"""本地联调入口。无参数运行只处理示例照片。"""
import argparse
import csv
from vision.events import FIELDS
from vision.reference import ACTIONS,NAMES
from contextlib import ExitStack
from datetime import datetime
import json
from pathlib import Path
import sys
import time
import cv2

from vision.scene import SceneVision
from vision.dashboard import dashboard, annotated
from vision.reference import predict
from vision.sources import open_stream, read_image
from vision.trials import Trials

HERE = Path(__file__).resolve().parent
WINDOW = "Face Vision"


def encode(path, frame):
    ok, data = cv2.imencode(".png", frame)
    if not ok:
        raise OSError("无法编码图片")
    data.tofile(path)


def record(r, full):
    return json.dumps({"prediction": predict(r), **r.to_dict(points=full, raw=True)},
                      ensure_ascii=False, allow_nan=False)


def records(faces,full,multi=False):
    if not multi and len(faces)==1:
        return record(faces[0],full)
    return json.dumps({"timestamp_ms":faces[0].timestamp_ms,
                       "faces":[json.loads(record(r,full)) for r in faces if r.detected]},
                      ensure_ascii=False,allow_nan=False)


def snapshot(folder,frame,faces,mode,model,selected=0):
    folder.mkdir(parents=True,exist_ok=True)
    encode(folder/"overlay.png",annotated(frame,faces,mode))
    encode(folder/"analysis.png",dashboard(frame,faces,model,mode=mode,selected=selected))
    (folder/"features.json").write_text(records(faces,True,model.max_faces>1),encoding="utf8")
    print(f"已保存 {folder}")


def process_stream(args, folder, model, challenge=None):
    camera = args.camera is not None
    trial = Trials(folder, args.repeats) if args.test else None
    modes = ["contour", "mesh", "off"]
    mode, log, writer = args.draw, None, None
    count = found = selected = 0
    with ExitStack() as stack:
        frames, rate = stack.enter_context(open_stream(args.camera if camera else args.video))
        if args.export or args.save_video or challenge:
            folder.mkdir(parents=True, exist_ok=challenge is None)
        events = None
        if args.export:
            event_log=stack.enter_context((folder/"events.csv").open("w",newline="",encoding="utf-8-sig"))
            events=csv.DictWriter(event_log,fieldnames=FIELDS)
            events.writeheader()
            if challenge:
                challenge.open(stack)
            else:
                stack.callback(lambda:events.writerows(model.finish_events()))
            log = stack.enter_context((folder/"frames.jsonl").open("w", encoding="utf8"))
        if challenge:
            stack.callback(challenge.close, model, events, cancel=True)
        if not args.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
            stack.callback(cv2.destroyAllWindows)
        start = last = time.perf_counter()
        fps = 0.
        cancelled = False
        for t, frame in frames:
            if count==0:
                first=t
            tick = time.perf_counter()
            faces = model.process_all(frame, t)
            result = faces[0]
            found += int(result.detected)
            count += 1
            rows = challenge.push(result, model.events) if challenge else model.events
            if log and (not challenge or challenge.start_ms is not None):
                events.writerows(rows)
                log.write(records(faces, args.full,model.max_faces>1)+"\n")
            if args.save_video and (not challenge or challenge.start_ms is not None):
                if writer is None:
                    writer = cv2.VideoWriter(str(folder/"overlay.mp4"),
                                             cv2.VideoWriter_fourcc(*"mp4v"), rate,
                                             (result.width, result.height))
                    stack.callback(writer.release)
                    if not writer.isOpened():
                        raise OSError("当前系统无法写入 mp4v 视频")
                writer.write(annotated(frame, faces, mode, hide=bool(trial or challenge or model.cal.active)))
            if not args.headless:
                now = time.perf_counter()
                current = 1/max(.001, now-last)
                fps = current if not fps else .85*fps+.15*current
                last = now
                prompt = trial.step(now, result) if trial else None
                state = challenge.state if challenge else None
                if state and state.done:
                    challenge.close(model, events)
                    state = challenge.state
                cv2.imshow(WINDOW, dashboard(frame, faces, model, fps, mode, prompt, camera, selected,
                                             challenge_state=state))
                delay = 1 if camera else max(1, round(1000/rate-1000*(time.perf_counter()-tick)))
                key = cv2.waitKey(delay) & 255
                if state and state.need_ack:
                    challenge.acknowledge(t + int((time.perf_counter()-tick)*1000))
                if state and state.done:
                    while (key not in (27, 81, 113, 32)
                           and cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1):
                        key = cv2.waitKey(50) & 255
                    break
                if key in [27, ord("q"), ord("Q")] or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    cancelled = True
                    break
                if key in [ord("m"), ord("M")]:
                    mode = modes[(modes.index(mode)+1) % len(modes)]
                elif challenge:
                    if key == 32 and not model.cal.active:
                        challenge.begin(t)
                elif 49<=key<=55 and model.profile is not None and not trial:
                    k=ACTIONS[key-49]
                    try:
                        model.teach(k,result)
                        model.notice=f"已学习 {NAMES[k]} × {model.profile.counts[k]}    已登记 {len(model.profile.means)}/7 类"
                    except ValueError as exc:
                        model.notice=str(exc)
                    print(model.notice)
                elif key==9:
                    selected=(selected+1)%len(faces)
                elif key in (67,99) and args.faces==1 and (not trial or trial.start is None):
                    model.calibrate()
                elif key in (82,114) and (not trial or trial.start is None):
                    model.cal.reset()
                    for tr in model.tracks.values():
                        tr.clear()
                elif trial and key == 32 and not model.cal.active:
                    trial.begin(time.perf_counter())
                elif not trial and key in [ord("s"), ord("S")]:
                    snapshot(folder/str(count), frame, faces, mode, model, selected)
            if args.limit and count >= args.limit:
                break
        if challenge:
            challenge.close(model, events, cancel=cancelled)
        print(f"共 {count} 帧，检出 {found} 帧，实际处理 {count/(time.perf_counter()-start):.1f} FPS")
        if folder.exists():
            print(folder)
    if args.export and count and not challenge:
        from event_chart import render
        render(folder,first,t)


def main():
    cv2.setNumThreads(4)
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, help="摄像头编号，从 0 开始")
    source.add_argument("--image", type=Path)
    source.add_argument("--video", type=Path)
    p.add_argument("--draw", choices=["contour", "mesh", "off"], default="contour")
    p.add_argument("--test", action="store_true", help="按提示完成七类动作测试")
    p.add_argument("--challenge", type=Path, help="单人挑战计划 JSON，摄像头按提示挑战，视频自由回放")
    p.add_argument("--repeats", type=int, default=3, help="每类轮数，默认 3，最多 50")
    p.add_argument("--headless", action="store_true")
    p.add_argument("--limit", type=int, help="流模式最多处理帧数")
    p.add_argument("--export", action="store_true", help="逐帧保存系数和质量信息")
    p.add_argument("--full", action="store_true", help="同时保存全部关键点，需配合 --export")
    p.add_argument("--save-video", action="store_true", help="另存叠加视频，不含音频")
    p.add_argument("--output", type=Path)
    p.add_argument("--faces",type=int,default=1,help="同时分析人数上限，1 到 6")
    p.add_argument("--reference",type=Path,help="单人自然表情校准图")
    p.add_argument("--calibrate",action="store_true",help="自动从视频开头采集自然表情")
    p.add_argument("--no-adaptive",action="store_true",help="关闭自动曝光校正")
    p.add_argument("--no-pose",action="store_true",help="关闭三维几何补偿")
    p.add_argument("--no-reject",action="store_true",help="关闭附加质量与低分拒判")
    p.add_argument("--enhance", action="store_true", help="低照度下开启 CLAHE")
    p.add_argument("--max-side", type=int, default=960)
    p.add_argument("--tau", type=float, default=75., help="EMA 时间常数，毫秒。0 关闭附加滤波")
    p.add_argument("--profile",type=Path,help="单人动作档案 JSON，流预览中按数字键登记")
    p.add_argument("--teach",choices=ACTIONS,help="给一张明确标注的图片登记动作")
    p.add_argument("--ema",action="store_true",help="改用 V5 固定时间常数")
    p.add_argument("--report",action="store_true",help="重建离线实验图表")
    args = p.parse_args()
    if args.report and args.challenge:
        p.error("挑战不能与重建实验图表同时使用")
    if args.report:
        from charts import build
        print(build(HERE/"results"))
        return
    if args.profile and (args.faces!=1 or args.profile.suffix.lower()!=".json" or args.no_reject):
        p.error("个人学习需要单人、启用质量检查和 .json 档案")
    if args.test and args.profile and not args.profile.is_file():
        p.error("请先登记个人档案")
    if args.teach and (not args.profile or not args.image):
        p.error("--teach 需配合 --profile 和 --image")
    stream = args.camera is not None or args.video is not None
    if args.test and (args.camera is None or args.headless):
        p.error("--test 需要 --camera 及预览窗口")
    if args.faces!=1 and (args.test or args.reference or args.calibrate):
        p.error("个人校准与测试仅支持单人")
    if args.calibrate and (not stream or args.reference):
        p.error("--calibrate 需要相机或视频，不能与校准图同时使用")
    if args.full and not args.export:
        p.error("--full 需配合 --export")
    if not stream and (args.save_video or args.export or args.limit):
        p.error("导出视频、逐帧日志、帧数限制仅支持流模式")
    if args.limit is not None and args.limit < 1:
        p.error("--limit 必须为正整数")
    folder = args.output or HERE/"runs"/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    challenge = None
    if args.challenge:
        from challenge_stream import ChallengeRun
        challenge = ChallengeRun(args, folder)
    with SceneVision(video=stream,enhance=args.enhance,max_side=args.max_side,
                     profile=args.profile,temporal=not args.ema,
                     max_faces=args.faces,tau_ms=args.tau,adaptive=not args.no_adaptive,
                     compensate=not args.no_pose,rejection=not args.no_reject) as model:
        if args.reference:
            model.set_reference(read_image(args.reference))
        if args.calibrate:
            model.calibrate()
        if stream:
            process_stream(args, folder, model, challenge)
        else:
            image = read_image(args.image or HERE/"examples"/"astronaut.png")
            faces = model.process_all(image, 0)
            r,selected=faces[0],0
            if args.teach:
                model.teach(args.teach,r)
                print("已更新",args.profile,model.profile.counts)
                return
            snapshot(folder, image, faces, args.draw,model)
            print(predict(r), len(r.landmarks), len(r.blendshapes), r.quality["flags"])
            if not args.headless:
                mode = args.draw
                try:
                    while True:
                        cv2.imshow(WINDOW, dashboard(image,faces,model,mode=mode,selected=selected))
                        key = cv2.waitKey(50) & 255
                        if key in (27, 81, 113) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                            break
                        if key in (77, 109):
                            mode = {"contour":"mesh", "mesh":"off", "off":"contour"}[mode]
                        if key == 9:
                            selected=(selected+1)%len(faces)
                        if key in (83, 115):
                            snapshot(folder, image, faces, mode,model,selected)
                finally:
                    cv2.destroyAllWindows()


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, RuntimeError, cv2.error) as e:
        sys.exit(f"运行失败：{e}")
