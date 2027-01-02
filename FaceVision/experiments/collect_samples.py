"""单人逐段采集。空格开始，回车确认保存。只写本地特征、事件和审核清单。"""
import argparse
import csv
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from algorithm import adapt_events, adapt_frame
from algorithm.features import SPECS, fit_baseline
from algorithm.feedback import NAMES, quality_hint
from algorithm.sequence import prepare_events
from algorithm.study import FIELDS, check_clip, fit_bank, load_study, write_bank


def record(f):
    return dict(timestamp_ms=f.t_ms, prediction=f.label, detected=f.track_id is not None,
                quality=dict(track_id=f.track_id, adjusted=f.cues, intensity=f.intensity,
                             tags=f.tags, calibrated=f.calibrated, rejection=f.invalid))


def save_clip(root, number, person, split, condition, frames, event):
    directory = root/f"clip-{number:03}"
    directory.mkdir()
    with (directory/"frames.jsonl").open("x", encoding="utf8") as out:
        for f in frames:
            out.write(json.dumps(record(f), allow_nan=False)+"\n")
    with (directory/"events.csv").open("x", encoding="utf8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(asdict(event)))
        writer.writeheader()
        writer.writerow(asdict(event))
    path = root/"manifest.csv"
    with path.open("a", encoding="utf-8-sig", newline="") as out:
        writer = csv.writer(out)
        if not out.tell():
            writer.writerow(FIELDS)
        writer.writerow([split, person, directory.name, event.action, event.start_ms,
                         condition, 1, "", ""])


class Take:
    def __init__(self, action, train):
        self.action, self.train = action, train
        self.frames, self.events = [], []
        self.phase, self.hint = "ready", "按空格开始，先保持自然表情"
        self.progress = 0.
        self.event = None

    def start(self):
        self.phase, self.hint = "rest", "自然合唇，放松眉眼 1.5 秒"

    def reject(self, reason):
        self.phase, self.hint = "failed", reason

    def push(self, f, events):
        if self.phase not in ("rest", "action"):
            return
        self.frames.append(f)
        if self.phase == "rest":
            if not f.valid or f.label != "neutral" or set(f.tags)-{"neutral"}:
                self.frames.clear()
                self.progress = 0.
                self.hint = quality_hint(f.invalid) if not f.valid else "先放松，等待动作提示"
                return
            if len(self.frames) > 1:
                prev = self.frames[-2]
                if (f.t_ms-prev.t_ms > 200 or f.track_id != prev.track_id
                        or f.calibrated != prev.calibrated):
                    self.frames = [f]
            self.progress = min(1., (f.t_ms-self.frames[0].t_ms)/1500, len(self.frames)/10)
            self.hint = "请继续放松，暂时不要做动作"
            if self.progress >= 1:
                self.base = fit_baseline(self.frames)
                self.phase, self.hint = "action", "现在开始做动作，达到时长后放松"
                self.progress = 0.
                self.levels = []
            return
        if f.valid and (f.track_id, f.calibrated) != (self.base.track_id, self.base.calibrated):
            return self.reject("轨迹或校准状态已改变")
        self.events.extend(e for e in events if e.start_ms > self.base.end_ms)
        if f.valid and f.label == self.action:
            # 对齐最终审核的高强度平台，避免把慢起势计入保持。
            self.levels.append((f.t_ms, f.intensity.get(self.action, 0.)))
            peak = max(v for _, v in self.levels)
            begin = f.t_ms
            for stamp, strength in reversed(self.levels):
                if peak <= 0 or strength < .8*peak or begin-stamp > 150:
                    break
                begin = stamp
            if self.progress < 1:
                self.progress = min(1., (f.t_ms-begin)/SPECS[self.action].hold_ms)
            self.hint = "请恢复自然表情" if self.progress >= 1 else "保持同一幅度，直到进度条填满"
        elif not f.valid:
            self.hint = quality_hint(f.invalid)
            self.levels.clear()
            self.progress = 0.
        else:
            self.levels.clear()
            self.hint = "等待动作结束，保持放松" if self.events or self.progress else "请按提示做动作"
        if f.t_ms-self.base.end_ms > 8000:
            return self.reject("本次超时，请重新采集")
        if not self.events or not f.valid or f.label != "neutral":
            return
        primary, _, problems = prepare_events(self.frames, self.events)
        if not primary or f.t_ms-primary[-1].end_ms < 300:
            return
        if problems:
            return self.reject(problems[0])
        if len(primary) != 1 or primary[0].action != self.action:
            return self.reject("主动作与目标不符，或检测到多个动作")
        try:
            check_clip(self.frames, primary[0], self.train)
        except ValueError as exc:
            return self.reject(str(exc))
        self.event = primary[0]
        self.phase = "review"
        self.hint = f"事件持续 {self.event.duration_ms} ms，请确认刚才的动作是否符合提示"


def panel(image, take, i, total, condition):
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw
    from vision.dashboard import line
    frame = cv2.flip(image, 1)
    h, w = frame.shape[:2]
    preview = cv2.resize(frame, (720, round(720*h/w)))
    height = max(500, len(preview))
    canvas = np.full((height, 1120, 3), (38, 26, 12), np.uint8)
    y = (height-len(preview))//2
    canvas[y:y+len(preview), :720] = preview
    side = Image.new("RGB", (400, height), "#0e1d2d")
    draw = ImageDraw.Draw(side)
    accent = "#ffbd75" if take.phase == "failed" else "#57e1c1"
    title = "示范采集" if take.train else "留出测试"
    line(draw, 20, 24, f"FaceVision    /    {title}    {i} / {total}", 17, accent, True)
    phase = dict(ready="准备", rest="自然表情", action="请开始", review="已通过检查 · 等待确认", failed="未通过检查")
    line(draw, 20, 85, phase[take.phase], 18)
    action = "放松静息" if take.phase == "rest" else NAMES[take.action]
    line(draw, 20, 127, action, 32, accent, True)
    note = {"standard": "标准示范", "normal": "正常速度", "fast": "加快起势和回落",
            "slow": "放慢起势和回落"}[condition]
    line(draw, 20, 184, f"{note}    保持 {SPECS[take.action].hold_ms/1000:g} 秒", 17)
    draw.rounded_rectangle((20, 228, 380, 240), 6, fill="#304559")
    if take.progress > .01:
        draw.rounded_rectangle((20, 228, 20+360*take.progress, 240), 6, fill=accent)
    for j in range(0, min(60, len(take.hint)), 20):
        line(draw, 20, 265+26*(j//20), take.hint[j:j+20], 17, accent)
    if take.phase == "review":
        draw.rounded_rectangle((20, height-162, 380, height-111), 9, fill=accent)
        line(draw, 36, height-146, "按回车确认保存，进入下一段", 20, "#103536", True)
        line(draw, 20, height-90, "R  重录    N  跳过    Q  退出且不保存本段", 16)
    else:
        line(draw, 20, height-134, "仅确认后保存特征，不保存画面", 16)
        line(draw, 20, height-90, "R  重录     N  跳过     Q  结束", 16)
    line(draw, 20, height-48, "单人采集  ·  请确保参与者同意", 15, "#afc4d4")
    canvas[:, 720:] = np.asarray(side)[:, :, ::-1]
    return canvas


def collect(args, folder):
    import cv2
    from vision.scene import SceneVision
    from vision.sources import open_stream
    from vision.reference import predict

    training = args.split == "train"
    jobs = [(a, "standard" if training else ("normal", "fast", "slow")[r%3])
            for r in range(args.repeats) for a in args.actions]
    index = kept = 0
    take = Take(jobs[0][0], training)
    window = "FaceVision | Sample collection"
    with SceneVision(video=True, max_faces=1) as model, open_stream(args.camera) as (frames, _), \
            (folder/"attempts.csv").open("x", newline="", encoding="utf-8-sig") as log:
        audit = csv.writer(log)
        audit.writerow(["index", "action", "condition", "decision", "reason"])
        try:
            for t, frame in frames:
                action, condition = jobs[index]
                result = model.process_all(frame, t)[0]
                take.push(adapt_frame(result, predict(result)), adapt_events(model.events))
                cv2.imshow(window, panel(frame, take, index+1, len(jobs), condition))
                key = cv2.waitKey(1) & 255
                if key in (27, 81, 113) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                    audit.writerow([index+1, action, condition, "quit", take.hint])
                    break
                if key in (10, 13) and take.phase == "review":
                    save_clip(folder, kept+1, args.person, args.split, condition, take.frames, take.event)
                    kept += 1
                    decision = "accepted"
                elif key in (78, 110):
                    decision = "skipped"
                elif key in (82, 114):
                    decision = "retry"
                else:
                    if key == 32 and take.phase == "ready":
                        take.start()
                    continue
                audit.writerow([index+1, action, condition, decision, take.hint])
                log.flush()
                if decision != "retry":
                    index += 1
                if index == len(jobs):
                    break
                take = Take(jobs[index][0], training)
                take.start()
        finally:
            model.finish_events()
            cv2.destroyAllWindows()
    print(f"已保存 {kept} 段，目录 {folder}")
    if kept and training:
        clips, _ = load_study([folder/"manifest.csv"])
        counts = {a: sum(c.action == a for c in clips) for a in args.actions}
        if min(counts.values()) >= 3:
            bank, _ = fit_bank(clips)
            write_bank(folder, bank)
            print("已生成 templates.json 和 challenge.json")
        else:
            print("示范数量尚不足，可合并多份清单建库", counts)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--person", required=True, help="匿名参与者编号，如 P01")
    p.add_argument("--split", required=True, choices=["train", "test"])
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--actions", nargs="+", choices=list(SPECS), default=list(SPECS))
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", args.person) or args.repeats < 1:
        p.error("请使用匿名英数字编号，重复次数须为正")
    if len(set(args.actions)) != len(args.actions):
        p.error("动作列表不能重复，重复次数请用 --repeats")
    folder = args.output or ROOT/"runs"/f"{args.person}-{args.split}-{datetime.now():%Y%m%d-%H%M%S}"
    try:
        folder.mkdir(parents=True)
        collect(args, folder)
    except (OSError, RuntimeError, ValueError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
