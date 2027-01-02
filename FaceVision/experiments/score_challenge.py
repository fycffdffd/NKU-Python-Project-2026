"""读取 FaceVision 单人导出和挑战计划，生成可追溯的整场成绩。"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithm import FrameSample, ActionEvent, replay
from algorithm.contracts import ACTIONS, CUE_KEYS
from algorithm.features import SPECS
from algorithm.plan import load_plan
from algorithm.report import export
from algorithm.session import SessionScorer, make_plan, score_session
from algorithm.templates import build_template, load_templates

NAMES = dict(zip(ACTIONS, ("中性", "微笑", "皱眉", "惊讶", "张嘴", "单眼闭合", "嘟嘴")))
OPS = dict(match="正确", substitute="错做", delete="漏做", insert="多做")


def demo_inputs():
    """五步合成挑战：按帧生成信号，不预设任何分项和总分。"""
    from build_templates import synthetic

    groups = list(synthetic())
    bank = {k: build_template([d for action, d in groups if action == k],
                              source="synthetic", template_id=f"{k}-synthetic-v1")
            for k in SPECS}
    plan = make_plan(["smile", "frown", "surprise", "wink", "pout"], bank)
    observed = ["smile", "frown", "open", "wink", "pout"]
    prompts = [(i+1, 2000 + i*4000) for i in range(len(plan))]
    rest = dict.fromkeys(CUE_KEYS, .02)
    rest.update(width=.56, brow=.23, inner_gap=.33, ear_max=.3, eye_ratio=.95)
    samples = {t: FrameSample(t, 1, "neutral", rest.copy(), {}, ("neutral",), False, ())
               for t in range(0, 21500, 50)}
    events = []
    for i, action in enumerate(observed):
        template = bank[action]
        start = prompts[i][1] + (300, 450, 350, 300, 1000)[i]
        active = list(template.trajectory[5:-5])
        if action == "wink":
            # 缩短稳定平台，保留起势和回落。
            del active[7:13]
        for j, vector in enumerate(active):
            t = start + j * 50
            level = max(abs(v) for v in vector)
            cues = rest.copy()
            for key, v, scale in zip(template.keys, vector, template.scales):
                amount = v * scale
                if action == "frown" and key == "brow_down" and level >= .8:
                    amount *= (1., .84, 1.16)[j % 3]
                cues[key] += amount
            samples[t] = FrameSample(t, 1, action, cues, {action: level}, (action,), False, ())
        events.append(ActionEvent(1, action, start, start+250, start+(len(active)-1)*50, "release"))
    return list(samples.values()), events, plan, bank, prompts


def live_demo(on_frame=None):
    """逐帧驱动状态机，模拟显示耗时、事件延迟和一次遮挡；用回放结果核验。"""
    from algorithm.live import LiveChallenge

    frames, events, plan, bank, prompts = demo_inputs()
    by_time = {f.t_ms: f for f in frames}
    engine = LiveChallenge(plan, bank)
    engine.start(0)
    emitted, samples, shown = [], [], []
    phase = None
    for t in range(0, 60000, 50):
        f = replace(frames[0], t_ms=t)
        batch = ()
        if shown:
            step, start = shown[-1]
            offset = start-prompts[step-1][1]
            e = events[step-1]
            if step == 2 and engine.attempt == 1:
                if 500 <= t-start < 1100:
                    f = replace(f, invalid=("occlusion_risk",))
            elif e.start_ms <= t-offset <= e.end_ms:
                f = replace(by_time[t-offset], t_ms=t)
            elif t-offset == e.end_ms+100:
                batch = (replace(e, start_ms=e.start_ms+offset, peak_ms=e.peak_ms+offset,
                                 end_ms=e.end_ms+offset),)
        samples.append(f)
        emitted.extend(batch)
        state = engine.push(f, batch)
        if on_frame is not None:
            on_frame(f, state)
        if phase != state.phase:
            print(f"{t:5} ms  {state.phase:9}  {state.prompt}")
            phase = state.phase
        if state.need_ack:
            shown.append((state.step_id, t+50))
            engine.ack_prompt(state.step_id, t+50)
        if state.done:
            report = engine.finish(t, ())
            if report != score_session(samples, emitted, plan, bank, shown):
                raise RuntimeError("逐帧结果与整场复算不一致")
            return report
    raise RuntimeError("合成挑战未能结束")


def fmt(value):
    return "—" if value is None else f"{value:.2f}"


def summary(report):
    print("合成对照，仅用于验证计算" if report["demo"] else "FaceVision 单人导出")
    print(f"模式 {report['mode']}   状态 {report['status']}   补测 {report['retries']} 次")
    if report["issues"]:
        print("观测不完整，以下对齐仅供排查，本场不结算。")
    for item in report["operations"]:
        expect = NAMES.get(item["expected"], "—")
        actual = NAMES.get(item["observed"], "—")
        line = f"{item['step_id'] or '·'}  {OPS[item['op']]}  {expect} → {actual}"
        s = item["scores"]
        if s:
            line += (f"  幅度 {fmt(s['amplitude'])}  动态 {fmt(s['dynamic'])}"
                     f"  保持 {fmt(s['hold'])}  响应 {fmt(s['response'])}  质量 {fmt(s['quality'])}")
        print(line)
    for note in report["feedback"]:
        print(f"建议 {note['step_id'] or '·'}  {note['text']}")
    for reason in report["issues"]:
        print("未完成：" + reason)
    if report["missing_templates"]:
        print("仅顺序练习，缺少模板：" + ", ".join(report["missing_templates"]))
    print(f"编辑代价 {report['edit_cost']:.1f}  顺序分 {fmt(report['sequence_score'])}"
          f"  匹配质量均值 {fmt(report['quality_mean'])}  综合分 {fmt(report['total'])}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="合成五步挑战")
    source.add_argument("--live-demo", action="store_true", help="逐帧模拟实时挑战和一次补测")
    source.add_argument("--session", type=Path, help="含 frames.jsonl 和 events.csv 的目录")
    parser.add_argument("--plan", nargs="+", choices=ACTIONS[1:], help="按要求依次列出目标动作")
    parser.add_argument("--challenge", type=Path, help="复用实时挑战的 JSON 计划")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--templates", type=Path, help="第二阶段模板库")
    mode.add_argument("--sequence-only", action="store_true", help="无模板时只检查顺序")
    parser.add_argument("--output", type=Path, help="新建报告目录，含 HTML 和 JSON")
    args = parser.parse_args()
    demo = args.demo or args.live_demo
    if (demo or args.challenge) and (args.plan or args.templates or args.sequence_only):
        parser.error("演示或挑战配置已指定任务和模板")
    if demo and args.challenge:
        parser.error("合成演示不能指定其他计划")
    if args.session and not args.challenge and (not args.plan or not (args.templates or args.sequence_only)):
        parser.error("回放需要 --plan，并选择 --templates 或 --sequence-only")
    try:
        if args.live_demo:
            report = live_demo()
        elif args.demo:
            report = score_session(*demo_inputs())
        elif args.challenge:
            report = replay(args.session, SessionScorer(*load_plan(args.challenge)))
        else:
            bank = load_templates(args.templates) if args.templates else {}
            report = replay(args.session, SessionScorer(make_plan(args.plan, bank), bank))
        report["demo"] = demo
        if not demo and "synthetic" in report["template_sources"]:
            print("注意：合成模板仅用于联调")
        summary(report)
        if args.output:
            export(args.output, report)
            print(f"已保存 {args.output / 'report.html'} 和 score.json")
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
