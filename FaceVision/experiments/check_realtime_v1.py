"""六步合成输入联调。复用本地 V1 模型，验证遮挡补测、错标纠正和回放。"""
import argparse
from dataclasses import replace
from pathlib import Path
import sys
from unittest.mock import patch

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithm.contracts import ActionEvent, CUE_KEYS, FrameSample
from algorithm.live import LiveChallenge
from algorithm.plan import load_plan
from algorithm.report import export
from algorithm.session import score_session


def check(path):
    plan, bank = load_plan(path)
    engine = LiveChallenge(plan, bank)
    engine.start(0)
    rest = FrameSample(0, 1, "neutral", dict.fromkeys(CUE_KEYS, 0.), {}, ("neutral",), False, ())
    frames, events, prompts = [], [], []
    with patch.object(bank.matcher, "predict", wraps=bank.matcher.predict) as predict:
        for t in range(0, 60000, 50):
            frame = replace(rest, t_ms=t)
            batch = ()
            if prompts:
                step, shown = prompts[-1]
                task = bank[plan[step-1].action]
                curve = task.trajectory[5:-5]
                start = shown+300
                i = (t-start)//50
                # 只更改模拟视觉层的主标签和事件，保留动作轨迹与强度。
                label = "smile" if task.action == "surprise" else task.action
                if step == 2 and engine.attempt == 1:
                    if 500 <= t-shown < 1100:
                        frame = replace(frame, invalid=("occlusion_risk",))
                elif 0 <= i < len(curve):
                    values = {k: v*s for k, v, s in zip(task.keys, curve[i], task.scales)}
                    frame = replace(frame, label=label, tags=(label,), cues={**rest.cues, **values},
                                    intensity={task.action: max(map(abs, curve[i]))})
                elif i == len(curve)+1:
                    batch = (ActionEvent(1, label, start, start+250, start+50*(len(curve)-1), "release"),)
            frames.append(frame)
            events.extend(batch)
            state = engine.push(frame, batch)
            if state.need_ack:
                prompts.append((state.step_id, t+50))
                engine.ack_prompt(*prompts[-1])
            if state.done:
                break
        report = engine.finish(t)
        if predict.call_count != 3:
            raise RuntimeError(f"期望仅匹配 3 次，实际 {predict.call_count} 次")
    if report != score_session(frames, events, plan, bank, prompts):
        raise RuntimeError("实时与离线复算不一致")
    legacy = score_session(frames, events, plan, dict(bank), prompts)
    if (report["status"] != "complete" or report["graded"] != 6 or report["retries"] != 1
            or legacy["matched"] != 5 or legacy["observed"][2] != "smile"
            or report["observed"][2] != "surprise"):
        raise RuntimeError("六步联调结果不符合预期")
    print("合成输入 · 复核前匹配 5/6，复核后 6/6，补测 1 次，V1 调用 3 次，逐帧与回放一致")
    return dict(report, demo=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.output, check(Path(__file__).resolve().parents[1]/"examples/challenge_v1_demo.json"))
