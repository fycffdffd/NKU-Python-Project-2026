"""从合成输入完整重算课堂演示。只打包本次生成的内容，不扫描历史 runs。"""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

import compare_dtw
import compare_scoring
import score_challenge
from algorithm import ReplayInspector, replay
from algorithm.report import export
from algorithm.templates import load_templates
from study_fixture import generate


def replay_data():
    states, frames = [], []

    def observe(sample, state):
        view = dict(phase=state.phase, step=state.step_id, attempt=state.attempt,
                    hint=state.hint, notes=list(state.feedback), label=sample.label if sample.valid else None)
        if not states or states[-1] != view:
            states.append(view)
        strength = sample.intensity.get(sample.label, 0.)
        frames.append([sample.t_ms, len(states)-1, round(state.progress, 4),
                       round(strength, 4) if sample.valid else None])

    score = score_challenge.live_demo(observe)
    score["demo"] = True
    return dict(states=states, frames=frames, score=score)


def check_demo(trace, curves, study):
    score = trace["score"]
    frames = trace["frames"]
    if (not score.get("demo") or score["template_sources"] != ["synthetic"]
            or score["status"] != "complete" or score["retries"] != 1
            or score["matched"] != 4 or score["sequence_score"] != 80
            or round(score["total"], 2) != 73.87):
        raise ValueError("五步挑战结算异常，请检查评分回归")
    if (not frames or frames[0][0] != 0 or any(b[0]-a[0] != 50 for a, b in zip(frames, frames[1:]))
            or trace["states"][frames[-1][1]]["phase"] != "DONE"
            or not any(s["phase"] == "RETRY" and s["step"] == 2 for s in trace["states"])):
        raise ValueError("挑战回放时间轴不完整")
    if (len(curves) != 3 or any(c["template_source"] != "synthetic" for c in curves)
            or curves[0]["score"] != 100 or curves[1]["distance"] >= curves[1]["linear_distance"]
            or curves[2]["worst_region"]["feature"] != "eye_wide"):
        raise ValueError("DTW 对照未通过")
    c = study["config"]
    if (c["source"] != "synthetic" or c["train_count"] != 18 or c["test_count"] != 378
            or c["seed"] != 2026 or c["shared_people"] or study["quality"][0]["pairs"] != 216
            or len(study["methods"]) != 6 or len(study["sequence"]) != 4):
        raise ValueError("实验来源、数据规模或对照组不符")


def render(trace, pages):
    # srcdoc 在 file:// 下直接使用内嵌报告，无需本地服务器或跨文件请求。
    template = Path(__file__).with_name("defense.html").read_text(encoding="utf8")
    data = json.dumps(dict(**trace, pages=pages), ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).replace("<", r"\u003c")
    return template.replace("__DEFENSE_DATA__", data)


def build(output):
    output.mkdir(parents=True, exist_ok=False)
    sample = replay(ROOT/"examples/replay_demo", ReplayInspector())
    if (sample["frames"], sample["valid_frames"], sample["eof_events"]) != (10, 8, 1):
        raise ValueError("适配器回放检查失败")
    trace = replay_data()
    export(output/"score", trace["score"])
    curves = compare_dtw.demo()
    compare_dtw.export(output/"dtw", dict(schema_version=1, demo=True, results=curves, skipped=[]))
    study = compare_scoring.experiment(list(generate(2026)), [], output/"study", 2026, 3)
    bank = load_templates(output/"study/templates.json")
    if len(bank) != 6 or any(t.sample_count != 3 or t.source != "synthetic" for t in bank.values()):
        raise ValueError("合成模板回读失败")
    check_demo(trace, curves, study)
    pages = [(output/name/"report.html").read_text(encoding="utf8")
             for name in ("score", "dtw", "study")]
    (output/"index.html").write_text(render(trace, pages), encoding="utf8")
    print("演示自检通过，打开", output/"index.html")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="新的输出目录")
    args = p.parse_args()
    try:
        build(args.output)
    except (ValueError, OSError) as e:
        p.error(str(e))


if __name__ == "__main__":
    main()
