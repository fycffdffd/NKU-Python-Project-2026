"""比较同类动作的动态相似度，导出路径、局部误差和离线图表。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithm import read_events, read_frames
from algorithm.contracts import ACTIONS
from algorithm.dynamic import score_event, score_trajectory
from algorithm.templates import build_template, load_templates


def demo():
    """三个受控算例，后两个使用相同的非均匀速度变化。"""
    from build_templates import synthetic

    demos = [item for name, item in synthetic() if name == "surprise"]
    t = build_template(demos, source="synthetic", template_id="surprise-synthetic-v1")
    x = np.array(t.trajectory)
    grid = np.interp(np.linspace(0, 1, 57), [0, .35, .72, 1], [0, .19, .78, 1])
    slow = np.column_stack([np.interp(grid, np.linspace(0, 1, len(x)), c) for c in x.T])
    changed = slow.copy()
    changed[24:32, t.keys.index("eye_wide")] *= .2
    return [dict(title=title, **score_trajectory(curve, t)) for title, curve in (
        ("原始轨迹", x), ("仅改变节奏", slow), ("改变节奏并减小睁眼幅度", changed))]


def evaluate(folder, templates, action, start_ms):
    bank = load_templates(templates)
    frames = list(read_frames(folder / "frames.jsonl"))
    results, skipped = [], []
    for event in read_events(folder / "events.csv"):
        if event.action not in ACTIONS[1:] or (action and event.action != action):
            continue
        if start_ms is not None and event.start_ms != start_ms:
            continue
        title = f"{event.action} · #{event.track_id} · {event.start_ms} ms"
        if event.action not in bank:
            skipped.append(f"{title}：模板库未覆盖该类")
            continue
        try:
            results.append(dict(title=title, **score_event(frames, event, bank[event.action])))
        except ValueError as exc:
            skipped.append(f"{title}：{exc}")
    return results, skipped


def export(folder, report):
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    page = Path(__file__).with_name("dtw_report.html").read_text(encoding="utf8")
    # JSON 置于非执行的 script 标签，转义小于号以免标识符提前结束标签。
    page = page.replace("__DTW_REPORT__", text.replace("<", r"\u003c"))
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "alignment.json").write_text(text + "\n", encoding="utf8")
    (folder / "report.html").write_text(page, encoding="utf8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="内置三组合成对照")
    source.add_argument("--session", type=Path, help="V9 单人导出目录")
    parser.add_argument("--templates", type=Path, help="第二阶段模板库 JSON")
    parser.add_argument("--action", choices=ACTIONS[1:], help="只比较某类动作")
    parser.add_argument("--start-ms", type=int, help="指定 events.csv 中的事件起点")
    parser.add_argument("--output", type=Path, help="新建报告目录，不覆盖已有目录")
    args = parser.parse_args()
    if args.demo and (args.templates or args.action or args.start_ms is not None):
        parser.error("模板、动作与起点参数只适用于 --session")
    if args.session and not args.templates:
        parser.error("--session 需要 --templates")
    try:
        if args.demo:
            results, skipped = demo(), []
        else:
            results, skipped = evaluate(args.session, args.templates, args.action, args.start_ms)
        for message in skipped:
            print(f"未评分 {message}", file=sys.stderr)
        if not results:
            parser.error("没有可评分动作，请检查事件、模板、静息基线和复位情况")
        if results[0]["template_source"] == "synthetic":
            print("合成模板，仅供验证流程")
        for r in results:
            print(f"{r['title']}   动态分 {r['score']:.2f}   DTW {r['distance']:.4f}"
                  f"   线性对照 {r['linear_distance']:.4f}   路径 {len(r['path'])} 格")
            region = r["worst_region"]
            if region:
                print(f"  局部偏差 {region['start_ms']}–{region['end_ms']} ms"
                      f"  {region['phase']} / {region['feature']}  {region['signed_error']:+.3f}")
        if args.output:
            export(args.output, dict(schema_version=1, demo=args.demo,
                                     results=results, skipped=skipped))
            print(f"已保存 {args.output / 'report.html'} 和 alignment.json")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
