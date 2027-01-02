"""离线回放单人导出文件，检查时间、轨迹、可用特征与事件。"""
import argparse
import json
from pathlib import Path
import sys

# 直接运行此脚本时导入项目内的 algorithm。根目录已有独立的 experiments.py。
ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from algorithm import ReplayInspector, replay


def trace(sample, events):
    identity = sample.track_id if sample.track_id is not None else "-"
    quality = ",".join(sample.invalid) or "ok"
    actions = ",".join(e.action for e in events) or "-"
    print(f"{sample.t_ms:7} ms  #{identity}  {sample.label:12}  {quality}  事件 {actions}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("directory", nargs="?", type=Path, help="含 frames.jsonl 和 events.csv 的目录")
    source.add_argument("--demo", action="store_true", help="使用随包合成示例")
    parser.add_argument("--trace", action="store_true", help="逐行显示帧状态和对应事件")
    parser.add_argument("--output", type=Path, help="另存新的 JSON 摘要，不覆盖已有文件")
    args = parser.parse_args()
    folder = ROOT / "examples" / "replay_demo" if args.demo else args.directory
    try:
        report = replay(folder, ReplayInspector(trace if args.trace else None))
        if args.output:
            if args.output.suffix.lower() != ".json":
                parser.error("输出文件应为 .json")
            args.output.parent.mkdir(parents=True, exist_ok=True)
            with args.output.open("x", encoding="utf8") as stream:
                json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
                stream.write("\n")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))

    coverage = report["coverage"]
    ratio = "无时间跨度" if coverage is None else f"{coverage:.1%}"
    print(f"帧数 {report['frames']}，有效 {report['valid_frames']}，"
          f"时长 {report['duration_ms']} ms，有效时间占比 {ratio}")
    print(f"轨迹 {report['track_ids']}，主标签 {report['label_counts']}")
    print(f"无效原因（可重叠） {report['invalid_reasons']}")
    print(f"提示 {len(report['prompts'])} 次，事件 {len(report['events'])} 条，"
          f"其中流末收尾 {report['eof_events']} 条")
    for e in report["events"]:
        print(f"  #{e['track_id']}  {e['action']}  {e['start_ms']}–{e['end_ms']} ms"
              f"  峰值 {e['peak_ms']} ms  {e['reason']}")
    if args.output:
        print(f"摘要已保存至 {args.output}")


if __name__ == "__main__":
    # Windows 重定向输出时可能使用不支持中文的系统代码页。
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
