"""从人工确认的 V9 单人示范清单构建动作模板，或运行六类合成演示。"""
import argparse
import csv
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from algorithm import ActionEvent, FrameSample, read_events, read_frames
from algorithm.contracts import CUE_KEYS
from algorithm.features import SPECS, extract_demo
from algorithm.templates import build_template, load_templates, save_templates


def synthetic():
    """固定的动作曲线和不同个体偏移，仅用来联调，未采集用户信息。"""
    changes = {
        "smile": (.76, .10, .38, .05),
        "frown": (.58, -.05, -.04, -.06),
        "surprise": (.64, .54, .21, .26, .37),
        "open": (.48, .76, .04, .03, .02),
        "wink": (.81, -.75, -.03, .02),
        "pout": (.72, -.14, .40, .03),
    }
    for action, spec in SPECS.items():
        for index, ramp in enumerate((250, 300, 350)):
            start = 2000
            end = start + 2 * ramp + spec.hold_ms
            event = ActionEvent(1, action, start, start+ramp, end, "release")
            frames = []
            for t in range(0, end + 401, 50):
                active = start <= t <= end
                level = max(0., min(1., (t-start+50)/ramp, (end-t+50)/ramp))
                cues = dict.fromkeys(CUE_KEYS, .01)
                cues.update(width=.56, brow=.23, inner_gap=.33, ear_max=.3, eye_ratio=.95)
                for key, change in zip(spec.keys, changes[action]):
                    cues[key] += .01 * index + change * level * (.95 + .05 * index)
                label = action if active else "neutral"
                frames.append(FrameSample(t, 1, label, cues, {action: level}, (label,), False, ()))
            yield action, extract_demo(frames, event)


def from_manifest(path):
    """一个目录可录多类和多次。只接收清单中明确选中的动作及事件。"""
    selections = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not {"directory", "action"}.issubset(reader.fieldnames or ()):
            raise ValueError("清单缺少 directory 或 action 列")
        for row in reader:
            directory = (row.get("directory") or "").strip()
            action = (row.get("action") or "").strip()
            start = (row.get("start_ms") or "").strip()
            if (not directory or action not in SPECS or (start and not start.isdecimal())
                    or None in row or None in row.values()):
                raise ValueError(f"清单第 {reader.line_num} 行的目录、动作或时间格式错误")
            folder = (path.parent / directory).resolve()
            selections.setdefault(folder, []).append((action, int(start) if start else None))

    accepted = set()
    for folder, choices in selections.items():
        frames = list(read_frames(folder / "frames.jsonl"))
        events = read_events(folder / "events.csv")
        used = set()
        for action, start in choices:
            matches = [e for e in events if e.action == action and
                       (start is None or e.start_ms == start)]
            if not matches:
                raise ValueError(f"{folder.name} 找不到 {action} 的指定事件，请核对 events.csv")
            for event in matches:
                if event in used:
                    raise ValueError(f"{folder.name} 重复选择 {action} {event.start_ms} ms")
                used.add(event)
                try:
                    demo = extract_demo(frames, event)
                except ValueError as exc:
                    print(f"跳过 {folder.name} {action} {event.start_ms} ms：{exc}", file=sys.stderr)
                    continue
                accepted.add(action)
                yield action, demo
    selected = {a for choices in selections.values() for a, _ in choices}
    if selected - accepted:
        raise ValueError("以下动作没有合格示范：" + ", ".join(sorted(selected - accepted)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--demo", action="store_true", help="生成六类合成示范，仅供联调")
    inputs.add_argument("--manifest", type=Path, help="人工审核清单 CSV，目录相对清单解析")
    inputs.add_argument("--check", type=Path, help="只读取、校验并概览已有模板库")
    parser.add_argument("--output", type=Path, help="保存为新 JSON 文件，不覆盖已有模板")
    parser.add_argument("--allow-single", action="store_true", help="允许单条示范建模，仅供试用")
    args = parser.parse_args()
    if args.check and (args.output or args.allow_single):
        parser.error("--check 为只读模式")
    try:
        if args.check:
            templates = list(load_templates(args.check).values())
        else:
            source = "synthetic" if args.demo else "v9_export"
            groups = {}
            items = synthetic() if args.demo else from_manifest(args.manifest)
            for action, demo in items:
                groups.setdefault(action, []).append(demo)
            if not groups:
                raise ValueError("没有合格示范，请检查静息基线、动作和复位")
            templates = []
            for action, demos in groups.items():
                if len(demos) < 3 and not (args.allow_single and len(demos) == 1):
                    raise ValueError(f"{action} 仅有 {len(demos)} 条合格示范，建议每类至少 3 条")
                templates.append(build_template(demos, source=source,
                                                template_id=f"{action}-{source}-v1"))
            if args.output:
                save_templates(args.output, templates)
                print(f"已保存 {args.output}")
            else:
                print("预览模式，指定 --output 才会保存文件")
    except (ValueError, OSError, csv.Error) as exc:
        parser.error(str(exc))
    print("合成数据，仅用于联调" if templates[0].source == "synthetic" else "V9 导出示范")
    for t in templates:
        note = "（单样本试用）" if t.sample_count == 1 else ""
        print(f"{t.action:10} {t.sample_count} 条{note}，代表第 {t.representative_index + 1} 条，"
              f"{len(t.trajectory)} × {len(t.keys)}，间隔 {t.dt_ms} ms，"
              f"保持段降级 {t.fallback_count} 条")
    missing = [k for k in SPECS if k not in {t.action for t in templates}]
    if missing:
        print("本库未覆盖：" + ", ".join(missing))


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()
