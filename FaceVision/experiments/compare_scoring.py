"""第六阶段实验入口。模板仅由训练组构建，候选距离和消融共享测试片段。"""
import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from algorithm.benchmark import (compare_summary, grouped, quality_summary,
                                 sequence_study, trial_rows)
from algorithm.dynamic import score_trajectory
from algorithm.features import normalize
from algorithm.study import fit_bank, load_study, write_bank


def write_csv(path, rows):
    if not rows:
        return
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def experiment(clips, skipped, output, seed, repeats):
    bank, references = fit_bank(clips)
    synthetic = clips[0].origin == "synthetic"
    pairs, items = trial_rows(clips, bank, references, repeats)
    methods = compare_summary(pairs, items)
    quality, reviewers = quality_summary(items, synthetic)
    static = ROOT/"results"/"scene_cv.csv"
    sequence, failures = sequence_study(static, seed)
    train = [c for c in clips if c.split == "train"]
    tests = [c for c in clips if c.split == "test"]
    # 提前固定展示规则，避免仅展示算法优势最大的样例。
    chosen = next((c for c in tests if c.condition == "slow"), tests[0])
    t = bank[chosen.action]
    trace = score_trajectory(normalize(chosen.series(t.keys), t.scales), t,
                             start_ms=chosen.motion.start_ms)
    train_ids, test_ids = ({c.person for c in group} for group in (train, tests))
    config = dict(seed=seed, repeats=repeats, python=platform.python_version(),
                  numpy=np.__version__, source=clips[0].origin,
                  static_source="results/scene_cv.csv", static_sha256=sha256(static.read_bytes()).hexdigest(),
                  train_count=len(train), test_count=len(tests), train_people=len(train_ids),
                  test_people=len(test_ids), shared_people=sorted(train_ids & test_ids),
                  classes=list(bank), train_by_action=Counter(c.action for c in train),
                  test_by_action=Counter(c.action for c in tests),
                  representative={k: dict(person=c.person, start_ms=c.event.start_ms,
                                          index=bank[k].representative_index) for k, c in references.items()})
    summary = dict(config=config, methods=methods, quality=quality, reviewers=reviewers,
                   sequence=sequence, by_condition=grouped(pairs, items, "condition"),
                   by_fps=grouped(pairs, items, "fps"), by_action=grouped(pairs, items, "action"),
                   skipped=skipped, failures=sum(x["dtw_top"] != x["action"] for x in items))
    payload = dict(**summary, items=items, trace=trace, trace_condition=chosen.condition)
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    page = Path(__file__).with_name("study_report.html").read_text(encoding="utf8")
    output.mkdir(parents=True, exist_ok=False)
    write_bank(output, bank)
    for name, rows in (("pairs", pairs), ("scores", items), ("sequence_errors", failures),
                       ("excluded", skipped), ("comparison", methods), ("ablation", quality),
                       ("sequence", sequence), ("conditions", summary["by_condition"])):
        write_csv(output/(name+".csv"), rows)
    for name, obj in (("summary", summary), ("alignment", trace)):
        (output/(name+".json")).write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                                                    indent=2)+"\n", encoding="utf8")
    (output/"report.html").write_text(page.replace("__STUDY__", data), encoding="utf8")
    print("受控合成实验，不能推断真人表现" if synthetic else "V9 人工确认片段，结果仅针对入选样本")
    print(f"训练 {len(train)} 段，测试 {len(items)} 段，排除 {len(skipped)} 段")
    if config["shared_people"]:
        print("同人跨场次验证，不可报告跨人泛化")
    for row in methods:
        print(f"{row['method']:12} 同类距离 {row['same']:.4f}  异类距离 {row['other']:.4f}"
              f"  成对排序 {row['rank']:.2%}  首选命中 {row['top1']:.2%}")
    print("完整结果", output/"report.html")
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true", help="独立生成训练和验证轨迹")
    source.add_argument("--manifest", type=Path, nargs="+", help="已审核的采集清单，一份或多份")
    p.add_argument("--output", type=Path, required=True, help="新建输出目录")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--repeats", type=int, default=3, help="距离内核计时重复次数")
    p.add_argument("--allow-same-person", action="store_true", help="允许同人不同场次，报告标明局限")
    p.add_argument("--build-only", action="store_true", help="仅合并示范并导出模板和挑战计划")
    args = p.parse_args()
    if args.output.exists() or args.seed < 0 or args.repeats < 1:
        p.error("输出目录须为新路径，种子非负，重复次数为正")
    try:
        if args.demo:
            from study_fixture import generate
            clips, skipped = list(generate(args.seed)), []
        else:
            clips, skipped = load_study(args.manifest, allow_same_person=args.allow_same_person)
        if args.build_only:
            bank, _ = fit_bank(clips)
            args.output.mkdir(parents=True)
            write_bank(args.output, bank)
            write_csv(args.output/"excluded.csv", skipped)
            print(f"已保存 {len(bank)} 类模板，排除 {len(skipped)} 段", args.output)
        else:
            experiment(clips, skipped, args.output, args.seed, args.repeats)
    except (ValueError, OSError, csv.Error) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    main()
