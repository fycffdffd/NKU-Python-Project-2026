"""复算三组冻结短片。计时仅覆盖 transform、全部示范距离和近邻聚合。"""
import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithm.expression_match import ACTIONS, ExpressionMatcher
from algorithm.fast_match import FastExpressionMatcher
from algorithm.replay import read_frames
from public_study import short_clip
from surprise_study import fingerprint


def run(root):
    frozen = root/"surprise-v1/frozen"
    if fingerprint(frozen) != json.loads((frozen/"freeze.json").read_text(encoding="utf8")):
        raise ValueError("冻结算法或训练结果已变化")
    reference = ExpressionMatcher.load(frozen/"model.json")
    portable = FastExpressionMatcher.load(frozen/"model.json")
    portable._kernel = None
    native = FastExpressionMatcher.load(frozen/"model.json")
    models = {"reference": reference, "numpy": portable}
    if native._kernel is not None:
        models["native"] = native
    elapsed = {name: [] for name in models}
    max_error = dict.fromkeys(models, 0.)
    groups = {}
    seen = set()
    for folder in ("surprise-v1/frozen", "surprise-v1/holdout", "surprise-v2/confirmation"):
        with (root/folder/"predictions.csv").open(encoding="utf-8-sig", newline="") as f:
            rows = list(csv.DictReader(f))
        if not rows:
            raise ValueError(f"缺少样本 {folder}")
        groups[folder] = len(rows)
        for row in rows:
            key = row["key"]
            if key in seen:
                raise ValueError(f"重复样本 {key}")
            frames = list(read_frames(root/"public-study/features"/key/"frames.jsonl"))
            delta = short_clip({}, frames).delta
            if not seen:
                for model in models.values():
                    model.predict(delta)
            seen.add(key)
            costs = {}
            # 轮换执行顺序，避免每次都由同一后端先运行。
            order = list(models)
            i = len(seen) % len(order)
            for name in order[i:] + order[:i]:
                model = models[name]
                start = perf_counter_ns()
                distances = model.distances(delta)
                result = model.aggregate(distances)
                elapsed[name].append((perf_counter_ns()-start)/1e6)
                costs[name] = distances
                if (result["action"] != row["optimized"] or
                        any("|".join(result["examples"][k]) != row["refs_"+k] or
                            abs(result["distances"][k]-float(row["new_"+k])) > 1e-10 for k in ACTIONS)):
                    raise ValueError(f"{key} 的 {name} 预测、近邻或类距离与冻结结果不一致")
            for name, values in costs.items():
                errors = [abs(values[k]-v) for k, v in costs["reference"].items()]
                if not np.isfinite(errors).all() or max(errors) > 1e-10:
                    raise ValueError(f"{key} 的 {name} 示范距离发生变化")
                max_error[name] = max(max_error[name], max(errors))
    times = {name: dict(median_ms=float(np.median(v)), p95_ms=float(np.percentile(v, 95)),
                        speedup=float(np.median(elapsed["reference"])/np.median(v)),
                        max_abs_error=max_error[name]) for name, v in elapsed.items()}
    return dict(groups=groups, clips=len(seen), examples=len(reference.examples), results=times)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("runs"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = json.dumps(run(args.runs), indent=2, allow_nan=False)
    print(result)
    if args.output:
        args.output.parent.mkdir(exist_ok=True, parents=True)
        with args.output.open("x", encoding="utf8") as f:
            f.write(result+"\n")
