"""同片段、同候选、同时间网格的算法对比；仅在实验中切换组件。"""
from collections import Counter, defaultdict
import csv
from itertools import combinations
from math import exp
from statistics import fmean, median
from time import perf_counter_ns

import numpy as np

from .dtw import distance, shape_curve
from .features import SPECS, normalize
from .scoring import WEIGHTS, quality_score, score_action
from .sequence import align_sequence
from .session import make_plan

METHODS = ("dtw", "linear", "absolute", "uniform", "no_shape", "first")
QUALITY = ("full", "linear", "no_amplitude", "no_dynamic", "no_hold",
           "no_stability", "no_duration")


def average(xs):
    values = list(xs)
    return fmean(values) if values else None


def linear_distance(x, y, weights):
    axis = np.linspace(0., len(y)-1, len(x))
    stretched = np.column_stack([np.interp(axis, np.arange(len(y)), col) for col in y.T])
    return float(np.sqrt(((x-stretched)**2) @ weights).mean())


def compare_pair(clip, template, reference, first, repeats):
    """耗时只包含两种距离计算，各自预热一次。其余消融共用相同的训练尺度。"""
    keys = template.keys
    w = np.asarray(template.weights)
    x = normalize(clip.series(keys), template.scales)
    y = np.asarray(template.trajectory)
    a, b = shape_curve(x, w), shape_curve(y, w)
    result = {}
    for name, metric in (("dtw", distance), ("linear", linear_distance)):
        result[name] = metric(a, b, w)
        times = []
        for _ in range(repeats):
            start = perf_counter_ns()
            metric(a, b, w)
            times.append((perf_counter_ns()-start)/1e6)
        result[name+"_ms"] = median(times)
    u = np.full(len(w), 1/len(w))
    result["uniform"] = distance(shape_curve(x, u), shape_curve(y, u), u)
    result["no_shape"] = distance(x, y, w)
    raw = [shape_curve(normalize(c.series(keys, center=False), template.scales), w)
           for c in (clip, reference)]
    result["absolute"] = distance(*raw, w)
    original = shape_curve(normalize(first.series(keys), template.scales), w)
    result["first"] = distance(a, original, w)
    return result


def quality_variants(scores, linear):
    """无提示的单动作评分。删除整项时对剩余项重新归一化。"""
    detail = scores["hold_detail"]
    a, d, h = (scores[k] for k in ("amplitude", "dynamic", "hold"))
    out = dict(full=scores["quality"], linear=quality_score(a, 100*exp(-linear/.5), h),
               no_stability=quality_score(a, d, detail["duration_ratio"]*100),
               no_duration=quality_score(a, d, detail["stability"]))
    for drop in ("amplitude", "dynamic", "hold"):
        keep = [k for k in ("amplitude", "dynamic", "hold") if k != drop]
        out["no_"+drop] = sum(WEIGHTS[k]*scores[k] for k in keep)/sum(WEIGHTS[k] for k in keep)
    return out


def trial_rows(clips, bank, references, repeats):
    if repeats < 1:
        raise ValueError("计时重复次数须为正")
    first = {k: next(c for c in clips if c.split == "train" and c.action == k) for k in bank}
    tests = [c for c in clips if c.split == "test"]
    if not tests or len(bank) < 2 or set(c.action for c in tests) != set(bank):
        raise ValueError("对照至少需要两类动作，测试和示范须覆盖相同的类别")
    pairs, items = [], []
    for i, clip in enumerate(tests, 1):
        ident = dict(clip=i, person=clip.person, action=clip.action, condition=clip.condition,
                     start_ms=clip.event.start_ms,
                     fps=round(1000*(len(clip.frames)-1)/(clip.frames[-1].t_ms-clip.frames[0].t_ms)))
        candidates = []
        for target, template in bank.items():
            metrics = compare_pair(clip, template, references[target], first[target], repeats)
            candidates.append(dict(**ident, target=target, same=target==clip.action, **metrics))
        pairs.extend(candidates)
        same = next(p for p in candidates if p["same"])
        t = bank[clip.action]
        step = make_plan([clip.action], bank)[0]
        s = score_action(clip.frames, clip.event, step, t, clip.motion.base)
        if not np.isclose(s["dtw_distance"], same["dtw"]):
            raise ValueError("实验与正式评分的 DTW 距离不一致")
        item = dict(**ident, rater1=clip.ratings[0], rater2=clip.ratings[1],
                    **quality_variants(s, same["linear"]),
                    amplitude=s["amplitude"], dynamic=s["dynamic"], hold=s["hold"],
                    worst_feature=(s["worst_region"] or {}).get("feature"))
        for m in METHODS:
            best = min(row[m] for row in candidates)
            winners = [p["target"] for p in candidates if abs(p[m]-best) <= 1e-10]
            item[m+"_top"] = winners[0] if len(winners)==1 else "tie"
        items.append(item)
    return pairs, items


def compare_summary(pairs, items):
    """同一参考动作下对正负例做成对排序，按参考类别宏平均。"""
    summary = []
    groups = defaultdict(list)
    for p in pairs:
        groups[p["target"]].append(p)
    for m in METHODS:
        ranks = []
        for group in groups.values():
            pos = [p[m] for p in group if p["same"]]
            neg = [p[m] for p in group if not p["same"]]
            ranks.append(fmean(1 if x < y else .5 if x == y else 0 for x in pos for y in neg))
        summary.append(dict(method=m, same=fmean(p[m] for p in pairs if p["same"]),
                            other=fmean(p[m] for p in pairs if not p["same"]),
                            rank=fmean(ranks),
                            top1=fmean(row[m+"_top"] == row["action"] for row in items),
                            median_ms=median(p[m+"_ms"] for p in pairs) if m+"_ms" in pairs[0] else None))
    return summary


def quality_summary(items, synthetic):
    groups = defaultdict(list)
    for x in items:
        groups[(x["person"], x["action"], round(x["fps"]) if synthetic else None)].append(x)
    votes = {k: [] for k in QUALITY}
    agreement = []
    for group in groups.values():
        for x, y in combinations(group, 2):
            if synthetic and {x["condition"], y["condition"]} & {"normal"} and (
                    x["condition"] in ("weak", "jitter", "short", "distort") or
                    y["condition"] in ("weak", "jitter", "short", "distort")):
                direction = 1 if x["condition"] == "normal" else -1
            elif not synthetic:
                ratings = [x[k]-y[k] for k in ("rater1", "rater2")
                           if x[k] is not None and y[k] is not None]
                if len(ratings) == 2 and all(ratings):
                    agreement.append(ratings[0]*ratings[1] > 0)
                if not ratings or not sum(ratings):
                    continue
                direction = np.sign(sum(ratings))
            else:
                continue
            for k in QUALITY:
                gap = (x[k]-y[k])*direction
                votes[k].append(.5 if abs(gap) < 1e-8 else int(gap > 0))
    rows = [dict(method=k, mean=fmean(x[k] for x in items),
                 pairs=len(votes[k]), rank=average(votes[k])) for k in QUALITY]
    return rows, dict(pairs=len(agreement), agreement=average(agreement))


def grouped(pairs, items, by):
    rows = []
    for key in sorted({x[by] for x in items}):
        group = [x for x in items if x[by] == key]
        same = [p for p in pairs if p[by] == key and p["same"]]
        rows.append(dict(group=key, count=len(group), dtw_distance=fmean(p["dtw"] for p in same),
                         linear_distance=fmean(p["linear"] for p in same),
                         **{k: fmean(x[k] for x in group) for k in QUALITY}))
    return rows


def _errors(target, observed, method):
    if method == "edit":
        return {(e.op, e.observed_index if e.op == "insert" else e.target_index)
                for e in align_sequence(target, observed).edits if e.op != "match"}
    return {("insert" if i >= len(target) else "delete" if i >= len(observed) else "substitute", i)
            for i in range(max(len(target), len(observed)))
            if i >= min(len(target), len(observed)) or target[i] != observed[i]}


def sequence_study(path, seed):
    """在现有静态预测上构造序列。插入按观测下标，删除和替换按目标下标计。"""
    rng = np.random.default_rng(seed)
    pool = defaultdict(list)
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["target"] in SPECS:
                pool[row["target"]].append(row["prediction"])
    if set(pool) != set(SPECS):
        raise ValueError("静态预测表须包含六类动作")
    counts = defaultdict(Counter)
    examples = []
    for i in range(120):
        order = list(rng.permutation(list(SPECS)))
        target, extra = order[:5], order[-1]
        pos = i % 5
        for kind in ("clean", "substitute", "delete", "insert", "swap"):
            truth, actual = set(), target.copy()
            if kind == "swap":
                j = i % 4
                actual[j], actual[j+1] = actual[j+1], actual[j]
                # 错位有多种等价编辑脚本，仅核对是否检出异常。
            elif kind != "clean":
                truth.add((kind, pos))
                if kind == "delete":
                    actual.pop(pos)
                elif kind == "insert":
                    actual.insert(pos, extra)
                else:
                    actual[pos] = extra
            noisy = [rng.choice(pool[k]) for k in actual]
            for source, obs in (("symbols", actual), ("static", noisy)):
                for method in ("position", "edit"):
                    errors = _errors(target, obs, method)
                    c = counts[source, method]
                    if kind == "swap":
                        c["swap"] += bool(errors)
                        c["swaps"] += 1
                    else:
                        c["tp"] += len(errors & truth)
                        c["fp"] += len(errors-truth)
                        c["fn"] += len(truth-errors)
                        c["exact"] += errors == truth
                        c["cases"] += 1
                        if errors != truth and i < 4:
                            examples.append(dict(source=source, method=method, kind=kind,
                                                 target=" ".join(target), observed=" ".join(obs),
                                                 expected=str(sorted(truth)), found=str(sorted(errors))))
    rows = []
    for (source, method), c in counts.items():
        tp, fp, fn = c["tp"], c["fp"], c["fn"]
        rows.append(dict(source=source, method=method, cases=c["cases"], precision=tp/max(1, tp+fp),
                         recall=tp/max(1, tp+fn), f1=2*tp/max(1, 2*tp+fp+fn),
                         exact=c["exact"]/c["cases"], swaps=c["swaps"], swap_detected=c["swap"]/c["swaps"]))
    return rows, examples
