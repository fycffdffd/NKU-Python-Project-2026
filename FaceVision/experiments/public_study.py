"""公开短片实验。原采集协议与短片协议独立，后者不伪造静息、复位或人工审核。"""
import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from algorithm.benchmark import METHODS, compare_pair, compare_summary, quality_variants, trial_rows
from algorithm.contracts import CUE_KEYS
from algorithm.features import (DT_MS, MAX_GAP_MS, SPECS, Baseline, Demonstration, extract_demo,
                                extract_motion, fit_baseline, hold_indices, normalize, robust_stats)
from algorithm.dynamic import score_trajectory
from algorithm.replay import read_frames, read_events
from algorithm.scoring import score_action
from algorithm.session import make_plan
from algorithm.study import Clip, check_clip, fit_bank, write_bank
from algorithm.templates import build_template, load_templates, save_templates
from public_videos import identify, write_rows
from compare_dtw import export as export_alignments


@dataclass
class ShortClip:
    meta: dict
    center: np.ndarray
    noise: np.ndarray
    delta: np.ndarray
    start_ms: int

    def series(self, keys, *, center=True):
        cols = [CUE_KEYS.index(k) for k in keys]
        return self.delta[:, cols] if center else self.delta[:, cols]+self.center[cols]

    def demonstration(self):
        # 只有训练时使用任务标签选主特征。连续 200ms 变化必须超过静息扰动。
        action = self.meta["action"]
        keys = SPECS[action].keys
        curve = self.series(keys)
        noise = self.noise[[CUE_KEYS.index(k) for k in keys]]
        # 惊讶可能主要表现为提眉或睁眼，单独张嘴不构成证据。
        signals = curve[:, :3] if action == "surprise" else curve[:, :1]
        signal = np.max(signals - np.maximum(.05, 3*noise[:signals.shape[1]]), axis=1)
        n = 1 + 200//DT_MS
        low = np.lib.stride_tricks.sliding_window_view(signal, n).min(axis=1)
        peak = int(low.argmax())
        if low[peak] <= 0:
            raise ValueError("主特征未连续增强 200ms 或低于噪声门限")
        hold = np.median(curve[peak:peak+n], axis=0)
        return Demonstration(action, False, curve, hold, noise, False)


def short_clip(meta, frames):
    """使用相同的全片时窗。只看观测质量，不根据目标动作截取测试数据。"""
    valid = [f for f in frames if f.valid]
    if len(valid) < 10 or len(valid) < .80*len(frames):
        raise ValueError("有效帧不足 10 帧或 80%")
    if len({f.track_id for f in valid}) != 1 or any(f.calibrated for f in valid):
        raise ValueError("发生换轨或校准")
    ticks = np.array([f.t_ms for f in valid])
    if (np.diff(ticks).max() > MAX_GAP_MS or ticks[0]-frames[0].t_ms > MAX_GAP_MS
            or frames[-1].t_ms-ticks[-1] > MAX_GAP_MS):
        raise ValueError("首尾或中间观测缺口超过 150ms")
    if ticks[-1]-ticks[0] < 600 or ticks[4]-frames[0].t_ms > 300:
        raise ValueError("片段过短或起始参考不足")
    values = np.array([[f.cues[k] for k in CUE_KEYS] for f in valid])
    center, noise = robust_stats(values[:5])
    grid = np.arange(ticks[0], ticks[-1]+1, DT_MS)
    curve = np.column_stack([np.interp(grid, ticks, col) for col in values.T])
    return ShortClip(meta, center, noise, curve-center, int(ticks[0]))


def strict_screen(frames, events, target, train):
    candidates = [e for e in events if e.action == target]
    if not candidates:
        return None, "未检出对应动作事件"
    failures = []
    for e in sorted(candidates, key=lambda x: x.start_ms):
        try:
            check_clip(frames, e, train)
            return e, "通过"
        except ValueError as exc:
            failures.append(str(exc))
    return None, " / ".join(dict.fromkeys(failures))


def compact_motion(frames, event):
    """短时挑战用的完整动作。保留真实的前后中性边界、自然释放和同轨约束。"""
    before = [f for f in frames if f.t_ms < event.start_ms]
    after = next((f for f in frames if f.t_ms > event.end_ms), None)
    rest = []
    for f in reversed(before):
        last = rest[-1].t_ms if rest else event.start_ms
        if (not f.valid or f.label != "neutral" or set(f.tags)-{"neutral"} or f.calibrated
                or f.track_id != event.track_id or last-f.t_ms > MAX_GAP_MS):
            break
        rest.append(f)
        if len(rest) >= 5 and rest[0].t_ms-f.t_ms >= 1500:
            break
    if len(rest)<5 or rest[0].t_ms-rest[-1].t_ms < 150:
        raise ValueError("起势前连续中性不足 5 帧或 150ms")
    if (not after or not after.valid or after.label != "neutral" or set(after.tags)-{"neutral"}
            or after.track_id != event.track_id or after.calibrated
            or after.t_ms-event.end_ms > MAX_GAP_MS):
        raise ValueError("缺少真实中性复位")
    center, noise = robust_stats(np.array([[f.cues[k] for k in CUE_KEYS] for f in rest]))
    base = Baseline(event.track_id, False, dict(zip(CUE_KEYS,center)), dict(zip(CUE_KEYS,noise)),
                    rest[-1].t_ms, rest[0].t_ms)
    return extract_motion(frames, event, baseline=base)


def compact_demo(frames, event):
    m = compact_motion(frames, event)
    base = m.base
    keys = SPECS[event.action].keys
    mask, fallback = hold_indices(m.active, event.action, hold_ms=1200)
    plateau = [f for f, keep in zip(m.active,mask) if keep]
    duration = plateau[-1].t_ms-plateau[0].t_ms
    if fallback or duration < 200:
        raise ValueError("缺少连续 200ms 强度平台")
    hold = np.median([base.delta(f, keys) for f in plateau], axis=0)
    spread = np.array([base.noise[k] for k in keys])
    n = 3 if event.action=="surprise" else 1
    if not np.any(hold[:n] > np.maximum(.05, 3*spread[:n])):
        raise ValueError("平台缺少对应动作特征")
    return Demonstration(event.action, False, m.delta, hold, spread, False), duration


def screen(root):
    records, short, strict = [], [], defaultdict(list)
    seen, compact = set(), defaultdict(list)
    for dataset in ("famed", "mmm"):
        with (root/(dataset+"_inventory.csv")).open(encoding="utf-8-sig") as stream:
            source = list(csv.DictReader(stream))
        for row in source:
            if row["selected"] != "1":
                continue
            info = identify(row["member"])
            folder = root/"features"/info["key"]
            meta = json.loads((folder/"done.json").read_text(encoding="utf8"))
            if meta["member"] != row["member"] or any(meta[k] != v for k, v in info.items()):
                raise ValueError("缓存来源与清单不符")
            frames = list(read_frames(folder/"frames.jsonl"))
            events = read_events(folder/"events.csv")
            if len(frames) != meta["frames"] or meta["events"] != len(events):
                raise ValueError("帧或事件记录不完整")
            target = info["action"]
            trainer = info["split"] == "train"
            r = dict(**info, frames=len(frames), valid=meta["valid"], duration_ms=meta["last_ms"],
                     events="|".join(e.action for e in events), strict="", start_ms="", short="",
                     fit="", compact="", compact_start="", hold_ms="",
                     first_neutral=sum(f.valid and f.label=="neutral" for f in frames[:5]))
            records.append(r)
            if meta["sha256"] in seen:
                r.update(strict="重复原片", short="重复原片")
                continue
            seen.add(meta["sha256"])
            if target not in SPECS:
                r.update(strict="对照", short="对照")
                continue
            e, reason = strict_screen(frames, events, target, trainer or info["split"]=="supplement")
            r["strict"] = reason
            if e:
                r["start_ms"] = e.start_ms
                if trainer:
                    strict[target].append((info, extract_demo(frames, e)))
            if trainer or info["split"]=="supplement":
                r["compact"] = "无自然释放事件"
                for event in sorted(events, key=lambda x:x.start_ms):
                    if event.action != target or event.reason != "release":
                        continue
                    try:
                        demo, duration = compact_demo(frames, event)
                    except ValueError as exc:
                        r["compact"] = str(exc)
                        continue
                    r.update(compact="通过", compact_start=event.start_ms, hold_ms=duration)
                    if trainer:
                        compact[target].append((info, demo, duration))
                    break
            try:
                clip = short_clip(info, frames)
                r["short"] = "通过"
                if trainer:
                    clip.demonstration()
                    r["fit"] = "通过"
                short.append(clip)
            except ValueError as exc:
                r["fit" if r["short"] else "short"] = str(exc)
    return records, strict, compact, short


def train_bank(short):
    groups = defaultdict(list)
    for c in short:
        if c.meta["split"] == "train":
            groups[c.meta["action"]].append(c)
    bank, refs, first = {}, {}, {}
    for k, group in sorted(groups.items()):
        if len({c.meta["person"] for c in group}) < 3:
            continue
        t = build_template([c.demonstration() for c in group], source="v9_export",
                           template_id=f"{k}-public-short-v1")
        bank[k], refs[k], first[k] = t, group[t.representative_index], group[0]
    return bank, refs, first


def compare(short, bank, refs, first, split, repeats):
    pairs, items = [], []
    for c in short:
        if c.meta["split"] != split or c.meta["action"] not in bank:
            continue
        candidates = []
        for k, t in bank.items():
            metrics = compare_pair(c, t, refs[k], first[k], repeats)
            candidates.append(dict(**c.meta, target=k, same=k==c.meta["action"], **metrics))
        pairs.extend(candidates)
        item = dict(c.meta)
        for method in METHODS:
            best = min(row[method] for row in candidates)
            winners = [row["target"] for row in candidates if abs(row[method]-best) <= 1e-10]
            item[method+"_top"] = winners[0] if len(winners)==1 else "tie"
        same = next(x for x in candidates if x["same"])
        item.update(dtw=same["dtw"], linear=same["linear"])
        items.append(item)
    return pairs, items


def score_compact(root, records, bank, out):
    """只复核独立组中的匹配事件，不把已筛过的事件当作识别率分母。"""
    scores = []
    for r in records:
        if r["split"]!="test" or r["action"] not in bank or r["short"]=="重复原片":
            continue
        folder = root/"features"/r["key"]
        frames = list(read_frames(folder/"frames.jsonl"))
        t = bank[r["action"]]
        step = make_plan([t.action], bank)[0]
        r["compact"] = "无自然释放事件"
        for e in sorted(read_events(folder/"events.csv"), key=lambda x:x.start_ms):
            if e.reason!="release" or e.action!=t.action:
                continue
            try:
                motion = compact_motion(frames, e)
            except ValueError as exc:
                r["compact"] = str(exc)
                continue
            s = score_action(frames, e, step, t, motion.base)
            trace = score_trajectory(normalize(motion.delta, t.scales), t, start_ms=motion.start_ms)
            if not np.isclose(trace["distance"], s["dtw_distance"]):
                raise ValueError("实时评分与离线对齐结果不一致")
            r.update(compact="通过", compact_start=e.start_ms, hold_ms=s["hold_detail"]["hold_ms"])
            scores.append(dict(key=r["key"], action=e.action, start_ms=e.start_ms,
                               amplitude=s["amplitude"], dynamic=s["dynamic"], hold=s["hold"],
                               hold_ms=r["hold_ms"], target_ms=t.hold_ms,
                               **quality_variants(s, trace["linear_distance"])))
            break
    if scores:
        write_rows(out/"compact_scores.csv", scores)
    return scores


def mouth_example(frames, event):
    """仅供事后示范。允许事件外短暂眨眼或低置信度，不补帧，不计入对照。"""
    if event.action != "pout" or event.reason != "release":
        raise ValueError("要求自然结束的嘟嘴动作")
    before = [f for f in frames if f.t_ms < event.start_ms]
    after = [f for f in frames if f.t_ms > event.end_ms]
    boundary = []
    for side, stamp in ((reversed(before), event.start_ms), (after, event.end_ms)):
        for f in side:
            if (abs(f.t_ms-stamp)>250 or f.track_id!=event.track_id or f.calibrated):
                break
            if f.valid:
                if f.label=="neutral" and not set(f.tags)-{"neutral"}:
                    boundary.append(f.t_ms)
                break
            if set(f.invalid)-{"confidence","uncertain","closed","both_closed"}:
                break
    if len(boundary)!=2:
        raise ValueError("250ms 内未找到同轨自然边界")
    base = fit_baseline(before)
    motion = extract_motion(frames, event, baseline=base)
    mask, fallback = hold_indices(motion.active, "pout", hold_ms=1200)
    high = [f for f, keep in zip(motion.active,mask) if keep]
    if fallback or high[-1].t_ms-high[0].t_ms < 900:
        raise ValueError("保持不足 900ms")
    keys = SPECS["pout"].keys
    noise = np.array([base.noise[k] for k in keys])
    hold = np.median([base.delta(f, keys) for f in high], axis=0)
    if hold[0] <= max(.05, 3*noise[0]):
        raise ValueError("嘟嘴幅度不足")
    return Demonstration("pout", False, motion.delta, hold, noise, False), boundary


def mmm_study(root, records, out, repeats):
    """同一人按拍摄场次隔离。只选指定功能动作，与情绪模仿、FAMED 分开。"""
    selected, audit, extra = [], [], []
    for r in records:
        if (r["split"] != "supplement" or "_schaede_" not in r["key"]
                or r["action"] not in ("smile", "pout") or r["short"] == "重复原片"):
            continue
        folder = root/"features"/r["key"]
        frames = list(read_frames(folder/"frames.jsonl"))
        train = r["condition"] == "99_1N"
        split = "train" if train else "test"
        last_end = last_extra = -1
        events = [e for e in read_events(folder/"events.csv") if e.action == r["action"]]
        if not events:
            audit.append(dict(key=r["key"], split=split, action=r["action"],
                              start_ms="", end_ms="", result="未检出对应动作事件"))
        for e in sorted(events, key=lambda x:x.start_ms):
            item = dict(key=r["key"], split=split, action=e.action, start_ms=e.start_ms,
                        end_ms=e.end_ms, result="通过")
            audit.append(item)
            if e.action=="pout" and e.start_ms>last_extra:
                try:
                    demo, boundary = mouth_example(frames, e)
                    item.update(before_ms=boundary[0], after_ms=boundary[1], extra="通过")
                    extra.append((r["key"],e,demo))
                    last_extra = e.end_ms
                except ValueError as exc:
                    item["extra"] = str(exc)
            try:
                if e.start_ms <= last_end:
                    raise ValueError("同一原片的片段重叠")
                motion = check_clip(frames, e, train)
            except ValueError as exc:
                item["result"] = str(exc)
                continue
            last_end = e.end_ms
            selected.append(Clip("M99", split, r["key"], frames, e, motion))
    if audit:
        write_rows(out/"mmm_events.csv", audit)
    counts = Counter(c.action for c in selected if c.split == "train")
    result = dict(train=counts, test=Counter(c.action for c in selected if c.split=="test"),
                  templates=[], methods=[])
    result["extra_pout"] = [dict(key=key, start_ms=e.start_ms) for key,e,_ in extra]
    if len(extra)>=3 and len({key for key,_,_ in extra})>=2:
        t = build_template([d for _,_,d in extra], source="v9_export",
                           template_id="pout-public-posthoc-v1")
        (out/"pout_demo").mkdir()
        write_bank(out/"pout_demo", {"pout":t})
        result["extra_bank"] = True
    clips = [c for c in selected if counts[c.action] >= 3]
    if not clips:
        return result
    bank, refs = fit_bank(clips)
    folder = out/"mmm_strict"
    folder.mkdir()
    write_bank(folder, bank)
    bank = load_templates(folder/"templates.json")
    result["templates"] = list(bank)
    result["representatives"] = {k:dict(key=v.condition,start_ms=v.event.start_ms)
                                  for k,v in refs.items()}
    if len(bank) >= 2 and {c.action for c in clips if c.split=="test"} == set(bank):
        pairs, items = trial_rows(clips,bank,refs,repeats)
        write_rows(folder/"pairs.csv",pairs)
        write_rows(folder/"scores.csv",items)
        result["methods"] = compare_summary(pairs,items)
        write_rows(folder/"comparison.csv",result["methods"])
    else:
        items = []
        for c in clips:
            if c.split!="test":
                continue
            t = bank[c.action]
            s = score_action(c.frames,c.event,make_plan([c.action],bank)[0],t,c.motion.base)
            items.append(dict(key=c.condition, action=c.action, start_ms=c.event.start_ms,
                              amplitude=s["amplitude"], dynamic=s["dynamic"], hold=s["hold"],
                              quality=s["quality"]))
        if items:
            write_rows(folder/"scores.csv",items)
    result["scored"] = len(items)
    return result


def analyze(root, out, repeats=3):
    if out.exists() or repeats < 1:
        raise ValueError("请使用新的结果目录，重复次数至少为 1")
    records, strict, compact, short = screen(root)
    bank, refs, first = train_bank(short)
    out.mkdir(parents=True)
    standard = {k: build_template([d for _,d in group], source="v9_export",
                                 template_id=f"{k}-public-strict-v1")
                for k,group in strict.items() if len(group)>=3}
    if standard:
        (out/"strict").mkdir()
        write_bank(out/"strict", standard)
    usable, compact_info = {}, {}
    for k, group in compact.items():
        if len(group)<3 or len({m["person"] for m,_,_ in group}) < 2:
            continue
        t = build_template([d for _,d,_ in group], source="v9_export",
                           template_id=f"{k}-public-compact-v1")
        usable[k] = replace(t, hold_ms=int(np.median([ms for _,_,ms in group])))
        compact_info[k] = dict(hold_ms=usable[k].hold_ms, clips=[m["key"] for m,_,_ in group],
                               representative=group[t.representative_index][0]["key"])
    if usable:
        (out/"compact").mkdir()
        write_bank(out/"compact", usable)
        load_templates(out/"compact/templates.json")
    scores = score_compact(root, records, usable, out)
    mmm = mmm_study(root, records, out, repeats)
    write_rows(out/"screening.csv", records)
    if not bank:
        raise ValueError("没有符合短片协议的训练类别，请核对筛查表")
    save_templates(out/"short_templates.json", list(bank.values()))
    bank = load_templates(out/"short_templates.json")
    summary = dict(repeats=repeats, source="v9_export", clips=len(records),
                   strict={k:len(v) for k,v in strict.items()}, strict_bank=list(standard),
                   compact=compact_info, compact_scores=scores, mmm=mmm,
                   frames=sum(r["frames"] for r in records),
                   valid=sum(r["valid"] for r in records),
                   train={k:[c.meta["key"] for c in short if c.meta["split"]=="train"
                             and c.meta["action"]==k] for k in bank},
                   representatives={k:c.meta["key"] for k,c in refs.items()})
    predictions = {}
    for split in ("test", "demo", "supplement"):
        pairs, items = compare(short, bank, refs, first, split, repeats)
        predictions[split] = items
        if not items:
            continue
        write_rows(out/(split+"_pairs.csv"), pairs)
        write_rows(out/(split+"_predictions.csv"), items)
        summary[split] = dict(count=len(items), by_action=Counter(i["action"] for i in items),
                              people=sorted({i["person"] for i in items}))
        if len(bank) >= 2 and {i["action"] for i in items} == set(bank):
            summary[split]["methods"] = compare_summary(pairs, items)
            write_rows(out/(split+"_comparison.csv"), summary[split]["methods"])
        traces = []
        for c in short:
            if c.meta["split"]!=split or c.meta["action"] not in bank:
                continue
            t = bank[c.meta["action"]]
            trace = score_trajectory(normalize(c.series(t.keys),t.scales), t, start_ms=c.start_ms)
            if not np.isclose(trace["distance"], items[len(traces)]["dtw"]):
                raise ValueError("轨迹回溯与距离内核不一致")
            traces.append(dict(title=c.meta["key"], **trace))
        export_alignments(out/(split+"_alignment"),
                          dict(schema_version=1, demo=False, results=traces, skipped=[]))
    (out/"summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2,
                                               allow_nan=False), encoding="utf8")
    page = Path(__file__).with_name("public_report.html").read_text(encoding="utf8")
    payload = json.dumps(dict(summary=summary, rows=records, pred=predictions),
                         ensure_ascii=False, allow_nan=False).replace("<", r"\u003c")
    (out/"report.html").write_text(page.replace("__PUBLIC_DATA__", payload), encoding="utf8")
    print("严格协议", summary["strict"], "短片模板", {k: t.sample_count for k,t in bank.items()})
    print("独立测试", summary.get("test",{}).get("by_action",{}))
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    analyze(a.directory, a.output, a.repeats)
