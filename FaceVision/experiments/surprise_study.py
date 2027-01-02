"""冻结三类轨迹模型，按参与者留出对照；不修改原模板、原筛选规则或原测试记录。"""
import argparse
from collections import Counter
from hashlib import sha256
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if __name__=="__main__":
    sys.path.insert(0,str(ROOT))

from algorithm.dtw import distance, shape_curve
from algorithm.dynamic import score_trajectory
from algorithm.expression_match import ACTIONS, KEYS, WEIGHTS, ExpressionMatcher, signals
from algorithm.features import normalize
from algorithm.replay import read_frames
from algorithm.templates import load_templates
from public_study import short_clip, train_bank
from public_videos import identify, write_rows

VARIANTS = ("baseline","shared_one","nearest","optimized")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")


def winner(costs):
    top = [k for k,d in costs.items() if d-min(costs.values())<=1e-10]
    return top[0] if len(top)==1 else "tie"


def read_clip(root, meta):
    d = root/"features"/meta["key"]
    info = json.loads((d/"done.json").read_text(encoding="utf8"))
    if any(info[k]!=v for k,v in meta.items()):
        raise ValueError("缓存与原片任务或分组冲突")
    fs = list(read_frames(d/"frames.jsonl"))
    if len(fs)!=info["frames"] or fs[-1].t_ms!=info["last_ms"]:
        raise ValueError("特征缓存不完整")
    return fs, info["sha256"]


def classify(c, model, bank, representatives):
    def original():
        scores = {}
        for k,t in bank.items():
            w = np.asarray(t.weights)
            x = shape_curve(normalize(c.series(t.keys),t.scales),w)
            scores[k] = distance(x, shape_curve(t.trajectory,w), w)
        return scores
    t0 = perf_counter()
    old = original()
    t1 = perf_counter()
    costs = model.distances(c.delta)
    result = model.aggregate(costs)
    t2 = perf_counter()
    single = {k:costs[key] for k,key in representatives.items()}
    out = dict(**c.meta, baseline=winner(old), shared_one=winner(single),
               nearest=model.aggregate(costs,1)["action"], optimized=result["action"],
               old_ms=1000*(t1-t0), new_ms=1000*(t2-t1))
    for k in ACTIONS:
        out["old_"+k] = old[k]
        out["new_"+k] = result["distances"][k]
        out["refs_"+k] = "|".join(result["examples"][k])
    # 仅作事后解释，不向分类器传入目标动作。
    x = signals(c.delta)
    for k,v in zip(KEYS,np.percentile(x,90,axis=0)):
        out["p90_"+k] = float(v)
    t = bank["surprise"]
    trace = score_trajectory(normalize(c.series(t.keys),t.scales), t, start_ms=c.start_ms)
    region = trace["worst_region"] or {}
    out.update({"error_"+k:region.get(k) for k in ("feature","phase","start_ms","end_ms","signed_error")})
    return out


def stats(items, method):
    hits = sum(i["action"]==i[method] for i in items)
    per_class = {}
    for k in ACTIONS:
        pos = [i for i in items if i["action"]==k]
        tp = sum(i[method]==k for i in pos)
        fp = sum(i[method]==k and i["action"]!=k for i in items)
        denom = len(pos)+tp+fp
        per_class[k] = dict(n=len(pos), tp=tp, fp=fp, recall=tp/len(pos) if pos else None,
                            precision=tp/(tp+fp) if tp+fp else None, f1=2*tp/denom if denom else None,
                            predictions=dict(Counter(i[method] for i in pos)))
    return dict(n=len(items), hits=hits, accuracy=hits/len(items) if items else None,
                macro_f1=(sum(x["f1"] for x in per_class.values())/3
                          if all(x["n"] for x in per_class.values()) else None), classes=per_class)


def evaluate(clips, model, bank, refs, out):
    data = [classify(c,model,bank,refs) for c in clips]
    write_rows(out/"predictions.csv",data)
    summary = {m:stats(data,m) for m in VARIANTS}
    by_person = []
    for pid in sorted({r["person"] for r in data}):
        group = [i for i in data if i["person"]==pid]
        x,y = [stats(group,k) for k in ("baseline","optimized")]
        by_person.append(dict(person=pid,n=len(group),old=x["hits"],new=y["hits"],
                              surprise=x["classes"]["surprise"]["n"],
                              old_tp=x["classes"]["surprise"]["tp"],new_tp=y["classes"]["surprise"]["tp"]))
    write_rows(out/"people.csv", by_person)
    summary["people"] = by_person
    summary["paired"] = dict(Counter(
        ("same" if a==b else "gain" if b else "loss") for i in data
        for a,b in [(i["baseline"]==i["action"],i["optimized"]==i["action"])]))
    summary["median_ms"] = {k:float(np.median([i[k] for i in data])) for k in ("old_ms","new_ms")}
    save(out/"summary.json",summary)
    return data


def fingerprint(folder):
    names = ("algorithm/expression_match.py", "algorithm/features.py", "algorithm/dtw.py",
             "experiments/public_study.py","experiments/public_videos.py","experiments/surprise_study.py")
    return {**{k:digest(ROOT/k) for k in names},
            **{k:digest(folder/k) for k in ("model.json","baseline.json","protocol.json")}}


def freeze(root, out):
    out.mkdir(parents=True,exist_ok=False)
    train, dev, seen = [], [], set()
    for row in rows(root/"famed_inventory.csv"):
        if row["selected"]!="1":
            continue
        meta = identify(row["member"])
        fs, raw_hash = read_clip(root,meta)
        if raw_hash in seen:
            raise ValueError("旧集合重复原片")
        seen.add(raw_hash)
        if meta["split"]=="demo" or meta["action"] not in ACTIONS:
            continue
        try:
            c = short_clip(meta,fs)
            if meta["split"]=="train":
                c.demonstration()
                train.append(c)
            else:
                dev.append(c)
        except ValueError:
            continue
    bank, refs, _ = train_bank(train)
    original = load_templates(root/"results/short_templates.json")
    if bank!=original or len(train)!=32:
        raise ValueError("未能复现原训练模板")
    model = ExpressionMatcher.fit(train)
    model.save(out/"model.json")
    (out/"baseline.json").write_bytes((root/"results/short_templates.json").read_bytes())
    refs = {k:c.meta["key"] for k,c in refs.items()}
    protocol = dict(train_people=list(range(21,27)), development_people=list(range(27,31)),
                    holdout_people=list(range(1,11)), old_sources=sorted(seen), representatives=refs,
                    primary="optimized", endpoints=["surprise recall","surprise false positives","accuracy","macro F1"])
    save(out/"protocol.json",protocol)
    old = {r["key"]:r["dtw_top"] for r in rows(root/"results/test_predictions.csv")}
    results = evaluate(dev,model,bank,refs,out)
    if len(dev)!=28 or old!={i["key"]:i["baseline"] for i in results}:
        raise ValueError("旧评测基准未能复现")
    save(out/"freeze.json",fingerprint(out))
    print("已固定训练与开发结果", len(train),len(dev),digest(out/"freeze.json"))


def check_holdout(root, protocol):
    expected = {f"F{i:02}_{v}_{k}" for i in protocol["holdout_people"]
                for v in ("normal","wig","cap") for k in ("anger","smile","surprise")}
    seen = set(protocol["old_sources"])
    clips, records = [], []
    for row in rows(root/"holdout_inventory.csv"):
        if row["selected"]!="1":
            continue
        meta = identify(row["member"], "holdout")
        if not meta or meta["key"] not in expected:
            raise ValueError("意外或重复的留出片段")
        expected.remove(meta["key"])
        fs, sha = read_clip(root,meta)
        if sha in seen:
            raise ValueError("原始视频重复或跨组")
        seen.add(sha)
        reason = "通过"
        try:
            clips.append(short_clip(meta,fs))
        except ValueError as exc:
            reason = str(exc)
        records.append(dict(**meta, frames=len(fs), quality=reason))
    if expected:
        raise ValueError(f"缺失指定留出视频 {sorted(expected)}")
    return clips,records


def verify(root, frozen, out):
    if fingerprint(frozen)!=json.loads((frozen/"freeze.json").read_text(encoding="utf8")):
        raise ValueError("算法或训练结果已变化，请勿混用冻结版本")
    protocol = json.loads((frozen/"protocol.json").read_text(encoding="utf8"))
    model = ExpressionMatcher.load(frozen/"model.json")
    bank = load_templates(frozen/"baseline.json")
    clips, records = check_holdout(root,protocol)
    if len({c.meta["action"] for c in clips})!=3:
        raise ValueError("留出样本未覆盖三个任务")
    out.mkdir(parents=True,exist_ok=False)
    write_rows(out/"screening.csv",records)
    evaluate(clips,model,bank,protocol["representatives"],out)
    print("留出验证已完成",len(clips),"/",len(records))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--frozen",type=Path,required=True)
    p.add_argument("--verify",type=Path,help="新留出评估输出目录；不传时仅训练并冻结")
    args = p.parse_args()
    if args.verify:
        verify(args.root,args.frozen,args.verify)
    else:
        freeze(args.root,args.frozen)
