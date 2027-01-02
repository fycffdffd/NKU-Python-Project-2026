"""把第一轮留出降为开发材料，用完全未参与设计的 Part 2 检验第二版。"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

if __name__=="__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from algorithm.surprise_refinement import refine
from algorithm.expression_match import ExpressionMatcher
from algorithm.templates import load_templates
from public_videos import write_rows
from famed_confirmation import inventory
from surprise_study import (rows, digest, fingerprint, save, stats, read_clip,
                            short_clip, classify, ROOT)


def version(frozen):
    if fingerprint(frozen)!=json.loads((frozen/"freeze.json").read_text(encoding="utf8")):
        raise ValueError("第一轮版本不一致")
    return {name:digest(ROOT/name) for name in ("algorithm/surprise_refinement.py",
            "experiments/confirm_surprise.py","experiments/famed_confirmation.py")} | {
                "first":digest(frozen/"freeze.json")}


def lock(root, frozen, folder):
    seen = set(json.loads((frozen/"protocol.json").read_text(encoding="utf8"))["old_sources"])
    for r in rows(root/"holdout_inventory.csv"):
        if r["selected"]=="1":
            seen.add(json.loads((root/"features"/r["key"]/"done.json").read_text(encoding="utf8"))["sha256"])
    if len(seen)!=210:
        raise ValueError("Part 1 和 Part 3 的已用原片检查失败")
    folder.mkdir(parents=True,exist_ok=False)
    save(folder/"protocol.json",dict(versions=version(frozen),seen=sorted(seen),
         participants=list(range(11,21)),primary="refined",minimum_gap=.10,maximum_ratio=1.25,
         support=dict(brow_inner=.10,brow_outer=.10,eye_wide=.05,jaw=.25)))
    print("第二轮已冻结",digest(folder/"protocol.json"))


def confirm(root, frozen, folder, out):
    protocol=json.loads((folder/"protocol.json").read_text(encoding="utf8"))
    if protocol["versions"]!=version(frozen) or out.exists():
        raise ValueError("检查冻结文件和新输出路径")
    model=ExpressionMatcher.load(frozen/"model.json")
    bank=load_templates(frozen/"baseline.json")
    refs=json.loads((frozen/"protocol.json").read_text(encoding="utf8"))["representatives"]
    seen=set(protocol["seen"])
    data,screen=[],[]
    for meta in inventory(root):
        fs,raw=read_clip(root,meta)
        if raw in seen:
            raise ValueError("视频已使用")
        seen.add(raw)
        item=dict(**meta,frames=len(fs),quality="通过")
        screen.append(item)
        try:
            clip=short_clip(meta,fs)
        except ValueError as exc:
            item["quality"]=str(exc)
            continue
        result=classify(clip,model,bank,refs)
        start=perf_counter()
        decision=refine(clip.delta,dict(action=result["optimized"],
                         distances={k:result["new_"+k] for k in bank}))
        extra=(perf_counter()-start)*1000
        data.append(dict(**result,refined=decision["action"],evidence="|".join(decision["evidence"]),
                         refined_ms=result["new_ms"]+extra))
    summary={m:stats(data,m) for m in ("baseline","shared_one","nearest","optimized","refined")}
    people=[]
    for pid in protocol["participants"]:
        group=[r for r in data if r["person"]==f"F{pid}"]
        row=dict(person=f"F{pid}",n=len(group),surprise=sum(r["action"]=="surprise" for r in group))
        for method in ("baseline","optimized","refined"):
            sub=stats(group,method)
            row[method]=sub["hits"]
            row[method+"_tp"]=sub["classes"]["surprise"]["tp"]
        people.append(row)
    out.mkdir()
    write_rows(out/"screening.csv",screen)
    write_rows(out/"predictions.csv",data)
    write_rows(out/"people.csv",people)
    save(out/"summary.json",summary)
    print("Part 2",len(data),"/",len(screen))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--frozen",required=True,type=Path)
    p.add_argument("--lock",required=True,type=Path)
    p.add_argument("--verify",type=Path)
    a=p.parse_args()
    if a.verify:
        confirm(a.root,a.frozen,a.lock,a.verify)
    else:
        lock(a.root,a.frozen,a.lock)
