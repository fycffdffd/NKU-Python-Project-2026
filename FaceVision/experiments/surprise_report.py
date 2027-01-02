"""从已完成的配对试验生成独立离线报告，仅包含汇总和相对特征。"""
import argparse
import json
from pathlib import Path
import sys
from statistics import median

if __name__ == "__main__":
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

from surprise_study import rows, digest, fingerprint, read_clip, short_clip

FIELDS = ("brow_inner","brow_outer","eye_wide","smile","jaw","gap")


def assemble(root, frozen, holdout, output, confirmation=None):
    if fingerprint(frozen)!=json.loads((frozen/"freeze.json").read_text(encoding="utf8")):
        raise ValueError("冻结结果已变化")
    payload = {"version":digest(frozen/"freeze.json"),"fields":FIELDS}
    groups = [("holdout",holdout),("dev",frozen)]
    if confirmation:
        groups.append(("confirmation",confirmation))
        payload["second"] = digest(confirmation.parent/"protocol.json")
    for key, folder in groups:
        summary = json.loads((folder/"summary.json").read_text(encoding="utf8"))
        predictions = rows(folder/"predictions.csv")
        for r in predictions:
            meta = {k:r[k] for k in ("person","split","action","key","condition","task")}
            fs,_ = read_clip(root,meta)
            clip = short_clip(meta,fs)
            r["curve"] = clip.series(FIELDS).round(4).T.tolist()
            r["start"] = clip.start_ms
        if key=="confirmation":
            summary["people"] = [dict(person=r["person"], n=r["n"], old=r["baseline"],
                                    new=r["refined"], surprise=r["surprise"],
                                    old_tp=r["baseline_tp"],new_tp=r["refined_tp"])
                                 for r in rows(folder/"people.csv")]
            summary["median_ms"] = dict(old_ms=median(float(r["old_ms"]) for r in predictions),
                                        new_ms=median(float(r["refined_ms"]) for r in predictions))
            summary["paired"] = dict(
                gain=sum(r["action"]==r["refined"] and r["action"]!=r["baseline"] for r in predictions),
                loss=sum(r["action"]!=r["refined"] and r["action"]==r["baseline"] for r in predictions))
        if key!="dev":
            screening = rows(folder/"screening.csv")
        else:
            screening = [r for r in rows(root/"results/screening.csv")
                         if r["split"]=="test" and r["action"]!="control"]
        payload[key] = dict(summary=summary, predictions=predictions, total=len(screening))
    html = Path(__file__).with_name("surprise_report.html").read_text(encoding="utf8")
    data = json.dumps(payload,ensure_ascii=False,allow_nan=False).replace("<",r"\u003c")
    with output.open("x",encoding="utf8") as f:
        f.write(html.replace("__DATA__",data))


if __name__=="__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--frozen",required=True,type=Path)
    p.add_argument("--holdout",required=True,type=Path)
    p.add_argument("--confirmation",type=Path)
    p.add_argument("--output",required=True,type=Path)
    args = p.parse_args()
    assemble(args.root,args.frozen,args.holdout,args.output,args.confirmation)
