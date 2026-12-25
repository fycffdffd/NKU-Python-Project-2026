"""从逐照片记录复核交叉验证指标，按人物重采样估计校准收益的不确定性。"""
import csv
from pathlib import Path
import json
import numpy as np
from vision.reference import NAMES, ACTIONS, metrics

ROOT=Path(__file__).resolve().parent/"results"


def read_rows(file):
    with file.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def read_json(file):
    return json.loads(file.read_text(encoding="utf8"))


def check_and_export(root=ROOT):
    old=read_json(root/"v4/scene_cv.json")
    cv=read_json(root/"scene_cv.json")
    fixed=read_json(root/"ablation.json")["original"]
    records=read_rows(root/"scene_cv.csv")
    assert len({r["file"] for r in records})==len(records)
    for group,items in [(cv,[(r["target"],r["prediction"]) for r in records if r["target"]!="closed"]),
                        (fixed,[(r["target"],r["output"]) for r in read_rows(root/"ablation_rows.csv")
                                if r["stage"]=="original"])]:
        for k,v in metrics(items).items():
            if group[k]!=v:
                raise ValueError(f"汇总与逐图记录不一致，检查 {k}")
    with (root/"七类识别成绩.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["类别"]+[s+m for s in ("V4五折","V5五折","V5固定回归")
                    for m in ("样本数","正确数","预测数","召回率","精确率","F1")])
        for k in ACTIONS:
            row=[NAMES[k]]
            for group in (old,cv,fixed):
                v=group["per_class"][k]
                row.extend([v["n"],v["correct"],v["predicted"],*[f"{v[m]:.2%}" for m in ("recall","precision","f1")]])
            w.writerow(row)
        row=["总体"]
        for group in (old,cv,fixed):
            row.extend([group["n"],group["correct"],"",f"{group['accuracy']:.2%}","",""])
        w.writerow(row)


def paired_interval(rows):
    # 同一人物的多个动作不独立，整个人一起抽样，保持两种设置配对。
    people=sorted({r["person"] for r in rows})
    counts=[]
    for who in people:
        items=[r for r in rows if r["person"]==who]
        gain=sum(int(r["after"]==r["target"])-int(r["before"]==r["target"]) for r in items)
        counts.append((gain,len(items)))
    x=np.array(counts)
    samples=np.random.default_rng(501).integers(len(x),size=(10000,len(x)))
    totals=x[samples].sum(1)
    return np.percentile(totals[:,0]/totals[:,1]*100,[2.5,97.5])


def paired_export(root=ROOT):
    with (root/"个人校准对比.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f)
        w.writerow(["分组","场景","人数","照片数","校准前正确","校准后正确","纠正","新增错误",
                    "校准前正确率","校准后正确率","差值（百分点）","95%下限（百分点）","95%上限（百分点）"])
        names=dict(original="原图",raw_dim="模拟弱光，未开增强与附加拒识",dim="模拟弱光，默认处理",
                   bright="模拟提亮",roll="旋转22度",gamma_jpeg="伽马1.8与JPEG质量65")
        for title,filename in (("固定回归","calibration_pairs.csv"),("按人物五折","paired_cv.csv")):
            data=read_rows(root/filename)
            for name in names:
                rows=[r for r in data if r["condition"]==name]
                if not rows:
                    continue
                assert len({r["file"] for r in rows})==len(rows)
                assert all(r["target"] not in ("neutral","closed") for r in rows)
                before=np.array([r["before"]==r["target"] for r in rows])
                after=np.array([r["after"]==r["target"] for r in rows])
                lo,hi=paired_interval(rows)
                w.writerow([title,names[name],len({r["person"] for r in rows}),len(rows),
                    before.sum(),after.sum(),(~before&after).sum(),(before&~after).sum(),
                    f"{before.mean():.2%}",f"{after.mean():.2%}",f"{100*(after.mean()-before.mean()):+.2f}",
                    f"{lo:+.2f}",f"{hi:+.2f}"])


if __name__=="__main__":
    check_and_export()
    paired_export()
