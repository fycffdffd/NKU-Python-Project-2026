"""对预先划分的全部未见人物逐图测试。额外单列双眼闭合与跨图库结果。"""
import argparse,csv,json,hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from extract import ROOT,rows,ensure,load
from vision import FaceVision
from vision.reference import ACTIONS,metrics,predict


def validate():
    ids,hashes=set(),set()
    for part in ("train","test","external"):
        group=rows(part)
        a={r["person"] for r in group}
        b={r["sha256"] for r in group}
        if ids&a or hashes&b:
            raise ValueError("数据集之间存在重复")
        ids.update(a)
        hashes.update(b)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"samples")
    p.add_argument("--output",type=Path,default=ROOT/"runs"/"evaluation")
    p.add_argument("--download",action="store_true")
    a=p.parse_args()
    validate()
    samples=rows("test")+rows("external")
    with ThreadPoolExecutor(5) as pool:
        files=list(pool.map(lambda r:ensure(a.data,r,a.download),samples))
    a.output.mkdir(exist_ok=True,parents=True)
    groups=dict(test=[],clear=[],external=[])
    controls=[]
    cv2.setNumThreads(4)
    with FaceVision(video=False) as model,(a.output/"predictions.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["file","split","clear","target","output",*ACTIONS])
        for row,file in zip(samples,files):
            r=model.process(load(file),0)
            answer=predict(r)
            target=row["label"]
            pair=(target,answer)
            if target=="closed":
                controls.append(answer)
            else:
                groups[row["split"]].append(pair)
                if row["clear"]=="1":
                    groups["clear"].append(pair)
            w.writerow([row["file"],row["split"],row["clear"],target,answer,
                        *(r.action_scores.get(k,"") for k in ACTIONS)])
        backend=model.head.encoder.backend
    report={k:metrics(v) for k,v in groups.items()}
    report["closed_control"]=dict(n=len(controls),false_wink=controls.count("wink"))
    report["backend"]=backend
    report["model_sha256"]=hashlib.sha256((ROOT/"models/seven.npz").read_bytes()).hexdigest()
    (a.output/"summary.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    for key in groups:
        s=report[key]
        print(key,s["correct"],s["n"],{k:v["correct"] for k,v in s["per_class"].items()})
    print(report["closed_control"],backend)


if __name__=="__main__":
    main()
