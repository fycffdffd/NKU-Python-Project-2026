"""5 折按人物分离。每折重新训练，预测时只计原图。"""
import argparse,csv,json,subprocess,tempfile
from pathlib import Path
from types import SimpleNamespace
import numpy as np
from extract import ROOT,rows,ensure,load
from vision.scene import SceneVision
from experiments import summarize
from contextlib import ExitStack
import cv2
from vision.fusion import classify
from vision.reference import metrics,predict
from evaluate import validate
from train_review import collect,train_subset,template


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("pool",type=Path)
    parser.add_argument("--trainer",required=True,help="已安装 PyTorch 的 Python 解释器路径")
    parser.add_argument("--output",type=Path,default=ROOT/"runs"/"cv")
    parser.add_argument("--paired",action="store_true",help="额外比较注册前后表现，需 --scene")
    parser.add_argument("--scene",action="store_true",help="重新从图片推理，启用新版默认管线")
    parser.add_argument("--data",type=Path,default=ROOT/"samples")
    parser.add_argument("--download",action="store_true")
    args=parser.parse_args()
    cv2.setNumThreads(4)
    audit=None
    if args.paired:
        if not args.scene:
            parser.error("--paired 需要 --scene")
        from paired_validation import PairedAudit
        audit=PairedAudit()
    stem="scene_cv" if args.scene else "cv"
    validate()
    data=np.load(args.pool,allow_pickle=False)
    if not bool(data["cv"]):
        raise ValueError("请用 extract.py --cv 构建交叉验证池")
    samples=[r for group in ["train","test"] for r in rows(group)
             if r["file"].startswith(("impa/","yale/"))]
    local=collect(args.data,args.download,cv=True) if args.scene else None
    first={}
    for i,name in enumerate(data["files"]):
        first.setdefault(name,i)
    pairs=[]
    closed=[]
    args.output.mkdir(exist_ok=True,parents=True)
    with ExitStack() as stack,tempfile.TemporaryDirectory() as d,(args.output/(stem+".csv")).open("w",newline="",encoding="utf-8-sig") as log:
        model=stack.enter_context(SceneVision(video=False,robust=False)) if args.scene else None
        f=Path(d)/"fit.npz"
        w=Path(d)/"weights.npz"
        writer=csv.writer(log)
        writer.writerow(["fold","file","target","prediction"])
        for fold in range(5):
            group=[r for r in samples if (int(r["person"][1:])-1)%5==fold]
            people=list({r["person"] for r in group})
            keep=~np.isin(data["people"],people)
            np.savez(f,**{k:data[k][keep] for k in ("x","y","files")})
            subprocess.run([args.trainer,str(ROOT/"train.py"),str(f),"--out",str(w)],check=True)
            with np.load(w,allow_pickle=False) as weights:
                p={k:weights[k] for k in weights.files}
            if model:
                model.head.p=p
                model.head.review=train_subset(local,people)
                model.pose_template=template(local,people)
            group.sort(key=lambda r:r["label"]!="neutral")
            for r in group:
                name=r["file"]
                answer="no_face"
                if model:
                    frame=load(ensure(args.data,r,args.download))
                    current=model.process(frame,0)
                    answer=predict(current)
                    if audit:
                        audit.observe(model,r,frame,current,fold+1)
                elif name in first:
                    x=data["x"][first[name]]
                    q={}
                    scores=classify(p,x,dict(zip(data["keys"],x[571:])),q)
                    answer=predict(SimpleNamespace(detected=True,quality=q,action_scores=scores))
                writer.writerow([fold+1,name,r["label"],answer])
                if r["label"]=="closed":
                    closed.append(answer)
                else:
                    pairs.append((r["label"],answer))
    if audit:
        audit.write(args.output)
    result=summarize(pairs)
    result["closed_control"]={"n":len(closed),"false_wink":closed.count("wink")}
    print(result["n"],result["correct"],result["per_class"])
    (args.output/(stem+".json")).write_text(json.dumps(result,indent=2),encoding="utf8")


if __name__=="__main__":
    main()
