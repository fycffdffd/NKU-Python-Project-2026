"""仅用 23 名训练者的正面自然照片与八种遮嘴训练缓存，拟合可见轮廓与参考差分。"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from extract import ROOT,rows,ensure,load
from train_occluded import FABRIC
from vision import SceneVision
from vision.adaptive import exposure
from vision.robust import align_face
from vision.relative import contour,differences,STATIC,RELATIVE,MODEL,ACTIONS


def fit(params,name,fields,data,labels):
    names=fields.split()
    active=name in ("delta","motion")
    idx=labels!="neutral" if active else np.ones(len(labels),bool)
    y=(labels[:,None]==np.array(ACTIONS)).astype(float)
    target=y[idx]
    penalty=(y@y.mean(0)*len(ACTIONS))[idx]
    if name=="rest":
        target=target[:,:1]
    bias=target.mean(0) if active else np.full(target.shape[1],1/7)
    K=np.zeros((len(target),len(target)))
    blocks={}
    for k in names:
        v=data[k][idx]
        mu=v.mean(0)
        z=v-mu
        sd=z.std(0).clip(.00001,None)
        z/=sd
        scale=np.sqrt((z*z).sum(1).mean())
        z/=scale
        K+=z@z.T/len(names)
        blocks[k]=(z,mu,sd*scale)
    reg=.7 if name=="rest" else 1.
    alpha=np.linalg.solve(K+np.diag(reg*penalty),target-bias)
    offset=bias.copy()
    for k,(z,mu,scale) in blocks.items():
        linear=(z.T@alpha/len(names))/scale[:,None]
        offset-=mu@linear
        params[name+"_"+k]=linear.astype("f")
    params[name+"_bias"]=offset


def collect(cache,data):
    allowed={r["file"]:r for r in rows("train")
             if r["file"].startswith(("impa/","yale/")) and r["label"] in ACTIONS}
    refs={}
    with SceneVision(video=False,explain=False) as model:
        for row in allowed.values():
            if row["label"]=="neutral":
                img=load(ensure(data,row,False))
                face=model._locate(exposure(img)[0],0)[0]
                if not face.detected:
                    raise ValueError(row["file"])
                refs[row["person"]]=align_face(img,face)[0]
    samples=[]
    labels=[]
    for tag in FABRIC.split():
        with np.load(cache/f"7train_{tag}.npz",allow_pickle=False) as records:
            seen=set()
            for fn,y,im in zip(records["files"],records["y"],records["im"],strict=True):
                if fn in seen or fn not in allowed or allowed[fn]["label"]!=y:
                    raise ValueError(f"未知照片、重复记录或标签不符 {fn}")
                seen.add(fn)
                anchor=refs[allowed[fn]["person"]]
                samples.append({**contour(im),**differences(im,anchor)})
                labels.append(y)
            if seen!=set(allowed):
                raise ValueError("缓存缺少训练样本")
            print(tag,len(seen),flush=True)
    return {k:np.asarray([s[k] for s in samples],"f") for k in samples[0]},np.array(labels)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/"runs/v9_train")
    parser.add_argument("--data",type=Path,default=ROOT/"samples")
    parser.add_argument("--out",type=Path,default=MODEL)
    args=parser.parse_args()
    cv2.setNumThreads(3)
    arrays,y=collect(args.cache,args.data)
    params={}
    for name,fields in {**STATIC,**RELATIVE}.items():
        fit(params,name,fields,arrays,y)
    np.savez_compressed(args.out,**params)
    print(args.out,flush=True)
