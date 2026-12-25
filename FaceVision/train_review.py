"""训练口型复核器。默认只读 train，交叉验证模式仅输出分折所需的中间特征。"""
from pathlib import Path
import argparse
import cv2
import numpy as np
from vision import FaceVision
from vision.adaptive import exposure, IDS
from vision.review import describe,fit,MODEL
from extract import rows,ensure,load,ROOT
from evaluate import validate


def collect(data,download=False,cv=False):
    pool=[r for group in (["train","test"] if cv else ["train"]) for r in rows(group)
          if r["file"].startswith(("impa/","yale/")) and
          r["label"] in ("neutral","surprise","open","pout")]
    records=[]
    with FaceVision(video=False,fusion=False) as engine:
        for row in pool:
            bgr=exposure(load(ensure(data,row,download)))[0]
            r=engine.process(bgr,0)
            if not r.detected:
                continue
            h=describe(bgr,r)
            pts=r.raw_landmarks*(r.width,r.height,r.width)
            anchors=(pts[IDS]-pts[1])*100/np.linalg.norm(pts[33]-pts[263])
            records.append([row["person"],row["label"],h[64],h[80],anchors])
    return dict(zip(("people","labels","h64","h80","anchors"),map(np.asarray,zip(*records))))


def train_subset(pool,exclude=()):
    keep=~np.isin(pool["people"],list(exclude))
    features={s:pool["h"+str(s)][keep] for s in (64,80)}
    return fit(features,pool["labels"][keep])


def template(pool,exclude):
    """每折只用训练侧的自然表情估算一个左右对称头姿模板。"""
    keep=(~np.isin(pool["people"],list(exclude)))&(pool["labels"]=="neutral")
    pts=np.median(pool["anchors"][keep],axis=0)
    for left,right in ((3,4),(5,6),(7,8),(10,11),(12,13)):
        flip=np.array([-1,1,1])
        pts[left]=(pts[left]+pts[right]*flip)*.5
        pts[right]=pts[left]*flip
    pts[[0,1,2,9],0]=0.
    return pts


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"samples")
    p.add_argument("--download",action="store_true")
    p.add_argument("--out",type=Path,default=MODEL)
    args=p.parse_args()
    cv2.setNumThreads(4)
    validate()
    training=collect(args.data,args.download)
    np.savez_compressed(args.out,**train_subset(training))
    print(len(training["labels"]),args.out)
