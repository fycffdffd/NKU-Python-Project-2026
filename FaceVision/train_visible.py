"""在训练人物上学习两个可见区域的动作分类器，0 类表示证据不足。"""
import argparse
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from extract import rows,load,ensure,ROOT
from vision import SceneVision
from vision.visibility import REGIONS
from validate_v6 import block

FEATURES={"upper":"ear_min ear_max eye_ratio blink_diff blink_min blink_max brow brow_inner eye_wide brow_down brow_outer inner_gap",
          "lower":"gap width aspect jaw smile pucker funnel press lower upper"}
CLASSES={"upper":("other","wink","frown"),"lower":("other","open","smile","pout")}


def train(data):
    X={"upper":[],"lower":[]}
    Y={"upper":[],"lower":[]}
    with SceneVision(video=False,explain=False,rejection=False) as m:
        for row in rows("train"):
            if not row["file"].startswith(("impa/","yale/")):
                continue
            im=load(ensure(data,row,False))
            r=m.process(im,0)
            if not r.detected:
                continue
            for k in [None,*REGIONS]:
                result=r if not k else m.process(block(im,r,k),0)
                if not result.detected:
                    continue
                for name,labels in CLASSES.items():
                    if k and (k=="mouth")!=(name=="upper"):
                        continue
                    c=result.quality["adjusted"]
                    X[name].append([c[j] for j in FEATURES[name].split()])
                    Y[name].append(labels.index(row["label"]) if row["label"] in labels else 0)
    weights={}
    for name in CLASSES:
        std=StandardScaler().fit(X[name])
        clf=LogisticRegression(alpha=1/.6,max_iter=500).fit(std.transform(X[name]),Y[name])
        weights.update({name+"_W":clf.coef_,name+"_b":clf.intercept_,
                        name+"_mean":std.mean_,name+"_scale":std.scale_,
                        name+"_keys":FEATURES[name].split(),name+"_classes":CLASSES[name]})
        print(name,len(X[name]))
    np.savez(ROOT/"models/visible.npz",**weights)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"samples")
    train(p.parse_args().data)
