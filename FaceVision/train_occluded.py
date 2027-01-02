"""训练 V10 纹理复核权重。复用 train_challenge.py 的原训练缓存。"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from extract import ROOT,rows
from vision.occluded import GROUPS,DETAIL,RADIAL,MODEL,PAIRS,descriptors,ACTIONS
from vision.robust import masked_features

FABRIC="wrap0 wrap1 wrap2 fabric0 fabric1 fabric2 fabric3 fabric4"
EYES="left0 left1 right0 right1 eye0 eye1 left_eye right_eye"


def read_cache(folder,face):
    allowed={r["file"]:r for r in rows("train")
             if r["file"].startswith(("impa/","yale/")) and r["label"] in ACTIONS}
    samples=[]
    people=[]
    labels=[]
    for tag in (FABRIC if face else EYES).split():
        with np.load(folder/f"7train_{tag}.npz",allow_pickle=False) as f:
            seen=set()
            for name,y,x,img,p in zip(*(f[k] for k in ["files","y","x","im","xyz"]),strict=True):
                if name in seen or name not in allowed or allowed[name]["label"]!=y:
                    raise ValueError(f"非训练照片、标签不符或重复记录 {name}")
                seen.add(name)
                people.append(allowed[name]["person"])
                samples.append(descriptors(img,masked_features(x,img,p) if face else None))
                labels.append(y)
    return ({k:np.asarray([d[k] for d in samples],"f") for k in samples[0]},
            (np.array(labels)[:,None]==np.array(ACTIONS)).astype(float),np.array(people))


def fit(data,t,face):
    # 不同区域共用归一化、核矩阵及支持向量，合并线性项以减少逐帧开销。
    prefix="face_" if face else "eye_"
    n=len(t)
    params={}
    vectors={}
    gram={}
    for k,X in data.items():
        mu,sd=X.mean(0),X.std(0).clip(.0001,None)
        key=prefix+k
        params[key+"_norm"]=np.stack([mu,sd])
        v=vectors[k]=np.clip((X-mu)/sd,-4,4)/np.float32(np.sqrt(X.shape[1]))
        g=v@v.T
        if k in RADIAL:
            sq=params[key+"_sq"]=np.diag(g).copy()
            params[key+"_bank"]=v
            g+=1.5*np.exp(-.5*np.maximum(0,sq[:,None]+sq[None,:]-2*g))
        gram[k]=g
    def kernel(names):
        return sum(gram[k] for k in names)/len(names)
    if face:
        coeff={k:np.zeros((n,7*len(GROUPS))) for k in data}
        penalty=t@t.mean(0)*7
        params[prefix+"bias"]=np.full(7*len(GROUPS),1/7)
        for i,fields in enumerate(GROUPS.values()):
            names=fields.split()
            alpha=np.linalg.solve(kernel(names)+np.diag(penalty),t-1/7)
            for k in names:
                coeff[k][:,7*i:7*i+7]=alpha/len(names)
    else:
        names=DETAIL.split()
        gram_all=kernel(names)
        alpha=np.zeros((n,len(PAIRS)))
        for i,(a,b) in enumerate(PAIRS):
            idx=(t[:,a]+t[:,b])>0
            target=(t[:,b]-t[:,a])[idx]
            penalty=1+target*target.mean()
            alpha[idx,i]=np.linalg.solve(gram_all[idx][:,idx]+np.diag(penalty),target)
        coeff={k:alpha/len(names) for k in names}
        params[prefix+"bias"]=np.zeros(len(PAIRS))
    for k,v in vectors.items():
        params[prefix+k+"_lin"]=(v.T@coeff[k]).astype("f")
        if k in RADIAL:
            params[prefix+k+"_rad"]=(1.5*coeff[k]).astype("f")
    return params


def grouped_check(data,t,people):
    from vision import occluded
    # 整个人留出。每折仅在其余人物上计算均值、标准差和权重。
    out=np.zeros((len(t),len(GROUPS),7))
    for j in range(5):
        keep=np.isin(people,np.unique(people)[j::5])
        f=fit({k:v[~keep] for k,v in data.items()},t[~keep],True)
        for i in np.flatnonzero(keep):
            out[i]=occluded.project({k:x[i] for k,x in data.items()},True,f)
    for name,v in zip(GROUPS,out.transpose(1,0,2)):
        print(name,int((v.argmax(1)==t.argmax(1)).sum()),len(t))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache",type=Path,default=ROOT/"runs/v9_train")
    parser.add_argument("--check",action="store_true",help="按训练人物做五折复核")
    parser.add_argument("--out",type=Path,default=MODEL)
    args=parser.parse_args()
    cv2.setNumThreads(2)
    params={}
    for face in (True,False):
        data,t,people=read_cache(args.cache,face)
        print("mouth" if face else "eye",len(t),len(set(people)),flush=True)
        params.update(fit(data,t,face))
        if args.check and face:
            grouped_check(data,t,people)
    np.savez_compressed(args.out,**params)
