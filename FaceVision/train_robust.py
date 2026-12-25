"""V7 数值模型重训。仅使用原始 train 划分中的 IMPA 与 Yale，按图像生成遮挡。"""
from pathlib import Path
import argparse
import numpy as np
import cv2
from extract import rows,load,ensure,ROOT
from validate_v6 import block
from vision.scene import SceneVision
from vision.adaptive import exposure,pose,signals,infer
from vision.robust import ACTIONS,MODEL,NONLINEAR,align_face,pair_features,masked_features

MOUTH=["mouth","lip0","lip1","lip2","lip3"]
EYES=["right_eye","left_eye","eye0","eye1"]


def augment(im,raw,region,rng):
    if region=="clear":
        return im
    if region in ("right_eye","left_eye","mouth"):
        return block(im,raw,region)
    span=np.linalg.norm((raw.raw_landmarks[33,:2]-raw.raw_landmarks[263,:2])*(raw.width,raw.height))
    lip=region.startswith("lip")
    ids=([61,291,13,14,0,17] if lip else ([33,133,159,145] if region=="eye0" else [362,263,386,374]))
    xy=raw.raw_landmarks[ids,:2]*(raw.width,raw.height)
    x0,y0=(xy.mean(0)+rng.uniform(-.04,.04,2)*span).astype(int)
    w=int((rng.uniform(.34,.51) if lip else rng.uniform(.18,.31))*span)
    h=int(w*rng.uniform(.52,.84))
    col=int(rng.integers(16,210))
    return cv2.rectangle(im.copy(),(x0-w,y0-h),(x0+w,y0+h),(col,)*3,-1)


def cache(data,folder):
    folder.mkdir(exist_ok=True,parents=True)
    with SceneVision(video=False,explain=False) as m:
        for region in ["clear",*MOUTH,*EYES]:
            rng=np.random.default_rng(710+int(region[-1]) if region[-1].isdigit() else 710)
            values=[]
            for row in rows("train"):
                if not row["file"].startswith(("impa/","yale/")):
                    continue
                im=load(ensure(data,row,False))
                raw=m._locate(exposure(im)[0],0)[0]
                if not raw.detected:
                    continue
                im=augment(im,raw,region,rng)
                corrected=exposure(im)[0]
                r=m._locate(corrected,0)[0]
                if not r.detected:
                    continue
                c=signals(pose(r)[1])
                x=infer(m.head,corrected,r,c,None)[1]
                img,pts=align_face(im,r)
                values.append([row["file"],row["label"],x,img,pts])
            np.savez_compressed(folder/f"7train_{region}.npz",
                                **dict(zip(["files","y","x","im","xyz"],map(np.array,zip(*values)))))
            print(region,len(values),flush=True)


def collect(folder,regions,pair=False):
    features=[]; labels=[]; penalty=[]
    allowed={r["file"]:r["label"] for r in rows("train") if r["file"].startswith(("impa/","yale/"))}
    for region in regions:
        with np.load(folder/f"7train_{region}.npz",allow_pickle=False) as d:
            for name,y,x,img,p in zip(d["files"],d["y"],d["x"],d["im"],d["xyz"],strict=True):
                if allowed.get(name)!=y:
                    raise ValueError("训练缓存含未知样本")
                if y not in ACTIONS or (pair and y not in ("open","surprise")):
                    continue
                features.append((pair_features if pair else masked_features)(x,img,p))
                labels.append(y)
                penalty.append(8. if region.startswith("lip") else 1.)
    return ({k:np.array([a[k] for a in features],np.float32) for k in features[0]},
            np.asarray(labels),np.asarray(penalty))


def fit(params,branch,inputs,y,weights,reg,penalty,radial,balanced=False):
    n=len(y)
    K=np.zeros((n,n))
    blocks=[]
    for k,X in inputs.items():
        key=branch+"_"+k
        w=weights[k]/sum(weights.values())
        mu=X.mean(0)
        sd=X.std(0).clip(.0001,None)
        norm=params[key+"_norm"]=np.stack([mu,sd])
        z=np.clip((X-mu)/sd,-4,4)/np.float32(np.sqrt(X.shape[1]))
        g=z@z.T
        K+=w*g
        if k in NONLINEAR:
            d=np.diag(g)
            K+=w*radial*np.exp(-.5*np.maximum(0.,d[:,None]+d[None,:]-2*g))
            params[key+"_sq"]=d
            params[key+"_bank"]=z
        blocks.append((key,z,w,k))
    bias=np.full(y.shape[1],1./y.shape[1]) if balanced else y.mean(0)
    alpha=np.linalg.solve(K+np.diag(reg*penalty),y-bias)
    params[branch+"_bias"]=bias
    for key,z,w,k in blocks:
        params[key+"_lin"]=(w*z.T@alpha).astype('f')
        if k in NONLINEAR:
            params[key+"_rad"]=(w*radial*alpha).astype('f')


def train(folder,path):
    params={}
    features,labels,penalty=collect(folder,["clear"],True)
    target=np.where(labels=="open",1.,-1.)[:,None]
    params["pair_bias"]=np.repeat(target.mean(),3)
    for j,(k,v) in enumerate(features.items()):
        part={}
        fit(part,"pair",{k:v},target,{k:1},.5,penalty,2.)
        for key,val in part.items():
            if key.endswith("_bias"):
                continue
            params[key]=val*np.eye(3,dtype='f')[j] if key.endswith(("_lin","_rad")) else val
    for branch,regions in [("mouth",MOUTH),("eye",EYES)]:
        inputs,labels,penalty=collect(folder,regions)
        target=(labels[:,None]==np.array(ACTIONS)).astype(float)
        weights=dict(fer=2,log=1,cue=2,bs=1,mesh=1,all=5,coarse=5,ratio=1)
        fit(params,branch,inputs,target,weights,.3,penalty,1.5)
        print(branch,len(labels),flush=True)
    np.savez_compressed(path,**params)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"samples")
    p.add_argument("--cache",type=Path,default=ROOT/"runs/v7_cache")
    p.add_argument("--reuse",action="store_true",help="复用本脚本生成的训练缓存")
    args=p.parse_args()
    cv2.setNumThreads(4)
    if not args.reuse:
        cache(args.data,args.cache)
    train(args.cache,MODEL)
