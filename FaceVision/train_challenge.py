"""V9 遮挡纹理及低分辨率辅助模型，只从原始训练人物生成，不读取评测缓存。"""
import argparse
from pathlib import Path
import cv2
import numpy as np
from extract import rows,ensure,load,ROOT
from train_robust import fit,collect,EYES,augment as solid_mask
from vision.adaptive import infer,signals,pose,exposure
from vision.scene import SceneVision
from vision.robust import align_face,ACTIONS,regions

BRANCHES={"fabric":5,"glare":4,"soft":5}


def augment(img,r,key,j,rng):
    pts=r.raw_landmarks[:,:2]*(r.width,r.height)
    span=max(1.,np.linalg.norm(pts[33]-pts[263]))
    h,w=img.shape[:2]
    if key=="soft":
        scale=min(1.,rng.uniform(29,73)/span)
        thumb=cv2.resize(img,None,fx=scale,fy=scale,interpolation=cv2.INTER_AREA)
        thumb=cv2.imdecode(cv2.imencode(".jpg",thumb,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(35,87))])[1],1)
        out=cv2.resize(thumb,(w,h),interpolation=[1,2][j%2])
        if j%2:
            out=cv2.cvtColor(cv2.cvtColor(out,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR)
        return out
    if key=="fabric":
        center=pts[1]+[0,rng.uniform(.31,.45)*span]
        axes=[rng.uniform(.39,.58),rng.uniform(.24,.39)]
    else:
        center=pts[[33,133] if j%2 else [362,263]].mean(0)
        axes=[rng.uniform(.19,.29),rng.uniform(.14,.22)]
    center=tuple(np.rint(center+rng.uniform(-.025,.025,2)*span).astype(int))
    axes=tuple((np.array(axes)*span).astype(int))
    alpha=np.zeros((h,w),np.uint8)
    cv2.ellipse(alpha,center,axes,rng.uniform(-20,20),0,360,255,-1)
    alpha=cv2.GaussianBlur(alpha,(5,5),rng.uniform(.6,1.8))[:,:,None]/255.
    y,x=np.ogrid[:h,:w]
    color=rng.uniform(32,202) if key=="fabric" else rng.uniform(22,105)
    grad=rng.uniform(-24,24)*(x-center[0])/span
    pattern=rng.uniform(3,14)*np.cos((y+x*rng.uniform(-1,1))*rng.uniform(16,75)/span)
    tex=grad+pattern+rng.normal(0,rng.uniform(3,10),(h,w))
    patch=np.clip(color+rng.uniform(-20,20,3)+tex[:,:,None],0,255)
    return np.uint8(np.rint(img*(1-alpha)+alpha*patch))


def cover(img,r,key,j,rng):
    """扰动位置、弧度、宽高、纹理和光照，避免网络过度依赖遮挡边界。"""
    p=r.raw_landmarks[:,:2]*(r.width,r.height)
    span=np.linalg.norm(p[33]-p[263])
    h,w=img.shape[:2]
    if key=="wrap":
        center=p[1]+[0,span*rng.uniform(.35,.42)]
        axes=[rng.uniform(.46,.55),rng.uniform(.30,.37)]
        color=rng.uniform(85,178)
    else:
        center=p[[362,263] if key=="left" else [33,133]].mean(0)
        axes=[rng.uniform(.22,.29),rng.uniform(.15,.21)]
        color=rng.uniform(25,93)
    center=tuple(np.rint(center+rng.normal(0,.012,2)*span).astype(int))
    axes=tuple(np.rint(np.array(axes)*span).astype(int))
    a=np.zeros((h,w),np.uint8)
    cv2.ellipse(a,center,axes,rng.uniform(-16,16),0,360,255,-1)
    alpha=cv2.GaussianBlur(a,(5,5),1.1)[:,:,None]/255.
    yy,xx=np.ogrid[:h,:w]
    pattern=rng.uniform(3,11)*np.sin((yy+xx*rng.uniform(-.6,.6))*rng.uniform(28,65)/span)
    noise=pattern+rng.normal(0,rng.uniform(4,9),(h,w))+(xx-center[0])*rng.uniform(-16,16)/span
    patch=np.clip(color+rng.uniform(-19,19,3)+noise[:,:,None],0,255)
    return np.uint8(np.rint(img*(1-alpha)+alpha*patch))


def build(folder,data):
    folder.mkdir(exist_ok=True,parents=True)
    with SceneVision(video=False,explain=False) as model:
        train=[]
        for row in rows("train"):
            if row["label"] not in ACTIONS or not row["file"].startswith(("impa/","yale/")):
                continue
            img=load(ensure(data,row,False))
            r=model._locate(exposure(img)[0],0)[0]
            if r.detected:
                train.append((row,img,r))
        extra={"wrap":3,"left":2,"right":2}
        plan={**BRANCHES,**extra,"mouth":1,"lip":2,"right_eye":1,"left_eye":1,"eye":2}
        needed={tag for tags in SOURCES.values() for tag in tags}
        for i,(key,count) in enumerate(plan.items()):
            for j in range(count):
                tag=key if count==1 else key+str(j)
                if key not in BRANCHES and tag not in needed:
                    continue
                path=folder/f"7train_{tag}.npz"
                if key in BRANCHES:
                    seed=8000+100*i+j
                elif key in extra:
                    seed=8000+100*list(extra).index(key)+j
                else:
                    seed=710+j
                rng=np.random.default_rng(seed)
                values=[]
                for row,img,r in train:
                    if key in extra:
                        im=cover(img,r,key,j,rng)
                    elif key in BRANCHES:
                        im=augment(img,r,key,j,rng)
                    else:
                        im=solid_mask(img,r,tag,rng)
                    src=exposure(im)[0]
                    face=model._locate(src,0)[0]
                    if not face.detected:
                        continue
                    c=signals(pose(face)[1])
                    x=infer(model.head,src,face,c,None)[1]
                    crop,p=align_face(im,face)
                    values.append([row["file"],row["label"],x,crop,p])
                np.savez_compressed(path,**dict(zip(["files","y","x","im","xyz"],map(np.array,zip(*values)))))
                print(path,len(values),flush=True)


# 每个分支按原训练人物学习，类别较少的动作按频次补偿。
SOURCES={
    "cloth":["wrap0","wrap1","wrap2","fabric0","fabric1","fabric2","mouth"],
    "flat":["mouth","lip1","wrap1","wrap2","fabric1"],
    "shade":[*EYES,"left1","right1"],
    "plain":[*EYES,"left1","right1"],
    "blur":["soft"+str(i) for i in range(5)],
}


def regional_fit(params,folder):
    allowed={r["file"]:r["label"] for r in rows("train")
             if r["file"].startswith(("impa/","yale/")) and r["label"] in ACTIONS}
    for name,keys in SOURCES.items():
        values=[]
        labels=[]
        for key in keys:
            with np.load(folder/f"7train_{key}.npz",allow_pickle=False) as d:
                seen=set()
                for fn,y,x,img,pts in zip(*(d[k] for k in ["files","y","x","im","xyz"]),strict=True):
                    if y not in ACTIONS:
                        continue
                    if fn in seen or allowed.get(fn)!=y:
                        raise ValueError(f"缓存含重复或非训练样本 {fn}")
                    seen.add(fn)
                    labels.append(y)
                    values.append(regions(name,x,img,pts))
        X={k:np.array([v[k] for v in values],np.float32) for k in values[0]}
        targets=(np.asarray(labels)[:,None]==np.asarray(ACTIONS)).astype(float)
        penalty=targets@targets.mean(0)*len(ACTIONS)
        fit(params,name,X,targets,{k:1 for k in X},4.,penalty,1.5,balanced=True)
        print(name,len(targets),flush=True)


def train(folder,out):
    params={}
    for key,count in BRANCHES.items():
        features,y,penalty=collect(folder,[key+str(i) for i in range(count)])
        weights=dict(fer=3,log=1,cue=2,bs=1,mesh=1,all=4,coarse=4,ratio=1)
        fit(params,key,features,(y[:,None]==np.array(ACTIONS)).astype(float),weights,.35,penalty,1.5)
        print(key,len(y),flush=True)
    regional_fit(params,folder)
    np.savez_compressed(out,**params)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"samples")
    p.add_argument("--cache",type=Path,default=ROOT/"runs/v9_train")
    p.add_argument("--reuse",action="store_true")
    args=p.parse_args()
    cv2.setNumThreads(4)
    if not args.reuse:
        build(args.cache,args.data)
    train(args.cache,ROOT/"models/challenge.npz")
