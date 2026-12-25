"""不依赖相机。原图、低分辨率、纹理遮挡以及闭眼干扰的配对压力测试。"""
import argparse,csv,json
from pathlib import Path
import cv2
import numpy as np
from extract import rows,ensure,load,ROOT
from vision import SceneVision
from vision.reference import predict,ACTIONS
from validate_v6 import summary


def variants(im,r,seed):
    yield "original",im
    if not r.detected:
        for k in ("low","cloth","lens"):
            yield k,im
        return
    pts=r.raw_landmarks[:,:2]*(r.width,r.height)
    span=max(1.,np.linalg.norm(pts[33]-pts[263]))
    size=np.maximum(24,np.rint(np.array(im.shape[1::-1])*min(1,45/span))).astype(int)
    small=cv2.resize(im,tuple(size),interpolation=cv2.INTER_AREA)
    small=cv2.imdecode(cv2.imencode(".jpg",small,[cv2.IMWRITE_JPEG_QUALITY,48])[1],1)
    yield "low",cv2.resize(small,im.shape[1::-1],interpolation=cv2.INTER_CUBIC)
    rng=np.random.default_rng(seed)
    for k,center,axes,col in (
        ("cloth",pts[1]+[0,.39*span],(.51,.34),(162,142,110)),
        ("lens",(pts[362]+pts[263])*.5,(.26,.18),(48,42,34))):
        alpha=np.zeros(im.shape[:2],np.uint8)
        cv2.ellipse(alpha,tuple(center.astype(int)),tuple((span*np.array(axes)).astype(int)),
                    -8,0,360,255,-1)
        alpha=cv2.GaussianBlur(alpha,(5,5),1)[:,:,None]/255.
        h,w=im.shape[:2]
        yy,xx=np.indices((h,w))
        noise=rng.normal(0,5,(h,w))+8*np.sin((yy+.28*xx)*42/span)+.10*(xx-center[0])
        color=np.clip(col+noise[:,:,None],0,255)
        yield k,np.uint8(np.rint(im*(1-alpha)+color*alpha))


def run(data,out):
    pairs={}; details=[]
    with SceneVision(video=False,explain=False) as m:
        for idx,row in enumerate(rows("test")):
            im=load(ensure(data,row,False))
            original=m.process(im,0)
            label=row["label"]
            seq=variants(im,original,8100+idx) if label in ACTIONS else [("closed",im)]
            for key,img in seq:
                r=original if key in ("original","closed") else m.process(img,0)
                pred=predict(r)
                hidden=r.quality.get("hidden_regions",[])
                pairs.setdefault(key,[]).append((label,pred))
                details.append([key,row["file"],label,pred," ".join(hidden)," ".join(r.quality.get("rejection",[]))])
    results={}
    for k,items in pairs.items():
        if k=="closed":
            results[k]=dict(n=len(items),false_wink=sum(p=="wink" for _,p in items),
                            accepted=sum(p in ACTIONS for _,p in items))
        else:
            target={"cloth":"mouth","lens":"left_eye"}.get(k)
            results[k]=dict(summary(items),flags=sum(bool(r[4]) for r in details if r[0]==k),
                            located=sum(target in r[4].split() for r in details if r[0]==k) if target else None)
    out.mkdir(parents=True,exist_ok=True)
    with (out/"stress_rows.csv").open("w",newline="") as f:
        w=csv.writer(f); w.writerow(["case","file","target","prediction","regions","rejection"]); w.writerows(details)
    (out/"stress.json").write_text(json.dumps(results,indent=2),encoding="utf8")
    for k,v in results.items():
        print(k,{j:c for j,c in v.items() if j not in ("confusion","per_class")})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    args=p.parse_args()
    cv2.setNumThreads(4)
    run(args.data,args.out)
