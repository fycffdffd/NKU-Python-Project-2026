"""复核随机化压力测试。沿用原始照片，逐张比较 V10 和 V11。"""
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from extract import load,rows
from vision import SceneVision
from vision.reference import predict,ACTIONS


def noisy(img,r,index,seed=59083):
    p=r.raw_landmarks[:,:2]*(r.width,r.height)
    span=np.linalg.norm(p[33]-p[263])
    h,w=img.shape[:2]
    rnd=np.random.default_rng(seed+index)
    size=tuple(np.maximum(20,np.rint(np.array([w,h])*min(1.,rnd.uniform(37,56)/span))).astype(int))
    small=cv2.resize(img,size,interpolation=cv2.INTER_AREA)
    small=cv2.imdecode(cv2.imencode(".jpg",small,[cv2.IMWRITE_JPEG_QUALITY,42])[1],1)
    yield "soft",cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR)
    for label,center,color,axes in [('lip',p[1]+[0,.37*span],147.,(.50,.34)),('eye',p[[33,133]].mean(0),57.,(.255,.19))]:
        center=center+rnd.uniform(-.022,.022,2)*span
        axes=np.array(axes)*rnd.uniform(.90,1.12)
        alpha=np.zeros((h,w),np.uint8)
        cv2.ellipse(alpha,tuple(np.rint(center).astype(int)),tuple(np.rint(np.array(axes)*span).astype(int)),rnd.uniform(-25,25),0,360,255,-1)
        a=cv2.GaussianBlur(alpha,(5,5),.85)[...,None]/255.
        y,x=np.ogrid[:h,:w]
        tex=rnd.uniform(1,9)*np.cos((x-y*.65)*44/span)+rnd.normal(0,rnd.uniform(4,10),(h,w))
        src=tex[...,None]+color+np.array([17.,-4.,-7.])
        yield label,np.uint8(np.rint(np.clip(src*a+img*(1-a),0,255)))



NEW=[312491,620287,908777]
FINAL=[1009311,1378693,1907221]
PREVIOUS=[81427,96443,123457,270713,582191,791357]


def run(data,mode,write,reference_only=False):
    import csv
    from extract import ROOT,ensure
    folder=ROOT/"results"
    cases={"base":([59083],"variable_rows.csv"),"extra":(PREVIOUS,"extra_seeds.csv"),
           "fresh":(NEW,"fresh_seeds.csv"),"final":(FINAL,"confirm_seeds.csv")}
    seeds,name=cases[mode]
    cv2.setNumThreads(3)
    records=[]
    previous={}
    if (folder/"v10"/name).exists():
        with (folder/"v10"/name).open(encoding="utf8") as f:
            previous={(int(r.get("seed",59083)),r["condition"],r["file"]):r for r in csv.DictReader(f)}
    if reference_only:
        with (folder/name).open(encoding="utf8") as f:
            previous={(int(r.get("seed",59083)),r["condition"],r["file"]):r for r in csv.DictReader(f)}
    refs={r["person"]:r for r in rows("test") if r["label"]=="neutral"}
    person=None
    with SceneVision(video=False,explain=False) as m:
        for i,row in enumerate(rows("test")):
            if row["label"] not in ACTIONS:
                continue
            im=load(ensure(data,row,False))
            base=m._locate(im,0)[0]
            if person!=row["person"]:
                person=row["person"]
                m.cal.reset()
                try:
                    m.set_reference(load(ensure(data,refs[person],False)))
                except ValueError:
                    pass
                current=m.cal.base,m.cal.anchor
            for seed in seeds:
                for k,img in noisy(im,base,i,seed):
                    if (k=="soft" and mode!="base") or (mode in ("fresh","final") and k=="eye"):
                        continue
                    record=previous[seed,k,row["file"]].copy() if previous else dict(
                        seed=seed,condition=k,file=row["file"],target=row["label"])
                    if record["target"]!=row["label"]:
                        raise ValueError("参考表与当前标签不符")
                    m.cal.base=m.cal.anchor=None
                    if not reference_only:
                        first=m.process(img,0)
                        record["V11"]=predict(first)
                    record["calibrated"]=""
                    record["reference"]=""
                    record["used"]=0
                    if k=="lip":
                        m.cal.base,m.cal.anchor=current
                        second=m.process(img,0)
                        record.update(calibrated=predict(second),reference=refs[person]["file"],
                                      used=int("relative_review" in second.quality))
                    records.append(record)
            if len(records)%240==0:
                print(mode,len(records),flush=True)
    for seed in seeds:
        for k in ("soft","lip","eye"):
            v=[r for r in records if r["condition"]==k and int(r.get("seed",seed))==seed]
            if not v:
                continue
            print(seed,k,len(v),{key:sum(r[key]==r["target"] for r in v)
                  for key in ("V10","V11","calibrated") if v[0].get(key)})
    if write:
        with (folder/name).open("w",encoding="utf8",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]))
            w.writeheader()
            w.writerows(sorted(records,key=lambda r:(r.get("seed",0),r["condition"])))


if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("--extra",action="store_true")
    parser.add_argument("--final",action="store_true")
    parser.add_argument("--fresh",action="store_true")
    parser.add_argument("--write",action="store_true")
    parser.add_argument("--reference-only",action="store_true",help="仅复测参考分支，需已生成同版本无参考对照表")
    args=parser.parse_args()
    run(args.data,"final" if args.final else "fresh" if args.fresh else "extra" if args.extra else "base",args.write,args.reference_only)
