"""组合干扰复核，预先固定旋转、弱光、缩小和压缩参数。"""
import argparse,csv,json
from pathlib import Path
import cv2
import numpy as np
from extract import rows,load,ensure,ROOT
from vision import SceneVision
from vision.reference import predict,ACTIONS
from validate_v6 import summary


def degrade(im,idx):
    h,w=im.shape[:2]
    rotate=cv2.getRotationMatrix2D((w/2,h/2),(-1)**idx*13,.77)
    im=cv2.warpAffine(im,rotate,(w,h),borderMode=cv2.BORDER_REFLECT_101)
    im=np.uint8(255*(im/255.)**1.45)
    im=cv2.resize(im,None,fx=.60,fy=.60,interpolation=cv2.INTER_AREA)
    return cv2.imdecode(cv2.imencode(".jpg",im,[cv2.IMWRITE_JPEG_QUALITY,57])[1],1)


def run(data,out):
    results=[]
    with SceneVision(video=False,explain=False) as m:
        for idx,row in enumerate(rows("test")):
            if row["label"] not in ACTIONS:
                continue
            frame=degrade(load(ensure(data,row,False)),idx)
            r=m.process(frame,0)
            results.append([row["file"],row["label"],predict(r)," ".join(r.quality.get("rejection",[]))])
    scores=summary([(v[1],v[2]) for v in results])
    out.mkdir(parents=True,exist_ok=True)
    with (out/"combined_rows.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["file","target","prediction","rejection"])
        w.writerows(results)
    (out/"combined.json").write_text(json.dumps(scores,indent=2),encoding="utf8")
    print(scores["correct"],scores["n"],scores["accepted"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,required=True)
    p.add_argument("--out",type=Path,default=ROOT/"results")
    args=p.parse_args()
    cv2.setNumThreads(4)
    run(args.data,args.out)
