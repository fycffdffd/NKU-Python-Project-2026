"""用同组公开照片检查校准状态、叠加标签及两人短轨迹。非独立准确率实验。"""
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
from extract import ROOT,load,ensure,rows
from vision import SceneVision
from vision.reference import predict


def run(data,out,download):
    report={}
    samples={(r["person"],r["label"]):r for r in rows("test")}
    def photo(person,label):
        return load(ensure(data,samples[person,label],download))
    with SceneVision(video=True) as model:
        rest=photo("I19","neutral")
        model.calibrate()
        for i in range(32):
            frame=model.process(rest,i*100)
        entered=frame.quality.get("calibrated",False)
        after=photo("I19","smile")
        for i in range(32,46):
            frame=model.process(after,i*100)
        report["calibration"]={"reference":"I19 neutral repeated","calibrated":entered,
            "next_action":predict(frame),"active":frame.quality.get("ongoing",{})}
    report["tags"]={}
    with SceneVision(video=False) as model:
        for i in range(6,16):
            person=f'Y{i:02d}'
            frame=model.process(photo(person,'wink'),0)
            report["tags"][person]=frame.quality['tags']
    # 左右拼接两张不同人物、不同动作的图片。仅验证同框处理和编号连续性。
    with SceneVision(video=True,max_faces=4,max_side=1280) as model:
        scene=np.hstack([photo('I19','smile'),photo('I20','pout')])
        check=[]
        for i in range(8):
            image=np.roll(scene,2*i,axis=1)
            group=model.process_all(image,40*i)
            group=sorted((r for r in group if r.detected),key=lambda r:r.landmarks[1,0])
            check.append([[r.quality['track_id'],predict(r)] for r in group])
        report["pair"]=check
        report["continuous"]=len(check[0])==2 and all(
            [r[0] for r in s]==[r[0] for r in check[0]] for s in check)
    out.mkdir(exist_ok=True,parents=True)
    (out/"scenarios.json").write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"samples")
    p.add_argument("--output",type=Path,default=ROOT/"runs"/"scenarios")
    p.add_argument("--download",action="store_true")
    a=p.parse_args()
    cv2.setNumThreads(4)
    run(a.data,a.output,a.download)
