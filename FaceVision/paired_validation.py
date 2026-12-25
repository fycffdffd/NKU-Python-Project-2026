"""同一人一张自然表情图用于注册，其他动作做校准前后的配对比较。"""
from collections import defaultdict
import csv
import json
import cv2
import numpy as np
from vision.reference import predict
from vision.adaptive import signals,pose


def challenge(frame):
    """开发后的附加压力条件。原始人员与照片没有变化。"""
    lut=np.rint(255*(np.arange(256)/255.)**1.8).astype(np.uint8)
    dark=cv2.LUT(frame,lut)
    ok,encoded=cv2.imencode(".jpg",dark,[cv2.IMWRITE_JPEG_QUALITY,65])
    if not ok:
        raise ValueError("不能编码压力测试输入")
    return cv2.imdecode(encoded,cv2.IMREAD_COLOR)


class PairedAudit:
    def __init__(self):
        self.results=[]
        self.bases={}
        self.registered=set()

    def observe(self,model,row,frame,before,fold):
        who=row["person"]
        target=row["label"]
        if target=="closed":
            return
        if target=="neutral":
            self.bases[who]=None
            if before.detected:
                ang,front=pose(before,model.compensate,model.pose_template)
                c=signals(front)
                if model.usable(c,ang):
                    self.bases[who]=c
                    self.registered.add(who)
            return
        base=self.bases[who]
        for mode in ("original","gamma_jpeg"):
            image=frame if mode=="original" else challenge(frame)
            off=before if mode=="original" else model.process(image,0)
            model.cal.base=base
            try:
                on=model.process(image,0)
            finally:
                model.cal.reset()
            self.results.append([fold,mode,who,row["file"],target,predict(off),predict(on),int(base is not None)])

    def write(self,out):
        with (out/"paired_cv.csv").open("w",encoding="utf-8-sig",newline="") as f:
            w=csv.writer(f)
            w.writerow(["fold","condition","person","file","target","before","after","registered"])
            w.writerows(self.results)
        groups=defaultdict(list)
        for fold,mode,who,name,target,before,after,registered in self.results:
            groups[mode].append((who,before==target,after==target))
        summary={"people":len(self.bases),"registered":len(self.registered)}
        for mode,items in groups.items():
            delta=defaultdict(int)
            for who,b,a in items:
                delta[who]+=int(a)-int(b)
            summary[mode]=dict(n=len(items),before=sum(b for _,b,a in items),
                after=sum(a for _,b,a in items),fixed=sum(a and not b for _,b,a in items),
                regressed=sum(b and not a for _,b,a in items),
                people_improved=sum(k>0 for k in delta.values()),people_worse=sum(k<0 for k in delta.values()))
        (out/"paired_cv.json").write_text(json.dumps(summary,indent=2),encoding="utf8")
        print(summary)
