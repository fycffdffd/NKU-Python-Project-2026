"""独立图库、人工弱标注和同一人物动作保持/切换下的遮挡试验。"""
import argparse,csv,hashlib,json,zipfile
from pathlib import Path
from collections import defaultdict
from contextlib import ExitStack
import cv2
import numpy as np
from extract import ROOT,rows,ensure,load
from validate_v6 import summary,block
from vision import SceneVision
from vision.reference import predict,ACTIONS

OUT=ROOT/"results"


def independent(data,stack):
    seen={r["sha256"] for s in ("train","test","external") for r in rows(s)}
    with (OUT/"ck_predictions.csv").open() as f:
        seen.update(r["sha256"] for r in csv.DictReader(f))
    zips={str(i):stack.enter_context(zipfile.ZipFile(data/f"fei{i}.zip")) for i in (1,2)}
    for source in ["fei","field"]:
        with (ROOT/"examples"/(source+"_protocol.csv")).open() as f:
            for row in csv.DictReader(f):
                name=row["name"]
                raw=(zips[row["zip"]].read(name) if source=="fei" else (data/"challenge7"/name).read_bytes())
                digest=hashlib.sha256(raw).hexdigest()
                if digest in seen or digest!=row["sha256"]:
                    raise ValueError("重复或文件校验不通过 "+name)
                seen.add(digest)
                yield source,name,row["label"],cv2.imdecode(np.frombuffer(raw,np.uint8),cv2.IMREAD_COLOR)


def extra_masks(im,r):
    # 位置和大小由眼角与鼻尖确定，不按嘴宽或张嘴程度改变遮挡尺寸。
    if not r.detected:
        return
    pts=r.raw_landmarks[:,:2]*(r.width,r.height)
    scale=np.linalg.norm(pts[33]-pts[263])
    for k,c,w,h in [("mouth",pts[1]+[0,scale*.38],.44,.30),
                    ("eye",(pts[33]+pts[133])/2,.25,.18)]:
        img=im.copy()
        cv2.ellipse(img,tuple(c.astype(int)),(int(scale*w),int(scale*h)),0,0,360,
                    (132,113,96),-1,lineType=cv2.LINE_AA)
        yield k,img


def external(data):
    report={}
    with ExitStack() as stack:
        m=stack.enter_context(SceneVision(video=False,explain=False))
        for source,name,target,im in independent(data,stack):
            original=m.process(im,0)
            cases=[(source,original)]
            if source=="fei":
                variants=dict(extra_masks(im,original))
                for k in ("mouth","eye"):
                    cases.append(("fei_"+k,m.process(variants[k],0) if k in variants else original))
            for cond,r in cases:
                q=r.quality
                report.setdefault(cond,[]).append((name,target,predict(r),
                      " ".join(q.get("hidden_regions",[]))," ".join(q.get("rejection",[]))))
    with (OUT/"holdout_rows.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["condition","file","target","prediction","mask","rejection"])
        for k,items in report.items():
            w.writerows([(k,*r) for r in items])
    return {k:dict(summary([(t,h) for _,t,h,*_ in items]),
                    flagged=sum(bool(r[3]) for r in items)) for k,items in report.items()}


def sequence(data):
    people=defaultdict(list)
    for row in rows("test"):
        if row["label"] in ACTIONS:
            people[row["person"]].append(row)
    groups=defaultdict(list)
    # 严格重放，使用相同的单帧检测结果构建短序列，避免 MediaPipe 内部跟踪跨轮影响。
    # 每组重新清空时序状态，观察帧只用模型输出，目标标签仅用于计分。
    with SceneVision(video=False,explain=False) as model:
        for samples in people.values():
            records=[]
            for row in samples:
                im=load(ensure(data,row,False))
                base=model.process(im,0)
                masked=block(im,base,"mouth")
                partial=model.process(masked,0)
                records.append((row,base,partial,cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),
                                cv2.cvtColor(masked,cv2.COLOR_BGR2GRAY)))
            from vision.robust import BriefMemory
            for j,(row,_,result,_,gray) in enumerate(records):
                for cond,previous in [("hold",records[j]),("switch",records[j-1])]:
                    _,base,_,old,_=previous
                    memory=BriefMemory()
                    if predict(base) in ACTIONS:
                        for t in (0,40,80):
                            memory.observe(t,base.action_scores,old,base)
                    q=result.quality
                    prior=None
                    if result.detected and not q.get("both_closed") and not (set(q["rejection"])-{"confidence","occlusion"}):
                        prior=memory.bridge(200,q["hidden_regions"],gray,result)
                    ans=max(prior,key=prior.get) if prior else predict(result)
                    groups[cond].append((row["file"],row["label"],predict(base),predict(result),ans,int(bool(prior))))
    with (OUT/"continuity_rows.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["condition","file","target","last_clear","masked","prediction","carried"])
        for k,items in groups.items():
            w.writerows([(k,*r) for r in items])
    return {k:dict(summary([(v[1],v[4]) for v in items]),carried=sum(v[-1] for v in items),
                   worsened=sum(v[1]==v[3] and v[1]!=v[4] for v in items)) for k,items in groups.items()}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["holdout","continuity"])
    p.add_argument("--data",type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(4)
    results=(external if args.mode=="holdout" else sequence)(args.data)
    for k,m in results.items():
        print(k,m["n"],m["accepted"],m["correct"],m.get("carried"),m.get("flagged"))
    results["weights"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((ROOT/"models").iterdir()) if p.suffix!=".txt"}
    (OUT/(args.mode+".json")).write_text(json.dumps(results,indent=2),encoding="utf8")
