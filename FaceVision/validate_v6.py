"""当前权重下的固定回归、局部遮挡、增量学习模拟以及独立跨库测试。"""
import argparse,csv,hashlib,json,tempfile
from pathlib import Path
from collections import defaultdict
import cv2
import numpy as np
from extract import ROOT,rows,load,ensure
from vision import SceneVision
from vision.reference import predict,ACTIONS,metrics
from vision.personal import Profile
from vision.visibility import REGIONS


def summary(pairs):
    m=metrics(pairs)
    n=sum(y in ACTIONS for _,y in pairs)
    m.update(accepted=n,accepted_accuracy=m["correct"]/n if n else None,
             no_face=sum(y=="no_face" for _,y in pairs))
    return m


def cross(data,m):
    with (ROOT/"examples/ck_protocol.csv").open() as f:
        items=list(csv.DictReader(f))
    known={r["sha256"] for k in ("train","test","external") for r in rows(k)}
    results=[]
    for row in items:
        path=data/row["name"]
        b=path.read_bytes()
        digest=hashlib.sha256(b).hexdigest()
        if digest in known or hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest()!=row["blob"]:
            raise ValueError("样本重复使用或校验失败 "+str(path))
        pred=predict(m.process(load(path),0))
        results.append([path.name,row["label"],pred,digest])
    with (ROOT/"results/ck_predictions.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["file","target","prediction","sha256"])
        w.writerows(results)
    stats=summary([(k,p) for _,k,p,_ in results])
    stats["people"]=len({name.split("_")[0] for name,*_ in results})
    stats["unique_files"]=len({row[-1] for row in results})
    return stats


def block(im,r,k):
    img=im.copy()
    if r.detected:
        pts=r.raw_landmarks[REGIONS[k],:2]*(r.width,r.height)
        x,y=pts.mean(0).astype(int)
        w=max(6,int(np.ptp(pts[:,0])*.71))
        h=int(w*.72)
        cv2.rectangle(img,(x-w,y-h),(x+w,y+h),(67,67,67),-1)
    return img


def regression(data,m):
    people=defaultdict(list)
    for row in rows("test"):
        if row["label"] in ACTIONS:
            people[row["person"]].append(row)
    groups=defaultdict(list)
    checks=defaultdict(int)
    details=[]
    with tempfile.TemporaryDirectory() as temp:
        for person,samples in people.items():
            queries=[]
            prof=Profile(Path(temp)/(person+".json"))
            for row in samples:
                path=ensure(data,row,False)
                im=load(path)
                target=row["label"]
                m.profile=prof
                r=m.process(im,0)
                m.profile=None
                # 不把同一人的前几张登记信息带入固定测试
                baseline=m.process(im,0)
                groups["original"].append((target,predict(baseline)))
                checks["clean_flag"]+=int(baseline.quality.get("occlusion_risk",False))
                try:
                    prof.teach(target,r.quality)
                    checks["enrolled"]+=1
                except ValueError:
                    pass
                for k in ("mouth","right_eye"):
                    masked=block(im,baseline,k)
                    result=m.process(masked,0)
                    output=predict(result)
                    groups[k].append((target,output))
                    q=result.quality
                    checks[k+"_located"]+=int(k in q.get("hidden_regions",[]))
                    checks[k+"_partial"]+=int(q.get("partial",False) and output in ACTIONS)
                    checks[k+"_partial_correct"]+=int(q.get("partial",False) and output==target)
                    details.append([row["file"],target,k,output," ".join(q.get("hidden_regions",[])),q.get("partial",False)])
                img=np.uint8(255*(im/255.)**1.8)
                img=cv2.imdecode(cv2.imencode(".jpg",img,[cv2.IMWRITE_JPEG_QUALITY,65])[1],1)
                queries.append((row["file"],target,img))
            for name,target,img in queries:
                for k,profile in [("before",None),("after",prof)]:
                    m.profile=profile
                    output=predict(m.process(img,0))
                    groups[k].append((target,output))
                    details.append([name,target,k,output,"",""])
            m.profile=None
    with (ROOT/"results/v7_rows.csv").open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["file","target","condition","prediction","regions","partial"])
        w.writerows(details)
    return dict(checks=dict(checks),**{k:summary(v) for k,v in groups.items()})


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode",choices=["cross","regression"])
    p.add_argument("--data",type=Path,required=True)
    args=p.parse_args()
    cv2.setNumThreads(4)
    with SceneVision(video=False,explain=False) as model:
        report=(cross if args.mode=="cross" else regression)(args.data,model)
    report["weights"]={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((ROOT/"models").iterdir()) if p.suffix!=".txt"}
    (ROOT/"results"/(args.mode+".json")).write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report.get("accuracy",report.get("checks")))
