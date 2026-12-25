"""同一图片集合上的消融与受控扰动实验。无需摄像头。"""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from contextlib import ExitStack
import argparse
import json
import csv
import cv2
import numpy as np
from extract import ROOT,load,rows,ensure
from vision.reference import metrics,predict,ACTIONS
from vision.scene import SceneVision
from vision.core import TemporalFilter
from vision.adaptive import pose,signals,reject
from evaluate import validate


def summarize(pairs):
    m=metrics(pairs)
    given=sum(b in ACTIONS for a,b in pairs)
    m.update(coverage=given/len(pairs) if pairs else None,
             rejected=sum(b=="uncertain" for _,b in pairs),
             missed=sum(b=="no_face" for _,b in pairs),
             accepted_accuracy=m["correct"]/given if given else None)
    return m


def baseline(r):
    if not r.detected:
        return "no_face"
    c=signals(r)
    if c["eye_ratio"]<.57 and c["blink_diff"]>.14:
        return "wink"
    if c["pucker"]>.6:
        return "pout"
    if c["gap"]>.33:
        return "open"
    if c["brow_inner"]>.2 and c["jaw"]>.18:
        return "surprise"
    if c["smile"]>.45:
        return "smile"
    if c["brow_down"]>.27:
        return "frown"
    return "neutral"


def variant(img,kind):
    if kind=="dim":
        return cv2.convertScaleAbs(img,alpha=.34,beta=3)
    if kind=="roll":
        h,w=img.shape[:2]
        return cv2.warpAffine(img,cv2.getRotationMatrix2D((w/2,h/2),22,1),(w,h),
                              borderMode=cv2.BORDER_REPLICATE)
    if kind=="bright":
        return cv2.convertScaleAbs(img,alpha=.56,beta=110)
    return img


def experiment(data,out,download=False):
    validate()
    out.mkdir(exist_ok=True,parents=True)
    samples=rows("test")
    with ThreadPoolExecutor(4) as pool:
        paths=list(pool.map(lambda r:ensure(data,r,download),samples))
    groups={}
    def record(log,mode,row,answer):
        groups.setdefault(mode,[]).append((row["label"],answer))
        log.writerow([mode,row["file"],row["person"],row["label"],answer])
    pairs={}
    def compare(condition,row,without,with_base):
        row_data=(row["person"],row["file"],row["label"],without,with_base,
                  int(row["person"] in references))
        pairs.setdefault(condition,[]).append(row_data)
    controls=[]
    references={}
    with ExitStack() as stack:
        log=csv.writer(stack.enter_context((out/"ablation_rows.csv").open("w",encoding="utf-8-sig",newline="")))
        log.writerow(["stage","file","person","target","output"])
        default=stack.enter_context(SceneVision(video=False,explain=False))
        plain=stack.enter_context(SceneVision(video=False,explain=False,compensate=False,
                                                adaptive=False,rejection=False))
        for row,path in zip(samples,paths):
            if row["label"]=="neutral":
                ref=default.process(load(path),0)
                if ref.detected:
                    angles,frontal=pose(ref)
                    c=signals(frontal)
                    if default.usable(c,angles):
                        references[row["person"]]=c
        for index,(row,path) in enumerate(zip(samples,paths)):
            im=load(path)
            default.cal.reset()
            r=default.process(im,0)
            if row["label"]=="closed":
                controls.append(predict(r))
                continue
            record(log,"original",row,predict(r))
            base=references.get(row["person"])
            if row["label"]!="neutral":
                default.cal.base=base
                compare("original",row,predict(r),predict(default.process(im,0)))
                default.cal.reset()
            uncorrected=plain.process(im,0)
            record(log,"base_original",row,predict(uncorrected))
            # 中性注册图只做注册，绝不将它计入个人校准实验。
            for condition in ("roll","bright","dim"):
                image=variant(im,condition)
                raw=plain.process(image,0)
                record(log,"base_"+condition,row,predict(raw))
                adapted=default.process(image,0)
                record(log,condition,row,predict(adapted))
                if row["label"]!="neutral":
                    default.cal.base=base
                    compare(condition,row,predict(adapted),predict(default.process(image,0)))
                    default.cal.reset()
            if row["label"]=="neutral":
                continue
            # 每个动作只计一次。用原图、旋转图、暗图作为同一姿势的三帧模拟序列。
            record(log,"A_rules",row,baseline(raw))
            record(log,"B_fusion",row,predict(raw))
            base=references.get(row["person"])
            plain.cal.base=base
            calibrated=plain.process(image,0)
            plain.cal.reset()
            record(log,"C_calibration",row,predict(calibrated))
            compare("raw_dim",row,predict(raw),predict(calibrated))
            default.cal.base=base
            default.rejection=False
            smoother=TemporalFilter(75)
            for j,view in enumerate([im,variant(im,"roll"),image]):
                f=default.process(view,j*40)
                if f.detected and not f.quality.get("both_closed"):
                    _,scores=smoother.update(j*40,f.raw_landmarks,f.action_scores)
                else:
                    smoother.reset()
                    scores={}
            record(log,"D_light_pose",row,predict(f))
            if scores:
                f.action_scores=scores
            record(log,"E_smoothing",row,predict(f))
            if scores:
                reject(f,f.quality["pose"],scores)
            record(log,"F_reject",row,predict(f))
            default.rejection=True
            if index%25==0:
                print("processed",index,flush=True)
    result={k:summarize(v) for k,v in groups.items()}
    result["meta"]={"registered":len(references),"planned":30,"closed":dict(Counter(controls)),
                    "simulation":["original","roll","dim"],"dt_ms":40}
    save(out,result,"ablation")
    paired_report={}
    with (out/"calibration_pairs.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["condition","person","file","target","before","after","registered"])
        for name,group in pairs.items():
            for entry in group:
                w.writerow([name,*entry])
            right=[(truth==before,truth==after) for _,_,truth,before,after,_ in group]
            paired_report[name]=dict(n=len(right),before=sum(a for a,b in right),
                after=sum(b for a,b in right),fixed=sum(not a and b for a,b in right),
                regressed=sum(a and not b for a,b in right),
                recalibrated=sum(r[-1] for r in group))
    print(paired_report)
    (out/"calibration.json").write_text(json.dumps(paired_report,indent=2),encoding="utf8")


def save(out,result,stem):
    (out/(stem+".json")).write_text(json.dumps(result,indent=2,ensure_ascii=False),encoding="utf8")
    with (out/(stem+".csv")).open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["场景","正确","总样本","总体准确率","覆盖率","有效结果准确率","拒识","漏检"])
        for k,v in result.items():
            if k=="meta":
                continue
            writer.writerow([k,v["correct"],v["n"],*(f'{v[m]:.2%}' if v[m] is not None else "—"
                              for m in ("accuracy","coverage","accepted_accuracy")),v["rejected"],v["missed"]])
    print((out/(stem+".csv")).read_text(encoding="utf-8-sig"),result.get('meta'))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"samples")
    p.add_argument("--output",type=Path,default=ROOT/"runs"/"experiments")
    p.add_argument("--download",action="store_true")
    args=p.parse_args()
    cv2.setNumThreads(4)
    experiment(args.data,args.output,args.download)
