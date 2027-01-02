"""在同一批遮挡图上切换复核，交替先后顺序。准备图像和文件读取不计时。"""
import sys
import json
from time import perf_counter
from pathlib import Path
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from vision.adaptive import exposure,pose,signals
from extract import ROOT,rows,load,ensure
from vision import SceneVision
from vision.robust import align_face
from vision.signals import ACTIONS
from stress import variants


def benchmark(data):
    batches={k:[] for k in ("cloth","lens")}
    cv2.setNumThreads(4)
    with SceneVision(video=False,explain=False) as model:
        refs={}
        for row in rows("test"):
            if row["label"]=="neutral":
                img=load(ensure(data,row,False))
                r=model._locate(exposure(img)[0],0)[0]
                refs[row["person"]]=(align_face(img,r)[0],signals(pose(r)[1]))
        for i,row in enumerate(rows("test")):
            if row["label"] not in ACTIONS:
                continue
            img=load(ensure(data,row,False))
            r=model.process(img,0)
            for name,frame in variants(img,r,8100+i):
                if name in batches:
                    batches[name].append((frame,refs[row["person"]]))
            if len(batches["cloth"])>=45:
                break
        results={}
        for name,frames in batches.items():
            timing={"V11":[],"reference":[]}
            for i,(frame,anchor) in enumerate(frames):
                methods=[("V11",None),("reference",anchor)]
                for version,ref in methods[::1 if i%2 else -1]:
                    model.cal.anchor,model.cal.base=ref if ref is not None else (None,None)
                    start=perf_counter()
                    model.process(frame,0)
                    delta=(perf_counter()-start)*1000
                    if i>=5:
                        timing[version].append(delta)
            results[name]={version:dict(n=len(v),median_ms=round(float(np.median(v)),2),
                                        p95_ms=round(float(np.percentile(v,95)),2))
                           for version,v in timing.items()}
    return results


if __name__=="__main__":
    report=benchmark(Path(sys.argv[1]))
    print(report)
    (ROOT/"results/texture_timing.json").write_text(json.dumps(report,indent=2),encoding="utf8")
