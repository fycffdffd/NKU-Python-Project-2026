"""测试同一人物的照明和眼镜条件。仅评估检出、覆盖率和跨条件稳定性。"""
import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
from extract import ROOT,ensure,load,rows
from vision import SceneVision
from vision.reference import ACTIONS,predict


def run(data,out,download):
    out.mkdir(exist_ok=True,parents=True)
    with (ROOT/"examples/conditions.csv").open(encoding="utf8") as f:
        samples=list(csv.DictReader(f))
    refs=[r for r in rows('test') if r["person"].startswith("Y") and r["label"]=="neutral"]
    with ThreadPoolExecutor(4) as pool:
        paths=list(pool.map(lambda r:ensure(data,r,download),samples+refs))
    observations={}
    paired=[]
    with SceneVision(video=False) as model:
        for row,path in zip(samples+refs,paths):
            r=model.process(load(path),0)
            observations[row['file']]=predict(r)
        for r,path in zip(refs,paths[len(samples):]):
            model.cal.reset()
            try:
                model.set_reference(load(path))
            except ValueError:
                pass
            for query,im in zip(samples,paths):
                if query["person"]==r["person"] and not query["duplicate_of"]:
                    pred=predict(model.process(load(im),0))
                    paired.append((query["file"],query["condition"],observations[query["file"]],
                                   pred,int(model.cal.base is not None)))
    with (out/"rest_controls.csv").open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.writer(f)
        w.writerow(["file","condition","before","after","registered"])
        w.writerows(paired)
    summaries={}
    ref={r['person']:observations[r['file']] for r in refs}
    with (out/'conditions_rows.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.writer(f)
        w.writerow(["file","condition","output","normal_output","duplicate_of"])
        for r in samples:
            pred=observations[r['file']]
            original=ref[r['person']]
            w.writerow([r['file'],r['condition'],pred,original,r['duplicate_of']])
            v=summaries.setdefault(r["condition"],dict(n=0,detected=0,accepted=0,paired=0,same=0,duplicates=0))
            v['n']+=1
            v['detected']+=int(pred!='no_face')
            v['accepted']+=int(pred in ACTIONS)
            v['duplicates']+=int(bool(r["duplicate_of"]))
            if pred in ACTIONS and original in ACTIONS:
                v['paired']+=1
                v['same']+=int(pred==original)
    print(summaries)
    (out/'conditions.json').write_text(json.dumps(summaries,indent=2),encoding='utf8')


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data",type=Path,default=ROOT/"samples")
    p.add_argument("--output",type=Path,default=ROOT/"runs"/"conditions")
    p.add_argument("--download",action="store_true")
    args=p.parse_args()
    cv2.setNumThreads(4)
    run(args.data,args.output,args.download)
