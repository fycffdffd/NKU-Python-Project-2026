"""独立的中性负对照。取同一人的两段 CK+ 序列的首帧，第二张合成遮嘴。"""
from pathlib import Path
import sys,csv,hashlib
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from extract import ROOT,load
from vision import SceneVision
from vision.reference import predict
from perturbations import noisy
import cv2


def check(folder,name,digest):
    path=folder/name
    if path.resolve().parent!=folder.resolve():
        raise ValueError(name)
    b=path.read_bytes()
    if hashlib.sha1(b"blob %d\0"%len(b)+b).hexdigest()!=digest:
        raise ValueError(name)
    return load(path)


def run(folder,new=False,final=False):
    cv2.setNumThreads(3)
    with (ROOT/("examples/ck_rest_final.csv" if final else "examples/ck_rest_new.csv" if new else "examples/ck_rest_protocol.csv")).open() as f:
        rows=list(csv.DictReader(f))
    results=[]
    with SceneVision(video=False,explain=False) as m:
        for i,r in enumerate(rows):
            base=check(folder,r["reference"],r["ref_blob"])
            im=check(folder,r["query"],r["blob"])
            m.cal.reset()
            raw=m._locate(im,0)[0]
            if not raw.detected:
                results.append([r["person"],"no_face","no_face",0,0])
                continue
            image=next(img for k,img in noisy(im,raw,i,143021) if k=="lip")
            before=predict(m.process(image,0))
            try:
                m.set_reference(base)
            except ValueError:
                pass
            after=m.process(image,0)
            results.append([r["person"],before,predict(after),int(m.cal.base is not None),
                            int("relative_review" in after.quality)])
    with (ROOT/("results/rest_final.csv" if final else "results/rest_new.csv" if new else "results/rest_pairs.csv")).open("w",newline="") as f:
        w=csv.writer(f)
        w.writerow(["person","before","after","enrolled","used"])
        w.writerows(results)
    print(len(results),sum(r[1]=="neutral" for r in results),sum(r[2]=="neutral" for r in results),
          sum(r[3] for r in results),sum(r[4] for r in results))


if __name__=="__main__":
    run(Path(sys.argv[1]),"--new" in sys.argv,"--final" in sys.argv)
