"""生成离线训练特征。默认不联网。"""
from concurrent.futures import ThreadPoolExecutor
import argparse,csv,hashlib,io,urllib.request
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from vision import FaceVision
from vision.fusion import Encoder
from vision.signals import signals

ROOT = Path(__file__).resolve().parent


def rows(split):
    with (ROOT/"examples/samples.csv").open(encoding="utf8") as f:
        return [r for r in csv.DictReader(f) if r["split"]==split]


def ensure(folder,r,download):
    f=folder/r["file"]
    if not f.resolve().is_relative_to(folder.resolve()):
        raise ValueError("样本路径越界")
    if f.exists() and hashlib.sha256(f.read_bytes()).hexdigest()==r["sha256"]:
        return f
    if download:
        for _ in range(3):
            try:
                with urllib.request.urlopen(r["url"], timeout=20) as resp:
                    data=resp.read()
                if hashlib.sha256(data).hexdigest()==r["sha256"]:
                    f.parent.mkdir(exist_ok=True,parents=True)
                    f.write_bytes(data)
                    return f
            except OSError:
                pass
    raise OSError(f"{f} 缺失或校验失败，检查网络后重试 --download")


def load(f):
    with Image.open(io.BytesIO(f.read_bytes())) as im:
        return cv2.cvtColor(np.array(im.convert("RGB")),cv2.COLOR_RGB2BGR)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--data",type=Path,default=ROOT/"samples")
    p.add_argument("--download",action="store_true")
    p.add_argument("--out",type=Path,default=ROOT/"features.npz")
    p.add_argument("--cv",action="store_true",help="仅生成分组交叉验证池，不能用于发布权重")
    args=p.parse_args()
    samples=rows("train")+(rows("test") if args.cv else [])
    with ThreadPoolExecutor(5) as pool:
        files=list(pool.map(lambda r:ensure(args.data,r,args.download),samples))
    x,y,names,people=[],[],[],[]
    cv2.setNumThreads(4)
    encoder=Encoder()
    with FaceVision(video=False,fusion=False) as m:
        for row,f in zip(samples,files):
            im=load(f)
            imgs=[im]
            if row["file"].startswith(("impa/","yale/","wiki/")):
                imgs.extend([cv2.flip(im,1),cv2.convertScaleAbs(im,alpha=.72,beta=18)])
            for index,img in enumerate(imgs):
                r=m.process(img,0)
                if not r.detected:
                    if not index:
                        break
                    continue
                v=signals(r)
                x.append(np.r_[encoder.extract(img,r),np.array(list(v.values()),np.float32)])
                y.append(row["label"])
                names.append(row["file"])
                people.append(row["person"])
    np.savez_compressed(args.out,x=x,y=y,files=names,people=people,keys=list(v),cv=args.cv)
    print(len(set(names)),len(names),encoder.backend)


if __name__=="__main__":
    main()

