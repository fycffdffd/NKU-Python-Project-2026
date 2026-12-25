"""复核随机化压力测试。使用与固定回归相同的原始照片，不写入正式结果。"""
import sys
from pathlib import Path
import numpy as np
import cv2
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from extract import load,rows
from vision import SceneVision
from vision.reference import predict,ACTIONS


def noisy(img,r,index):
    p=r.raw_landmarks[:,:2]*(r.width,r.height)
    span=np.linalg.norm(p[33]-p[263])
    h,w=img.shape[:2]
    rnd=np.random.default_rng(59083+index)
    size=tuple(np.maximum(20,np.rint(np.array([w,h])*min(1.,rnd.uniform(37,56)/span))).astype(int))
    small=cv2.resize(img,size,interpolation=cv2.INTER_AREA)
    small=cv2.imdecode(cv2.imencode(".jpg",small,[cv2.IMWRITE_JPEG_QUALITY,42])[1],1)
    yield "soft",cv2.resize(small,(w,h),interpolation=cv2.INTER_LINEAR)
    for label,center,color,axes in [('lip',p[1]+[0,.37*span],147.,(.50,.34)),('eye',p[[33,133]].mean(0),57.,(.255,.19))]:
        center=center+rnd.uniform(-.022,.022,2)*span
        axes=np.array(axes)*rnd.uniform(.90,1.12)
        alpha=np.zeros((h,w),np.uint8)
        cv2.ellipse(alpha,tuple(np.rint(center).astype(int)),tuple(np.rint(np.array(axes)*span).astype(int)),rnd.uniform(-25,25),0,360,255,-1)
        a=cv2.GaussianBlur(alpha,(5,5),.85)[...,None]/255.
        y,x=np.ogrid[:h,:w]
        tex=rnd.uniform(1,9)*np.cos((x-y*.65)*44/span)+rnd.normal(0,rnd.uniform(4,10),(h,w))
        src=tex[...,None]+color+np.array([17.,-4.,-7.])
        yield label,np.uint8(np.rint(np.clip(src*a+img*(1-a),0,255)))


if __name__=="__main__":
    cv2.setNumThreads(3)
    data=Path(sys.argv[1])
    with SceneVision(video=False,explain=False) as m:
        scores={}
        for i,row in enumerate(rows("test")):
            if row['label'] not in ACTIONS:continue
            im=load(data/row['file'])
            base=m._locate(im,0)[0]
            for k,img in noisy(im,base,i):
                r=m.process(img,0)
                scores.setdefault(k,[]).append([row['label'],predict(r),r.quality.get('hidden_regions')])
        for k,v in scores.items():
            print(k,len(v),sum(a==b for a,b,_ in v),sum(bool(c) for a,b,c in v))
