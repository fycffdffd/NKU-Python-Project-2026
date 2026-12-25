"""局部可用性检查及可见区域的保守动作判定。"""
from functools import lru_cache
from pathlib import Path
import numpy as np
import cv2
from .signals import ACTIONS

REGIONS={"right_eye":[33,133,159,145],"left_eye":[362,263,386,374],
         "mouth":[61,291,13,14,0,17]}


def textured_cover(patch):
    """细碎纹理较多、低频轮廓很少。缩小后仍有明显眼口边缘时不判遮挡。"""
    if min(patch.shape)<7:
        return False
    f=patch.astype(np.float32)
    contrast=float(f.std())
    if not 3.<=contrast<15.:
        return False
    smooth=cv2.GaussianBlur(f,(5,5),1.25)
    if (smooth-f).std()<.48*contrast:
        return False
    # 小块中的暗色眼睑也可能有强高通响应。连续边缘的二阶差分
    # 相对较小，散布在两个方向上的颗粒才作为纹理证据。
    if cv2.Laplacian(f,cv2.CV_32F)[1:-1,1:-1].std()<1.6*contrast:
        return False
    coarse=cv2.resize(smooth,(6,4),interpolation=cv2.INTER_AREA)
    return bool(coarse.std()<7.5 and np.ptp(coarse)<27)


def hidden(gray,r,strict=True,texture=True):
    points=r.raw_landmarks[:,:2]*(r.width,r.height)
    masked=[]
    for k,ids in REGIONS.items():
        pts=points[ids]
        x,y=np.rint(pts.mean(0)).astype(int)
        w=max(3,int(.41*np.ptp(pts[:,0])))
        h=max(2,int(w*.5))
        if x-w<0 or y-h<0 or x+w>=r.width or y+h>=r.height:
            masked.append(k)
            continue
        patch=gray[y-h:y+h+1,x-w:x+w+1]
        # 检查低纹理块和占比极大的单色块，容忍边缘处少量漏出的皮肤。
        flat=float(patch.std())<3.
        dominated=np.bincount(patch.ravel(),minlength=256).max()/patch.size>.76
        if strict and not (flat or dominated):
            # 在口型大幅变化、定位略偏时也检查中心附近的小块。
            a,b=max(2,w//2),max(2,h//2)
            for dy in (-b,0,b):
                patch2=gray[max(0,y+dy-b):y+dy+b+1,max(0,x-a):x+a+1]
                if patch2.size>=35 and np.ptp(patch2)==0 and 5<int(patch2[0,0])<250:
                    flat=True
                    break
        if flat or dominated:
            masked.append(k)
        elif strict and texture:
            a=int(.36*np.ptp(pts[:,0]))
            b=int(a*.55)
            if textured_cover(gray[y-b:y+b+1,x-a:x+a+1]):
                r.quality.setdefault("textured_regions",[]).append(k)
                masked.append(k)
    return masked


@lru_cache(maxsize=1)
def model():
    with np.load(Path(__file__).resolve().parents[1]/"models/visible.npz",allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def visible_only(masked,lv,c):
    eye=any(k.endswith("_eye") for k in masked)
    safe=dict.fromkeys(ACTIONS,0.)
    if eye and "mouth" in masked:
        return None,safe
    region="lower" if eye else "upper"
    weights=model()
    def get(name):
        return weights[region+"_"+name]
    x=np.array([c[k] for k in get("keys")])
    z=get("W")@np.clip((x-get("mean"))/get("scale"),-4.,4.)+get("b")
    probs=np.exp(z-z.max())
    probs/=probs.sum()
    scores=safe.copy()
    for k,v in zip(get("classes")[1:],probs[1:]):
        safe[str(k)]=lv[k]
        scores[str(k)]=float(v)
    # 0 类包含其他动作，证据不足时保留拒判。
    if max(scores.values())<.68:
        return None,safe
    return {k:v/sum(scores.values()) for k,v in scores.items()},safe
