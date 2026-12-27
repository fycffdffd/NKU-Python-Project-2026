"""局部曝光、头姿估计、个人基线与分类解释。"""
from dataclasses import replace
import cv2
import numpy as np
from .signals import signals, ACTIONS
from .fusion import classify
from .review import describe,margins,refine

# 训练组 18 张正脸的 3D 锚点中位数，外眼角间距约 100，左右对称化。
IDS = [1,6,168,33,263,133,362,234,454,10,127,356,98,327]
REFERENCE = np.array([[0,0,0],[0,-40,21],[0,-49,26],[-50,-46,51],[50,-46,51],
                      [-19,-43,45],[19,-43,45],[-76,-24,111],[76,-24,111],
                      [0,-103,34],[-76,-41,108],[76,-41,108],[-19,6,27],[19,6,27]],float)


def exposure(bgr):
    """用亮度分位数抑制暗背景干扰，保留原图供渲染和质量检查。"""
    thumb = cv2.resize(bgr, (96,72), interpolation=cv2.INTER_AREA)
    lo, hi = np.percentile(cv2.cvtColor(thumb,cv2.COLOR_BGR2GRAY), [1,99])
    if hi >= 118 and lo <= 76:
        return bgr,1.
    # 稳健黑白点拉伸。统一三通道映射，避免将暗背景误认为暗脸。
    black=max(0.,lo-3)
    gain=min(3.,210/max(40.,hi-black))
    lut=np.clip((np.arange(256)-black)*gain,0,255).round().astype("uint8")
    corrected=cv2.LUT(bgr,lut)
    if hi-lo<50:
        ycc=cv2.cvtColor(corrected,cv2.COLOR_BGR2YCrCb)
        y=ycc[:,:,0]
        local=cv2.createCLAHE(clipLimit=1.8,tileGridSize=(8,8)).apply(y)
        ycc[:,:,0]=cv2.addWeighted(y,.75,local,.25,0)
        corrected=cv2.cvtColor(ycc,cv2.COLOR_YCrCb2BGR)
    return corrected,float(gain)


def pose(r, correct=True,template=None):
    """以人脸中心构造虚拟相机，避免近景和多人偏离画面中心时的系统偏差。"""
    shape=REFERENCE if template is None else template
    size=np.array([r.width,r.height,r.width])
    xyz=r.raw_landmarks*size
    pts=xyz[IDS,:2].copy()
    cen=(pts[7]+pts[8])/2
    span=max(1.,float(np.linalg.norm(pts[3]-pts[4])))
    f=max(r.width,r.height,span*6.)
    K=np.array([[f,0,cen[0]],[0,f,cen[1]],[0,0,1]])
    try:
        guess=np.array([*(pts[0]-cen)*100/span,f*100/span],float).reshape(3,1)
        ok,rv,tv=cv2.solvePnP(shape,pts,K,None,np.zeros((3,1)),guess,True,
                             flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok or tv[2,0]<=0:
            return None,r
        rot=cv2.Rodrigues(rv)[0]
        pitch,yaw,roll=cv2.RQDecomp3x3(rot)[0]
        proj=cv2.projectPoints(shape,rv,tv,K,None)[0][:,0]
        err=float(np.sqrt(np.mean(np.sum((proj-pts)**2,axis=1)))/span)
        if not np.isfinite([pitch,yaw,roll,err]).all() or err>.24:
            return None,r
    except cv2.error:
        return None,r
    info=dict(yaw=round(yaw,2),pitch=round(pitch,2),roll=round(roll,2),
              error=round(err,4),corrected=False)
    if not correct or max(abs(yaw),abs(pitch))<7 or max(abs(yaw),abs(pitch))>47:
        return info,r
    # 弱透视下逆旋转，再与原始二维几何混合，减小深度噪声影响。
    local=(xyz-xyz[1])@rot
    weight=min(.85,(max(abs(yaw),abs(pitch))-7)/18)
    xy=xyz-xyz[1]
    # 撤销平面内旋转再混合，防止两个坐标系之间的缩放偏差。
    a=np.radians(roll)
    xy[:,:2]=xy[:,:2]@np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
    frontal=(xy*(1-weight)+local*weight+xyz[1])/size
    info["corrected"]=True
    return info,replace(r,raw_landmarks=frontal)


# 训练组自然表情的典型值。只校正部分稳定的个体差异，保留原始测量。
REST=dict(ear_min=.30,ear_max=.31,blink_diff=.03,brow=.23,brow_down=.08,
          brow_inner=.02,brow_outer=.04,eye_wide=.01,width=.57,smile=.01,
          gap=.003,jaw=.01,pucker=.01,inner_gap=.34)


def personalize(c,base):
    if not base:
        return c.copy()
    out=c.copy()
    for k,normal in REST.items():
        shift=np.clip(base[k]-normal,-.15,.15)
        out[k]=max(0.,float(c[k]-.42*shift))
    out["aspect"]=out["gap"]/max(.01,out["width"])
    return out


class Calibration:
    """单人会话，连续有效 3 秒。仅驻留内存，换人应重新校准。"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.active=False
        self.base=None
        self.anchor=None
        self.samples=[]
        self.start=self.last=None
        self.progress=0.

    def begin(self):
        self.reset()
        self.active=True

    def update(self,t,c,valid):
        if not self.active:
            return
        if not valid or (self.last is not None and t-self.last>400):
            self.samples.clear()
            self.start=None
            self.progress=0.
        if not valid:
            return
        self.last=t
        if self.start is None:
            self.start=t
        self.samples.append([c[k] for k in REST])
        self.progress=min(1.,(t-self.start)/3000,len(self.samples)/15)
        if self.progress>=1:
            self.base=dict(zip(REST,map(float,np.median(self.samples,axis=0))))
            self.active=False
            self.samples.clear()


def intensities(c):
    """各动作独立强度，允许同时激活。量纲为 0 到 1。"""
    def unit(x):
        return min(1.,max(0.,float(x)))
    smile=unit((c["smile"]-.04)/.86)
    frown=unit(.76*(c["brow_down"]-.1)/.48+.24*unit((.228-c["brow"])/.05))
    opening=unit(.67*c["gap"]/.45+.33*c["jaw"]/.78)
    wink=unit(.65*unit((.90-c["eye_ratio"])/.55)+.35*unit(c["blink_diff"]/.42))
    if c["ear_max"]<.1 or c["eye_ratio"]>.83:
        wink=0.
    pout=unit(.72*c["pucker"]+.28*unit((.56-c["width"])/.14))
    brow=max(c["brow_inner"],c["brow_outer"])
    surprise=unit(.45*unit(brow/.65)+.25*unit(c["eye_wide"]/.18)+.30*unit(c["gap"]/.24))
    if c["gap"]<.065 or brow<.10:
        surprise*=.45
    values=[smile,frown,surprise,opening,wink,pout]
    return dict(zip(ACTIONS,[1-max(values)]+values))


def infer(head,bgr,r,c,base):
    original=signals(r)
    r.features.update({"raw_"+k:v for k,v in original.items()})
    # 先做不带个人信息的推理，再用同一帧的静息差值修正模棱两可的输出。
    emb=head.encoder.extract(bgr,r)
    x=np.r_[emb,np.array(list(c.values()),np.float32)]
    initial=classify(head.p,x,c,r.quality)
    local=margins(head.review,describe(bgr,r))
    result=refine(initial,c,local,base,r.quality)
    return result,x,personalize(c,base)


def attribution(p,x,key):
    """依次将四组输入替换为训练均值，计算该类平均网络 logit 改变量。"""
    z=np.clip((x-p["mu"])/p["std"],-4,4)
    h=np.einsum('i,mij->mj',z,p["w1"])+p["b1"][:,0]
    w=p["w2"][:,:,ACTIONS.index(key)]
    delta={}
    for name,i,j in (("appearance",0,512),("network",512,519),
                     ("blendshapes",519,571),("geometry",571,595)):
        minus=h-np.einsum('i,mij->mj',z[i:j],p["w1"][:,i:j])
        effect=((np.maximum(h,0)-np.maximum(minus,0))*w).sum(1).mean()
        delta[name]=round(float(effect),3)
    return delta


def reject(r,angles,scores,enabled=True):
    q=r.quality
    top=sorted(scores.values(),reverse=True)
    q["confidence"],q["margin"]=top[0],top[0]-top[1]
    reasons=[]
    if q.get("both_closed"):
        reasons.append("closed")
    if enabled:
        if not angles or abs(angles["yaw"])>44 or abs(angles["pitch"])>40 or abs(angles["roll"])>45:
            reasons.append("pose")
        if q.get("span",0)<34 and not q.get("small_review",{}).get("used"):
            reasons.append("small")
        if q.get("face_luma",120)<24 or q.get("face_luma",120)>240:
            reasons.append("light")
        if q.get("sharpness",100)<5 and q.get("normalized_sharpness",0)<10:
            reasons.append("blur")
        if q.get("occlusion_risk") and not q.get("partial"):
            reasons.append("occlusion")
        if top[0]<.33 or top[0]-top[1]<.045:
            reasons.append("confidence")
    q["rejection"]=reasons
    return reasons


def obstruction(gray,r):
    from .visibility import hidden
    return bool(hidden(gray,r))
