"""二阶段口型复核和个人静息基线的相对动作证据。"""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from .signals import ACTIONS

MODEL = Path(__file__).resolve().parents[1]/"models"/"mouth.npz"
PAIRS = (("wide",80,"surprise","open",.30),("inner",64,"neutral","pout",.10),
         ("outer",80,"neutral","pout",.10))


@lru_cache(2)
def descriptor(side):
    return cv2.HOGDescriptor((side,side),(16,16),(8,8),(8,8),9)


def describe(bgr, frame):
    """以眼距为尺度，大小两个方窗保留口部纹理与下颌周围梯度。"""
    pts = frame.raw_landmarks[:,:2]*(frame.width,frame.height)
    axis = pts[263]-pts[33]
    u,v = axis/max(1.,float(axis@axis))*96.
    rot = np.array([[u,v],[-v,u]])
    mat = np.column_stack((rot,[80,56]-rot@((pts[33]+pts[263])*.5)))
    crop = cv2.warpAffine(cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY),mat,(160,208),
                          borderMode=cv2.BORDER_REFLECT)
    center = tuple(((pts[[0,17]]@rot.T+mat[:,2]).mean(0)).tolist())
    result = {}
    for size in (64,80):
        patch = cv2.getRectSubPix(crop,(size,size),center)
        hog = descriptor(size)
        result[size] = (hog.compute(patch)+hog.compute(cv2.flip(patch,1))).ravel()*.5
    return result


def fit(features, labels):
    """带 L2 正则的二分类，按对偶形式求解，运行时只保存线性参数。"""
    labels = np.asarray(labels)
    factors = {}
    for name,size,left,right,reg in PAIRS:
        take = np.isin(labels,[left,right])
        x = np.asarray(features[size][take],dtype=np.float64)
        target = 2.*(labels[take]==right)-1.
        if len(np.unique(target))!=2:
            raise ValueError("复核模型缺少训练类别")
        mu = x.mean(0)
        std = x.std(0).clip(.01,None)
        z = np.clip((x-mu)/std,-4,4)
        mat = z@z.T + reg*z.shape[1]*np.eye(len(z))
        w = z.T@np.linalg.solve(mat,target-target.mean())
        factors[name] = np.vstack((mu,std,w,np.full(len(mu),target.mean())))
    return factors


def load_weights(path=MODEL):
    with np.load(path,allow_pickle=False) as f:
        return {name:f[name] for name,*_ in PAIRS}


def margins(weights,features):
    out = {}
    for name,size,*_ in PAIRS:
        mu,std,w,b = weights[name]
        out[name] = float(np.clip((features[size]-mu)/std,-4,4)@w+b[0])
    return out


def redistribute(z,left,right,margin):
    """保留这一对类别的总分，避免改变无关类别的相对排序。"""
    total = np.logaddexp(z[left],z[right])
    z[left] = total-np.logaddexp(0.,margin)
    z[right] = total-np.logaddexp(0.,-margin)


def unit(value):
    return max(0.,min(1.,float(value)))


def relative(c,base):
    """相对个人静息值计算变化量。对明显动作保留分类器判断。"""
    e = {k:c[k]-base[k] for k in base if k in c}
    asym = unit(((-e["ear_min"]+e["ear_max"])/.15+e["blink_diff"]/.4)/2)
    squeeze = unit((-e["ear_min"]-e["ear_max"])/.18)
    frown = .55*unit(e["brow_down"]/.35)+.25*unit(-e["brow"]/.04)+.20*squeeze
    raised = unit(e["brow_inner"]/.6+e["brow_outer"]/.7)
    surprise = (.4*raised+.25*unit(e["ear_max"]/.1)+.35*unit(e["gap"]/.3))*unit(e["gap"]/.10)
    smile = .72*unit(e["smile"]/.65)+.28*unit(e["width"]/.14)
    pout = .58*unit(e["pucker"]/.5)+.42*unit(-e["width"]/.08)
    quiet = max(0.,.25-max(smile,frown,surprise,asym,pout))
    return np.array([quiet,smile*unit((smile-.4)/.2),frown,surprise,
                     surprise*unit((c["gap"]-.17)/.15),asym,pout])


def refine(scores,c,local,base,quality):
    if quality.get("both_closed"):
        return scores
    z = np.log(np.maximum(1e-14,[scores[k] for k in ACTIONS]))
    primary = int(np.argmax(z))
    if primary in (3,4):
        # 舌、牙齿与唇缘梯度补充开口幅度。圆形口型增加惊讶的相对权重。
        rounded = c["funnel"]*unit((.68-c["width"])*6)*(1-c["smile"])
        delta = (3*local["wide"]-14*rounded)*unit((.46-c["gap"])/.08)
        redistribute(z,3,4,z[4]-z[3]+delta)
    if primary in (0,6) and c["gap"]<.14 and c["smile"]<.3 and c["pucker"]<.50:
        support = .65*local["inner"]+.35*local["outer"]
        physical = c["pucker"]>.10 or (c["gap"]>.015 and c["press"]<.12)
        if support>.08 and z[6]-z[0]>-4 and physical:
            redistribute(z,0,6,8*support)
    if primary==0 and scores["neutral"]<.5:
        z[1] += unit(3*c["smile"]-.4)
    # 两眼差异与较大一侧的眼裂同时支持单眼动作时，抵消旧版对近似对称的惩罚。
    if .65<c["eye_ratio"]<.70 and .15<c["blink_diff"]<.20 and c["ear_max"]>.18:
        z[5] += 7.
    quality["mouth_review"] = local
    quality["before_calibration"] = ACTIONS[int(np.argmax(z))]
    if base:
        evidence = relative(c,base)
        if np.argmax(z)!=0:
            evidence[1:] = 0.
        offset = np.clip(8*evidence,0,4.5)
        z += offset
        quality["calibration_shift"] = dict(zip(ACTIONS,map(float,offset)))
    probs = np.exp(z-z.max())
    return dict(zip(ACTIONS,map(float,probs/probs.sum())))
