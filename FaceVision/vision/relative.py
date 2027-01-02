"""有纹理遮嘴时的轮廓复核和单人参考差分。参考图仅在当前校准会话内存中。"""
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import cv2
import numpy as np
from .robust import gradient
from .signals import ACTIONS

MODEL=Path(__file__).resolve().parents[1]/"models/relative.npz"
STATIC={"face":"fine coarse cheeks jaw bridge chin","upper":"bridge bridge_wide bridge_small"}
RELATIVE={"rest":"flow upperflow diffup absup pixup difflow abslow diffjaw absjaw",
          "delta":"maskedhog","motion":"rawflow maskedflow rawhog maskedhog"}
NEUTRAL,SMILE,FROWN,SURPRISE,OPEN,WINK,POUT=range(7)


@lru_cache(1)
def weights():
    with np.load(MODEL,allow_pickle=False) as d:
        return dict(d)


@lru_cache(3)
def window(a,b):
    yy,xx=np.ogrid[:208,:160]
    return np.clip((((xx-80)/a)**2+((yy-131)/b)**2-1)*4,0,1).astype("f")


def contrast(im,sigma=5):
    f=im.astype("f")
    z=f-cv2.GaussianBlur(f,(0,0),sigma)
    return z/np.sqrt(25+cv2.GaussianBlur(z*z,(0,0),sigma+1))


def render(z,w):
    return np.uint8(np.clip(128+z*w*42,0,255))


def contour(im):
    z=contrast(im)
    pic=render(z,window(52,36))
    return dict(fine=gradient(pic,8),coarse=gradient(pic,16),
                cheeks=gradient(pic[64:184,8:152],6),jaw=gradient(pic[72:192,8:152],12),
                chin=gradient(pic[96:],8),bridge=gradient(pic[32:144,8:152],8),
                bridge_wide=gradient(render(z,window(61,43))[32:144,8:152],8),
                bridge_small=gradient(render(z,window(46,29))[32:144,8:152],8))


def pool(z,size):
    return cv2.resize((z+cv2.flip(z,1))/2,size,interpolation=cv2.INTER_AREA)


def field(anchor,current):
    # 估计参考图到当前帧的位移场，横向以离开中线为正，保留纵向符号。
    flow=cv2.calcOpticalFlowFarneback(anchor,current,None,.5,3,21,4,7,1.5,0)
    dx,dy=flow[:,:,0],flow[:,:,1]
    dx=dx*np.sign(np.arange(160,dtype="f")-80)
    return [dx,dy,abs(dx),abs(dy)]


# 三个光流场互不依赖。工作线程只读图像，同一帧的所有任务均在返回前完成。
_FLOW_POOL=ThreadPoolExecutor(max_workers=3,thread_name_prefix="face-flow")


def differences(im,anchor):
    flow=_FLOW_POOL.submit(field,anchor,im)
    x,y=contrast(im),contrast(anchor)
    pairs={name:(render(x,w),render(y,w)) for name,w in (("raw",1.),("masked",window(52,36)))}
    futures={name:_FLOW_POOL.submit(field,b,a) for name,(a,b) in pairs.items()}
    d={}
    for name,sl in (("up",slice(8,88)),("low",slice(88,200)),("jaw",slice(144,208))):
        diff=gradient(im[sl],8)-gradient(anchor[sl],8)
        d["diff"+name]=diff
        d["abs"+name]=abs(diff)
    def normalized(x):
        f=x.astype("f")
        delta=f-cv2.GaussianBlur(f,(0,0),4)
        return delta/np.sqrt(16+cv2.GaussianBlur(delta*delta,(0,0),5))
    diff=(normalized(im)-normalized(anchor))[8:88]
    d["pixup"]=np.hstack([pool(z,(20,24)).ravel() for z in (diff,abs(diff))])
    d["flow"]=np.stack([pool(z,(20,24)) for z in flow.result()])
    d["upperflow"]=d["flow"][:,:10].ravel()
    d["flow"]=d["flow"].ravel()
    for name,(a,b) in pairs.items():
        d[name+"hog"]=gradient(a,8)-gradient(b,8)
        d[name+"flow"]=np.hstack([pool(z,(16,20)).ravel() for z in futures[name].result()])
    return d


def score(name,features):
    params=weights()
    v=params[name+"_bias"].copy()
    for k in (STATIC.get(name) or RELATIVE[name]).split():
        key=name+"_"+k
        v+=np.einsum("i,ij->j",features[k],params[key])
    return v


def static_vote(s,img,q):
    # 嘟嘴与中性两个候选都在前两名才复查，鼻梁与下颌线索分开使用。
    first,second=s.argsort()[-2:][::-1]
    if {first,second}!={NEUTRAL,POUT}:
        return s
    d=contour(img)
    expert=score("face" if first==NEUTRAL else "upper",d)
    gap=np.ptp(np.sort(expert)[-2:])
    if expert.argmax()!=second or gap<.10:
        return s
    if first==POUT and q["adjusted"]["pucker"]>.3:
        return s
    out=s.copy()
    out[first],out[second]=s[second],s[first]
    q["contour_review"]={"from":ACTIONS[first],"to":ACTIONS[second],"margin":float(gap)}
    return out


def patch_similarity(anchor,img):
    # 局部允许四像素平移，避免头部刚性移动被误解为面部运动。
    scores=[]
    for y,x,w,h in [(18,32,39,27),(44,32,39,26),(72,24,36,18),
                    (94,10,20,22),(127,9,17,23),(148,13,22,16)]:
        for u in (x,160-x-w):
            patch=anchor[y:y+h,u:u+w]
            search=img[y-4:y+h+4,u-4:u+w+4]
            if patch.std()>=3:
                scores.append(cv2.minMaxLoc(cv2.matchTemplate(search,patch,cv2.TM_CCOEFF_NORMED))[1])
    return float(np.mean(scores)) if len(scores)>=6 else 0.


def relative_vote(s,img,anchor,q):
    if anchor is None or anchor.shape!=img.shape:
        return static_vote(s,img,q)
    # 明显失配、噪声或换人时不使用上一张参考图强制解释运动。
    eye=img[10:86,12:148]
    ref=anchor[10:86,12:148]
    similarity=float(cv2.matchTemplate(eye,ref,cv2.TM_CCOEFF_NORMED)[0,0])
    if min(eye.std(),ref.std())<6 or similarity<.35 or not np.isfinite(similarity):
        return static_vote(s,img,q)
    d=differences(img,anchor)
    rest=float(score("rest",d)[0])
    action=.6*score("delta",d)+.4*score("motion",d)
    winner=s.argmax()
    out=s+action
    if winner in (OPEN,WINK,FROWN):
        out[winner]+=.25
    # 静息和动作分开建模，弱差异连续过渡，避免由单一像素变化直接决定标签。
    out[NEUTRAL]=2*rest-.35+.35*s[NEUTRAL]
    local=patch_similarity(anchor,img)
    # 动作分支不含静息类。两种静息证据相合时，应保护原来的中性判断。
    preserve=(winner==NEUTRAL and (s[NEUTRAL]>.90 or
              (rest>.25 and similarity>.97) or
              (rest>.35 and similarity>.95 and local>.94 and s[NEUTRAL]>.55)))
    still=local>.95 and similarity>.98 and rest>.35
    if preserve or still:
        out[NEUTRAL]=max(out[NEUTRAL],max(out[1:])+.16)
    elif out.argmax()==POUT and out[POUT]-out[SURPRISE]<.55:
        # 可见下颌两侧同步下移，同时有睁眼证据时，减少对收唇的依赖。
        dy=d["flow"].reshape(4,24,20)[1]
        lower=float(np.median(dy[17:22,2:6])+np.median(dy[18:23,4:8]))
        c=q["adjusted"]
        if lower>3. and c["ear_max"]>.32 and c["brow_inner"]<.55:
            out[SURPRISE]+=.60
    # 单侧眼裂闭合从可见眼部直接观察，差分不应将明确眨眼变成拒判。
    if winner==WINK and q["adjusted"]["eye_ratio"]<.65 and s[WINK]>.6:
        return s
    # 静息类与动作类分别训练。差分单独支持嘟嘴时，要回查不依赖参考的判定。
    if winner==NEUTRAL and (out.argmax()==POUT or np.ptp(np.sort(out)[-2:])<.05):
        plain=static_vote(s,img,q)
        if plain.argmax()==NEUTRAL and (s[NEUTRAL]>.55 or similarity>.95 or local>.94):
            return plain
    if winner in (SMILE,POUT) and out.argmax()==NEUTRAL and rest<.55 and not still:
        return s
    out=.75*out
    q["relative_review"]=dict(similarity=round(similarity,4),local=round(local,4),rest=round(rest,4),
                              before=ACTIONS[winner],after=ACTIONS[out.argmax()])
    return out
