"""纹理遮挡的独立复核。输入是当前帧对齐灰度图和特征，运行时不读取样本。"""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from .signals import ACTIONS

MODEL=Path(__file__).resolve().parents[1]/"models/occluded.npz"
RADIAL=("fer","cue","bs","ratio")
GROUPS={
    "combined":"big high fine base dog diff fer cue bs ratio outer3 var3 top3",
    "shape":"neck side big fine high base dog diff fer cue bs ratio",
    "broad":"big base dog high fer cue",
    "jaw":"neck side fine ldog contour dog jaw1 jaw3 jaw6 var3 outer3",
    "skin":"var3 var6 outer3 outer6 top3 top6 fine big dog high",
}
DETAIL="fine dog diff big"
PAIRS=((6,2),(0,2),(4,3))
NEUTRAL,SMILE,FROWN,SURPRISE,OPEN,WINK,POUT=range(7)


def pooled(z,step):
    h,w=z.shape
    return cv2.resize(z,(w//step,h//step),interpolation=cv2.INTER_AREA).ravel()


def symmetric(z):
    return .5*(z+cv2.flip(z,1))


def direction(z):
    dx=cv2.Sobel(z,cv2.CV_32F,1,0)
    dy=cv2.Sobel(z,cv2.CV_32F,0,1)
    mag,ang=cv2.cartToPolar(dx,dy)
    a=ang*4/np.pi
    # 两端的方向相邻。避免对每一层逐像素取模。
    fields=[]
    for i in range(8):
        phase=a-i+4
        # phase ∈ [-3, 12]，一次平移即可折回 [0, 8)。
        cv2.subtract(phase,8.,dst=phase,mask=cv2.compare(phase,8.,cv2.CMP_GE))
        cv2.add(phase,8.,dst=phase,mask=cv2.compare(phase,0.,cv2.CMP_LT))
        weight=cv2.max(1-cv2.absdiff(phase,4.),0.)
        fields.append(pooled(symmetric(weight*mag),10))
    return np.hstack(fields)


@lru_cache(1)
def uniform_codes():
    # 八邻域共 256 种取值，预先计算均匀模式编号。
    bits=np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1)
    flips=(bits!=np.roll(bits,1,axis=1)).sum(axis=1)
    return np.where(flips<=2,bits.sum(axis=1),9).astype(np.uint8)


def patterns(g,r):
    """多半径局部二值模式。合并非均匀模式，补充局部对比度和中心残差。"""
    h,w=g.shape
    b=cv2.copyMakeBorder(g,r,r,r,r,cv2.BORDER_REFLECT)
    offsets=((0,r),(r,r),(r,0),(r,-r),(0,-r),(-r,-r),(-r,0),(-r,r))
    nb=[b[r+i:r+h+i,r+j:r+w+j] for i,j in offsets]
    m=sum(nb)/8
    sd=np.sqrt(sum((k-m)**2 for k in nb)/8+1)
    index=np.zeros_like(g,dtype=np.uint8)
    for i,k in enumerate(nb):
        index|=cv2.bitwise_and(cv2.compare(k,g,cv2.CMP_GT),1<<i)
    code=cv2.LUT(index,uniform_codes())
    return [symmetric((code==i).astype("f")) for i in range(10)]+[symmetric(np.log(sd)),symmetric((g-m)/sd)]


def descriptors(img,base=None):
    from .robust import gradient
    g=img.astype("f")
    m=cv2.GaussianBlur(g,(0,0),5)
    v=cv2.GaussianBlur(g*g,(0,0),5)-m*m
    z=(g-m)/np.sqrt(np.maximum(0,v)+16)
    d=dict(big=gradient(img,16),fine=gradient(img[80:200,8:152],6),
           dog=pooled(symmetric(z),4),diff=direction(z))
    if base is None:
        return d
    sides=np.hstack([img[66:174,:42],img[66:174,-42:]])
    d.update(neck=gradient(img[144:208],8),side=gradient(sides,6),
             high=gradient(img[:96,8:152],8),ldog=pooled(symmetric(z[128:]),4),
             contour=direction(z[120:]),base=base["all"])
    d.update({k:base[k] for k in RADIAL})
    for radius in (1,3,6):
        code=patterns(g,radius)
        d["jaw"+str(radius)]=np.hstack([pooled(x[120:200,20:140],10) for x in code])
        if radius>1:
            d["outer"+str(radius)]=np.hstack([pooled(x[72:192],10) for x in code])
            d["top"+str(radius)]=np.hstack([pooled(x[8:88],10) for x in code])
            d["var"+str(radius)]=np.hstack([pooled(x[72:200],8) for x in code[-2:]])
    return d


@lru_cache(1)
def weights():
    with np.load(MODEL,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def opinions(img,base=None):
    return project(descriptors(img,base),base is not None,weights())


def project(features,face,params):
    prefix="face_" if face else "eye_"
    out=params[prefix+"bias"].copy()
    for name,x in features.items():
        key=prefix+name
        mu,sd=params[key+"_norm"]
        v=np.clip((x-mu)/sd,-4,4).astype("f")/np.float32(np.sqrt(mu.size))
        out+=np.einsum("i,ij->j",v,params[key+"_lin"])
        if name in RADIAL:
            dist=params[key+"_sq"]+v@v-2*np.einsum("ij,j->i",params[key+"_bank"],v)
            out+=np.einsum("i,ij->j",np.exp(-.5*np.maximum(0,dist)),params[key+"_rad"])
    return out.reshape(len(GROUPS),7) if face else out


def mouth_choice(s,views,c):
    first,second=np.argsort(s)[-2:][::-1]
    if first==WINK:
        return None
    joint,shape,broad,jaw,skin=views
    candidates=list(views.argmax(1))
    votes=np.bincount(candidates,minlength=7)
    alt=votes.argmax()
    wide,raised,opening=c["eye_wide"],c["brow_inner"],c["ear_max"]
    # 遮挡边缘会干扰唇距。用下颌纹理及眼睑、眉毛共同复核张口和惊讶。
    if first==OPEN and wide>.12 and raised<.6 and opening>.4 and s[SURPRISE]>.15 and jaw[OPEN]<.6:
        return SURPRISE,"wide_eyes"
    if first==SURPRISE and jaw[OPEN]>.4 and s[OPEN]>.15:
        if (skin[OPEN]>.4 and jaw[OPEN]>jaw[SURPRISE] and opening>.36) or raised>.7:
            return OPEN,"jaw"
    if first==POUT and jaw[OPEN]>.45 and s[OPEN]>.25 and max(joint[OPEN],shape[OPEN])>.3:
        return OPEN,"jaw"
    if first==NEUTRAL and jaw[OPEN]>0 and s[SURPRISE]>.1 and max(shape[SURPRISE],joint[SURPRISE])>.25:
        if (raised>.7 and c["brow_outer"]>.5) or (jaw[SURPRISE]>.4 and skin[SURPRISE]>.35):
            return SURPRISE,"brow"
    if candidates[:3].count(WINK)>=2 and c["eye_ratio"]<.7 and opening>.15:
        return WINK,"asymmetry"
    # 静态纹理容易把张嘴和中性改成惊讶，必须先通过上面的眉眼复核。
    if alt==SURPRISE and first in (OPEN,NEUTRAL):
        return None
    if alt in (first,WINK) or (first==OPEN and jaw[OPEN]>.5):
        return None
    # 收唇几乎不可见。两种候选都很接近时避免用微弱的下半脸差异翻转。
    if first==NEUTRAL and alt==POUT and s[first]-s[alt]<.1:
        return None
    if first==POUT and alt==NEUTRAL and shape[POUT]>.3:
        return None
    if votes[alt]>=3 and candidates[:3].count(alt)>=2:
        if second==alt or (s[first]-s[second]<.15 and s[alt]>.1):
            return int(alt),"consensus"
    return None


def review_texture(branch,s,extra,img,base,quality):
    if s.max()<.24:
        return s
    if branch=="fabric":
        if s.argmax()==WINK:
            return s
        choice=mouth_choice(s,opinions(img,base),quality["adjusted"])
    elif branch=="glare":
        first,second=np.argsort(s)[-2:][::-1]
        if (first,second) not in PAIRS or (first==NEUTRAL and extra.argmax()!=FROWN):
            return s
        diff=opinions(img)[PAIRS.index((first,second))]
        choice=(second,"detail") if diff>s[first]-s[second] else None
    else:
        return s
    if choice is None:
        return s
    target,reason=choice
    quality["texture_review"]={"from":ACTIONS[s.argmax()],"to":ACTIONS[target],"cue":reason}
    # 维持整体分数质量，复核仅重新分配候选之间的差值。
    out=s.copy()
    winner=s.argmax()
    out[winner],out[target]=s[target],s[winner]
    return out
