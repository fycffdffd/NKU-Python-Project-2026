"""V11 局部遮挡复核和张嘴/惊讶二次判别。模型仅使用数值数组。"""
from functools import lru_cache
from pathlib import Path
import cv2
import numpy as np
from .signals import ACTIONS
from .occluded import review_texture
from .review import redistribute

MODEL=Path(__file__).resolve().parents[1]/"models/robust.npz"
IDX=[10,33,133,159,145,1,152,234,454,61,291,13,14,0,17,199,107,336,93,323,127,356,50,280]
PAIRS=np.triu_indices(len(IDX),1)
NONLINEAR={"fer","log","cue","bs","ratio","top","eyes"}

@lru_cache(1)
def weights():
    with np.load(MODEL,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def align_face(im,r):
    p=r.raw_landmarks*(r.width,r.height,r.width)
    axis=p[263,:2]-p[33,:2]
    u,v=axis/max(1.,axis@axis)*96
    R=np.array([[u,v],[-v,u]])
    M=np.column_stack((R,[80,56]-R@((p[33,:2]+p[263,:2])*.5)))
    crop=cv2.warpAffine(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),M,(160,208),borderMode=cv2.BORDER_REFLECT)
    mesh=np.column_stack((p[:,:2]@R.T+M[:,2],p[:,2]*np.hypot(u,v)))
    return crop,mesh


def gradient(img,cell):
    h,w=img.shape
    hog=cv2.HOGDescriptor((w,h),(cell*2,cell*2),(cell,cell),(cell,cell),9)
    return ((hog.compute(img)+hog.compute(cv2.flip(img,1)))*.5).ravel()


def masked_features(x,img,p):
    pts=p[IDX]
    return dict(fer=x[:512],log=x[512:519],bs=x[519:571],cue=x[571:],
                mesh=p.ravel(),ratio=np.linalg.norm(pts[PAIRS[0]]-pts[PAIRS[1]],axis=1),
                all=gradient(img[16:160,16:144],8),coarse=gradient(img[8:176,8:152],12))


# 局部梯度沿双眼坐标系提取。纹理遮挡只作为选择权重的依据。
REGIONAL={
    "cloth": "fer log cue all coarse upper brow jaw mouth lips",
    "flat": "all coarse mouth lips",
    "shade": "fer log cue bs mesh all coarse ratio upper brow top eyes mouth lips",
    "plain": "all coarse mouth lips",
    "blur": "fer cue all coarse upper brow jaw chin mouth lips eyes top",
}


def regions(branch,x,img,p,base=None):
    f={} if base is None else dict(base)
    if not f:
        f.update(masked_features(x,img,p))
    fields=REGIONAL[branch].split()
    if "upper" in fields:
        f["upper"]=gradient(img[8:88,8:152],8)
        f["brow"]=gradient(img[16:76,8:152],6)
    if "jaw" in fields:
        f["jaw"]=gradient(img[120:192,8:152],12)
    if "chin" in fields:
        f["chin"]=gradient(img[136:184,16:144],8)
    if "top" in fields:
        f["top"]=x[571:][[0,1,2,3,4,5,10,11,12,13,18,21]]
        f["eyes"]=np.r_[f["top"],p[[105,334,107,336,159,145,386,374],:2].ravel()]
    f["mouth"]=gradient(img[80:160,16:144],8)
    f["lips"]=gradient(cv2.getRectSubPix(img,(80,80),tuple(p[[0,17],:2].mean(0))),8)
    return {k:np.asarray(f[k],dtype=np.float32) for k in fields}


def pair_features(x,img,p):
    center=tuple(p[[0,17],:2].mean(0))
    patch=cv2.getRectSubPix(img,(64,64),center)
    return dict(fer=x[:512],gray=cv2.resize(cv2.equalizeHist(patch),(16,16),interpolation=3).ravel(),
                lip=gradient(cv2.getRectSubPix(img,(48,48),center),8))


@lru_cache(1)
def challenge_weights():
    with np.load(MODEL.with_name("challenge.npz"),allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


def apply(branch,inputs):
    # 线性项在训练时合并。低维特征再加高斯核，避免保存训练照片或整张梯度图。
    params=challenge_weights() if branch in REGIONAL or branch in ("fabric","glare","soft") else weights()
    pred=params[branch+"_bias"].copy()
    for name,v in inputs.items():
        key=branch+"_"+name
        mu,scale=params[key+"_norm"]
        z=np.clip((v-mu)/scale,-4,4)/np.sqrt(float(len(mu)))
        pred+=np.einsum('i,ij->j',z,params[key+"_lin"])
        if key+"_bank" in params:
            bank=params[key+"_bank"]
            dist=params[key+"_sq"]+z@z-2*np.einsum('ij,j->i',bank,z)
            pred+=np.einsum('i,ij->j',np.exp(-.5*np.maximum(0,dist)),params[key+"_rad"])
    return pred


def review(scores,x,im,r):
    """处理张口幅度与整脸外观冲突、眉眼下压和中性接近的情况。"""
    q=r.quality
    if q.get("both_closed"):
        return scores
    label=max(scores,key=scores.get)
    c=q["adjusted"]
    # 大脸裁图常经插值放大。绝对拉普拉斯能量不足时，再按眼距将脸归一化。
    if q.get("sharpness",100)<5 and q.get("span",0)>=120:
        crop,_=align_face(im,r)
        focus=float(cv2.Laplacian(crop[22:152,18:142],cv2.CV_32F).var())
        q["normalized_sharpness"]=round(focus,2)
    # 明显的上下唇分离及张颌与闭口类冲突。只在眼口特征给出相符证据时复核。
    if label in ("neutral","pout","frown","surprise") and c["smile"]<.38 and c["ear_max"]>.11:
        gap,jaw=c["gap"],c["jaw"]
        raised=max(c["brow_outer"],c["brow_inner"])
        eyes=c["eye_wide"]
        visible=gap>.19 and jaw>.20
        alert=(gap>.075 and (eyes>.10 or raised>.74)) or (gap>.12 and raised>.45 and c["width"]<.54)
        # 嘟嘴也可能伴随挑眉。收唇较强或下颌几乎没动时不能仅凭挑眉改判。
        if (visible or alert) and label!="surprise" and c["pucker"]<.48 and jaw>.055:
            surprise=alert or (raised>.48 and eyes>.035 and c["width"]<.60)
            target="surprise" if surprise else "open"
            if visible and c["width"]>.61 and eyes<.025:
                target="open"
            q["geometry_review"]=target
            scores={k:.30*v+.70*float(k==target) for k,v in scores.items()}
            label=target
        elif label=="surprise" and gap>.25 and jaw>.38 and raised<.17 and eyes<.025 and c["width"]>.58:
            scores={k:.3*v+.70*float(k=="open") for k,v in scores.items()}
            label="open"
            q["geometry_review"]=label
    z=np.log(np.maximum(1e-12,[scores[k] for k in ACTIONS]))
    if label in ("surprise","open"):
        img,p=align_face(im,r)
        votes=apply("pair",pair_features(x,img,p))
        # 三个判别器的正方向为大张嘴。外观证据不足时保留几何与唇部纹理。
        face,gray,lip=map(float,votes)
        delta=z[4]-z[3]
        texture=.5*gray+.5*lip
        c=q["adjusted"]
        def unit(x):
            return float(np.clip(x,0,1))
        # 睁眼抬眉和口腔的纹理联合投票。唇部上提、明显露齿时优先保留大张口。
        raised=unit((c["brow_inner"]-.6)/.28)*unit((c["brow_outer"]-.55)/.2)
        clear=unit((.14-c["upper"])/.07)*unit((.12-c["funnel"])/.06)
        evidence=max(0.,-face-.34)*18+raised*6
        correction=(evidence+max(0.,-texture)*2)*clear*unit((.65-texture)/.32)
        # 强烈的眼部扩张配合收窄的口型，也可能呈现较大的口腔开度。
        # 由已有图像网络和几何特征共同支持时降低对下颌幅度的依赖。
        wide=unit((c["eye_wide"]-.11)/.12)
        narrow=unit((.59-c["width"])/.09)
        visual=unit((float(x[518]-max(x[512:518]))-5)/3)
        roundness=unit((.53-c["width"])/.08)
        eye_vote=max(wide,roundness)
        evidence2=10*eye_vote*visual*narrow*unit((1.2-lip)/.45)*unit((.14-c["funnel"])/.04)
        margin=delta-max(correction,evidence2)
        redistribute(z,3,4,margin)
        q["aperture_review"]=dict(face=face,gray=gray,lip=lip,margin=float(margin))
    elif label in ("neutral","frown"):
        c=q["adjusted"]
        down=c["brow_down"]
        if down>.30 and c["brow"]<.22 and scores["frown"]>.15 and c["ear_max"]<.30:
            z[2]+=1.25
        if down<.10 and c["brow"]>.215 and scores["neutral"]>.2:
            z[0]+=1.5
    else:
        return scores
    prob=np.exp(z-z.max())
    return dict(zip(ACTIONS,map(float,prob/prob.sum())))


def second_opinion(scores,x,im,r):
    """以降质训练的模型复查冲突项，需要相符的几何或外观证据。"""
    q=r.quality
    if q.get("both_closed"):
        return scores
    c=q["adjusted"]
    winner=max(scores,key=scores.get)
    if winner in ("smile","wink"):
        return scores
    raised=max(c["brow_outer"],c["brow_inner"])
    gap,jaw=c["gap"],c["jaw"]
    eyes=c["eye_wide"]
    width=c["width"]
    visual=float(x[518]-max(x[512:518]))
    soft=q.get("sharpness",100)<30
    if not soft and winner=="neutral" and gap<.08 and c["brow_down"]<.1:
        return scores
    img,pts=align_face(im,r)
    features=masked_features(x,img,pts)
    opinion=apply("soft",features)
    alt=ACTIONS[int(np.argmax(opinion))]
    q["secondary"]=dict(choice=alt,support=round(float(opinion.max()),4))
    target=None
    # 嘴唇收拢并非嘟嘴的充分条件，强烈的眼眉动作及视觉模型可补充判断。
    if winner in ("neutral","pout") and c["smile"]<.30 and gap>.045:
        surprised=(visual>3 and opinion[3]>.33 and
                   (eyes>.06 or raised>.4 or (gap>.11 and jaw>.05)))
        if surprised and (c["pucker"]<.6 or c["ear_max"]>.32):
            target="surprise"
    if winner=="open" and visual>3 and opinion[3]>.4 and opinion[3]-opinion[4]>.08:
        if (width<.52 and visual>6) or (c["brow_inner"]<.15 and gap>.32):
            target="surprise"
    if winner=="open" and visual>7 and eyes>.15 and width<.52 and q.get("aperture_review",{}).get("face",0)<-.7:
        target="surprise"
    if winner=="frown" and alt=="neutral" and opinion[0]>.48 and opinion[0]-opinion[2]>.10:
        if c["brow_down"]<.25 or x[516]>max(x[512:516]):
            target="neutral"
    if soft and winner=="neutral" and alt=="frown" and opinion[2]>.36 and c["brow"]<.22 and c["brow_down"]>.12:
        target="frown"
    # 模糊图像上，完整张颌和明显唇距比口腔高频纹理更可靠。
    if soft:
        if winner in ("neutral","surprise","open","frown") and gap>.23 and jaw>.30:
            if raised<.38 and eyes<.035 and c["smile"]<.65 and (visual<3 or width>.44):
                target="open"
            if winner=="neutral" and alt=="open" and c["smile"]<.65:
                target="open"
        if winner=="surprise" and alt=="open" and opinion[4]>.42 and width>.56 and eyes<.06:
            target="open"
        if winner=="open" and alt=="open" and opinion[4]>.6:
            target="open"
        if winner=="frown" and alt=="frown" and opinion[2]>.35 and c["brow_down"]>.2:
            target="frown"
        # 窄圆口型伴随眉头抬起时，参考独立的整脸与口内灰度判别。
        votes=q.get("aperture_review",{})
        if (winner=="open" and width<.52 and .17<gap<.34 and c["brow_inner"]>.2
                and votes.get("face",0)<-.3 and votes.get("gray",0)<-.2 and c["pucker"]<.5):
            target="surprise"
        # 眉毛上抬也可能是张大嘴带来的联动。下颌大幅下降时加入口周和下巴证据。
        if winner=="surprise" and gap>.3 and jaw>.4 and c["smile"]<.45:
            local=apply("blur",regions("blur",x,img,pts,features))
            consensus=(opinion+2*local)/3.
            if (consensus.argmax()==4 and consensus[4]>.5 and
                    consensus[4]-consensus[3]>.06 and local[4]>local[3]):
                target="open"
    if target is None:
        return scores
    q["secondary"]["decision"]=target
    # 这是受限的投票权重，不是概率校准。
    return {k:.4*s+.6*float(k==target) for k,s in scores.items()}


def fuse_regions(branch,logits,extra,c):
    """局部证据不足时保留原有整脸分数。两个模型的分数不等同于概率。"""
    first,second=np.argsort(logits)[-2:][::-1]
    choice,other=np.argsort(extra)[-2:][::-1]
    base_gap=logits[first]-logits[second]
    gap=extra[choice]-extra[other]
    if first==choice:
        return (logits+extra)*.5 if base_gap<gap else logits
    top,alt=ACTIONS[first],ACTIONS[choice]
    if branch in ("glare","eye"):
        # 遮眼时不依据单眼的开合推翻原来的眨眼结果。
        if choice!=second or gap<.10 or "wink" in (top,alt):
            return logits
        weight=1. if branch=="glare" else .4
    else:
        # 嘴部不可见，优先采信能观察到的眼睑不对称或眉头收紧。
        if top=="wink":
            return logits
        if alt=="wink" and c["eye_ratio"]<.72 and c["blink_diff"]>.15 and c["ear_max"]>.13:
            return extra
        if alt=="frown" and c["brow_down"]>.35 and c["brow_inner"]<.15 and gap>.04:
            return extra
        if choice!=second:
            return logits
        if top=="surprise" and alt=="open":
            # 口部遮挡会扭曲唇部点位。只在两模型的前两名有重叠，
            # 且下颌、唇距或眉部存在明显变化时采用局部判断。
            if c["jaw"]>.2 or c["gap"]>.12 or (c["brow_inner"]>.6 and c["brow_outer"]>.45):
                return extra
            return logits
        if branch=="mouth" or gap<.05 or "smile" in (top,alt):
            return logits
        weight=1.25
    candidate=(logits+weight*extra)/(1.+weight)
    if np.ptp(np.sort(candidate)[-2:])<.02 and base_gap>.02:
        return logits
    return candidate


def recover(mask,x,im,r,scores,levels,anchor=None):
    if len(mask)!=1:
        return None,dict.fromkeys(ACTIONS,0.)
    mouth=mask[0]=="mouth"
    branch="mouth" if mouth else "eye"
    crop,pts=align_face(im,r)
    if r.quality.get("textured_regions"):
        branch="fabric" if mouth else "glare"
    base=masked_features(x,crop,pts)
    logits=apply(branch,base)
    if branch=="glare":
        # 纹理遮眼时也保留原眼部模型的表情线索。
        other=apply("eye",base)
        logits=.35*logits+.65*other
    if not mouth:
        logits+=.17*np.array([scores[k] for k in ACTIONS])
    # 保留原分支的整脸证据。各局部模型在相同的训练人物上做过类别平衡。
    local={"fabric":"cloth","mouth":"flat","glare":"shade","eye":"plain"}[branch]
    extra=apply(local,regions(local,x,crop,pts,base))
    logits=fuse_regions(branch,logits,extra,r.quality["adjusted"])
    logits=review_texture(branch,logits,extra,crop,base,r.quality)
    if branch=="fabric" and logits.max()>=.24:
        from .relative import relative_vote
        logits=relative_vote(logits,crop,anchor,r.quality)
    peak=np.max(logits)
    q=r.quality
    q["occlusion_branch"]=branch
    q["local_support"]=float(peak)
    # 遮挡下不报告被挡部位的强度，复合标签只根据可见信号产生。
    visible={"wink","frown"} if mouth else {"smile","open","pout"}
    safe={k:levels[k] if k in visible else 0. for k in ACTIONS}
    if peak<.24:
        return None,safe
    prob=np.exp((logits-peak)*10)
    return dict(zip(ACTIONS,map(float,prob/prob.sum()))),safe


class BriefMemory:
    """只保留本轨迹最近的可靠动作和低分辨率灰度缩略图。遮挡预测不能自我续期。"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.last=None
        self.count=0
        self.anchor=None
        self.thumb=None
        self.scores=None

    def observe(self,t,scores,gray,r):
        label=max(scores,key=scores.get)
        if scores[label]<.60:
            self.reset()
            return
        same=self.last is not None and 0<t-self.last<180 and label==max(self.scores,key=self.scores.get)
        self.count=self.count+1 if same else 1
        self.last=t
        self.scores=dict(scores)
        self.anchor=self.location(r)
        self.thumb=self.patch(gray,self.anchor)

    @staticmethod
    def location(r):
        pts=r.raw_landmarks[:,:2]*(r.width,r.height)
        d=max(10.,np.linalg.norm(pts[33]-pts[263]))
        cx,cy=pts[1]
        return cx,cy,d

    @staticmethod
    def patch(gray,anchor):
        cx,cy,d=anchor
        roi=cv2.getRectSubPix(gray,(int(1.65*d),int(1.72*d)),(float(cx),float(cy)))
        return cv2.resize(roi,(96,96),interpolation=cv2.INTER_AREA)

    def bridge(self,t,mask,gray,r):
        if len(mask)!=1 or self.last is None or not 0<t-self.last<=280 or self.count<3:
            self.reset()
            return None
        pos=self.location(r)
        if (np.linalg.norm(np.subtract(self.anchor[:2],pos[:2]))>.18*self.anchor[2]
                or abs(self.anchor[2]-pos[2])>.18*self.anchor[2]):
            self.reset()
            return None
        # 灰度块匹配允许轻微的跟踪位移，只比较仍可见的图像部分。
        box=(slice(12,38),slice(14,82)) if mask[0]=="mouth" else (slice(51,83),slice(16,80))
        def detail(img):
            return img.astype("f")-cv2.GaussianBlur(img.astype("f"),(9,9),2.)
        prev=detail(self.thumb)[box]
        if prev.std()<4:
            self.reset()
            return None
        y,x=box[0].start,box[1].start
        sim=0.
        for anchor in (self.anchor,pos):
            current=detail(self.patch(gray,anchor))
            match=cv2.matchTemplate(current,prev,cv2.TM_CCOEFF_NORMED)
            sim=max(sim,float(np.max(match[y-6:y+7,x-6:x+7])))
        if sim<.96:
            self.reset()
            return None
        r.quality["continuity_ms"]=t-self.last
        r.quality["visible_similarity"]=round(sim,4)
        return self.scores.copy()
