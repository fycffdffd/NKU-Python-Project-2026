"""融合对齐人脸的外观、表情网络输出以及 MediaPipe 系数。"""
import hashlib
from pathlib import Path
import cv2
import numpy as np
from .device import runtime
from .signals import ACTIONS, signals

ROOT = Path(__file__).resolve().parents[1] / "models"
FER_SHA = "38fc6c63bac5e38d3f024181eaf6be82c7fcc8c9a58fe5c9f70284ce7823fd39"
TEMPLATE = np.asarray([[38.2946,51.6963],[73.5318,51.5014],[56.0252,71.7366],
                       [41.5493,92.3655],[70.7299,92.2041]], np.float32)


def align(bgr, pts):
    """最小二乘相似变换，五个锚点约束旋转、平移和统一尺度。"""
    xy = pts[:, :2] * (bgr.shape[1], bgr.shape[0])
    anchors = np.array([(xy[33]+xy[133])/2, (xy[362]+xy[263])/2,
                        xy[1], xy[61], xy[291]])
    src = anchors - anchors.mean(0)
    dst = TEMPLATE - TEMPLATE.mean(0)
    norm = max(1., float((src*src).sum()))
    a = (src*dst).sum()/norm
    b = (src[:, 0]*dst[:, 1]-src[:, 1]*dst[:, 0]).sum()/norm
    rotation = np.array([[a,-b],[b,a]])
    offset = TEMPLATE.mean(0) - rotation@anchors.mean(0)
    return np.column_stack([rotation, offset])


class Encoder:
    def __init__(self):
        data = (ROOT/"fer.onnx").read_bytes()
        if hashlib.sha256(data).hexdigest() != FER_SHA:
            raise ValueError("fer.onnx 模型校验失败")
        self.net = cv2.dnn.readNetFromONNX(np.frombuffer(data, np.uint8))
        self.session, self.backend = runtime(data)

    def extract(self, bgr, result):
        matrix = align(bgr, result.raw_landmarks)
        views = []
        for scale in (1., .89):
            m = matrix * scale
            m[:, 2] += (1.-scale)*56
            crop = cv2.warpAffine(bgr, m, (112,112), borderMode=cv2.BORDER_REPLICATE)
            views.extend([crop, cv2.flip(crop, 1)])
        blob = cv2.dnn.blobFromImages(views, 1./127.5, (112,112), (127.5,)*3, swapRB=True)
        if self.session is not None:
            try:
                embedding, logits = self.session.run(["481","label"], {"data":blob})
            except Exception as e:
                print(f"加速推理失败，改用 OpenCV CPU：{e}")
                self.session, self.backend = None, "OpenCV CPU"
        if self.session is None:
            self.net.setInput(blob)
            embedding, logits = self.net.forward(["481", "label"])
        bs = result.raw_blendshapes
        muscles = np.array([bs[k] for k in sorted(bs)], dtype=np.float32)
        return np.concatenate([embedding.mean(0), logits.mean(0), muscles])


class ActionHead:
    def __init__(self):
        self.encoder = Encoder()
        with np.load(ROOT/"seven.npz", allow_pickle=False) as d:
            if tuple(d["classes"]) != ACTIONS+("closed",):
                raise ValueError("类别顺序错误")
            self.p = {k:d[k] for k in ("mu","std","w1","b1","w2","b2")}

    def scores(self, bgr, result):
        enc = self.encoder.extract(bgr, result)
        cues = signals(result)
        result.features.update({"raw_"+k:v for k,v in cues.items()})
        x = np.r_[enc,np.asarray(list(cues.values()),dtype=np.float32)]
        return classify(self.p, x, cues, result.quality)


def classify(p, x, cues, quality):
    z = np.clip((x-p["mu"])/p["std"], -4, 4)
    h = np.maximum(0, np.einsum("i,mij->mj",z,p["w1"])+p["b1"][:,0])
    logit = (np.einsum("mi,mij->mj",h,p["w2"])+p["b2"][:,0]).mean(0)
    return decision(logit,cues,quality)


def decision(logit, c, quality):
    """第八项只用作双眼闭合干扰检测，避免眨双眼变成单眼动作。"""
    scores=logit[:7].copy()
    asymmetric = c["eye_ratio"]<.63 and c["blink_diff"]>.12
    if logit[7]>scores.max() and c["ear_max"]<.14 and not asymmetric:
        quality["both_closed"]=True
    if c["ear_max"]<.09 or (c["eye_ratio"]>.65 and c["blink_diff"]<.2):
        scores[5]-=7
    elif asymmetric and c["ear_max"]>.09:
        scores[5]+=3. if c["smile"]<.65 else .6
    # 张嘴主要体现下颌大幅下降；小开口配合抬眉更支持惊讶。
    aperture = np.clip((c["gap"]-.335)*45,-4,3)
    scores[4]+=aperture
    if c["gap"]<.13:
        scores[4]-=5
    if c["gap"]>.30 and c["brow_inner"]<.15 and c["eye_wide"]<.06:
        scores[4]+=.65
    if c["brow_down"]>.25:
        scores[2]+=.65
    if c["pucker"]<.12 and c["width"]>.55:
        scores[6]-=1.2
    if c["pucker"]>.60 and c["width"]<.48 and c["brow_down"]<.25:
        scores[6]+=.8
    if c["smile"]<.20 and c["gap"]<.06:
        scores[0]+=.18
    values=np.exp(scores-scores.max())
    return dict(zip(ACTIONS,map(float,values/values.sum())))

