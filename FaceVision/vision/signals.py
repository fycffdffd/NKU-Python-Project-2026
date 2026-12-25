"""几何量除以眼距或眼宽，使距离不随像素尺度改变。"""
import numpy as np

ACTIONS = ("neutral","smile","frown","surprise","open","wink","pout")


def signals(r):
    xy = r.raw_landmarks[:, :2] * (r.width, r.height)
    def d(i,j):
        return float(np.linalg.norm(xy[i]-xy[j]))
    def ear(a,b,c,d1,e,f):
        return (d(c,d1)+d(e,f))/(2*max(d(a,b),.01))
    right = ear(33,133,160,144,158,153)
    left = ear(362,263,385,380,387,373)
    high, low = max(left,right), min(left,right)
    b = r.raw_blendshapes
    def pair(k):
        return (b[k+"Left"]+b[k+"Right"])/2
    closed, opened = max(b["eyeBlinkLeft"],b["eyeBlinkRight"]), min(b["eyeBlinkLeft"],b["eyeBlinkRight"])
    space = max(d(33,263),.01)
    lip = d(13,14)/space
    width = d(61,291)/space
    brow = (d(105,159)+d(334,386))/(2*space)
    return dict(ear_min=low, ear_max=high, eye_ratio=low/max(.01,high), blink_diff=closed-opened,
                blink_min=opened, blink_max=closed, jaw=b["jawOpen"], gap=lip, width=width,
                aspect=lip/max(.01,width), brow=brow, brow_inner=b["browInnerUp"],
                eye_wide=pair("eyeWide"), brow_down=pair("browDown"), smile=pair("mouthSmile"),
                pucker=b["mouthPucker"], funnel=b["mouthFunnel"], press=pair("mouthPress"),
                brow_outer=pair("browOuterUp"), cheek=pair("cheekSquint"), lower=pair("mouthLowerDown"),
                inner_gap=d(107,336)/space, upper=pair("mouthUpperUp"), nose=pair("noseSneer"))
