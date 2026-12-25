"""OpenCV 批量绘制连线。仅本地预览依赖 PIL 中文字体。"""
from functools import lru_cache

import cv2
import mediapipe as mp
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from .reference import predict, NAMES, ACTIONS

links = mp.tasks.vision.FaceLandmarksConnections


def indices(group):
    return np.array([(edge.start, edge.end) for edge in group], np.int32)


CONTOUR = indices(links.FACE_LANDMARKS_CONTOURS)
DETAIL = indices(links.FACE_LANDMARKS_LIPS + links.FACE_LANDMARKS_LEFT_EYEBROW +
                 links.FACE_LANDMARKS_RIGHT_EYEBROW)
IRIS = indices(links.FACE_LANDMARKS_LEFT_IRIS + links.FACE_LANDMARKS_RIGHT_IRIS)
MESH = indices(links.FACE_LANDMARKS_TESSELATION)


def draw_face(bgr, result, mode="contour"):
    out = bgr.copy()
    if mode == "off" or not result.detected:
        return out
    xy = np.rint(result.landmarks[:, :2] * (out.shape[1], out.shape[0])).astype(np.int32)
    if mode == "mesh":
        overlay = out.copy()
        cv2.polylines(overlay, xy[MESH], False, (255, 224, 144), 1, cv2.LINE_AA)
        cv2.addWeighted(out, .72, overlay, .28, 0, dst=out)
    cv2.polylines(out, xy[CONTOUR], False, (182, 246, 56), 1, cv2.LINE_AA)
    cv2.polylines(out, xy[DETAIL], False, (70, 191, 255), 1, cv2.LINE_AA)
    cv2.polylines(out, xy[IRIS], False, (255, 255, 255), 1, cv2.LINE_AA)
    return out


@lru_cache(None)
def font(size, bold=False):
    for path in [("msyhbd.ttc" if bold else "msyh.ttc"), "simhei.ttf",
                 "/System/Library/Fonts/PingFang.ttc",
                 "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            pass
    return ImageFont.load_default(size=size)


TIPS = {"small":"靠近镜头", "dark":"增加补光", "bright":"减弱光照",
        "blur":"画面模糊", "turn":"面向镜头", "tilt":"保持头部水平",
        "clipped":"回到画面中心", "no_face":"请正对镜头"}


def preview(frame, result, fps, mode, prompt=None, mirror=False):
    scale = min(960/frame.shape[1], 600/frame.shape[0])
    w, h = round(frame.shape[1]*scale), round(frame.shape[0]*scale)
    shown = draw_face(cv2.resize(frame, (w, h)), result, mode)
    if mirror:
        shown = cv2.flip(shown, 1)
    height = max(540, h)
    side = Image.new("RGB", (312, height), "#101d2d")
    d = ImageDraw.Draw(side)
    fg, muted, mint, amber = "#f1f5fa", "#adc1d5", "#58e0c4", "#ffc470"

    def line(x, y, value, size=16, color=fg, bold=False):
        d.text((x, y), value, font=font(size, bold), fill=color, anchor="lt")

    line(22, 20, "FACE VISION   /   07", 15, mint, True)
    line(178, 21, result.quality.get("backend", "MediaPipe"), 14, muted)
    name = predict(result)
    line(22, 54, prompt[0] if prompt else NAMES[name], 29, fg, True)
    tips = [TIPS.get(f, f) for f in result.quality["flags"]]
    if result.quality.get("both_closed") and not prompt:
        tips.insert(0, "双眼闭合")
    line(22, 99, "  ".join(tips[:2]) if tips else "画面正常", 16, amber if tips else muted)
    d.line((22,130,290,130), fill="#304559")
    if prompt:
        line(22, 160, prompt[1], 20, mint, True)
        line(22, 214, prompt[2], 16)
        line(22, 278, "准备时调整动作，保持时计分", 16, muted)
        line(22, 311, "测试中隐藏预测结果", 16, muted)
    else:
        line(22, 146, "动作匹配分", 14, muted)
        for i, key in enumerate(ACTIONS):
            y = 178 + 30*i
            color = mint if name == key else muted
            value = result.action_scores.get(key, 0.)
            line(22, y, NAMES[key], 15, color, key == name)
            line(251, y, f"{value:.2f}" if name in ACTIONS else "—", 14, color)
            d.rounded_rectangle((100,y+5,236,y+11), 3, fill="#2b4053")
            if value > .01 and name in ACTIONS:
                d.rounded_rectangle((100,y+5,100+136*value,y+11), 3, fill=color)
    d.line((22,393,290,393), fill="#304559")
    line(22, 411, f"{len(result.landmarks)} 个关键点     {len(result.blendshapes)} 项系数", 15, muted)
    rate = f"{fps:.1f} FPS" if fps else "单张图片"
    line(22, 443, f"{rate}      {result.process_ms:.1f} ms / 帧", 16)
    line(22, 479, "M   切换轮廓 / 网格 / 原图", 15, muted)
    hint = "S   保存画面与特征" if not prompt else ("空格   开始" if prompt[0] == "动作测试" else "")
    line(22, 507, hint, 15, muted)
    line(222, 507, "Q   退出", 15, muted)
    panel = cv2.cvtColor(np.asarray(side), cv2.COLOR_RGB2BGR)
    out = np.full((height, w+312, 3), (32, 22, 12), np.uint8)
    out[(height-h)//2:(height-h)//2+h, :w] = shown
    out[:, w:] = panel
    return out

