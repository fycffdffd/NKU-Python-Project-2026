"""单人视觉接口。每个视频流独占一个 FaceVision，输入原始 BGR 帧。"""
from dataclasses import dataclass, field
from pathlib import Path
import hashlib
import math
import time

import cv2
import mediapipe as mp
import numpy as np

MODEL = Path(__file__).resolve().parents[1] / "models" / "face_landmarker.task"
SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


@dataclass
class FrameResult:
    timestamp_ms: int
    width: int
    height: int
    detected: bool
    landmarks: np.ndarray      # N × 3，归一化 x,y 和相对 z
    raw_landmarks: np.ndarray
    blendshapes: dict[str, float]
    raw_blendshapes: dict[str, float]
    features: dict[str, float]
    quality: dict
    process_ms: float
    action_scores: dict[str, float] = field(default_factory=dict)

    def to_dict(self, *, points=True, raw=False):
        """生成可直接 JSON 编码的对象。无脸时数组、字典为空。"""
        out = {k: v for k, v in vars(self).items()
               if k not in ("landmarks", "raw_landmarks", "raw_blendshapes")}
        if points:
            out["landmarks"] = self.landmarks.tolist()
        if raw:
            out["raw_blendshapes"] = self.raw_blendshapes
            if points:
                out["raw_landmarks"] = self.raw_landmarks.tolist()
        return out


def geometry(points, width, height):
    """先转回像素以消除画幅比例的影响，再按外眼角距离缩放。"""
    xy = points[:, :2] * (width, height)

    def dist(i, j):
        return float(np.linalg.norm(xy[i] - xy[j]))

    eyes = dist(33, 263)
    if eyes < 1:
        return {}
    return dict(mouth_width=dist(61, 291) / eyes,
                lip_gap=dist(13, 14) / eyes,
                brow_gap=dist(107, 336) / eyes,
                brow_eye=(dist(105, 159) + dist(334, 386)) / (2 * eyes))


def prepare(frame, max_side, enhance):
    h, w = frame.shape[:2]
    scale = min(1., max_side / max(w, h))
    if scale < 1:
        frame = cv2.resize(frame, (max(1, round(w*scale)), max(1, round(h*scale))),
                           interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    light = float(gray.mean())
    corrected = enhance and light < 65
    if corrected:
        # 仅处理亮度通道，避免各颜色通道独立均衡产生偏色。
        ycc = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
        ycc[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(gray)
        frame = cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR)
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), gray, {
        "frame_luma": round(light, 1), "enhanced": corrected, "flags": []}


def assess(gray, points, quality):
    """仅给采集提示，不抛弃困难样本。方位由双眼与鼻尖的相对位置近似。"""
    h, w = gray.shape
    xy = points[:, :2] * (w, h)
    start = np.floor(xy.min(axis=0)).astype(int)
    end = np.ceil(xy.max(axis=0)).astype(int)
    flags = quality["flags"]
    if np.any(start < 0) or np.any(end > (w, h)):
        flags.append("clipped")
    x, y = np.maximum(0, start)
    u, v = np.minimum((w, h), end)
    if u-x < 3 or v-y < 3:
        return
    roi = gray[y:v, x:u]
    light = float(roi.mean())
    sharp = float(cv2.Laplacian(roi, cv2.CV_32F).var())
    axis = xy[263] - xy[33]
    offset = xy[1] - (xy[33] + xy[263]) * .5
    asym = abs(float(offset @ axis)) / max(float(axis @ axis), 1.)
    roll = math.degrees(math.atan2(axis[1], axis[0]))
    quality.update(face_luma=round(light, 1), sharpness=round(sharp, 1),
                   nose_offset=round(asym, 3), roll_deg=round(roll, 1))
    for condition, flag in [(light < 65, "dark"), (light > 210, "bright"),
                            (u-x < 90, "small"), (sharp < 30, "blur"),
                            (asym > .22, "turn"), (abs(roll) > 20, "tilt")]:
        if condition:
            flags.append(flag)


class TemporalFilter:
    def __init__(self, tau_ms=75.):
        if not math.isfinite(tau_ms) or tau_ms < 0:
            raise ValueError("tau_ms 必须非负且有限")
        self.tau = tau_ms
        self.reset()

    def reset(self):
        self.last = None

    def update(self, t, points, scores, alpha=None):
        # 时间常数适应采样率。大幅位移、断流或模型输出结构变化时丢弃历史。
        if self.last is not None and self.tau:
            prev, old, values = self.last
            if (0 < t-prev <= 400 and points.shape == old.shape and
                    values.keys() == scores.keys() and
                    np.linalg.norm(points[1, :2]-old[1, :2]) < .15):
                keep = math.exp(-(t-prev) / self.tau) if alpha is None else 1-alpha
                points = keep*old + (1-keep)*points
                scores = {k: keep*values[k] + (1-keep)*v for k, v in scores.items()}
        self.last = (t, points.copy(), scores.copy())
        return points, scores


class FaceVision:
    def __init__(self, *, video=True, max_side=960, enhance=False, tau_ms=75,
                 model=MODEL, retry=True, fusion=True, max_faces=1):
        if max_side < 128:
            raise ValueError("max_side 至少为 128")
        data = Path(model).read_bytes()
        if Path(model).resolve() == MODEL and hashlib.sha256(data).hexdigest() != SHA256:
            raise ValueError("模型校验失败，请恢复原版 face_landmarker.task")
        self.video, self.max_side, self.enhance = video, max_side, enhance
        self.filter = TemporalFilter(tau_ms)
        self.action_filter = TemporalFilter(tau_ms)
        self.head = None
        if fusion:
            from .fusion import ActionHead
            self.head = ActionHead()
        self.retry = retry
        self.last_ms = -1
        self.size = None
        task = mp.tasks.vision
        options = task.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_buffer=data),
            running_mode=task.RunningMode.VIDEO if video else task.RunningMode.IMAGE,
            num_faces=max_faces, output_face_blendshapes=True)
        self.model = task.FaceLandmarker.create_from_options(options)

    def _locate(self, bgr, timestamp_ms=None):
        if (not isinstance(bgr, np.ndarray) or bgr.dtype != np.uint8 or
                bgr.ndim != 3 or bgr.shape[2] != 3 or not bgr.size):
            raise ValueError("需要非空的 uint8 H×W×3 BGR 画面")
        t = time.monotonic_ns()//1_000_000 if timestamp_ms is None else int(timestamp_ms)
        if t < 0 or (self.video and t <= self.last_ms and timestamp_ms is not None):
            raise ValueError("视频时间戳须为严格递增的非负毫秒数")
        if self.video:
            t = max(self.last_ms+1, t)
        h, w = bgr.shape[:2]
        if self.size != (w, h):
            self.filter.reset()
            self.action_filter.reset()
            self.size = (w, h)
        rgb, gray, quality = prepare(bgr, self.max_side, self.enhance)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        if self.video:
            result = self.model.detect_for_video(image, t)
            self.last_ms = t
        else:
            result = self.model.detect(image)
        # 大特写画面中人脸可能超出检测框。静态图漏检时补边重试。
        pad = 0
        if self.retry and not self.video and not result.face_landmarks:
            pad = round(.22*max(gray.shape))
            padded = cv2.copyMakeBorder(rgb, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
            result = self.model.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=padded))
            quality["padding_retry"] = True
        frames = []
        for face, coefficients in zip(result.face_landmarks, result.face_blendshapes):
            quality_face = dict(quality, flags=[])
            raw = np.array([(p.x,p.y,p.z) for p in face], np.float32)
            if pad:
                size = np.asarray(gray.shape[::-1])
                raw[:, :2] = (raw[:, :2]*(size+2*pad)-pad)/size
                raw[:, 2] *= (size[0]+2*pad)/size[0]
            weights = {c.category_name:float(c.score) for c in coefficients}
            assess(gray,raw,quality_face)
            frames.append(FrameResult(t,w,h,True,raw,raw,weights,weights,
                                      geometry(raw,w,h),quality_face,0.))
        if not frames:
            quality["flags"].append("no_face")
            empty = np.empty((0,3),np.float32)
            frames.append(FrameResult(t,w,h,False,empty,empty,{},{},{},quality,0.))
        return frames

    def process(self, bgr, timestamp_ms=None):
        start = time.perf_counter()
        frame = self._locate(bgr, timestamp_ms)[0]
        t, raw = frame.timestamp_ms, frame.raw_landmarks
        if not frame.detected:
            self.filter.reset()
            self.action_filter.reset()
        elif self.video:
            frame.landmarks, frame.blendshapes = self.filter.update(t, raw, frame.raw_blendshapes)
            frame.features = geometry(frame.landmarks,frame.width,frame.height)
        if frame.detected and self.head is not None:
            action = self.head.scores(bgr, frame)
            if self.video:
                _, action = self.action_filter.update(t, raw, action)
            frame.action_scores = action
        frame.process_ms = (time.perf_counter()-start)*1000
        if self.head is not None:
            frame.quality["backend"] = self.head.encoder.backend
        return frame

    def close(self):
        if self.model is not None:
            self.model.close()
            self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
