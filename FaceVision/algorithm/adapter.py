"""FaceVision V9 单人输入适配。只复制评分所需的字段，不加载视觉模型。"""
from collections.abc import Iterable, Mapping
from math import isfinite
from typing import Protocol

from .contracts import ACTIONS, CUE_KEYS, EVENT_ACTIONS, ActionEvent, FrameSample


class VisionFrame(Protocol):
    timestamp_ms: int
    detected: bool
    quality: dict


def integer(value, field: str, minimum: int = 0) -> int:
    """CSV 给出十进制字符串，实时与 JSON 接口给出整数。拒绝静默截断。"""
    if isinstance(value, str) and value.isdecimal():
        value = int(value)
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} 必须是 ≥ {minimum} 的整数")
    return value


def _strings(value, name):
    if not isinstance(value, (tuple, list)) or not all(isinstance(s, str) for s in value):
        raise ValueError(f"{name} 必须是字符串列表")
    return tuple(value)


def _values(raw, keys, field, invalid):
    if not isinstance(raw, Mapping):
        raise ValueError(f"{field} 必须是对象")
    values = {}
    for name in keys:
        if name not in raw:
            continue
        v = raw[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not isfinite(v):
            invalid.append(f"invalid_{field}")
            continue
        values[name] = float(v)
    return values


def _sample(timestamp, detected, q, label):
    t = integer(timestamp, "timestamp_ms")
    if type(detected) is not bool or not isinstance(q, Mapping):
        raise ValueError("需要布尔值 detected 和对象 quality")
    if not detected:
        return FrameSample(t, None, "no_face", {}, {}, (), False, ("no_face",))
    if label not in (*ACTIONS, "uncertain"):
        raise ValueError("检测到人脸时需要 V9 的 prediction 主标签")

    track = q.get("track_id")
    bad = list(_strings(q.get("rejection", ()), "rejection"))
    if track is None:
        bad.append("missing_track")
    else:
        track = integer(track, "track_id", 1)
    if label == "uncertain":
        bad.append("uncertain")
    for key in ("calibrating", "partial", "occlusion_risk", "both_closed", "calibrated"):
        if type(q.get(key, False)) is not bool:
            raise ValueError(f"{key} 必须是布尔值")
        if key != "calibrated" and q.get(key):
            bad.append(key)
    if "continuity_ms" in q:
        bad.append("carried")

    cues = _values(q.get("adjusted", {}), CUE_KEYS, "cues", bad)
    if len(cues) != len(CUE_KEYS):
        bad.append("missing_cues")
    intensity = _values(q.get("intensity", {}), ACTIONS, "intensity", bad)
    tags = _strings(q.get("tags", ()), "tags")
    return FrameSample(t, track, label, cues, intensity, tags,
                       q.get("calibrated", False), tuple(dict.fromkeys(bad)))


def adapt_frame(result: VisionFrame, label: str) -> FrameSample:
    """实时路径由调用方提供 vision.reference.predict(result)，不要用 tags 替代。"""
    return _sample(result.timestamp_ms, result.detected, result.quality, label)


def adapt_record(record: Mapping) -> FrameSample:
    """单人 --export 的一条 JSON 记录。事件始终另行提供。"""
    if not isinstance(record, Mapping):
        raise ValueError("帧记录必须是 JSON 对象")
    if "faces" in record:
        raise ValueError("只支持单人导出，请用 --faces 1 重新导出")
    return _sample(record.get("timestamp_ms"), record.get("detected"),
                   record.get("quality"), record.get("prediction"))


def adapt_event(row: Mapping) -> ActionEvent:
    """接受 model.events 的字典或 csv.DictReader 的一行。"""
    if not isinstance(row, Mapping):
        raise ValueError("事件必须是对象")
    action, reason = row.get("action"), row.get("reason")
    if action not in EVENT_ACTIONS:
        raise ValueError("未知事件 action")
    if reason not in ("release", "lost", "quality", "gap", "resize", "reopen", "eof"):
        raise ValueError("未知事件 reason")
    start, peak, end = (integer(row.get(k), k) for k in ("start_ms", "peak_ms", "end_ms"))
    if not start <= peak <= end:
        raise ValueError("事件时间须满足 start_ms ≤ peak_ms ≤ end_ms")
    if "duration_ms" in row and integer(row["duration_ms"], "duration_ms") != end - start:
        raise ValueError("duration_ms 与事件起止时间不符")
    return ActionEvent(integer(row.get("track_id"), "track_id", 1),
                       action, start, peak, end, reason)


def adapt_events(rows: Iterable[Mapping]) -> tuple[ActionEvent, ...]:
    """逐批转换；跨批去重由拥有整场数据的回放器处理。"""
    return tuple(adapt_event(row) for row in rows)
