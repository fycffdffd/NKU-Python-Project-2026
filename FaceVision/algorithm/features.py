"""按动作选特征，独立估计每名参与者的静息基线。时间单位为毫秒。"""
from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from .contracts import CUE_KEYS, ActionEvent, FrameSample

DT_MS = 50
MAX_GAP_MS = 150
CONTEXT_MS = 250
REST_MS = 1500
RATIOS = {"ear_min", "ear_max", "eye_ratio", "gap", "width", "aspect", "brow", "inner_gap"}


@dataclass(frozen=True)
class ActionSpec:
    keys: tuple[str, ...]
    weights: tuple[float, ...]
    hold_ms: int = 1200


SPECS = {
    "smile": ActionSpec(("smile", "width", "cheek", "gap"), (.50, .20, .20, .10)),
    "frown": ActionSpec(("brow_down", "brow", "inner_gap", "ear_max"), (.45, .25, .20, .10)),
    "surprise": ActionSpec(("brow_inner", "brow_outer", "eye_wide", "gap", "jaw"),
                           (.25, .15, .25, .20, .15)),
    "open": ActionSpec(("gap", "jaw", "width", "brow_inner", "eye_wide"),
                       (.40, .30, .10, .10, .10)),
    "wink": ActionSpec(("blink_diff", "eye_ratio", "ear_max", "blink_min"),
                       (.40, .30, .20, .10), hold_ms=400),
    "pout": ActionSpec(("pucker", "width", "funnel", "gap"), (.50, .25, .15, .10)),
}


def robust_stats(matrix):
    """每列中位数与按正态分布标定的 MAD，输入为样本 × 特征。"""
    center = np.median(matrix, axis=0)
    return center, 1.4826 * np.median(np.abs(matrix - center), axis=0)


def _values(sample, keys):
    try:
        x = np.array([sample.cues[k] for k in keys], dtype=float)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("缺少有效动作特征") from exc
    if x.shape != (len(keys),) or not np.isfinite(x).all():
        raise ValueError("动作特征必须是有限数值")
    return x


@dataclass(frozen=True)
class Baseline:
    track_id: int
    calibrated: bool
    center: dict[str, float]
    noise: dict[str, float]
    start_ms: int
    end_ms: int

    def delta(self, sample: FrameSample, keys: Sequence[str]) -> np.ndarray:
        if not sample.valid:
            raise ValueError(f"无效帧 {sample.t_ms} ms: {sample.invalid}")
        if sample.track_id != self.track_id or sample.calibrated != self.calibrated:
            raise ValueError("轨迹或校准模式已变，请重新采集静息基线")
        return _values(sample, keys) - [self.center[k] for k in keys]


def fit_baseline(samples: Iterable[FrameSample]) -> Baseline:
    """取第一个连续合格的静息窗口。无效帧、换轨、校准切换或断流会重新计时。"""
    window = []
    last = -1
    for s in samples:
        if s.t_ms <= last:
            raise ValueError("时间戳须严格递增")
        last = s.t_ms
        if not s.valid or s.track_id is None or s.label != "neutral" or set(s.tags) - {"neutral"}:
            window.clear()
            continue
        if window and (s.t_ms - window[-1].t_ms > 200 or s.track_id != window[-1].track_id
                       or s.calibrated != window[-1].calibrated):
            window.clear()
        window.append(s)
        if len(window) >= 10 and s.t_ms - window[0].t_ms >= REST_MS:
            center, noise = robust_stats(np.array([_values(f, CUE_KEYS) for f in window]))
            return Baseline(s.track_id, s.calibrated, dict(zip(CUE_KEYS, center.tolist())),
                            dict(zip(CUE_KEYS, noise.tolist())), window[0].t_ms, s.t_ms)
    raise ValueError("缺少连续 1500 ms 且至少 10 帧的有效中性表情")


def normalize(delta, scales):
    """尺度仅来自示范库；不使用待评用户的最大动作反推尺度。"""
    data, scale = np.asarray(delta, float), np.asarray(scales, float)
    if (data.ndim not in (1, 2) or scale.shape != (data.shape[-1],)
            or not np.isfinite(data).all() or not np.isfinite(scale).all()
            or (scale <= 0).any()):
        raise ValueError("归一化要求有限特征与同维正尺度")
    return np.clip(data / scale, -3., 3.)


@dataclass(frozen=True)
class Demonstration:
    action: str
    calibrated: bool
    delta: np.ndarray       # 已按 DT_MS 采样，仍保留原始量纲
    hold_delta: np.ndarray  # 保持段各维中位数
    noise: np.ndarray
    fallback: bool


def hold_indices(active, action, *, hold_ms=None):
    """取峰值所在的连续高强度段，限制最大长度。缺少可靠强度时取中间一半。"""
    times = np.array([s.t_ms for s in active])
    levels = np.array([s.intensity.get(action, np.nan) for s in active])
    if np.isfinite(levels).all() and levels.max() > 0:
        peak = int(levels.argmax())
        strong = levels >= .8 * levels[peak]
        left = right = peak
        while left and strong[left - 1]:
            left -= 1
        while right + 1 < len(times) and strong[right + 1]:
            right += 1
        # 计分时单个峰值只提供幅度证据，不能把中间半段误算成保持。
        if right > left or hold_ms is not None:
            cap = SPECS[action].hold_ms if hold_ms is None else hold_ms
            start = max(times[left], min(times[peak] - cap / 2, times[right] - cap))
            return (times >= start) & (times <= min(times[right], start + cap)), False
    lo, hi = np.percentile(times, [25, 75])
    if hold_ms is not None and hi - lo > hold_ms:
        mid = (lo+hi)/2
        lo, hi = mid - hold_ms/2, mid + hold_ms/2
    return (times >= lo) & (times <= hi), True


@dataclass(frozen=True)
class Motion:
    start_ms: int
    base: Baseline
    delta: np.ndarray
    active: tuple[FrameSample, ...]
    interpolated_ms: tuple[int, ...]


def extract_motion(frames: Sequence[FrameSample], event: ActionEvent, *,
                   allow_low_confidence_gap: bool = False,
                   baseline: Baseline | None = None,
                   window_end_ms: int | None = None,
                   feature_keys: Sequence[str] | None = None) -> Motion:
    """模板与待评动作共用时窗。评分时只可跨越同一动作内部短暂的低置信度。"""
    if event.action not in SPECS or event.reason != "release":
        raise ValueError("仅接受六类主动动作自然结束的 release 事件")
    times = np.array([s.t_ms for s in frames])
    if np.any(np.diff(times) <= 0):
        raise ValueError("时间戳须严格递增")
    i, j = np.searchsorted(times, [event.start_ms, event.end_ms])
    if (j >= len(frames) or j <= i or times[i] != event.start_ms or times[j] != event.end_ms
            or event.peak_ms not in times[i:j+1]):
        raise ValueError("事件起止或峰值时间与帧记录不符")

    # 仅在当前连续轨迹、同一校准状态内向前找静息样本，可复用同一场开头的基线。
    if baseline is None:
        start = i
        while start > 0:
            prev = frames[start - 1]
            if (prev.track_id != event.track_id or prev.calibrated != frames[i].calibrated
                    or times[start] - prev.t_ms > 400):
                break
            start -= 1
        base = fit_baseline(frames[start:i])
    else:
        base = baseline
        if event.track_id != base.track_id or event.start_ms < base.end_ms:
            raise ValueError("事件与本场静息基线不匹配")
    if window_end_ms is not None:
        j = min(j, int(np.searchsorted(times, window_end_ms)) - 1)
    active = tuple(frames[i:j+1])
    skipped = set()
    if allow_low_confidence_gap:
        for f in active[1:-1]:
            if (f.invalid and set(f.invalid) <= {"uncertain", "confidence"}
                    and f.track_id == event.track_id and f.calibrated == base.calibrated):
                skipped.add(f.t_ms)
        active = tuple(f for f in active if f.t_ms not in skipped)
    if len(active) < (3 if event.action == "wink" else 5):
        raise ValueError("动作原始帧不足")
    if sum(f.label == event.action for f in active) * 2 <= len(active):
        raise ValueError("主标签与示范动作不一致，请人工复核")
    left, right = i, j
    while left and times[i] - times[left-1] <= CONTEXT_MS:
        f = frames[left-1]
        if not f.valid or f.label != "neutral" or set(f.tags) - {"neutral"}:
            break
        left -= 1
    while (right + 1 < len(frames) and times[right+1] - times[j] <= CONTEXT_MS
           and (window_end_ms is None or times[right+1] < window_end_ms)):
        f = frames[right+1]
        if not f.valid or f.label != "neutral" or set(f.tags) - {"neutral"}:
            break
        right += 1
    # 独立示范和第三阶段仍要求双侧复位。整场计分只取观测到的边界，不借相邻动作补齐。
    if baseline is None and (left == i or right == j):
        raise ValueError("动作前后 250 ms 内均需有中性复位帧")
    observed = [f for f in frames[left:right+1] if f.t_ms not in skipped]
    ticks = np.array([f.t_ms for f in observed])
    if np.diff(ticks).max() > MAX_GAP_MS:
        raise ValueError("动作帧间隔超过 150 ms，不能插值")
    keys = SPECS[event.action].keys if feature_keys is None else feature_keys
    delta = np.stack([base.delta(s, keys) for s in observed])
    grid = np.arange(ticks[0], ticks[-1] + 1, DT_MS)
    curve = np.column_stack([np.interp(grid, ticks, col) for col in delta.T])
    return Motion(int(ticks[0]), base, curve, active, tuple(sorted(skipped)))


def extract_demo(frames: Sequence[FrameSample], event: ActionEvent) -> Demonstration:
    """从一段有明确标签且已复位的单人演示中提取轨迹，拒绝拼接别人的基线。"""
    motion = extract_motion(frames, event)
    keys = SPECS[event.action].keys
    noise = np.array([motion.base.noise[k] for k in keys])
    mask, fallback = hold_indices(motion.active, event.action)
    hold = np.median([motion.base.delta(f, keys) for f, keep in zip(motion.active, mask)
                      if keep], axis=0)
    if not np.any(np.abs(hold) > np.maximum(3 * noise, 1e-6)):
        raise ValueError("动作变化没有超过静息噪声")
    return Demonstration(event.action, motion.base.calibrated, motion.delta, hold, noise, fallback)
