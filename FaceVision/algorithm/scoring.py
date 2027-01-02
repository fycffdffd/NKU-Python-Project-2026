"""单次动作的分项指标与整场综合成绩。保留未舍入的值用于计算。"""
from dataclasses import replace
from math import exp, isfinite
from statistics import fmean
from typing import Sequence

import numpy as np

from .contracts import ActionEvent, FrameSample, StepSpec
from .dynamic import score_trajectory
from .features import Baseline, extract_motion, hold_indices, normalize, robust_stats
from .templates import ActionTemplate

WEIGHTS = {"amplitude": .30, "dynamic": .30, "hold": .25, "response": .15}


def response_score(response_ms: int, limit_ms: int = 1500) -> float:
    if response_ms < 0 or limit_ms <= 300:
        raise ValueError("动作不能早于提示，响应上限须超过 300 ms")
    return 100. * max(0., min(1., (limit_ms-response_ms)/(limit_ms-300)))


def quality_score(amplitude: float, dynamic: float, hold: float,
                  response: float | None = None) -> float:
    """缺提示的自由回放将三项按 0.85 重新归一化。"""
    values = dict(amplitude=amplitude, dynamic=dynamic, hold=hold)
    if response is not None:
        values["response"] = response
    if not all(isfinite(v) and 0 <= v <= 100 for v in values.values()):
        raise ValueError("分项成绩应在 0–100 之间")
    return sum(WEIGHTS[k]*v for k, v in values.items()) / sum(WEIGHTS[k] for k in values)


def overall_score(sequence_score: float, matched_quality: Sequence[float], *,
                  complete: bool) -> float | None:
    if not complete:
        return None
    if not all(isfinite(v) and 0 <= v <= 100 for v in (sequence_score, *matched_quality)):
        raise ValueError("顺序与质量分应在 0–100 之间")
    return sequence_score / 100 * fmean(matched_quality) if matched_quality else 0.


def hold_metrics(active: Sequence[FrameSample], baseline: Baseline, template: ActionTemplate,
                 target_ms: int, *, skipped_ms: Sequence[int] = ()) -> dict:
    """仅使用原始帧。跳过的低置信度时刻可用于 DTW 插值，但不能贡献保持时间。"""
    if not active or target_ms <= 0:
        raise ValueError("需要有效观测和正保持时长")
    if template.calibration_mode != baseline.calibrated:
        raise ValueError("校准模式与模板不一致")
    mask, fallback = hold_indices(active, template.action, hold_ms=target_ms)
    selected = [f for f, keep in zip(active, mask) if keep]
    if not selected:
        raise ValueError("没有可用的保持段")
    duration = 0
    for a, b in zip(selected, selected[1:]):
        dt = b.t_ms - a.t_ms
        if dt <= 0:
            raise ValueError("保持段时间必须严格递增")
        if dt <= 200 and not any(a.t_ms < t < b.t_ms for t in skipped_ms):
            duration += dt
    z = np.stack([template.transform(f, baseline) for f in selected])
    center, spread = robust_stats(z)
    weights = np.asarray(template.weights)
    error = (center - template.hold_center) / template.tolerance
    amplitude = 100 * exp(-.5 * float(weights @ error**2))
    fluctuation = float(np.sqrt(weights @ spread**2))
    stability = 100 * exp(-fluctuation / .30)
    fraction = min(1., duration/target_ms)
    return dict(
        amplitude=amplitude, hold=stability*fraction,
        stability=stability, fluctuation=fluctuation, duration_ratio=fraction,
        hold_ms=duration, target_ms=target_ms, hold_frames=len(selected),
        hold_start_ms=selected[0].t_ms, hold_end_ms=selected[-1].t_ms,
        fallback=fallback, center=dict(zip(template.keys, center.tolist())),
        deviations=dict(zip(template.keys, error.tolist())),
    )


def score_action(frames: Sequence[FrameSample], event: ActionEvent, step: StepSpec,
                 template: ActionTemplate, baseline: Baseline, *,
                 prompt_ms: int | None = None, window_end_ms: int | None = None,
                 source_event: ActionEvent | None = None) -> dict:
    """只为配对成功的动作调用一次。错做、插入和删除由序列层处理。"""
    if event.action != step.action or template.action != step.action or template.template_id != step.template_id:
        raise ValueError("动作、步骤和模板必须一致")
    # 用原事件核验主标签和时间戳，按复核后的模板取特征。保留原始帧及各类强度。
    source = source_event or event
    if replace(source, action=event.action) != event:
        raise ValueError("复核不能修改事件时间、轨迹或结束原因")
    motion = extract_motion(frames, source, allow_low_confidence_gap=True,
                            baseline=baseline, window_end_ms=window_end_ms, feature_keys=template.keys)
    detail = hold_metrics(motion.active, baseline, template, step.hold_ms,
                          skipped_ms=motion.interpolated_ms)
    curve = normalize(motion.delta, template.scales)
    dynamic = score_trajectory(curve, template, start_ms=motion.start_ms)
    latency = None if prompt_ms is None else event.start_ms - prompt_ms
    response = None if latency is None else response_score(latency, step.response_limit_ms)
    parts = dict(amplitude=detail["amplitude"], dynamic=dynamic["score"],
                 hold=detail["hold"], response=response)
    return dict(**parts, quality=quality_score(**parts), response_ms=latency,
                hold_detail=detail, dtw_distance=dynamic["distance"],
                worst_region=dynamic["worst_region"], interpolated_ms=list(motion.interpolated_ms))
