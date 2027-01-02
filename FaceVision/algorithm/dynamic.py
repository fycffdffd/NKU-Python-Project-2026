"""把单个动作与同类模板比较。动态分描述形状，幅度和稳定性留给独立分项。"""
from dataclasses import asdict
from typing import Sequence

import numpy as np

from .contracts import ActionEvent, FrameSample
from .dtw import align, shape_curve
from .features import extract_motion, normalize
from .templates import ActionTemplate

PHASES = ("onset", "hold", "release")


def _phases(reference, weights):
    """模板加权范数峰值附近连续 ≥80% 的区间为保持段，前后为起势、回落。"""
    energy = np.sqrt((reference ** 2) @ weights)
    peak = int(energy.argmax())
    if energy[peak] <= 1e-12:
        raise ValueError("参考轨迹没有可比较的动作变化")
    high = energy >= .8 * energy[peak]
    left = right = peak
    while left and high[left-1]:
        left -= 1
    while right+1 < len(high) and high[right+1]:
        right += 1
    return np.array([0] * left + [1] * (right-left+1) + [2] * (len(high)-right-1))


def _diagnose(x, y, path, keys, weights, start_ms, dt_ms):
    i, j = np.asarray(path).T
    residual = x[i] - y[j]
    squared = weights * residual ** 2
    local = np.sqrt(squared.sum(axis=1))
    # 把每格欧氏距离按各维平方误差比例分摊。所有维的贡献合计恰好为形状距离。
    shares = np.divide(squared, local[:, None], out=np.zeros_like(squared),
                       where=local[:, None] > 0)
    features = {k: float(v) for k, v in zip(keys, shares.mean(axis=0))}
    phases = _phases(y, weights)[j]
    phase_errors = {}
    for index, name in enumerate(PHASES):
        part = local[phases == index]
        if part.size:
            phase_errors[name] = float(part.mean())

    # 每个用户时刻只算一次。若它匹配了多个模板点，取对应格子的平均偏差。
    count = np.bincount(i, minlength=len(x))
    per_frame = np.bincount(i, weights=local) / count
    peak = int(per_frame.argmax())
    worst = None
    if per_frame[peak] > 1e-10:
        left = right = peak
        threshold = per_frame[peak] * .5
        while left and per_frame[left-1] >= threshold:
            left -= 1
        while right+1 < len(x) and per_frame[right+1] >= threshold:
            right += 1
        region = (left <= i) & (i <= right)
        # 在该区间等权汇总用户帧的各特征贡献，定位主导偏差与方向。
        k = int((shares[region] / count[i[region], None]).sum(axis=0).argmax())
        peak_pair = int(np.argmax(np.where(region, shares[:, k], -1.)))
        worst = {
            "start_ms": start_ms + left * dt_ms,
            "end_ms": start_ms + right * dt_ms,
            "peak_ms": start_ms + peak * dt_ms,
            "feature": keys[k],
            "feature_peak_ms": start_ms + int(i[peak_pair]) * dt_ms,
            "template_ms": int(j[peak_pair]) * dt_ms,
            "phase": PHASES[phases[peak_pair]],
            "signed_error": float(residual[peak_pair, k]),
            "observed": float(x[i[peak_pair], k]),
            "reference": float(y[j[peak_pair], k]),
        }
    return {
        "local_costs": local.tolist(),
        "frame_errors": per_frame.tolist(),
        "feature_contributions": features,
        "phase_mean_errors": phase_errors,
        "worst_phase": max(phase_errors, key=phase_errors.get) if worst else None,
        "dominant_feature": max(features, key=features.get) if worst else None,
        "worst_region": worst,
    }


def score_trajectory(trajectory, template: ActionTemplate, *, start_ms=0,
                     band=None, penalty=.02, sigma=.50) -> dict:
    """输入为按模板字段、尺度和采样间隔处理的 z 矩阵。返回可直接写入 JSON 的结果。"""
    if type(start_ms) is not int or start_ms < 0:
        raise ValueError("轨迹起点必须是非负整数毫秒")
    w = np.asarray(template.weights)
    x = shape_curve(trajectory, w)
    y = shape_curve(template.trajectory, w)
    if len(x) < 2:
        raise ValueError("动态评分至少需要两个采样点")
    match = align(x, y, w, band=band, penalty=penalty, sigma=sigma)
    details = _diagnose(x, y, match.path, template.keys, w, start_ms, template.dt_ms)
    # 将模板在相对进度上等距插值到用户长度，作为无时间规整的对照。
    grid = np.linspace(0., len(y)-1, len(x))
    linear = np.column_stack([np.interp(grid, np.arange(len(y)), col) for col in y.T])
    straight = float(np.sqrt(((x - linear) ** 2) @ w).mean())
    return {
        "action": template.action, "template_id": template.template_id,
        "template_source": template.source, "keys": list(template.keys),
        "start_ms": start_ms, "dt_ms": template.dt_ms,
        "user_shape": x.tolist(), "template_shape": y.tolist(),
        "score": match.score, "distance": match.distance, "total_cost": match.total_cost,
        "linear_distance": straight, "sigma": sigma, "band": match.band, "penalty": penalty,
        "stretch_steps": match.stretch_steps, "stretch_cost": match.stretch_cost,
        "path": [list(pair) for pair in match.path], **details,
    }


def score_event(frames: Sequence[FrameSample], event: ActionEvent,
                template: ActionTemplate, **options) -> dict:
    """面向 V9 回放或完整事件缓存。数据不足时抛出 ValueError，不能当作零分。"""
    if event.action != template.action:
        raise ValueError("事件类别与模板不一致，不能计算同类动态分")
    motion = extract_motion(frames, event, allow_low_confidence_gap=True)
    if motion.base.calibrated != template.calibration_mode:
        raise ValueError("校准模式与模板不符")
    z = normalize(motion.delta, template.scales)
    report = score_trajectory(z, template, start_ms=motion.start_ms, **options)
    report.update(event=asdict(event), valid_samples=len(motion.active),
                  interpolated_ms=list(motion.interpolated_ms))
    return report
