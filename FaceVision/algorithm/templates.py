"""多次示范的尺度估计、代表轨迹选择与可复用的模板文件。"""
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from .contracts import FrameSample
from .dtw import distance, shape_curve
from .features import (DT_MS, RATIOS, SPECS, Baseline, Demonstration,
                       normalize, robust_stats)

SCHEMA_VERSION = 1
FEATURE_VERSION = "v9-adjusted-relative-1"


def _medoid(curves, weights):
    """只比较形状，保存的原轨迹仍保留动作幅度。"""
    shapes = [shape_curve(x, weights) for x in curves]
    total = np.zeros(len(shapes))
    for i, x in enumerate(shapes):
        for j in range(i):
            d = distance(x, shapes[j], weights)
            total[i] += d
            total[j] += d
    return int(total.argmin())


@dataclass(frozen=True)
class ActionTemplate:
    action: str
    template_id: str
    keys: tuple[str, ...]
    weights: tuple[float, ...]
    scales: tuple[float, ...]
    hold_center: tuple[float, ...]
    tolerance: tuple[float, ...]
    trajectory: tuple[tuple[float, ...], ...]
    dt_ms: int
    hold_ms: int
    sample_count: int
    representative_index: int
    fallback_count: int
    calibration_mode: bool
    source: str

    def __post_init__(self):
        spec = SPECS.get(self.action)
        if spec is None or self.keys != spec.keys:
            raise ValueError("模板动作或特征顺序不匹配")
        if not isinstance(self.template_id, str) or not self.template_id.strip():
            raise ValueError("缺少 template_id")
        if self.source not in ("synthetic", "v9_export") or type(self.calibration_mode) is not bool:
            raise ValueError("模板的来源或校准模式错误")
        counts = (self.sample_count, self.representative_index, self.fallback_count,
                  self.hold_ms, self.dt_ms)
        if (any(type(v) is not int for v in counts) or self.dt_ms != DT_MS or self.hold_ms <= 0
                or not 0 <= self.representative_index < self.sample_count
                or not 0 <= self.fallback_count <= self.sample_count):
            raise ValueError("模板的样本数、代表索引或时间参数错误")
        if len(self.trajectory) < 2:
            raise ValueError("模板轨迹过短")
        for vector in (self.weights, self.scales, self.hold_center, self.tolerance, *self.trajectory):
            if (len(vector) != len(self.keys)
                    or any(type(v) not in (float, int) for v in vector)
                    or not np.isfinite(vector).all()):
                raise ValueError("模板向量维数不符或含非有限值")
        if (min(self.weights) < 0 or not np.isclose(sum(self.weights), 1)
                or min(self.scales) <= 0 or min(self.tolerance) <= 0):
            raise ValueError("模板权重、尺度或容差无效")
        if np.max(np.abs(self.trajectory)) > 3 or np.max(np.abs(self.hold_center)) > 3:
            raise ValueError("模板数值超出归一化范围")

    def transform(self, sample: FrameSample, baseline: Baseline) -> np.ndarray:
        """评估端仅采集自己的静息基线，复用示范集的尺度。"""
        if baseline.calibrated != self.calibration_mode:
            raise ValueError("用户与模板的校准模式不同")
        return normalize(baseline.delta(sample, self.keys), self.scales)


def build_template(demos: Sequence[Demonstration], *, source: str, template_id: str) -> ActionTemplate:
    if not demos:
        raise ValueError("没有可用示范")
    first = demos[0]
    if any(d.action != first.action or d.calibrated != first.calibrated for d in demos):
        raise ValueError("同一模板的示范必须是同一动作和校准模式")
    spec = SPECS[first.action]
    # 示范公共尺度，噪声独立按各自的静息窗口估计，再取中位数。
    p90 = np.percentile(np.abs(np.vstack([d.delta for d in demos])), 90, axis=0)
    noise = np.median([d.noise for d in demos], axis=0)
    floor = [.02 if k in RATIOS else .05 for k in spec.keys]
    scales = np.maximum(np.maximum(p90, 3 * noise), floor)
    curves = [normalize(d.delta, scales) for d in demos]
    hold = np.stack([normalize(d.hold_delta, scales) for d in demos])
    center, spread = robust_stats(hold)
    index = _medoid(curves, np.array(spec.weights))
    return ActionTemplate(
        action=first.action, template_id=template_id, keys=spec.keys, weights=spec.weights,
        scales=tuple(scales.tolist()), hold_center=tuple(center.tolist()),
        tolerance=tuple(np.maximum(.20, spread).tolist()),
        trajectory=tuple(map(tuple, curves[index].tolist())), dt_ms=DT_MS,
        hold_ms=spec.hold_ms, sample_count=len(demos), representative_index=index,
        fallback_count=sum(d.fallback for d in demos), calibration_mode=first.calibrated,
        source=source,
    )


def _check_bank(templates):
    if not templates or len({t.action for t in templates}) != len(templates):
        raise ValueError("模板库为空或含重复动作")
    if len({t.template_id for t in templates}) != len(templates):
        raise ValueError("模板编号重复")
    if len({(t.source, t.calibration_mode) for t in templates}) != 1:
        raise ValueError("同一库不能混用来源或校准模式")


def save_templates(path: str | Path, templates: Sequence[ActionTemplate]) -> None:
    _check_bank(templates)
    payload = {"schema_version": SCHEMA_VERSION, "feature_version": FEATURE_VERSION,
               "templates": [asdict(t) for t in templates]}
    text = json.dumps(payload, ensure_ascii=False, allow_nan=False, indent=2)
    path = Path(path)
    if path.suffix.lower() != ".json":
        raise ValueError("模板库路径需以 .json 结尾")
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8") as stream:
        stream.write(text + "\n")


def load_templates(path: str | Path) -> dict[str, ActionTemplate]:
    data = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if (not isinstance(data, dict) or type(data.get("schema_version")) is not int
            or data["schema_version"] != SCHEMA_VERSION
            or data.get("feature_version") != FEATURE_VERSION
            or not isinstance(data.get("templates"), list)):
        raise ValueError("模板库格式或特征版本不匹配")
    templates = []
    for i, raw in enumerate(data["templates"], 1):
        try:
            for k in ("keys", "weights", "scales", "hold_center", "tolerance"):
                raw[k] = tuple(raw[k])
            raw["trajectory"] = tuple(map(tuple, raw["trajectory"]))
            templates.append(ActionTemplate(**raw))
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            raise ValueError(f"第 {i} 个模板无效: {exc}") from exc
    _check_bank(templates)
    return {t.action: t for t in templates}
