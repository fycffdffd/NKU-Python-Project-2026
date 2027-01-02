"""在事件清洗之后、目标对齐之前进行三类轨迹复核。"""
from dataclasses import replace

from .contracts import CUE_KEYS
from .expression_match import ACTIONS, signals
from .features import extract_motion


class EventReviewer:
    """缓存仅在一场内有效。结算时重新校验帧与边界，轨迹相同才复用。"""

    def __init__(self, matcher):
        self.matcher = matcher
        self.cache = {}

    def review(self, frames, event, base, end, issues):
        info = dict(original=event.action, action=event.action, start_ms=event.start_ms)

        def keep(reason):
            return event, dict(info, reason=reason)

        if event.action not in ACTIONS:
            return keep("不在三类复核范围")
        if issues or event.reason != "release":
            return keep("观察窗无效")
        if base is None or base.calibrated:
            return keep("缺少未校准的静息基线")
        try:
            motion = extract_motion(frames, event, baseline=base, feature_keys=CUE_KEYS,
                                    allow_low_confidence_gap=True, window_end_ms=end)
        except ValueError as exc:
            return keep(str(exc))
        if len(motion.delta) < 13 or not signals(motion.delta).any():
            return keep("轨迹不足 600 ms 或缺少有效变化")
        key = (event, motion.delta.tobytes())
        if key not in self.cache:
            self.cache[key] = self.matcher.predict(motion.delta)
        result = self.cache[key]
        info.update(distances=result["distances"], examples=result["examples"])
        if result["action"] == "tie":
            return keep("类别距离并列")
        info["action"] = result["action"]
        return replace(event, action=info["action"]), info
