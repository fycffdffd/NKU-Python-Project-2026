"""动作评价模块的公共接口，仅依赖 Python 标准库。"""
from .adapter import adapt_event, adapt_events, adapt_frame, adapt_record
from .contracts import ActionEvent, ChallengeEngine, FrameSample, LiveState, StepSpec
from .inspection import ReplayInspector
from .replay import read_events, read_frames, replay

__all__ = [
    "ActionEvent", "ChallengeEngine", "FrameSample", "LiveState", "StepSpec",
    "ReplayInspector", "adapt_event", "adapt_events", "adapt_frame", "adapt_record",
    "read_events", "read_frames", "replay",
]
