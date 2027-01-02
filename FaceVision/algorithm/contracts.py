"""视觉、挑战算法与交互层之间的约定。全部时间为同一视频流内的毫秒。"""
from dataclasses import dataclass
from typing import Protocol, TypeVar

ACTIONS = ("neutral", "smile", "frown", "surprise", "open", "wink", "pout")
EVENT_ACTIONS = ACTIONS[1:] + ("blink", "double_blink")
CUE_KEYS = (
    "ear_min", "ear_max", "eye_ratio", "blink_diff", "blink_min", "blink_max",
    "jaw", "gap", "width", "aspect", "brow", "brow_inner", "eye_wide",
    "brow_down", "smile", "pucker", "funnel", "press", "brow_outer", "cheek",
    "lower", "inner_gap", "upper", "nose",
)


@dataclass(frozen=True, slots=True)
class FrameSample:
    """单人单帧快照。保留无效帧及原因，避免把观测间断误当成持续保持。"""

    t_ms: int
    track_id: int | None
    label: str
    cues: dict[str, float]
    intensity: dict[str, float]
    tags: tuple[str, ...]
    calibrated: bool
    invalid: tuple[str, ...]

    @property
    def valid(self) -> bool:
        return not self.invalid


@dataclass(frozen=True, slots=True)
class ActionEvent:
    """动作起止与峰值均为观测时间，事件可能在后续帧才送达。"""

    track_id: int
    action: str
    start_ms: int
    peak_ms: int
    end_ms: int
    reason: str

    @property
    def duration_ms(self) -> int:
        return self.end_ms - self.start_ms


@dataclass(frozen=True, slots=True)
class StepSpec:
    step_id: int
    action: str
    hold_ms: int
    response_limit_ms: int
    template_id: str

    def __post_init__(self):
        if self.action not in ACTIONS[1:]:
            raise ValueError("挑战步骤只支持六个非中性动作")
        if self.step_id < 1 or self.hold_ms <= 0 or self.response_limit_ms <= 300:
            raise ValueError("步骤编号、保持时间须为正，响应时限须大于 300 ms")
        if not self.template_id.strip():
            raise ValueError("缺少模板编号")


@dataclass(frozen=True, slots=True)
class LiveState:
    phase: str
    step_id: int | None
    prompt: str
    hint: str
    progress: float
    need_ack: bool
    done: bool
    step_count: int = 0
    attempt: int = 1
    remaining_ms: int | None = None
    observed: str = ""
    feedback: tuple[str, ...] = ()
    practice: bool = False
    synthetic: bool = False


Report = TypeVar("Report", covariant=True)


class ChallengeEngine(Protocol[Report]):
    """供回放器和主循环调用的接口。后续评分器与当前数据检查器可返回不同报告。"""

    def start(self, t_ms: int) -> None: ...
    def ack_prompt(self, step_id: int, t_ms: int) -> None: ...
    def push(self, sample: FrameSample, events: tuple[ActionEvent, ...]) -> LiveState: ...
    def finish(self, t_ms: int, tail_events: tuple[ActionEvent, ...]) -> Report: ...
    def cancel(self, reason: str) -> None: ...
