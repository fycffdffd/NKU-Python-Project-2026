"""第一阶段的回放消费者：检查数据质量和事件，尚不计算动作成绩。"""
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict

from .contracts import ActionEvent, FrameSample, LiveState


class ReplayInspector:
    def __init__(self, on_frame: Callable[[FrameSample, tuple[ActionEvent, ...]], None] | None = None):
        self.on_frame = on_frame
        self.first_ms = None
        self.previous = None
        self.labels = Counter()
        self.reasons = Counter()
        self.tracks = set()
        self.valid_frames = 0
        self.valid_ms = 0
        self.events = []
        self.prompts = []
        self.report = None
        self.cancelled = None

    def start(self, t_ms: int) -> None:
        if self.first_ms is not None:
            raise RuntimeError("每场回放需创建新的 ReplayInspector")
        self.first_ms = t_ms

    def ack_prompt(self, step_id: int, t_ms: int) -> None:
        self.prompts.append({"step_id": step_id, "shown_ms": t_ms})

    def push(self, sample: FrameSample, events: tuple[ActionEvent, ...]) -> LiveState:
        if self.first_ms is None or self.report is not None or self.cancelled is not None:
            raise RuntimeError("当前没有进行中的回放")
        self.events.extend(events)
        if sample.track_id is not None:
            self.tracks.add(sample.track_id)
        self.labels[sample.label] += 1
        self.reasons.update(sample.invalid)
        self.valid_frames += int(sample.valid)
        prev = self.previous
        if prev is not None:
            dt = sample.t_ms - prev.t_ms
            if dt <= 0:
                raise ValueError("帧时间必须严格递增")
            if (dt <= 200 and prev.valid and sample.valid
                    and prev.track_id == sample.track_id
                    and prev.calibrated == sample.calibrated):
                self.valid_ms += dt
        self.previous = sample
        if self.on_frame:
            self.on_frame(sample, events)
        step = self.prompts[-1]["step_id"] if self.prompts else None
        return LiveState("replay", step, sample.label, ", ".join(sample.invalid), 0., False, False)

    def finish(self, t_ms: int, tail_events: tuple[ActionEvent, ...]) -> dict:
        if self.report is not None:
            return self.report
        if self.previous is None or self.cancelled is not None:
            raise RuntimeError("没有可完成的回放")
        self.events.extend(tail_events)
        ordered = sorted(self.events, key=lambda e: (e.start_ms, e.end_ms, e.track_id, e.action))
        span = t_ms - self.first_ms
        self.report = {
            "schema_version": 1,
            "mode": "inspection",
            "first_ms": self.first_ms,
            "last_ms": t_ms,
            "duration_ms": span,
            "frames": sum(self.labels.values()),
            "valid_frames": self.valid_frames,
            "valid_ms": self.valid_ms,
            "coverage": self.valid_ms / span if span else None,
            "track_ids": sorted(self.tracks),
            "label_counts": dict(self.labels),
            "invalid_reasons": dict(self.reasons),
            "prompts": self.prompts,
            "events": [asdict(e) for e in ordered],
            "eof_events": len(tail_events),
        }
        return self.report

    def cancel(self, reason: str) -> None:
        self.cancelled = reason
        self.previous = None
        self.events.clear()
