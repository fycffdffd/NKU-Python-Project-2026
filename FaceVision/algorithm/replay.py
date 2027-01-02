"""逐帧读取 V9 导出，不载入图像。CSV 是唯一事件源，EOF 事件只交给 finish。"""
import csv
import json
from collections.abc import Iterator
from pathlib import Path
from typing import TypeVar

from .adapter import adapt_event, adapt_record, integer
from .contracts import ActionEvent, ChallengeEngine, FrameSample

T = TypeVar("T")


def read_frames(path: Path) -> Iterator[FrameSample]:
    previous = -1
    with path.open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            try:
                sample = adapt_record(json.loads(line))
                if sample.t_ms <= previous:
                    raise ValueError("timestamp_ms 必须严格递增")
                previous = sample.t_ms
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
            yield sample
    if previous < 0:
        raise ValueError(f"{path.name}: 没有帧记录")


def _csv_rows(path, required):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            missing = required.difference(reader.fieldnames or ())
            if missing:
                raise ValueError(f"{path.name}: 缺少列 {', '.join(sorted(missing))}")
            for row in reader:
                if None in row or None in row.values():
                    raise ValueError(f"{path.name}:{reader.line_num}: CSV 列数不符")
                yield reader.line_num, row
        except csv.Error as exc:
            raise ValueError(f"{path.name}:{reader.line_num}: {exc}") from exc


def read_events(path: Path) -> list[ActionEvent]:
    """V9 同时存在多种动作，文件写入顺序未必是结束时间顺序。"""
    required = {"track_id", "action", "start_ms", "peak_ms", "end_ms", "reason"}
    seen = {}
    for line_number, row in _csv_rows(path, required):
        try:
            event = adapt_event(row)
            key = (event.track_id, event.action, event.start_ms, event.end_ms)
            if key in seen and seen[key] != event:
                raise ValueError("重复事件的峰值或结束原因冲突")
            seen[key] = event
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
    return sorted(seen.values(), key=lambda e: (e.end_ms, e.start_ms, e.track_id, e.action))


def _read_prompts(path: Path) -> list[tuple[int, int]]:
    if not path.exists():
        return []
    result = []
    seen = set()
    for line_number, row in _csv_rows(path, {"step_id", "shown_ms"}):
        try:
            step = integer(row["step_id"], "step_id", 1)
            shown = integer(row["shown_ms"], "shown_ms")
            attempt = integer(row.get("attempt", 1), "attempt", 1)
            if (attempt > 2 or (step, attempt) in seen
                    or (attempt == 2 and (not result or result[-1][0] != step))):
                raise ValueError("同一步只能紧接着补测一次，需显式标注 attempt=2")
            if result and shown <= result[-1][1]:
                raise ValueError("shown_ms 必须严格递增")
            seen.add((step, attempt))
            result.append((step, shown))
        except ValueError as exc:
            raise ValueError(f"{path.name}:{line_number}: {exc}") from exc
    return result


def replay(directory: str | Path, engine: ChallengeEngine[T]) -> T:
    """按流内时间驱动消费者。CSV 没有实际送达时间，普通事件按 end_ms 归并。

    保留事件和边界索引，逐行释放图像特征。帧数再多也不缓存整段 JSONL。
    """
    root = Path(directory)
    events = read_events(root / "events.csv")
    prompts = _read_prompts(root / "prompts.csv")
    tail = tuple(e for e in events if e.reason == "eof")
    normal = [e for e in events if e.reason != "eof"]
    # 三个关键时刻都必须来自这条轨迹，防止混用两次导出的文件。
    boundaries = {(e.track_id, t) for e in events for t in (e.start_ms, e.peak_ms, e.end_ms)}
    event_index = prompt_index = 0
    last = None
    try:
        for sample in read_frames(root / "frames.jsonl"):
            now = sample.t_ms
            if last is None:
                if prompts and prompts[0][1] < now:
                    raise ValueError("prompts.csv: 提示时间早于首帧")
                engine.start(now)
            last = now
            boundaries.discard((sample.track_id, now))
            while prompt_index < len(prompts) and prompts[prompt_index][1] <= now:
                engine.ack_prompt(*prompts[prompt_index])
                prompt_index += 1
            begin = event_index
            while event_index < len(normal) and normal[event_index].end_ms <= now:
                event_index += 1
            engine.push(sample, tuple(normal[begin:event_index]))

        if boundaries:
            track, t = min(boundaries)
            raise ValueError(f"events.csv: 轨迹 {track} 在 {t} ms 没有对应帧")
        if prompt_index != len(prompts):
            raise ValueError("prompts.csv: 提示时间超过末帧")
        return engine.finish(last, tail)
    except Exception:
        if last is not None:
            engine.cancel("replay_error")
        raise
