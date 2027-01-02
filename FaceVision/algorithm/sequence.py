"""动作序列层。每个动作是一个符号，不在这里比较帧或动作得分。"""
from dataclasses import dataclass, replace
from typing import Sequence

from .contracts import ACTIONS, ActionEvent, FrameSample


@dataclass(frozen=True)
class Edit:
    op: str
    target_index: int | None
    observed_index: int | None
    cost: float


@dataclass(frozen=True)
class SequenceResult:
    cost: float
    score: float
    edits: tuple[Edit, ...]


def align_sequence(target: Sequence[str], observed: Sequence[str], *,
                   windows: Sequence[int] | None = None) -> SequenceResult:
    """加权编辑距离。windows[j] 指定第 j 个观测能匹配的目标下标，均从 0 开始。"""
    m, n = len(target), len(observed)
    if not m:
        raise ValueError("任务序列不能为空")
    if windows is not None and (len(windows) != n or
            any(type(k) is not int or not 0 <= k < m for k in windows)):
        raise ValueError("每个观测都应对应一个有效的目标窗口")

    # 后缀 DP，整数十分位消除 0.6 的浮点平局误差。按代价、负匹配数、
    # 正确配对的观测位置之和排序；再按配对、删除、插入的顺序确定唯一回溯。
    choices = [bytearray(n) for _ in range(m)]
    below = [(6 * (n - j), 0, 0) for j in range(n+1)]
    for i in range(m-1, -1, -1):
        row = [None] * n + [(10 * (m-i), 0, 0)]
        for j in range(n-1, -1, -1):
            delete, insert = below[j], row[j+1]
            # 上一窗的多做应先于本窗的漏做出现在回溯结果里。
            candidates = [(insert[0]+6, *insert[1:], 2)]
            if windows is None or windows[j] >= i:
                candidates.append((delete[0]+10, *delete[1:], 1))
            if windows is None or windows[j] == i:
                cost, matches, position = below[j+1]
                same = target[i] == observed[j]
                candidates.append((cost + (0 if same else 10), matches - int(same),
                                   position + (j if same else 0), 0))
            best = min(candidates)
            row[j], choices[i][j] = best[:3], best[3]
        below = row

    edits = []
    i = j = 0
    while i < m or j < n:
        move = 2 if i == m else 1 if j == n else choices[i][j]
        if move == 0:
            same = target[i] == observed[j]
            edits.append(Edit("match" if same else "substitute", i, j, 0. if same else 1.))
            i += 1
            j += 1
        elif move == 1:
            edits.append(Edit("delete", i, None, 1.))
            i += 1
        else:
            edits.append(Edit("insert", None, j, .6))
            j += 1
    cost = below[0][0] / 10
    return SequenceResult(cost, max(0., 100 * (m-cost) / m), tuple(edits))


def _overlap(a, b, end):
    common = min(end(a), end(b)) - max(a.start_ms, b.start_ms)
    return common * 2 > min(end(a)-a.start_ms, end(b)-b.start_ms)


def prepare_events(frames: Sequence[FrameSample], events: Sequence[ActionEvent], *,
                   window_end_ms: int | None = None):
    """不读取目标。去重、合并无复位的同动作碎片，按主标签证据筛掉重叠副标签。"""
    def end(e):
        # 只裁决窗内证据，仍返回原始事件以保留起止与峰值，供回放校验。
        return e.end_ms if window_end_ms is None else min(e.end_ms, window_end_ms-1)

    unique = {}
    for e in events:
        if e.action not in ACTIONS[1:]:
            continue
        key = (e.track_id, e.action, e.start_ms, e.end_ms)
        if key in unique and unique[key] != e:
            raise ValueError("重复事件的峰值或结束原因冲突")
        unique[key] = e
    combined = []
    for e in sorted(unique.values(), key=lambda a: (a.start_ms, a.end_ms, a.action)):
        last = combined[-1] if combined else None
        if (last and last.track_id == e.track_id and last.action == e.action
                and last.reason == e.reason == "release" and 0 <= e.start_ms-last.end_ms < 150):
            gap = [f for f in frames if last.end_ms < f.t_ms < e.start_ms]
            if all(f.valid and f.track_id == e.track_id and f.label == e.action for f in gap):
                combined[-1] = replace(last, end_ms=e.end_ms)
                continue
        combined.append(e)

    ranked = []
    for e in combined:
        samples = [s for s in frames if e.start_ms <= s.t_ms <= end(e)]
        support = 0.
        for a, b in zip(samples, samples[1:]):
            gap = b.t_ms-a.t_ms
            if gap <= 200 and a.valid and b.valid and a.track_id == b.track_id == e.track_id:
                support += gap * ((a.label == e.action) + (b.label == e.action)) / 2
        valid = [f for f in samples if f.valid and f.track_id == e.track_id]
        strength = sum(f.intensity.get(e.action, 0.) for f in valid) / max(1, len(valid))
        ranked.append((support, strength, e))
    ranked.sort(key=lambda item: (-item[0], -item[1], item[2].start_ms, item[2].action))
    kept, secondary, issues = [], [], []
    for support, _, e in ranked:
        if any(e.track_id == other.track_id and _overlap(e, other, end) for other in kept):
            secondary.append(e)
            continue
        kept.append(e)
        if e.reason != "release":
            issues.append(f"{e.start_ms} ms 动作截断（{e.reason}）")
        if support * 2 <= end(e) - e.start_ms:
            issues.append(f"{e.start_ms} ms 主标签证据不足")
    return sorted(kept, key=lambda e: e.start_ms), secondary, issues
