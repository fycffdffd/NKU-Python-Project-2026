"""整场结算。提示模式按窗口对齐，自由回放在整条序列上对齐。"""
from dataclasses import asdict
from statistics import fmean
from typing import Sequence

from .contracts import ActionEvent, FrameSample, LiveState, StepSpec
from .features import SPECS, fit_baseline
from .feedback import feedback
from .review import EventReviewer
from .scoring import WEIGHTS, overall_score, score_action
from .sequence import align_sequence, prepare_events
from .templates import ActionTemplate


def make_plan(actions, templates, *, response_limit_ms=1500):
    """相同动作可重复，每次分配独立的步骤编号。"""
    result = []
    for i, action in enumerate(actions, 1):
        if action not in SPECS:
            raise ValueError(f"未知挑战动作 {action}")
        t = templates.get(action)
        result.append(StepSpec(i, action, t.hold_ms if t else SPECS[action].hold_ms,
                               response_limit_ms, t.template_id if t else "sequence-only"))
    return result


def coverage(frames, start, end):
    """按原始时间积分。首尾缺失及不连续的观测均不算有效时间。"""
    if end <= start:
        raise ValueError("观察窗时长须为正")
    valid_ms = 0
    last_valid = start
    gap = 0
    prev = None
    for s in frames:
        if not start <= s.t_ms <= end:
            continue
        if s.valid:
            gap = max(gap, s.t_ms - last_valid)
            last_valid = s.t_ms
            if (prev and prev.valid and s.track_id == prev.track_id
                    and s.calibrated == prev.calibrated and s.t_ms-prev.t_ms <= 200):
                valid_ms += s.t_ms-prev.t_ms
        prev = s
    return valid_ms / (end-start), max(gap, end-last_valid)


def _window(frames, events, start, end, guided):
    ratio, gap = coverage(frames, start, end)
    scoped = [e for e in events if start <= e.start_ms < end or (not guided and e.start_ms == end)]
    kept, secondary, issues = prepare_events(frames, scoped, window_end_ms=end if guided else None)
    if ratio < .70:
        issues.append("有效时间占比低于 70%")
    if gap > 400:
        issues.append("连续缺测超过 400 ms")
    if guided and frames[-1].t_ms < end - 200:
        issues.append("观察窗未录完")
    if guided and any(e.action in SPECS and e.start_ms < start <= e.end_ms for e in events):
        issues.append("提示前已有动作，需复位")
    if not kept and any(f.valid and f.label == "wink" and start <= f.t_ms < end for f in frames):
        issues.append("检测到单眼动作但未形成有效事件")
    return kept, dict(start_ms=start, end_ms=end, coverage=ratio, max_gap_ms=gap,
                      secondary=[asdict(e) for e in secondary], issues=issues)


def _guided_windows(plan, prompts):
    """同一步可有一次显式补测。每个事件只能归属一个互不重叠的窗口。"""
    windows = [[] for _ in plan]
    index = -1
    previous_end = -1
    for step_id, t in prompts:
        if index+1 < len(plan) and plan[index+1].step_id == step_id:
            index += 1
        elif index < 0 or plan[index].step_id != step_id or len(windows[index]) != 1:
            raise ValueError("提示顺序与计划不一致或重复补测")
        if t < previous_end:
            raise ValueError("相邻提示的观察窗不能重叠")
        step = plan[index]
        previous_end = t + step.response_limit_ms + step.hold_ms + 500
        windows[index].append((t, previous_end))
    return windows


def score_session(frames: Sequence[FrameSample], events: Sequence[ActionEvent],
                  plan: Sequence[StepSpec], templates: dict[str, ActionTemplate],
                  prompts: Sequence[tuple[int, int]] = (), *, reviewer=None) -> dict:
    """对完整单人会话结算。没有提示时省去反应分，缺失任一目标模板仅给顺序分。"""
    if not plan or len({s.step_id for s in plan}) != len(plan):
        raise ValueError("任务计划不能为空，步骤编号不能重复")
    if not frames or any(a.t_ms >= b.t_ms for a, b in zip(frames, frames[1:])):
        raise ValueError("需要时间严格递增的帧记录")
    guided = bool(prompts)
    target = [s.action for s in plan]
    missing = sorted(set(target) - templates.keys())
    if any(s.action in templates and s.template_id != templates[s.action].template_id for s in plan):
        raise ValueError("计划中的模板编号与已加载模板不符")
    issues, attempts = [], []
    tracks = {(f.track_id, f.calibrated) for f in frames if f.valid}
    if len(tracks) > 1:
        issues.append("轨迹或校准模式改变，须重新开始")
    if reviewer is None and getattr(templates, "matcher", None) is not None:
        reviewer = EventReviewer(templates.matcher)
    base = None
    if not missing or reviewer is not None:
        try:
            before = prompts[0][1] if guided else frames[-1].t_ms
            base = fit_baseline(f for f in frames if f.t_ms <= before)
            if not missing and any(templates[a].calibration_mode != base.calibrated for a in target):
                issues.append("基线与模板校准模式不一致")
        except ValueError as exc:
            if not missing:
                issues.append(str(exc))

    observed, owners, scores, sources = [], [], {}, {}
    windows = _guided_windows(plan, prompts) if guided else [[(frames[0].t_ms, frames[-1].t_ms)]]
    retry_count = valid_windows = 0
    for i, ranges in enumerate(windows):
        if not ranges:
            issues.append(f"第 {plan[i].step_id} 步没有提示记录")
            continue
        for attempt, (start, end) in enumerate(ranges, 1):
            kept, detail = _window(frames, events, start, end, guided)
            if reviewer is not None:
                reviewed, detail["classification"] = [], []
                for original in kept:
                    event, decision = reviewer.review(frames, original, base,
                                                      end if guided else None, detail["issues"])
                    sources[event] = original
                    reviewed.append(event)
                    detail["classification"].append(decision)
                kept = reviewed
            detail.update(step_id=plan[i].step_id if guided else None, attempt=attempt,
                          observed=[e.action for e in kept])
            attempts.append(detail)
            # 提示窗彼此独立。先定位同类事件，再做质量核验；不能按得分挑选补测。
            if guided and not missing and not detail["issues"] and base is not None:
                match = next((e for e in kept if e.action == plan[i].action), None)
                if match:
                    try:
                        scores[match] = score_action(frames, match, plan[i], templates[match.action],
                                                     base, prompt_ms=start, window_end_ms=end,
                                                     source_event=sources.get(match))
                    except ValueError as exc:
                        detail["issues"].append(str(exc))
            if attempt < len(ranges):
                if not detail["issues"]:
                    raise ValueError("有效轮次不能补测，错做和漏做也应保留")
                retry_count += 1
                continue
            issues.extend(f"第 {plan[i].step_id} 步：{msg}" if guided else msg
                          for msg in detail["issues"])
            if not detail["issues"]:
                valid_windows += 1
            owners.extend([i] * len(kept))
            observed.extend(kept)

    labels = [e.action for e in observed]
    alignment = align_sequence(target, labels, windows=owners if guided else None)
    operations, graded = [], []
    for edit in alignment.edits:
        i, j = edit.target_index, edit.observed_index
        step = plan[i] if i is not None else None
        event = observed[j] if j is not None else None
        step_id = step.step_id if step else (plan[owners[j]].step_id if guided else None)
        row = dict(op=edit.op, step_id=step_id, expected=step.action if step else None,
                   observed=event.action if event else None, cost=edit.cost,
                   event=asdict(event) if event else None, scores=None)
        if edit.op == "match" and not missing and base is not None:
            if not guided:
                try:
                    scores[event] = score_action(frames, event, step, templates[event.action], base,
                                                 source_event=sources.get(event))
                except ValueError as exc:
                    issues.append(f"第 {step_id} 步：{exc}")
            if event in scores:
                row["scores"] = scores[event]
                graded.append(scores[event])
        operations.append(row)

    complete = not issues and not missing
    qualities = [s["quality"] for s in graded]
    means = {k: fmean(s[k] for s in graded) if graded and graded[0][k] is not None else None
             for k in WEIGHTS}
    total = overall_score(alignment.score, qualities, complete=complete)
    report = dict(
        schema_version=1, mode="guided" if guided else "replay",
        status="incomplete" if issues else "sequence_only" if missing else "complete",
        plan=[asdict(s) for s in plan], target=target, observed=labels,
        template_sources=sorted({templates[a].source for a in target if a in templates}),
        missing_templates=missing, steps=len(plan), matched=sum(e.op == "match" for e in alignment.edits),
        graded=len(graded), attempts=attempts, valid_windows=valid_windows,
        retries=retry_count, retry_rate=retry_count/len(plan),
        issues=issues, operations=operations, edit_cost=alignment.cost,
        sequence_score=None if issues else alignment.score, matched_means=means,
        quality_mean=fmean(qualities) if qualities else None, total=total,
    )
    if reviewer is not None:
        report["matcher"] = "expression-v1"
    report["feedback"] = feedback(report, frames, None if missing else base, templates)
    return report


class SessionScorer:
    """复用第一阶段 replay 协议。收齐尾事件后统一结算，单场一次性使用。"""

    def __init__(self, plan, templates):
        self.plan, self.templates = plan, templates
        matcher = getattr(templates, "matcher", None)
        self.reviewer = EventReviewer(matcher) if matcher is not None else None
        self.frames, self.events, self.prompts = [], [], []
        self.state = "ready"
        self.report = None

    def start(self, t_ms):
        if self.state != "ready":
            raise RuntimeError("本场已经启动")
        self.state = "recording"

    def ack_prompt(self, step_id, t_ms):
        if self.state != "recording":
            raise RuntimeError("当前没有进行中的场次")
        if not self.prompts or self.prompts[-1] != (step_id, t_ms):
            self.prompts.append((step_id, t_ms))

    def push(self, sample: FrameSample, events: tuple[ActionEvent, ...]) -> LiveState:
        if self.state != "recording":
            raise RuntimeError("当前没有进行中的场次")
        self.frames.append(sample)
        self.events.extend(events)
        step = self.prompts[-1][0] if self.prompts else None
        return LiveState("recording", step, sample.label, ", ".join(sample.invalid), 0., False, False)

    def finish(self, t_ms, tail_events):
        if self.report is not None:
            return self.report
        if self.state != "recording":
            raise RuntimeError("当前没有进行中的场次")
        self.report = score_session(self.frames, [*self.events, *tail_events], self.plan,
                                    self.templates, self.prompts, reviewer=self.reviewer)
        if self.reviewer is not None:
            self.reviewer.cache.clear()
        self.state = "finished"
        self.frames.clear()
        self.events.clear()
        return self.report

    def cancel(self, reason):
        if self.reviewer is not None:
            self.reviewer.cache.clear()
        self.frames.clear()
        self.events.clear()
        self.prompts.clear()
        self.state = "cancelled"
