"""单人挑战状态机。仅依赖适配后的帧和事件，时钟由采集端提供。"""
from dataclasses import replace

from .contracts import LiveState
from .features import CONTEXT_MS, REST_MS
from .feedback import NAMES, quality_hint
from .session import SessionScorer, score_session

RESET_MS = 300
REVIEW_MS = 1500


def _neutral(f):
    return f.valid and f.label == "neutral" and not set(f.tags)-{"neutral"}


class LiveChallenge:
    """每场新建实例。显示 CUE 后回传一次实际时间，DONE 后由调用方统一收尾。"""

    def __init__(self, plan, templates):
        self.plan = tuple(plan)
        if not self.plan or len({s.step_id for s in plan}) != len(plan):
            raise ValueError("计划不能为空且步骤编号不能重复")
        for step in self.plan:
            t = templates.get(step.action)
            if t and (t.template_id != step.template_id or t.action != step.action):
                raise ValueError("目标模板与计划不一致")
        self.practice = any(s.action not in templates for s in self.plan)
        self.bank = templates
        self.session = SessionScorer(self.plan, templates)
        self.index = 0
        self.attempt = 1
        self.identity = None
        self.last = None
        self.rest_start = self.hold_start = None
        self.rest_count = 0
        self.review_until = None
        self.notices = ()
        self.state = self._view("READY", "准备挑战", "正对镜头，按空格开始")

    @property
    def step(self):
        return self.plan[self.index]

    def _view(self, phase, title, hint, progress=0., remaining=None):
        self.state = LiveState(
            phase, self.step.step_id, title, hint, max(0., min(1., progress)),
            phase == "CUE", phase in ("DONE", "CANCELLED"),
            len(self.plan), self.attempt, remaining,
            NAMES.get(self.last.label, "暂不可用") if self.last and self.last.valid else "—",
            self.notices, self.practice, any(t.source == "synthetic" for t in self.bank.values()))
        return self.state

    def start(self, t_ms):
        if self.state.phase != "READY" or t_ms < 0:
            raise ValueError("请从准备状态开始，使用非负流内时间")
        self.session.start(t_ms)
        self.started = t_ms
        return self._view("BASELINE", "采集自然表情", "放松眉眼，自然合唇")

    def cancel(self, reason):
        if self.session.report is not None:
            raise RuntimeError("已结算的场次不能取消")
        self.session.cancel(reason)
        self.last = None
        self.notices = ()
        return self._view("CANCELLED", "挑战已中止", reason)

    def _cue(self):
        self.notices = ()
        self.review_until = self.hold_start = None
        self.window_index = len(self.session.frames)-1
        return self._view("CUE", NAMES[self.step.action], f"请保持 {self.step.hold_ms/1000:g} 秒")

    def ack_prompt(self, step_id, t_ms):
        if (self.state.phase == "PERFORM" and step_id == self.step.step_id):
            return
        if self.state.phase != "CUE" or step_id != self.step.step_id or t_ms < self.last.t_ms:
            raise ValueError("提示确认与当前步骤或流时间不符")
        self.session.ack_prompt(step_id, t_ms)
        self.shown = t_ms
        self.deadline = t_ms+self.step.response_limit_ms+self.step.hold_ms+500
        self.rest_start = None
        self._view("PERFORM", NAMES[self.step.action], self.state.hint,
                   remaining=self.deadline-t_ms)

    def _rest(self, f, continuous):
        if not continuous or not _neutral(f):
            self.rest_start = None
            self.rest_count = 0
        if not _neutral(f):
            return 0
        if self.rest_start is None:
            self.rest_start = f.t_ms
        self.rest_count += 1
        return f.t_ms-self.rest_start

    def push(self, sample, events=()):
        phase = self.state.phase
        if phase in ("READY", "DONE", "CANCELLED"):
            raise RuntimeError("当前场次未启动或已结束")
        t = sample.t_ms
        if t < self.started or (self.last and t <= self.last.t_ms):
            raise ValueError("采集帧时间须严格递增")
        continuous = self.last is not None and t-self.last.t_ms <= 200
        self.session.push(sample, events)
        self.last = sample
        if sample.valid:
            identity = (sample.track_id, sample.calibrated)
            if self.identity and self.identity != identity:
                return self.cancel("轨迹或校准模式改变，请重新开始")
            self.identity = identity
            if not self.practice and self.bank[self.step.action].calibration_mode != sample.calibrated:
                return self.cancel("校准模式与模板不同，请检查计划")
        if phase == "BASELINE":
            duration = self._rest(sample, continuous)
            if duration >= REST_MS and self.rest_count >= 10:
                self.base_end = len(self.session.frames)
                return self._cue()
            hint = "放松眉眼，自然合唇，保持 1.5 秒" if sample.valid else quality_hint(sample.invalid)
            return self._view("BASELINE", "采集自然表情", hint,
                              min(duration/REST_MS, self.rest_count/10))
        if phase == "CUE":
            return self.state
        if phase == "PERFORM" and t < self.deadline:
            if not continuous or not sample.valid or sample.label != self.step.action:
                self.hold_start = None
            if t >= self.shown and sample.valid and sample.label == self.step.action:
                if self.hold_start is None:
                    self.hold_start = t
            elapsed = 0 if self.hold_start is None else t-self.hold_start
            hint = f"请保持 {self.step.hold_ms/1000:g} 秒"
            if not sample.valid:
                hint = quality_hint(sample.invalid)
            elif elapsed >= self.step.hold_ms:
                hint = "已观察到目标时长，请自然放松"
            return self._view("PERFORM", NAMES[self.step.action], hint,
                              elapsed/self.step.hold_ms, self.deadline-t)
        return self._reset(sample, continuous)

    def _reset(self, f, continuous):
        # 等待 V9 自然释放事件。即使在上轮末尾已放松，也从窗口结束后计时。
        duration = self._rest(f, continuous)
        if duration >= RESET_MS and self.review_until is None:
            # 复用结算代码，仅检查当前窗。第一次结束后不对历史动作逐帧重跑 DTW。
            frames = self.session.frames
            start = max(self.base_end, self.window_index)
            while start > self.base_end and frames[start-1].t_ms >= self.shown-CONTEXT_MS:
                start -= 1
            subset = frames[:self.base_end] + frames[start:]
            events = [e for e in self.session.events if e.end_ms >= self.shown]
            result = score_session(subset, events, [self.step],
                                   {} if self.practice else self.bank, [self.session.prompts[-1]],
                                   reviewer=self.session.reviewer)
            self.retry = bool(result["issues"]) and self.attempt == 1
            self.notices = tuple(n["text"] for n in result["feedback"]) or ("动作已匹配，完成本步",)
            for decision in result["attempts"][0].get("classification", []):
                if decision["action"] != decision["original"]:
                    note = f"轨迹复核：{NAMES[decision['original']]} → {NAMES[decision['action']]}"
                    self.notices = (note, *self.notices)
                    break
            if result["issues"] and not self.retry:
                self.notices = ("本步补测后仍缺少有效观测，本场不计总分",)
            self.review_until = f.t_ms+REVIEW_MS
        if self.review_until is not None:
            if f.t_ms >= self.review_until and duration >= RESET_MS:
                if self.retry:
                    self.attempt = 2
                elif self.index+1 == len(self.plan):
                    return self._view("DONE", "挑战结束", "正在汇总结果", 1.)
                else:
                    self.index += 1
                    self.attempt = 1
                return self._cue()
            phase = "RETRY" if self.retry else "RESET"
            title = "本步需要补测" if self.retry else "本步结束"
        else:
            phase, title = "RESET", "恢复自然表情"
        hint = "请放松眉眼，保持自然表情"
        if not f.valid:
            hint = quality_hint(f.invalid)
        elif duration >= RESET_MS:
            hint = "请保持放松，等待下一次提示"
        elif f.t_ms-self.deadline >= 2000:
            hint = "仍在等待复位，请放松并自然合唇"
        return self._view(phase, title, hint, duration/RESET_MS)

    def finish(self, t_ms, tail_events=()):
        if self.state.phase != "DONE":
            raise RuntimeError("需完成最后一步复位后才能结算")
        if self.session.report is not None:
            return self.session.report
        report = self.session.finish(t_ms, tail_events)
        total = report["total"]
        title = "未完成，暂不计分"
        if total is not None:
            title = f"综合分  {total:.2f}"
        elif report["sequence_score"] is not None:
            title = f"顺序分  {report['sequence_score']:.2f}"
        self.state = replace(self.state, prompt=title,
                             hint=f"匹配 {report['matched']} / {len(self.plan)} 步，补测 {report['retries']} 次",
                             feedback=tuple((f"第 {n['step_id']} 步 · " if n["step_id"] else "")+n["text"]
                                            for n in report["feedback"][:2]))
        self.last = None
        return report
