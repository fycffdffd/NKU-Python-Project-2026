"""把 FaceVision 主循环接到单人评价引擎。摄像头等待显示确认，视频不合成提示。"""
import csv
from pathlib import Path

from algorithm import adapt_events, adapt_frame
from algorithm.live import LiveChallenge
from algorithm.plan import load_plan
from algorithm.report import export
from algorithm.session import SessionScorer
from vision.reference import predict


class ChallengeRun:
    def __init__(self, args, folder):
        if args.faces != 1 or args.test or args.teach or args.no_reject or args.report:
            raise ValueError("挑战仅支持单人，需启用拒判且不能同时测试、教学或重建图表")
        self.camera = args.camera is not None
        if not self.camera and args.video is None:
            raise ValueError("挑战需要 --camera 或 --video")
        if self.camera and args.headless:
            raise ValueError("摄像头挑战需要预览窗口确认提示时间")
        self.folder = Path(folder)
        if self.folder.exists():
            raise ValueError("挑战请使用新的输出目录，避免覆盖原始记录")
        plan, bank = load_plan(args.challenge)
        self.engine = LiveChallenge(plan, bank) if self.camera else SessionScorer(plan, bank)
        self.start_ms = None
        self.last_ms = None
        self.prompt_writer = None
        self.closed = False
        self.report = None
        if getattr(bank, "matcher", None) is not None:
            print("已启用 V1 轨迹复核，微笑、皱眉、惊讶在动作结束后判定。")
        if any(s.action not in bank for s in plan):
            print("仅顺序练习，部分或全部目标没有模板。")
        elif any(t.source == "synthetic" for t in bank.values()):
            print("正在使用合成模板，仅用于联调。")

    def open(self, stack):
        if self.camera:
            log = stack.enter_context((self.folder/"prompts.csv").open("x", newline="", encoding="utf-8-sig"))
            self.prompt_writer = csv.writer(log)
            self.prompt_writer.writerow(["step_id", "shown_ms", "attempt"])

    @property
    def state(self):
        return self.engine.state if self.camera else None

    def begin(self, now):
        if self.camera and self.state.phase == "READY":
            self.engine.start(now)
            print("开始采集自然表情")

    def acknowledge(self, shown):
        state = self.state
        if state and state.need_ack:
            self.engine.ack_prompt(state.step_id, shown)
            if self.prompt_writer:
                self.prompt_writer.writerow([state.step_id, shown, state.attempt])

    def _rows(self, events):
        # 等待空格期间产生的事件不属于本场，也没有相应的导出帧。
        return tuple(dict(e) for e in events if self.start_ms is not None and e["start_ms"] >= self.start_ms)

    def push(self, result, events):
        if self.camera and self.state.phase == "READY":
            return ()
        self.last_ms = result.timestamp_ms
        if self.start_ms is None:
            self.start_ms = self.last_ms
            if not self.camera:
                self.engine.start(self.start_ms)
        rows = self._rows(events)
        self.engine.push(adapt_frame(result, predict(result)), adapt_events(rows))
        return rows

    def close(self, model, writer, *, cancel=False):
        """正常结束和异常退出共用收尾。只读一次尾事件，先写导出再结算。"""
        if self.closed:
            return
        self.closed = True
        tail = self._rows(model.finish_events())
        if writer:
            writer.writerows(tail)
        if cancel or self.start_ms is None or (self.camera and self.state.phase != "DONE"):
            if self.camera and self.state.phase == "CANCELLED":
                print(self.state.hint)
            else:
                self.engine.cancel("用户退出或采集提前结束")
            print("挑战未完成，本次不生成成绩。")
            return
        self.report = self.engine.finish(self.last_ms, adapt_events(tail))
        self.report["demo"] = False
        export(self.folder/"result", self.report)
        print("已保存", self.folder/"result"/"report.html")
        for note in self.report["feedback"]:
            print(f"建议 {note['step_id'] or '·'}  {note['text']}")
