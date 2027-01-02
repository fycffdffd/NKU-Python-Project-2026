"""控制流内时钟，验证提示、复位、补测、失效和反馈证据。"""
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from algorithm.contracts import CUE_KEYS, ActionEvent, FrameSample
from algorithm.features import extract_demo
from algorithm.live import LiveChallenge
from algorithm.plan import load_plan
from algorithm.session import make_plan, score_session
from algorithm.templates import build_template


def sample(t, label="neutral", invalid=(), **values):
    cues = dict.fromkeys(CUE_KEYS, 0.)
    cues.update(values)
    return FrameSample(t, 1, label, cues, {label: .95}, (label,), False, invalid)


def motion(label="smile", **values):
    frames = [sample(t, label, **values) if 2000 <= t <= 3200 else sample(t)
              for t in range(0, 7001, 50)]
    return frames, ActionEvent(1, label, 2000, 2100, 3200, "release")


def template(label="smile", **values):
    demo = extract_demo(*motion(label, **values))
    return build_template([demo], source="synthetic", template_id=label+"-test")


class LiveTest(TestCase):
    def setUp(self):
        self.bank = {"smile": template(smile=.6)}
        self.plan = make_plan(["smile"], self.bank)
        self.engine = LiveChallenge(self.plan, self.bank)
        self.engine.start(0)

    def cue(self):
        for t in range(0, 1501, 50):
            state = self.engine.push(sample(t))
        self.assertTrue(state.need_ack)
        self.engine.ack_prompt(1, 1700)

    def test_baseline_interruption_and_wait_ack(self):
        for t in range(0, 2001, 50):
            state = self.engine.push(sample(t, invalid=("no_face",) if t == 1000 else ()))
        self.assertEqual(state.phase, "BASELINE")
        for t in range(2050, 4001, 50):
            self.engine.push(sample(t))
        self.assertEqual(self.engine.state.phase, "CUE")
        self.assertEqual(self.engine.session.prompts, [])
        with self.assertRaises(ValueError):
            self.engine.ack_prompt(1, 3500)
        with self.assertRaises(ValueError):
            self.engine.ack_prompt(2, 4050)
        self.engine.ack_prompt(1, 4050)
        self.engine.ack_prompt(1, 4200)
        self.assertEqual(self.engine.session.prompts, [(1, 4050)])

    def test_capture_release_and_repeat_finish(self):
        self.cue()
        frames, event = motion(smile=.6)
        for f in frames[31:]:
            state = self.engine.push(f, (event,) if f.t_ms == 3300 else ())
            if f.t_ms == 2600:
                self.assertEqual(state.progress, .5)
            if f.t_ms == 4900:
                self.assertEqual(state.phase, "RESET")
            if state.done:
                break
        r = self.engine.finish(f.t_ms)
        self.assertEqual(r["total"], 100)
        self.assertEqual(r["operations"][0]["scores"]["response_ms"], 300)
        self.assertIs(r, self.engine.finish(f.t_ms))
        self.assertEqual(self.engine.session.frames, [])

    def test_invalid_frame_resets_progress_and_warns(self):
        self.cue()
        for t in range(1550, 2301, 50):
            self.engine.push(sample(t, "smile"))
        self.assertEqual(self.engine.state.progress, .5)
        state = self.engine.push(sample(2350, invalid=("occlusion_risk",)))
        self.assertIn("遮挡", state.hint)
        self.assertEqual(state.progress, 0)
        self.assertEqual(self.engine.push(sample(2400, "smile")).progress, 0)

    def test_no_reset_no_next_cue(self):
        self.cue()
        for t in range(1550, 8001, 50):
            state = self.engine.push(sample(t, "smile"))
        self.assertEqual(state.phase, "RESET")
        self.assertIn("复位", state.hint)
        self.assertFalse(state.done)
        self.engine.cancel("退出")
        self.assertFalse(self.engine.session.frames)
        with self.assertRaises(RuntimeError):
            self.engine.finish(8000)

    def test_track_or_calibration_change_cancels(self):
        for change in (dict(track_id=2), dict(calibrated=True)):
            engine = LiveChallenge(self.plan, self.bank)
            engine.start(0)
            engine.push(sample(0))
            self.assertEqual(engine.push(replace(sample(50), **change)).phase, "CANCELLED")
            self.assertFalse(engine.session.frames)

    def test_no_third_attempt(self):
        self.cue()
        shown = 1700
        for t in range(1550, 13001, 50):
            reasons = ("no_face",) if 300 <= t-shown <= 900 else ()
            state = self.engine.push(sample(t, invalid=reasons))
            if state.phase == "RETRY":
                self.assertIn("画面中央", state.feedback[0])
            if state.need_ack:
                shown = t+50
                self.engine.ack_prompt(1, shown)
            if state.done:
                break
        r = self.engine.finish(t)
        self.assertEqual((r["retries"], r["status"], r["total"]), (1, "incomplete", None))
        self.assertEqual([n["code"] for n in r["feedback"]], ["capture"])
        self.assertEqual(r["feedback"][0]["feature"], "max_gap_ms")

    def test_valid_omission_is_not_retried(self):
        self.cue()
        for t in range(1550, 7001, 50):
            if self.engine.push(sample(t)).done:
                break
        r = self.engine.finish(t)
        self.assertEqual((r["total"], r["retries"]), (0, 0))
        self.assertEqual(r["feedback"][0]["code"], "delete")

    def test_reject_invalid_plan_and_clock(self):
        with self.assertRaises(ValueError):
            LiveChallenge([], {})
        with self.assertRaises(ValueError):
            LiveChallenge([*self.plan, *self.plan], self.bank)
        self.engine.push(sample(100))
        with self.assertRaises(ValueError):
            self.engine.push(sample(100))
        with TemporaryDirectory() as d:
            p = Path(d)/"input.json"
            for bad in [{}, {"actions": ["neutral"]}, {"actions": ["wink"], "response_limit_ms": 300},
                        {"actions": "smile"}, {"actions": ["open"], "templats": "x"}]:
                p.write_text(json.dumps(bad))
                with self.assertRaises(ValueError):
                    load_plan(p)

    def test_headless_live_demo(self):
        cli = Path(__file__).resolve().parents[1]/"experiments"/"score_challenge.py"
        with TemporaryDirectory() as d:
            cmd = [sys.executable, str(cli), "--live-demo", "--output", "report"]
            proc = subprocess.run(cmd, cwd=d, capture_output=True)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            r = json.loads((Path(d)/"report/score.json").read_text(encoding="utf8"))
            self.assertEqual((r["retries"], r["matched"], round(r["total"], 2)), (1, 4, 73.87))
            self.assertEqual({n["code"] for n in r["feedback"]},
                             {"stability", "duration", "response", "substitute", "surprise_eyes"})


class FeedbackTest(TestCase):
    def test_signed_amplitude_and_no_overcorrection(self):
        bank = {"smile": template(smile=.6)}
        for strength, word in ((.3, "提"), (.9, "放松"), (.6, None)):
            frames, e = motion(smile=strength)
            r = score_session(frames, [e], make_plan(["smile"], bank), bank, [(1, 1700)])
            notes = r["feedback"]
            if word:
                self.assertLessEqual(len(notes), 2)
                self.assertEqual(notes[0]["feature"], "smile")
                self.assertIn(word, notes[0]["text"])
            else:
                self.assertEqual(notes, [])

    def test_surprise_advice_requires_both_brow_and_eye_evidence(self):
        bank = {"surprise": template("surprise", brow_inner=.5, eye_wide=.5)}
        for brow, eye, count in ((0., 0., 2), (.5, 0., 1), (0., .5, 1)):
            frames, e = motion("open", brow_inner=brow, eye_wide=eye)
            r = score_session(frames, [e], make_plan(["surprise"], bank), bank, [(1, 1700)])
            self.assertEqual(len(r["feedback"]), count)
            self.assertIn("系统识别为张嘴", r["feedback"][0]["text"])
        r = score_session(frames, [e], make_plan(["surprise"], {}), {}, [(1, 1700)])
        self.assertEqual(len(r["feedback"]), 1)
