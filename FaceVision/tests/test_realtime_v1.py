"""校验分类先于对齐、原始证据不变、评分与复核缓存的作用域。"""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from algorithm.expression_match import ExpressionMatcher
from algorithm.fast_match import FastExpressionMatcher
from algorithm.live import LiveChallenge
from algorithm.plan import ChallengeBank, load_plan
from algorithm.session import make_plan, score_session
from test_live import motion, template
from v1_fixture import matcher


class RealtimeV1Test(TestCase):
    def setUp(self):
        self.model = matcher()
        self.bank = ChallengeBank({"surprise": template("surprise", brow_inner=.6)}, self.model)
        self.plan = make_plan(["surprise"], self.bank)
        self.frames, self.event = motion("smile", brow_inner=.6)

    def test_fast_distances_variable_lengths_and_ties(self):
        rng = np.random.default_rng(81)
        examples = [replace(e, curve=e.curve[:n]) for e, n in zip(self.model.examples, (2, 5, 9, 17, 24, 35))]
        reference = ExpressionMatcher(self.model.scale, examples)
        fast = FastExpressionMatcher(self.model.scale, examples)
        for data in [np.zeros((5, 24)), *(rng.normal(size=(m, 24)) for m in (2, 3, 7, 48, 93))]:
            original = reference.distances(data)
            for kernel in (fast._kernel, None):
                with patch.object(fast, "_kernel", kernel):
                    actual = fast.distances(data)
                self.assertEqual(original.keys(), actual.keys())
                np.testing.assert_allclose(list(original.values()), list(actual.values()), atol=1e-12, rtol=0)
        self.assertLessEqual(fast._schedule.cache_info().currsize, 4)

    def test_live_reuses_decision_and_grades_new_label(self):
        live = LiveChallenge(self.plan, self.bank)
        live.start(0)
        with patch.object(self.model, "predict", wraps=self.model.predict) as predict:
            for f in self.frames:
                state = live.push(f, (self.event,) if f.t_ms == 3300 else ())
                if state.need_ack:
                    live.ack_prompt(1, f.t_ms)
                if f.t_ms == 4000:
                    predict.assert_not_called()
                if f.t_ms == 5200:
                    self.assertIn("微笑 → 惊讶", state.feedback[0])
                if state.done:
                    break
            report = live.finish(f.t_ms)
            predict.assert_called_once()
        self.assertFalse(live.session.reviewer.cache)
        replay = score_session(self.frames, [self.event], self.plan, self.bank, [(1, 1500)])
        self.assertEqual(report, replay)
        self.assertEqual(report["observed"], ["surprise"])
        self.assertEqual(report["graded"], 1)
        self.assertEqual(report["operations"][0]["scores"]["dynamic"], 100)
        self.assertEqual(self.event.action, "smile")
        self.assertEqual(self.frames[41].label, "smile")
        self.assertNotIn("surprise", self.frames[41].intensity)

    def test_target_cannot_choose_prediction(self):
        for action in ("surprise", "smile", "frown"):
            bank = ChallengeBank({}, self.model)
            report = score_session(self.frames, [self.event], make_plan([action], bank), bank)
            self.assertEqual(report["observed"], ["surprise"])
            self.assertEqual(report["matched"], int(action == "surprise"))
            self.assertIsNone(report["total"])
        actual = score_session(self.frames, [self.event], self.plan, self.bank)
        self.assertEqual(actual["graded"], 1)
        self.assertIsNone(actual["operations"][0]["scores"]["response"])

    def test_unsupported_actions_and_no_event(self):
        with patch.object(self.model, "predict") as predict:
            for action in ("open", "wink", "pout"):
                frames, event = motion(action, brow_inner=.6)
                r = score_session(frames, [event], self.plan, self.bank)
                self.assertEqual(r["observed"], [action])
                self.assertIn("reason", r["attempts"][0]["classification"][0])
            self.assertFalse(score_session(self.frames, [], self.plan, self.bank)["observed"])
            predict.assert_not_called()

    def test_tie_preserves_raw_label(self):
        with patch.object(self.model, "predict", return_value=dict(action="tie", examples={}, distances={})):
            r = score_session(self.frames, [self.event], self.plan, self.bank)
        self.assertEqual(r["observed"], ["smile"])
        self.assertIn("并列", r["attempts"][0]["classification"][0]["reason"])

    def test_bad_window_or_missing_baseline(self):
        with patch.object(self.model, "predict") as predict:
            for frames, event in ((self.frames, replace(self.event, reason="eof")),
                                  (self.frames[33:], self.event),
                                  ([replace(f, calibrated=True) for f in self.frames], self.event),
                                  motion("smile")):
                r = score_session(frames, [event], self.plan, self.bank)
                self.assertEqual(r["observed"], ["smile"])
                self.assertIn("reason", r["attempts"][0]["classification"][0])
            predict.assert_not_called()

    def test_legacy_and_missing_matcher(self):
        bank = dict(self.bank)
        report = score_session(self.frames, [self.event], self.plan, bank)
        self.assertEqual(report["observed"], ["smile"])
        self.assertNotIn("matcher", report)
        self.assertNotIn("classification", report["attempts"][0])
        with TemporaryDirectory() as folder:
            path = Path(folder)/"challenge.json"
            for value in ("", None, "missing.json", "challenge.json"):
                path.write_text(json.dumps(dict(actions=["smile"], matcher=value)))
                with self.assertRaises(ValueError):
                    load_plan(path)
