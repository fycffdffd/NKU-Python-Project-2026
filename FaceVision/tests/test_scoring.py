"""第四阶段分项、整场、补测、回放和导出。"""
import csv
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

from algorithm.contracts import ActionEvent, CUE_KEYS, FrameSample
from algorithm.features import extract_demo, fit_baseline
from algorithm.replay import replay
from algorithm.scoring import hold_metrics, overall_score, quality_score, response_score
from algorithm.session import SessionScorer, coverage, make_plan, score_session
from algorithm.templates import build_template, save_templates

CLI = Path(__file__).resolve().parents[1] / "experiments" / "score_challenge.py"


def capture(start=2000, stop=5300):
    frames = []
    for t in range(0, stop+1, 50):
        active = start <= t <= start+1700
        u = max(0., min(1., (t-start+50)/300, (start+1750-t)/300))
        cues = dict.fromkeys(CUE_KEYS, 0.)
        cues["smile"] = .7*u
        label = "smile" if active else "neutral"
        frames.append(FrameSample(t, 1, label, cues, {"smile": u}, (label,), False, ()))
    return frames, ActionEvent(1, "smile", start, start+250, start+1700, "release")


def write_capture(root, frames, event):
    with (root/"frames.jsonl").open("w", encoding="utf8") as stream:
        for f in frames:
            q = dict(adjusted=f.cues, tags=f.tags, track_id=f.track_id, intensity=f.intensity,
                     rejection=f.invalid)
            stream.write(json.dumps(dict(timestamp_ms=f.t_ms, prediction=f.label,
                                         detected=True, quality=q))+"\n")
    with (root/"events.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(asdict(event)))
        writer.writeheader()
        writer.writerow(asdict(event))


class ScoringTest(TestCase):
    def setUp(self):
        self.frames, self.event = capture()
        self.base = fit_baseline(self.frames)
        self.template = build_template([extract_demo(self.frames, self.event)],
                                       source="synthetic", template_id="smile-test")
        self.bank = {"smile": self.template}
        self.plan = make_plan(["smile"], self.bank)
        self.prompts = [(1, 1700)]
        self.plateau = self.frames[45:70]

    def test_hand_example_and_missing_scores(self):
        q = quality_score(85, 90, 80, 100)
        self.assertEqual(q, 87.5)
        self.assertEqual(overall_score(80, [q]*4, complete=True), 70)
        self.assertEqual(overall_score(0, [], complete=True), 0)
        self.assertIsNone(overall_score(0, [], complete=False))
        self.assertAlmostEqual(quality_score(85, 90, 80), 72.5/.85)
        for v in (-1, 101, math.nan, math.inf):
            with self.assertRaises(ValueError):
                quality_score(v, 100, 100)

    def test_response_boundaries(self):
        self.assertEqual([response_score(t) for t in (0, 300, 900, 1500, 1600)],
                         [100, 100, 50, 0, 0])
        with self.assertRaises(ValueError):
            response_score(-1)

    def test_time_and_stability_separate(self):
        def measure(frames):
            return hold_metrics(frames, self.base, self.template, 1200)
        stable = measure(self.plateau)
        self.assertEqual((stable["hold"], stable["amplitude"]), (100, 100))
        self.assertEqual(measure(self.plateau[:13])["hold"], 50)
        self.assertEqual(measure(self.plateau[:1])["hold"], 0)
        for i, f in enumerate(self.plateau):
            f.cues["smile"] += (0., .14, -.14)[i%3]
        noisy = measure(self.plateau)
        self.assertAlmostEqual(noisy["fluctuation"], .2*1.4826*math.sqrt(.5))
        self.assertAlmostEqual(noisy["hold"], 100*math.exp(-noisy["fluctuation"]/.30))
        self.assertEqual(noisy["amplitude"], 100)

    def test_missing_intensity_and_one_peak(self):
        frames = [replace(f, intensity={}) for f in self.plateau]
        d = hold_metrics(frames, self.base, self.template, 1200)
        self.assertTrue(d["fallback"])
        self.assertEqual(d["hold_ms"], 600)
        frames = [replace(f, intensity={"smile": float(i == 5)}) for i, f in enumerate(frames)]
        self.assertEqual(hold_metrics(frames, self.base, self.template, 1200)["hold"], 0)

    def test_guided_and_replay(self):
        r = score_session(self.frames, [self.event], self.plan, self.bank, self.prompts)
        self.assertEqual((r["status"], r["mode"], r["total"]), ("complete", "guided", 100))
        self.assertEqual(r["operations"][0]["scores"]["response_ms"], 300)
        free = score_session(self.frames, [self.event], self.plan, self.bank)
        self.assertEqual((free["mode"], free["total"]), ("replay", 100))
        self.assertIsNone(free["matched_means"]["response"])

    def test_interpolated_frame_does_not_add_hold_time(self):
        self.frames[55] = replace(self.frames[55], invalid=("uncertain",))
        r = score_session(self.frames, [self.event], self.plan, self.bank, self.prompts)
        s = r["operations"][0]["scores"]
        self.assertEqual(s["interpolated_ms"], [2750])
        self.assertEqual(s["hold_detail"]["hold_ms"], 1100)
        self.assertAlmostEqual(r["attempts"][0]["coverage"], 3100/3200)

    def test_late_action_ends_after_window(self):
        frames, event = capture(3600, 5700)
        r = score_session(frames, [event], self.plan, self.bank, self.prompts)
        self.assertEqual(r["status"], "complete")
        s = r["operations"][0]["scores"]
        self.assertEqual(s["response"], 0)
        self.assertLess(s["hold_detail"]["hold_end_ms"], 4900)
        self.assertEqual(s["hold_detail"]["hold_ms"], 1050)
        self.assertAlmostEqual(s["hold"], 87.5)

    def test_repeated_action_cannot_match_earlier_empty_step(self):
        frames, event = capture(5300, 8300)
        plan = make_plan(["smile", "smile"], self.bank)
        r = score_session(frames, [event], plan, self.bank, [(1, 1700), (2, 5000)])
        self.assertEqual(r["valid_windows"], 2)
        self.assertEqual([e["op"] for e in r["operations"]], ["delete", "match"])
        self.assertEqual((r["quality_mean"], r["total"]), (100, 50))

    def test_omission_wrong_and_missing_template(self):
        neutral, _ = capture(start=6000)
        r = score_session(neutral, [], self.plan, self.bank, self.prompts)
        self.assertEqual((r["total"], r["operations"][0]["op"]), (0, "delete"))
        frames = [replace(f, label="open") if f.label == "smile" else f for f in self.frames]
        r = score_session(frames, [replace(self.event, action="open")],
                          self.plan, self.bank, self.prompts)
        self.assertEqual((r["total"], r["operations"][0]["op"]), (0, "substitute"))
        self.assertIsNone(r["quality_mean"])
        r = score_session(self.frames, [self.event], self.plan, {}, self.prompts)
        self.assertEqual((r["status"], r["sequence_score"], r["total"]), ("sequence_only", 100, None))

    def test_coverage_and_invalid_observations(self):
        self.assertEqual(coverage(self.frames[:5], 0, 500), (.4, 300))
        for frames, event in [
            (self.frames[:-20], self.event),
            (self.frames, replace(self.event, reason="eof")),
            ([replace(f, invalid=("no_face",)) if f.t_ms > 2500 else f for f in self.frames], self.event),
            ([*self.frames[:-1], replace(self.frames[-1], track_id=2)], self.event),
        ]:
            r = score_session(frames, [event], self.plan, self.bank, self.prompts)
            self.assertEqual((r["status"], r["total"], r["sequence_score"]), ("incomplete", None, None))
            self.assertTrue(r["issues"])

    def test_preexisting_action_and_missing_prompts(self):
        r = score_session(self.frames, [self.event], self.plan, self.bank, [(1, 2050)])
        self.assertIn("复位", str(r["issues"]))
        plan = make_plan(["smile", "smile"], self.bank)
        r = score_session(self.frames, [self.event], plan, self.bank, self.prompts)
        self.assertIn("没有提示", str(r["issues"]))
        with self.assertRaisesRegex(ValueError, "重叠"):
            score_session(self.frames, [self.event], plan, self.bank, [(1, 1700), (2, 4800)])

    def test_retry_only_for_failed_observation(self):
        frames, event = capture(5300, 8300)
        with self.assertRaisesRegex(ValueError, "不能补测"):
            score_session(frames, [event], self.plan, self.bank, [(1, 1700), (1, 5000)])
        frames = [replace(f, invalid=("uncertain",)) if 2000 <= f.t_ms <= 2500 else f
                  for f in frames]
        with TemporaryDirectory() as d:
            root = Path(d)
            write_capture(root, frames, event)
            (root/"prompts.csv").write_text("step_id,shown_ms,attempt\n1,1700,1\n1,5000,2\n")
            engine = SessionScorer(self.plan, self.bank)
            r = replay(root, engine)
            self.assertIs(engine.finish(8300, ()), r)
            self.assertEqual((r["total"], r["retries"], r["observed"]), (100, 1, ["smile"]))
            self.assertTrue(r["attempts"][0]["issues"])

    def test_cli_with_export_and_demo(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            write_capture(root, self.frames, self.event)
            save_templates(root/"bank.json", [self.template])
            (root/"prompts.csv").write_text("step_id,shown_ms\n1,1700\n")
            for name, args in [("example", ["--demo"]),
                               ("session", ["--session", ".", "--plan", "smile",
                                            "--templates", "bank.json"])]:
                cmd = [sys.executable, str(CLI), *args, "--output", name]
                result = subprocess.run(cmd, cwd=d, capture_output=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                r = json.loads((root/name/"score.json").read_text(encoding="utf8"))
                html = (root/name/"report.html").read_text(encoding="utf8")
                self.assertNotIn("__SESSION_REPORT__", html)
                if r["demo"]:
                    self.assertEqual((r["sequence_score"], r["graded"]), (80, 4))
                    self.assertEqual(round(r["total"], 2), 73.87)
                    self.assertIsNone(r["operations"][2]["scores"])
                else:
                    self.assertEqual(r["total"], 100)
