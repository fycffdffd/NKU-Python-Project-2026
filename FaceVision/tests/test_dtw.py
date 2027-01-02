"""校验最优代价、回溯、动态分、时间定位和 V9 导出对接。"""
import csv
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from algorithm.contracts import CUE_KEYS, ActionEvent, FrameSample
from algorithm.dtw import align, distance, shape_curve
from algorithm.dynamic import score_trajectory, score_event
from algorithm.features import extract_demo
from algorithm.templates import build_template, save_templates

CLI = Path(__file__).resolve().parents[1] / "experiments" / "compare_dtw.py"


def enumerate_costs(x, y, i=0, j=0):
    """独立枚举小矩阵中所有合法路径，用于检查动态规划最优解。"""
    here = abs(x[i] - y[j])
    if i == len(x)-1 and j == len(y)-1:
        yield here
    for di, dj in ((1, 1), (1, 0), (0, 1)):
        if i+di < len(x) and j+dj < len(y):
            for rest in enumerate_costs(x, y, i+di, j+dj):
                yield here + rest + (.02 if di != dj else 0.)


class DtwTest(TestCase):
    def test_exhaustive_and_path_invariants(self):
        rng = np.random.default_rng(22)
        for m in range(1, 6):
            for n in range(1, 6):
                a, b = rng.random((m, 1)), rng.random((n, 1))
                result = align(a, b, [1.], band=1.)
                self.assertAlmostEqual(result.total_cost, min(enumerate_costs(a[:, 0], b[:, 0])))
                self.assertAlmostEqual(distance(a, b, [1.], band=1.), result.distance)
                self.assertEqual(result.path[0], (0, 0))
                self.assertEqual(result.path[-1], (m-1, n-1))
                stretch = 0
                for (i, j), (u, v) in zip(result.path, result.path[1:]):
                    self.assertIn((u-i, v-j), {(0, 1), (1, 0), (1, 1)})
                    stretch += (u == i or v == j)
                self.assertEqual(stretch, result.stretch_steps)
                cost = sum(abs(a[i, 0]-b[j, 0]) for i, j in result.path)
                self.assertAlmostEqual(cost + .02 * stretch, result.total_cost)

    def test_identical_tie_and_window(self):
        x = np.zeros((6, 2))
        result = align(x, x, [.1, .9], penalty=0)
        self.assertEqual(result.score, 100)
        self.assertEqual(result.path, tuple((i, i) for i in range(6)))
        r = align(x, x[:4], [.2, .8])
        for i, j in r.path:
            self.assertLessEqual(abs((i+1)/6 - (j+1)/4), r.band + 1e-12)
        with self.assertRaisesRegex(ValueError, "路径"):
            align(x, x[:4], [.2, .8], band=0)

    def test_known_weighted_score(self):
        r = align([[2, 0]], [[0, 0]], [.25, .75])
        self.assertEqual(r.distance, 1)
        self.assertAlmostEqual(r.score, 100 * math.exp(-2))

    def test_invalid_inputs(self):
        for x, w in (([], [1]), ([[np.nan]], [1]), ([[0, 0]], [1]), ([[0]], [2]),
                     ([[1]], [np.inf]), ([[0]], [-1])):
            with self.assertRaises(ValueError):
                align(x, [[0]], w)
        for bad in (dict(sigma=0.), dict(penalty=-.1), dict(band=1.1)):
            with self.assertRaises(ValueError):
                align([[0]], [[0]], [1], **bad)


def fixture():
    frames = []
    for t in range(0, 4100, 50):
        active = 2000 <= t <= 3700
        u = max(0., min(1., (t-1950)/350, (3750-t)/350))
        cues = dict.fromkeys(CUE_KEYS, .02)
        cues.update(brow_inner=.6*u, brow_outer=.5*u, eye_wide=.2*u,
                    gap=.25*u, jaw=.4*u)
        label = "surprise" if active else "neutral"
        frames.append(FrameSample(t, 1, label, cues, {"surprise": u}, (label,), False, ()))
    event = ActionEvent(1, "surprise", 2000, 2300, 3700, "release")
    template = build_template([extract_demo(frames, event)], source="synthetic", template_id="t")
    return frames, event, template


class DynamicTest(TestCase):
    def setUp(self):
        self.frames, self.event, self.template = fixture()

    def test_identity_no_false_location(self):
        r = score_event(self.frames, self.event, self.template)
        self.assertEqual((r["score"], r["start_ms"]), (100., 1750))
        self.assertIsNone(r["worst_region"])
        self.assertIsNone(r["dominant_feature"])
        x = np.asarray(self.template.trajectory)
        self.assertAlmostEqual(score_trajectory(x * .6, self.template)["score"], 100)
        np.testing.assert_allclose(shape_curve(x, self.template.weights),
                                   shape_curve(x * .6, self.template.weights))

    def test_event_location_signed_error_and_conservation(self):
        for f in self.frames:
            if 2600 <= f.t_ms <= 2950:
                f.cues["eye_wide"] *= .2
        r = score_event(self.frames, self.event, self.template)
        b = r["worst_region"]
        self.assertEqual((b["start_ms"], b["end_ms"]), (2600, 2950))
        self.assertEqual((b["phase"], b["feature"]), ("hold", "eye_wide"))
        self.assertLess(b["signed_error"], 0)
        self.assertEqual(r["worst_phase"], "hold")
        self.assertEqual(r["dominant_feature"], "eye_wide")
        self.assertAlmostEqual(sum(r["local_costs"]) + r["stretch_cost"], r["total_cost"])
        self.assertAlmostEqual(sum(r["feature_contributions"].values())
                               + r["stretch_cost"]/len(r["path"]), r["distance"])
        json.dumps(r, allow_nan=False)

    def test_short_gaps_and_real_evidence(self):
        self.frames[52] = replace(self.frames[52], label="uncertain",
                                  invalid=("uncertain", "confidence"))
        r = score_event(self.frames, self.event, self.template)
        self.assertEqual(r["interpolated_ms"], [2600])
        self.assertEqual(r["valid_samples"], 34)
        self.assertAlmostEqual(r["score"], 100)
        with self.assertRaises(ValueError):
            extract_demo(self.frames, self.event)
        for i in (53, 54):
            self.frames[i] = replace(self.frames[i], invalid=("confidence",))
        with self.assertRaisesRegex(ValueError, "插值"):
            score_event(self.frames, self.event, self.template)

    def test_reject_unsupported_event_or_input(self):
        for e in (replace(self.event, action="open"), replace(self.event, reason="lost"),
                  replace(self.event, reason="eof"), replace(self.event, track_id=3)):
            with self.assertRaises(ValueError):
                score_event(self.frames, e, self.template)
        with self.assertRaisesRegex(ValueError, "校准"):
            score_event(self.frames, self.event, replace(self.template, calibration_mode=True))
        self.frames[51] = replace(self.frames[51], invalid=("occlusion_risk",))
        with self.assertRaises(ValueError):
            score_event(self.frames, self.event, self.template)

    def test_demo_beats_linear_on_tempo_change(self):
        with TemporaryDirectory() as d:
            folder = Path(d) / "demo"
            cmd = [sys.executable, str(CLI), "--demo", "--output", str(folder)]
            result = subprocess.run(cmd, cwd=d, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            exact, slow, changed = json.loads((folder / "alignment.json").read_text(
                encoding="utf8"))["results"]
            self.assertEqual(exact["score"], 100.)
            self.assertLess(slow["distance"], slow["linear_distance"])
            self.assertGreater(slow["score"], changed["score"])
            self.assertEqual(changed["worst_region"]["feature"], "eye_wide")
            html = (folder / "report.html").read_text(encoding="utf8")
            self.assertNotIn("__DTW_REPORT__", html)
            self.assertIn("eye_wide", html)
            self.assertNotEqual(subprocess.run(cmd, cwd=d, capture_output=True).returncode, 0)

    def test_v9_cli_serialization_and_select_event(self):
        with TemporaryDirectory() as d:
            root = Path(d)
            save_templates(root/"bank.json", [self.template])
            with (root/"frames.jsonl").open("w", encoding="utf8") as stream:
                for s in self.frames:
                    q = dict(adjusted=s.cues, tags=s.tags, track_id=s.track_id, intensity=s.intensity)
                    row = dict(timestamp_ms=s.t_ms, prediction=s.label, detected=True, quality=q)
                    stream.write(json.dumps(row)+"\n")
            with (root/"events.csv").open("w", encoding="utf-8-sig", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(asdict(self.event)))
                writer.writeheader()
                writer.writerow(asdict(self.event))
            cmd = [sys.executable, str(CLI), "--session", ".", "--templates", "bank.json",
                   "--action", "surprise", "--start-ms", "2000", "--output", "out"]
            result = subprocess.run(cmd, cwd=d, capture_output=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            r = json.loads((root/"out/alignment.json").read_text(encoding="utf8"))
            expected = score_event(self.frames, self.event, self.template)
            self.assertEqual(r["results"], [dict(title="surprise · #1 · 2000 ms", **expected)])
