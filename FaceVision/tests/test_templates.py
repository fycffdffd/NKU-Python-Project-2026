"""第二阶段，从个体基线到 V9 导出清单和 JSON 模板的回归测试。"""
import csv
import json
import subprocess
import sys
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from algorithm.contracts import CUE_KEYS, ActionEvent, FrameSample
from algorithm.features import SPECS, extract_demo, fit_baseline, normalize
from algorithm.templates import build_template, load_templates, save_templates

SCRIPT = Path(__file__).resolve().parents[1] / "experiments" / "build_templates.py"
EVENT = ActionEvent(1, "smile", 2000, 2400, 3400, "release")


def clip(offset=0., strength=.7, step=100):
    frames = []
    for t in range(0, 3801, step):
        active = 2000 <= t <= 3400
        level = max(0., min(1., (t-1900)/400, (3500-t)/400))
        values = dict.fromkeys(CUE_KEYS, .02 + offset)
        values.update(smile=offset + strength * level, width=.5 + offset + .1 * level)
        label = "smile" if active else "neutral"
        frames.append(FrameSample(t, 1, label, values, {"smile": level}, (label,), False, ()))
    return frames


def build(demos):
    return build_template(demos, source="synthetic", template_id="smile-test")


class IndividualFeatures(TestCase):
    def test_rest_is_robust_to_one_outlier(self):
        frames = clip()
        frames[5].cues["smile"] = .9
        base = fit_baseline(frames)
        self.assertEqual((base.start_ms, base.end_ms), (0, 1500))
        self.assertEqual(base.center["smile"], 0.)
        self.assertEqual(base.noise["smile"], 0.)

    def test_rest_requires_continuous_valid_neutral(self):
        raw = clip()[:20]
        for change in (dict(invalid=("partial",)), dict(track_id=2),
                       dict(calibrated=True), dict(tags=("smile",)), dict(label="open")):
            seq = raw.copy()
            seq[8] = replace(seq[8], **change)
            with self.assertRaisesRegex(ValueError, "1500"):
                fit_baseline(seq)
        for bad in (raw[:15], raw[::2][:9], raw[:4] + raw[8:], []):
            with self.assertRaises(ValueError):
                fit_baseline(bad)

    def test_rest_resets_and_recovers(self):
        frames = clip()
        frames[2] = replace(frames[2], invalid=("uncertain",))
        self.assertEqual(fit_baseline(frames).start_ms, 300)
        with self.assertRaisesRegex(ValueError, "递增"):
            fit_baseline([frames[0], frames[0]])

    def test_offset_invariance_and_fixed_scale(self):
        t = build([extract_demo(clip(), EVENT)])
        a, b, weak = clip(), clip(.1), clip(.1, .35)
        x = t.transform(a[25], fit_baseline(a))
        np.testing.assert_allclose(x, t.transform(b[25], fit_baseline(b)), atol=1e-10)
        self.assertAlmostEqual(t.transform(weak[25], fit_baseline(weak))[0], x[0]/2)
        self.assertEqual(t.scales[2:], (.05, .02))
        self.assertEqual(min(t.tolerance), .2)

    def test_noise_floor_and_clipping(self):
        demo = extract_demo(clip(), EVENT)
        t = build([replace(demo, noise=np.full(4, .3))])
        np.testing.assert_allclose(t.scales, .9)
        np.testing.assert_array_equal(normalize([100, -50], [1, 1]), [3, -3])
        for bad in ([0, 1], [1], [np.inf, 1]):
            with self.assertRaises(ValueError):
                normalize([1, 1], bad)

    def test_baseline_cannot_cross_track_or_mode(self):
        frames = clip()
        t = build([extract_demo(frames, EVENT)])
        base = fit_baseline(frames)
        for change in (dict(track_id=2), dict(calibrated=True), dict(invalid=("carried",))):
            with self.assertRaises(ValueError):
                t.transform(replace(frames[24], **change), base)
        with self.assertRaisesRegex(ValueError, "校准模式"):
            t.transform(frames[24], replace(base, calibrated=True))

    def test_resampling_preserves_motion(self):
        a = extract_demo(clip(), EVENT)
        b = extract_demo(clip(step=50), EVENT)
        # 100 ms 采样只含前后各 200 ms 的中性边界。
        np.testing.assert_allclose(a.delta, b.delta[1:-1], atol=1e-10)
        self.assertAlmostEqual(a.hold_delta[0], .7)
        self.assertFalse(a.fallback)
        fallback = extract_demo([replace(f, intensity={}) for f in clip()], EVENT)
        self.assertTrue(fallback.fallback)

    def test_truncated_noisy_and_false_events_rejected(self):
        raw = clip()
        with self.assertRaisesRegex(ValueError, "release"):
            extract_demo(raw, replace(EVENT, reason="eof"))
        with self.assertRaisesRegex(ValueError, "静息噪声"):
            extract_demo([replace(f, cues=raw[0].cues) for f in raw], EVENT)
        with self.assertRaisesRegex(ValueError, "主标签"):
            extract_demo(raw, replace(EVENT, action="open"))
        with self.assertRaisesRegex(ValueError, "复位"):
            extract_demo(raw[:35], EVENT)
        with self.assertRaisesRegex(ValueError, "插值"):
            extract_demo(raw[:26]+raw[27:], EVENT)
        for change in (dict(track_id=2), dict(calibrated=True), dict(invalid=("occlusion",))):
            seq = raw.copy()
            seq[25] = replace(seq[25], **change)
            with self.assertRaises(ValueError):
                extract_demo(seq, EVENT)


class TemplateBank(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.path = self.root / "模板.json"
        self.demo = extract_demo(clip(), EVENT)

    def test_medoid_rejects_outlying_shape_and_preserves_order(self):
        bad = replace(self.demo, delta=self.demo.delta[::-1] * -1)
        t = build([bad, self.demo, self.demo])
        self.assertNotEqual(t.representative_index, 0)
        np.testing.assert_allclose(t.trajectory, normalize(self.demo.delta, t.scales))
        with self.assertRaises(ValueError):
            build([self.demo, replace(self.demo, calibrated=True)])
        with self.assertRaises(ValueError):
            build([])

    def test_round_trip_and_overwrite_guard(self):
        t = build([self.demo])
        save_templates(self.path, [t])
        self.assertEqual(load_templates(self.path), {"smile": t})
        with self.assertRaises(FileExistsError):
            save_templates(self.path, [t])

    def test_bad_banks_rejected(self):
        save_templates(self.path, [build([self.demo])])
        original = self.path.read_text(encoding="utf8")
        for key, value in (("keys", ["gap"]), ("weights", [1]*4),
                           ("scales", [1, 1, 0, 1]), ("trajectory", [[0, 1]]*2),
                           ("hold_center", [np.nan]*4), ("sample_count", 0),
                           ("source", "unknown"), ("dt_ms", 0)):
            bank = json.loads(original)
            bank["templates"][0][key] = value
            self.path.write_text(json.dumps(bank), encoding="utf8")
            with self.assertRaises(ValueError):
                load_templates(self.path)
        bank = json.loads(original)
        bank["feature_version"] = "unknown"
        self.path.write_text(json.dumps(bank), encoding="utf8")
        with self.assertRaises(ValueError):
            load_templates(self.path)

    def run_cli(self, *args):
        return subprocess.run([sys.executable, str(SCRIPT), *args], cwd=self.root,
                              capture_output=True, encoding="utf8")

    def test_demo_builds_six_distinct_actions(self):
        result = self.run_cli("--demo", "--output", self.path)
        self.assertEqual(result.returncode, 0, result.stderr)
        bank = load_templates(self.path)
        self.assertEqual(set(bank), set(SPECS))
        for t in bank.values():
            self.assertEqual((t.source, t.sample_count, t.dt_ms), ("synthetic", 3, 50))
            self.assertAlmostEqual(sum(t.weights), 1.)
        self.assertEqual(self.run_cli("--check", self.path).returncode, 0)

    def test_v9_csv_manifest_to_bank(self):
        manifest = self.root / "清单.csv"
        rows = ["directory,action,start_ms"]
        for i in range(3):
            folder = self.root / f"样本{i}"
            folder.mkdir()
            with (folder / "frames.jsonl").open("w", encoding="utf8") as stream:
                for f in clip(.01*i):
                    q = dict(adjusted=f.cues, track_id=1, tags=f.tags, intensity=f.intensity)
                    data = dict(timestamp_ms=f.t_ms, detected=True, prediction=f.label, quality=q)
                    stream.write(json.dumps(data) + "\n")
            with (folder / "events.csv").open("w", newline="", encoding="utf-8-sig") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(asdict(EVENT)))
                writer.writeheader()
                writer.writerow(asdict(EVENT))
            rows.append(f"{folder.name},smile,2000")
        manifest.write_text("\n".join(rows), encoding="utf-8-sig")
        result = self.run_cli("--manifest", manifest, "--output", self.path)
        self.assertEqual(result.returncode, 0, result.stderr)
        t = load_templates(self.path)["smile"]
        self.assertEqual((t.source, t.sample_count), ("v9_export", 3))
        for invalid in (rows + rows[1:2], rows[:2], rows + ["样本0,smile,9999"]):
            manifest.write_text("\n".join(invalid), encoding="utf8")
            self.assertNotEqual(self.run_cli("--manifest", manifest).returncode, 0)
