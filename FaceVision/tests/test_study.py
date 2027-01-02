"""离线模拟采集、筛查、训练验证隔离、成对指标和报告。"""
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from algorithm.benchmark import (compare_summary, grouped, linear_distance, quality_summary,
                                 sequence_study, trial_rows)
from algorithm.study import check_clip, fit_bank, load_study
from algorithm.templates import load_templates

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"experiments"))
from collect_samples import Take, save_clip
from compare_scoring import experiment
from study_fixture import generate
sys.path.pop(0)


class StudyTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = list(generate(2026, 1))
        cls.two = [c for c in cls.data if c.action in ("smile", "frown") and
                   (c.split == "train" or c.condition in ("normal", "short"))
                   and c.frames[1].t_ms == 50]

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_review_then_save_roundtrip(self):
        clip = self.data[0]
        take = Take("smile", True)
        take.push(clip.frames[0], ())
        self.assertFalse(take.frames)
        take.start()
        sent = False
        for f in clip.frames:
            deliver = not sent and f.t_ms >= clip.event.end_ms+100
            take.push(f, (clip.event,) if deliver else ())
            sent |= deliver
        self.assertEqual(take.phase, "review")
        save_clip(self.root, 1, "P1", "train", "standard", take.frames, take.event)
        raw = (self.root/"clip-001/frames.jsonl").read_text()
        self.assertNotIn("landmarks", raw)
        clips, skipped = load_study([self.root/"manifest.csv"])
        self.assertFalse(skipped)
        np.testing.assert_allclose(clips[0].motion.delta, clip.motion.delta)

    def test_take_interrupt_and_change_track(self):
        take = Take("smile", True)
        take.start()
        for f in self.data[0].frames[:12]:
            take.push(f, ())
        take.push(replace(f, invalid=("no_face",)), ())
        self.assertEqual(take.progress, 0)
        for f in self.data[0].frames[:31]:
            take.push(f, ())
        take.push(replace(self.data[0].frames[31], track_id=3), ())
        self.assertEqual(take.phase, "failed")

    def test_progress_excludes_ramp(self):
        take = Take("smile", True)
        take.start()
        for f in self.data[0].frames:
            take.push(f, ())
            if f.t_ms == 3200:
                self.assertLess(take.progress, 1)
            if f.t_ms == 3450:
                self.assertEqual(take.progress, 1)
                break

    def test_short_hold_not_training(self):
        x = next(c for c in self.data if c.condition=="short" and c.action=="smile")
        check_clip(x.frames, x.event, False)
        with self.assertRaisesRegex(ValueError, "75%"):
            check_clip(x.frames, x.event, True)

    def test_require_three_demos(self):
        with self.assertRaisesRegex(ValueError, "3 段"):
            fit_bank(self.data[:1])

    def test_leakage_and_duplicate_guards(self):
        for i, x in enumerate(self.two, 1):
            save_clip(self.root, i, "P01", x.split, x.condition, x.frames, x.event)
        p = self.root/"manifest.csv"
        with self.assertRaisesRegex(ValueError, "同时出现"):
            load_study([p])
        clips, skipped = load_study([p], allow_same_person=True)
        self.assertEqual(len(clips), len(self.two))
        self.assertFalse(skipped)
        with self.assertRaisesRegex(ValueError, "重复"):
            load_study([p, p], allow_same_person=True)

    def test_unapproved_rejected_before_read(self):
        c = self.two[0]
        save_clip(self.root, 1, "P01", c.split, c.condition, c.frames, c.event)
        path = self.root/"manifest.csv"
        path.write_text(path.read_text(encoding="utf-8-sig").replace(",1,,", ",0,,"), encoding="utf8")
        clips, skip = load_study([path])
        self.assertFalse(clips)
        self.assertEqual(len(skip), 1)

    def test_training_unchanged_by_holdout(self):
        train = [c for c in self.two if c.split=="train"]
        self.assertEqual(fit_bank(train)[0], fit_bank(self.two)[0])
        bank, refs = fit_bank(self.two)
        pairs, items = trial_rows(self.two, bank, refs, 1)
        self.assertEqual(len(pairs), 2*len(items))
        self.assertEqual(len(compare_summary(pairs, items)), 6)
        self.assertEqual(len(grouped(pairs, items, "fps")), 1)
        self.assertEqual(quality_summary(items, True)[0][0]["pairs"], 2)
        self.assertIsNone(quality_summary(items, False)[0][0]["rank"])

    def test_rating_agreement_not_derived_from_model(self):
        pairs, items = trial_rows(self.two, *fit_bank(self.two), 1)
        for x in items:
            x["rater1"] = x["rater2"] = 90 if x["condition"]=="normal" else 30
        methods, reviewers = quality_summary(items, False)
        self.assertEqual(reviewers, {"pairs": 2, "agreement": 1})
        self.assertEqual(methods[0]["pairs"], 2)
        self.assertAlmostEqual(linear_distance(np.array([[0.], [.5], [1.]]),
                                               np.array([[0.], [1.]]), np.array([1.])), 0)

    def test_located_edits_known_ground_truth(self):
        a, _ = sequence_study(ROOT/"results/scene_cv.csv", 2026)
        self.assertEqual(a[1]["f1"], 1)
        self.assertLess(a[0]["f1"], a[1]["f1"])
        self.assertEqual(a[1]["cases"], 480)
        self.assertEqual(a[2]["swaps"], 120)

    def test_report_and_template_reuse(self):
        folder = self.root/"out"
        report = experiment(self.two, [], folder, 2026, 1)
        self.assertEqual(report["config"]["source"], "synthetic")
        bank = load_templates(folder/"templates.json")
        self.assertEqual(bank["smile"].sample_count, 3)
        self.assertNotIn("__STUDY__", (folder/"report.html").read_text(encoding="utf8"))
        self.assertTrue(json.loads((folder/"alignment.json").read_text())["path"])
        with (folder/"scores.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 4)
