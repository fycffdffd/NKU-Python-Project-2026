"""不需要加载 MediaPipe 即可验证的 V9 接口约定。"""
import json
import math
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase

from algorithm import StepSpec, adapt_frame, adapt_record, adapt_events
from algorithm.contracts import CUE_KEYS


class AdapterTest(TestCase):
    def setUp(self):
        path = Path(__file__).resolve().parents[1] / "examples/replay_demo/frames.jsonl"
        self.record = json.loads(path.read_text(encoding="utf8").splitlines()[1])
        self.q = self.record["quality"]
        self.live = SimpleNamespace(timestamp_ms=100, detected=True, quality=self.q)

    def test_live_and_json_match_and_do_not_keep_input(self):
        sample = adapt_frame(self.live, "smile")
        self.assertEqual(adapt_record(self.record), sample)
        self.assertTrue(sample.valid)
        self.assertEqual(tuple(sample.cues), CUE_KEYS)
        self.q["adjusted"]["smile"] = 0.
        self.q["intensity"].clear()
        self.q["tags"].clear()
        self.assertEqual(sample.cues["smile"], .8)
        self.assertEqual(sample.intensity["smile"], .9)
        self.assertEqual(sample.tags, ("smile",))

    def test_primary_not_replaced_by_tag_or_scores(self):
        self.record.update(prediction="uncertain", action_scores={"smile": .99})
        self.q["rejection"] = ["confidence", "confidence"]
        sample = adapt_record(self.record)
        self.assertEqual(sample.label, "uncertain")
        self.assertEqual(sample.invalid, ("confidence", "uncertain"))

    def test_no_face_placeholder(self):
        self.live.detected = False
        self.live.quality = {}
        s = adapt_frame(self.live, "no_face")
        self.assertEqual((s.track_id, s.cues, s.invalid), (None, {}, ("no_face",)))

    def test_occluded_or_calibrating_is_invalid_even_with_prediction(self):
        self.q.update(partial=True, continuity_ms=80, occlusion_risk=True,
                      calibrating=True, both_closed=True, calibrated=False)
        self.assertEqual(set(adapt_record(self.record).invalid),
                         {"partial", "carried", "occlusion_risk", "calibrating", "both_closed"})

    def test_bad_measurements_are_never_replaced_by_zero(self):
        del self.q["adjusted"]["gap"]
        for value in (math.nan, math.inf, None, False, "1"):
            with self.subTest(value=value):
                self.q["adjusted"]["jaw"] = value
                s = adapt_record(self.record)
                self.assertIn("missing_cues", s.invalid)
                self.assertNotIn("gap", s.cues)
                self.assertNotIn("jaw", s.cues)

    def test_reject_wrong_shape_and_timestamp(self):
        for record in ({"faces": []}, [], dict(self.record, timestamp_ms=3.1),
                       dict(self.record, timestamp_ms=-1), dict(self.record, prediction=None)):
            with self.assertRaises(ValueError):
                adapt_record(record)

    def test_event_adapters_and_validation(self):
        e = dict(track_id=1, action="blink", start_ms=50, peak_ms=80, end_ms=130,
                 reason="reopen", duration_ms=80)
        parsed = adapt_events([e])
        self.assertEqual(parsed, adapt_events([{k: str(v) for k, v in e.items()}]))
        self.assertEqual(parsed[0].duration_ms, 80)
        for change in (dict(track_id=0), dict(duration_ms=79), dict(peak_ms=131),
                       dict(reason="typo"), dict(action="neutral")):
            with self.assertRaises(ValueError):
                adapt_events([dict(e, **change)])

    def test_step_spec(self):
        StepSpec(1, "smile", 1200, 1500, "smile-v1")
        with self.assertRaises(ValueError):
            StepSpec(1, "blink", 1200, 1500, "blink-v1")
        with self.assertRaises(ValueError):
            StepSpec(1, "smile", 1200, 300, "smile-v1")
