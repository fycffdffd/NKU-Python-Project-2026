"""用独立穷举和有歧义的事件序列校验第四阶段。"""
from dataclasses import replace
from itertools import product
from unittest import TestCase

from algorithm.contracts import ActionEvent, FrameSample
from algorithm.sequence import align_sequence, prepare_events


def brute(a, b):
    if not a or not b:
        return len(a) + .6*len(b)
    return min(1+brute(a[1:], b), .6+brute(a, b[1:]),
               (a[0] != b[0])+brute(a[1:], b[1:]))


class SequenceTest(TestCase):
    def test_exhaustive_short_sequences(self):
        words = [w for n in range(4) for w in product(("smile", "open"), repeat=n)]
        for a, b in product(words[1:], words):
            r = align_sequence(a, b)
            self.assertAlmostEqual(r.cost, brute(a, b))
            self.assertAlmostEqual(sum(e.cost for e in r.edits), r.cost)
            self.assertEqual([e.target_index for e in r.edits if e.target_index is not None],
                             list(range(len(a))))
            self.assertEqual([e.observed_index for e in r.edits if e.observed_index is not None],
                             list(range(len(b))))

    def test_edit_types_and_floor(self):
        r = align_sequence(["smile", "wink", "pout"], ["open", "smile", "frown"],
                           windows=[0, 0, 1])
        self.assertEqual([e.op for e in r.edits], ["insert", "match", "substitute", "delete"])
        self.assertEqual(r.cost, 2.6)
        self.assertAlmostEqual(r.score, 100*.4/3)
        self.assertEqual(align_sequence(["wink"], ["pout"]*5).score, 0)

    def test_repeated_action_and_window(self):
        r = align_sequence(["wink"], ["wink", "wink"])
        self.assertEqual([e.op for e in r.edits], ["match", "insert"])
        r = align_sequence(["smile", "smile"], ["smile"], windows=[1])
        self.assertEqual([e.op for e in r.edits], ["delete", "match"])
        self.assertEqual(align_sequence(["smile", "wink"], ["wink"], windows=[0]).cost, 2)
        self.assertEqual(align_sequence(["smile", "wink"], ["wink"]).cost, 1)
        r = align_sequence(["smile", "wink"], ["smile", "open"], windows=[0, 0])
        self.assertEqual([e.op for e in r.edits], ["match", "insert", "delete"])

    def test_invalid_inputs(self):
        with self.assertRaises(ValueError):
            align_sequence([], [])
        for ids in ([], [-1], [1], [False]):
            with self.assertRaises(ValueError):
                align_sequence(["open"], ["open"], windows=ids)


class EventTest(TestCase):
    def setUp(self):
        self.frames = [FrameSample(t, 1, "open", {}, {"open": .6, "surprise": .9},
                                   ("open", "surprise"), False, ()) for t in range(0, 851, 50)]
        self.event = ActionEvent(1, "open", 0, 200, 400, "release")

    def test_primary_support_beats_secondary_intensity(self):
        e = self.event
        side = replace(e, action="surprise")
        kept, secondary, issues = prepare_events(self.frames, [
            e, e, side, replace(e, action="blink"), replace(e, action="double_blink")])
        self.assertEqual((kept, secondary, issues), ([e], [side], []))
        self.assertTrue(prepare_events(self.frames, [side])[2])

    def test_fragments_with_and_without_reset(self):
        e = self.event
        other = replace(e, start_ms=500, peak_ms=650, end_ms=850)
        self.assertEqual(prepare_events(self.frames, [other, e])[0], [replace(e, end_ms=850)])
        self.frames[9] = replace(self.frames[9], label="neutral")
        self.assertEqual(prepare_events(self.frames, [e, other])[0], [e, other])

    def test_conflicting_duplicates(self):
        with self.assertRaises(ValueError):
            prepare_events(self.frames, [self.event, replace(self.event, peak_ms=250)])

    def test_support_must_come_from_inside_window(self):
        frames = [replace(f, label="neutral") if f.t_ms < 150 else f for f in self.frames]
        self.assertFalse(prepare_events(frames, [self.event])[2])
        self.assertTrue(prepare_events(frames, [self.event], window_end_ms=150)[2])
        self.assertFalse(prepare_events(self.frames, [self.event], window_end_ms=150)[2])
