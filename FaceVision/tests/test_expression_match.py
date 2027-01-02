"""只使用内存曲线，检查独立留出与短片推断约定。"""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

from algorithm.contracts import CUE_KEYS
from algorithm.expression_match import ACTIONS, ExpressionMatcher, signals
from algorithm.surprise_refinement import refine

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from public_study import short_clip
from public_videos import identify
from study_fixture import generate
from surprise_study import stats, check_holdout, verify
sys.path.pop(0)


class ExpressionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clips = [short_clip(dict(action=c.action, key=c.person+c.action,
                                     person=c.person, split="train"), c.frames)
                     for c in generate(2026, persons=0) if c.action in ACTIONS]

    def test_part_one_only(self):
        for name in ("1/normal/anger_ff.mov","famed_part1/01/normal/anger_ff.mov"):
            row = identify(name,"holdout")
            self.assertEqual((row["key"],row["split"]),("F01_normal_anger","holdout"))
        for path in ("11/cap/anger_ff.mov","famed_part3/21/cap/anger_ff.mov",
                     "1/wig/smile_tq.mov","2/normal/conversation_ff.mov"):
            self.assertIsNone(identify(path,"holdout"))

    def test_blocks_nontraining_and_duplicates(self):
        c = self.clips[0]
        for split in ("holdout","test","demo","supplement"):
            with self.assertRaises(ValueError):
                ExpressionMatcher.fit(self.clips+[replace(c,meta=dict(c.meta,split=split))])
        with self.assertRaises(ValueError):
            ExpressionMatcher.fit(self.clips+[c])
        with self.assertRaises(ValueError):
            ExpressionMatcher.fit(self.clips[:3])

    def test_neighbors_must_be_different_people(self):
        c = self.clips[0]
        twin = replace(c,meta=dict(c.meta,key="copy"))
        model = ExpressionMatcher.fit(self.clips+[twin])
        costs = {e.key:1. for e in model.examples}
        costs[c.meta["key"]]=0.
        costs["copy"]=.1
        match = model.aggregate(costs)
        self.assertEqual(match["distances"][c.meta["action"]],.5)
        self.assertNotIn("copy",match["examples"][c.meta["action"]])
        self.assertEqual(model.aggregate({k:1. for k in costs})["action"],"tie")

    def test_raised_brows_with_closed_mouth(self):
        model = ExpressionMatcher.fit(self.clips)
        x = next(c for c in self.clips if c.meta["action"]=="surprise").delta.copy()
        x[:,[CUE_KEYS.index(k) for k in ("gap","jaw","smile")]]=0
        self.assertEqual(model.predict(x)["action"],"surprise")
        for bad in [x[0],x[:,:-1],np.full_like(x,np.nan)]:
            with self.assertRaises(ValueError):
                signals(bad)

    def test_roundtrip_and_version_check(self):
        with TemporaryDirectory() as d:
            path = Path(d)/"model.json"
            model = ExpressionMatcher.fit(self.clips)
            model.save(path)
            x = self.clips[0].delta
            self.assertEqual(model.predict(x), ExpressionMatcher.load(path).predict(x))
            obj = json.loads(path.read_text(encoding="utf8"))
            obj["keys"].reverse()
            path.write_text(json.dumps(obj),encoding="utf8")
            with self.assertRaises(ValueError):
                ExpressionMatcher.load(path)
            (path.parent/"freeze.json").write_text("{}",encoding="utf8")
            for name in ("baseline","protocol"):
                (path.parent/(name+".json")).write_text("{}",encoding="utf8")
            with self.assertRaisesRegex(ValueError,"冻结"):
                verify(path.parent,path.parent,path.parent/"out")

    def test_missing_holdout_is_not_silently_dropped(self):
        with TemporaryDirectory() as d:
            (Path(d)/"holdout_inventory.csv").write_text("member,selected\n",encoding="utf8")
            with self.assertRaisesRegex(ValueError,"缺失"):
                check_holdout(Path(d),dict(holdout_people=[1],old_sources=[]))

    def test_false_alarms_and_ties(self):
        items = [dict(action=a,pred=p) for a,p in [
            ("surprise","surprise"),("smile","surprise"),("surprise","tie"),("frown","frown")]]
        summary = stats(items,"pred")
        self.assertEqual(summary["accuracy"],.5)
        self.assertEqual(summary["classes"]["surprise"]["fp"],1)
        self.assertEqual(summary["classes"]["surprise"]["f1"],.5)

    def test_second_pass_requires_margin_and_support(self):
        x=np.zeros((20,len(CUE_KEYS)))
        x[:,CUE_KEYS.index("gap")]=.14
        base=dict(action="smile", distances=dict(smile=.4, frown=.6, surprise=.5))
        self.assertFalse(refine(x,base)["reordered"])
        x[:,CUE_KEYS.index("brow_inner")]=.12
        self.assertEqual(refine(x,base)["action"],"surprise")
        self.assertEqual(base["action"],"smile")
        base["distances"]["surprise"]=.51
        self.assertFalse(refine(x,base)["reordered"])
        base["distances"]["surprise"]=.5
        x[:,CUE_KEYS.index("gap")]=.02
        self.assertFalse(refine(x,base)["reordered"])
        base["action"]="tie"
        x[:,CUE_KEYS.index("gap")]=.12
        self.assertEqual(refine(x,base)["action"],"tie")

    def test_single_spike_cannot_trigger_review(self):
        x=np.zeros((50,len(CUE_KEYS)))
        x[4]=1.
        base=dict(action="frown", distances=dict(smile=.7, frown=.4, surprise=.42))
        self.assertFalse(refine(x,base)["reordered"])
        base["distances"]["smile"]=np.nan
        with self.assertRaises(ValueError):
            refine(x,base)
