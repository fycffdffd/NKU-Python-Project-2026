"""参考差分、参考清除、回退和实验分母。"""
import csv
import json
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from vision.relative import (relative_vote,contour,differences,score,STATIC,
                             RELATIVE,patch_similarity)
from vision.adaptive import Calibration
from vision.scene import SceneVision

ROOT=Path(__file__).resolve().parents[1]


def records(path):
    with (ROOT/path).open(encoding="utf8") as f:
        return list(csv.DictReader(f))


class ReferenceReview(TestCase):
    def test_missing_reference_uses_static(self):
        s=np.array([.45,.0,.0,.0,.0,.0,.4])
        with patch("vision.relative.static_vote",return_value=s) as fallback:
            self.assertIs(relative_vote(s,None,None,{}),s)
            fallback.assert_called_once()

    def test_low_contrast_and_irrelevant_reference(self):
        img=np.random.default_rng(30).integers(0,255,(208,160),dtype=np.uint8)
        s=np.array([.6,.3,.1,0,0,0,0])
        for ref in [np.full_like(img,130),255-img,img[:100]]:
            with patch("vision.relative.differences",side_effect=AssertionError):
                self.assertIs(relative_vote(s,img,ref,{}),s)

    def test_numerics(self):
        im=np.random.default_rng(599).integers(0,255,(208,160),dtype=np.uint8)
        a=contour(im)
        b=differences(im,im)
        self.assertGreater(patch_similarity(im,im),.99)
        for name in STATIC:
            self.assertTrue(np.isfinite(score(name,a)).all())
        for name in RELATIVE:
            self.assertTrue(np.isfinite(score(name,b)).all())

    def test_anchor_lifecycle(self):
        c=Calibration()
        for reset in (c.reset,c.begin):
            c.anchor=np.ones((208,160),np.uint8)
            reset()
            self.assertIsNone(c.anchor)
            self.assertIsNone(c.base)

    def test_reference_quality(self):
        a=dict(yaw=0.,pitch=0.,roll=0.)
        c=dict(smile=.01,pucker=.56,gap=.01,ear_min=.25,brow_down=.1,
               width=.54,jaw=.01,funnel=.02)
        self.assertTrue(SceneVision.usable(c,a))
        self.assertFalse(SceneVision.usable(dict(c,width=.4),a))
        self.assertFalse(SceneVision.usable(dict(c,funnel=.45),a))

    def test_pairing(self):
        for name in ["confirm_seeds","fresh_seeds","extra_seeds","variable_rows"]:
            data=records("results/"+name+".csv")
            prior=records("results/v10/"+name+".csv")
            keys=lambda r:(r.get("seed",""),r["file"],r["condition"],r["target"],r["V10"])
            self.assertCountEqual(map(keys,data),map(keys,prior))
            for seed in set(r.get("seed") for r in data):
                group=[r for r in data if r.get("seed")==seed and r["condition"]=="lip"]
                self.assertEqual(len({r["file"] for r in group}),160)
                self.assertEqual(sum(r["file"]!=r["reference"] for r in group),130)
                self.assertTrue(all(r["calibrated"] and r["V11"] for r in group))

    def test_different_rest_images(self):
        old=records("examples/ck_rest_protocol.csv")
        new=records("examples/ck_rest_new.csv")
        self.assertFalse({r["blob"] for r in old}&{r["blob"] for r in new})
        final=records("examples/ck_rest_final.csv")
        self.assertFalse({r["blob"] for r in old+new}&{r["blob"] for r in final})
        for group,filename in [(old,"rest_pairs"),(new,"rest_new"),(final,"rest_final")]:
            results=records("results/"+filename+".csv")
            self.assertEqual(len(group),len(results))
            for r,p in zip(group,results):
                self.assertNotEqual(r["ref_blob"],r["blob"])
                self.assertEqual(r["person"],p["person"])
                self.assertTrue(r["reference"].startswith(r["person"]+"_"))
                self.assertTrue(r["query"].startswith(r["person"]+"_"))

    def test_closed_controls(self):
        data=json.loads((ROOT/"results/stress.json").read_text())
        self.assertEqual(data["closed"]["n"],30)
        self.assertEqual(data["closed"]["accepted"],0)
