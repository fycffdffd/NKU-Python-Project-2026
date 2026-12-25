"""检查 V7 的训练边界、短时沿用、输入质量、输出统计。"""
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from collections import defaultdict
import csv,json,hashlib
import numpy as np
import cv2
from vision.scene import SceneVision
from vision.sources import read_image
from vision.robust import BriefMemory,recover,weights
from vision.reference import ACTIONS,predict,metrics
from vision.adaptive import reject
from vision.sequence import Timeline
from validate_v6 import block

ROOT=Path(__file__).resolve().parents[1]


class Continuity(TestCase):
    def setUp(self):
        self.gray=np.random.default_rng(48).integers(0,255,(160,160),dtype="uint8")
        self.m=BriefMemory()
        points=np.full((478,3),.5)
        points[33,0]=.25
        points[263,0]=.75
        self.r=SimpleNamespace(raw_landmarks=points,width=160,height=160,quality={})
        self.p=dict(smile=.9,neutral=.1)

    def train(self,n=3):
        for i in range(n):
            self.m.observe(40*i,self.p,self.gray,self.r)

    def test_hold_expires(self):
        self.train()
        for t in [120,200,360]:
            self.assertEqual(self.m.bridge(t,["mouth"],self.gray,self.r),self.p)
        self.assertIsNone(self.m.bridge(361,["mouth"],self.gray,self.r))

    def test_two_frames_are_insufficient(self):
        self.train(2)
        self.assertIsNone(self.m.bridge(180,["mouth"],self.gray,self.r))

    def test_different_appearance(self):
        self.train()
        self.assertIsNone(self.m.bridge(180,["mouth"],255-self.gray,self.r))
        self.assertIsNone(self.m.bridge(210,["mouth"],self.gray,self.r))

    def test_loss_or_replacement(self):
        self.train()
        self.r.raw_landmarks[1,0]=.76
        self.assertIsNone(self.m.bridge(180,["mouth"],self.gray,self.r))

    def test_compound_mask(self):
        self.train()
        mask=["right_eye","mouth"]
        self.assertIsNone(self.m.bridge(120,mask,self.gray,self.r))
        self.assertIsNone(recover(mask,None,None,None,None,None)[0])

    def test_no_auxiliary_tag(self):
        levels=dict.fromkeys(ACTIONS,.95)
        tags,ongoing,_=Timeline().step(100,"open",levels,partial=True)
        self.assertEqual(tags,["open"])
        self.assertEqual(list(ongoing),tags)


class Pipeline(TestCase):
    def test_blur_is_still_rejected(self):
        q={"span":180,"sharpness":1.,"normalized_sharpness":4.}
        p=dict(smile=.89,neutral=.11)
        reasons=reject(SimpleNamespace(quality=q),dict(pitch=0,yaw=0,roll=0),p)
        self.assertIn("blur",reasons)

    def test_mask_on_stream(self):
        img=read_image(ROOT/"examples/astronaut.png")
        with SceneVision(video=True) as m:
            for j in range(5):
                r=m.process(img,j*40)
            masked=block(img,r,"mouth")
            for j in range(5,16):
                r=m.process(masked,40*j)
                self.assertTrue(r.detected)
                self.assertIn("mouth",r.quality["hidden_regions"])
                json.dumps(r.to_dict(),allow_nan=False)
                self.assertLessEqual(r.quality.get("continuity_ms",0),280)
                self.assertNotIn("blink",[v["action"] for v in m.events])
            self.assertNotIn("continuity_ms",r.quality)

    def test_train_counts(self):
        p=weights()
        self.assertEqual(len(p["mouth_fer_bank"]),640)
        self.assertEqual(len(p["eye_fer_bank"]),512)
        self.assertEqual(len(p["pair_fer_bank"]),41)

    def test_holdout_separation_and_scores(self):
        seen=set()
        for path in ("examples/samples.csv","results/ck_predictions.csv"):
            with (ROOT/path).open() as f:
                seen.update(r["sha256"] for r in csv.DictReader(f))
        for group in ["fei","field"]:
            with (ROOT/"examples"/(group+"_protocol.csv")).open() as f:
                for row in csv.DictReader(f):
                    self.assertNotIn(row["sha256"],seen)
                    seen.add(row["sha256"])
        groups=defaultdict(list)
        with (ROOT/"results/holdout_rows.csv").open() as f:
            for row in csv.DictReader(f):
                groups[row["condition"]].append((row["target"],row["prediction"]))
        report=json.loads((ROOT/"results/holdout.json").read_text())
        self.assertEqual(len(groups["fei"]),400)
        self.assertEqual(len(groups["field"]),35)
        for k,pairs in groups.items():
            self.assertEqual(metrics(pairs)["confusion"],report[k]["confusion"])

    def test_fixed_weights(self):
        for experiment in ["cross","regression","continuity","holdout"]:
            report=json.loads((ROOT/"results"/(experiment+".json")).read_text())
            for name,digest in report["weights"].items():
                self.assertEqual(digest,hashlib.sha256((ROOT/"models"/name).read_bytes()).hexdigest())
