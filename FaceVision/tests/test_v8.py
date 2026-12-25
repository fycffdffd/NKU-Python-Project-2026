"""真实拒判标记、遮挡路由、历史过期和样本隔离。"""
import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import cv2
import numpy as np
from vision import SceneVision
from vision.adaptive import reject
from vision.events import EventDetector
from vision.reference import ACTIONS,metrics,predict
from vision.robust import challenge_weights,REGIONAL,regions,apply,fuse_regions
from vision.personal import Profile,SCALES,vector
from vision.visibility import textured_cover
from vision.sources import read_image
from vision.dashboard import dashboard
from validate_v6 import block
from stress import variants

ROOT=Path(__file__).resolve().parents[1]


def frame(closed=False,quality=None):
    q=dict(track_id=1,span=100,both_closed=closed,tags=[] if closed else ["neutral"],
           adjusted=dict(blink_min=.8 if closed else .02,ear_max=.07 if closed else .30))
    q.update(quality or {})
    reject(SimpleNamespace(quality=q),dict(yaw=0,pitch=0,roll=0),dict(neutral=.92,smile=.08))
    return q


class Blinks(TestCase):
    def test_closed_rejection_is_an_observation(self):
        e=EventDetector()
        out=[]
        for i,v in enumerate([0,1,1,0,0,1,1,0]):
            q=frame(bool(v))
            if v:
                self.assertIn("closed",q["rejection"])
            out+=e.step(i*50,[q])
        self.assertEqual([s["action"] for s in out],["blink","blink","double_blink"])

    def test_low_quality_interrupts_blink(self):
        for problem in [dict(occlusion_risk=True),dict(span=20),dict(sharpness=1)]:
            e=EventDetector()
            for j,q in enumerate([frame(),frame(True),frame(True,problem),frame(True),frame()]):
                self.assertFalse(e.step(60*j,[q]))

    def test_long_closure_is_not_blink(self):
        e=EventDetector()
        for j,v in enumerate([0]+[1]*12+[0]):
            self.assertFalse(e.step(50*j,[frame(bool(v))]))


class Damage(TestCase):
    def test_texture(self):
        r=np.random.default_rng(18)
        patch8=r.normal(114,5,(32,64)).astype("uint8")
        self.assertTrue(textured_cover(patch8))
        self.assertFalse(textured_cover(np.zeros_like(patch8)))
        patch8[:,28:32]=15
        self.assertFalse(textured_cover(patch8))

    def test_dark_eye_edge(self):
        # 两条模糊的眼睑轮廓，只有 7 个像素高。
        y,x=np.indices((7,15))
        t=y+.06*x
        shade=24-15*np.exp(-((t-2)/1.15)**2)+15*np.exp(-((t-5)/1.15)**2)
        self.assertFalse(textured_cover(shade.astype("uint8")))

    def test_tiny_face_needs_two_votes(self):
        q=dict(span=32)
        r=SimpleNamespace(quality=q)
        angles=dict(yaw=0,pitch=0,roll=15)
        scores=dict(neutral=.83,smile=.17)
        reject(r,angles,scores)
        self.assertIn("small",q["rejection"])
        q["small_review"]=dict(used=False)
        reject(r,angles,scores)
        self.assertIn("small",q["rejection"])
        q["small_review"]["used"]=True
        reject(r,angles,scores)
        self.assertFalse(q["rejection"])

    def test_new_weights(self):
        params=challenge_weights()
        for branch,n in [("soft",640),("glare",512),("fabric",640)]:
            self.assertEqual(len(params[branch+"_fer_bank"]),n)
            self.assertEqual(params[branch+"_bias"].shape,(len(ACTIONS),))

    def test_inference_and_profile_guards(self):
        img=read_image(ROOT/"examples/astronaut.png")
        with tempfile.TemporaryDirectory() as d,SceneVision(video=False,profile=Path(d)/"u.json") as m:
            face=m.process(img,0)
            for k,variant in variants(img,face,8100):
                r=m.process(variant,0)
                json.dumps(r.to_dict(),allow_nan=False)
                if k in ("cloth","lens"):
                    self.assertTrue(r.quality["occlusion_risk"])
                    with self.assertRaises(ValueError):
                        m.teach("smile",r)
                    with self.assertRaises(ValueError):
                        m.set_reference(variant)
                    self.assertEqual(dashboard(variant,[r],m).shape[0],654)
            self.assertFalse(m.profile.path.exists())

    def test_memory_cannot_extend_with_ema(self):
        img=read_image(ROOT/"examples/astronaut.png")
        fixed=dict.fromkeys(ACTIONS,0.)
        fixed["frown"]=1.
        bridge=dict.fromkeys(ACTIONS,0.)
        bridge["smile"]=1.
        with SceneVision(video=True,tau_ms=5000) as m:
            r=m.process(img,0)
            covered=block(img,r,"mouth")
            with patch("vision.scene.recover",return_value=(fixed,dict.fromkeys(ACTIONS,0.))), \
                 patch("vision.robust.BriefMemory.bridge",side_effect=[bridge,None]):
                self.assertEqual(predict(m.process(covered,40)),"smile")
                self.assertEqual(predict(m.process(covered,80)),"frown")


class Evidence(TestCase):
    def test_stress_tables(self):
        for folder in [ROOT/"results",ROOT/"results/v7"]:
            stats=json.loads((folder/"stress.json").read_text())
            with (folder/"stress_rows.csv").open() as f:
                records=list(csv.DictReader(f))
            for k in ("original","cloth","lens","low"):
                subset=[r for r in records if r["case"]==k]
                self.assertEqual(len({r["file"] for r in subset}),160)
                actual=metrics([(r["target"],r["prediction"]) for r in subset])
                self.assertEqual(actual["confusion"],stats[k]["confusion"])

    def test_same_combined_inputs(self):
        def pairs(folder):
            with (folder/"combined_rows.csv").open() as f:
                return [(r["file"],r["target"]) for r in csv.DictReader(f)]
        folder=ROOT/"results"
        self.assertEqual(len(pairs(folder)),160)
        self.assertEqual(pairs(folder),pairs(folder/"v7"))

class Refinement(TestCase):
    def test_regional_scores(self):
        x=np.zeros(595,dtype=np.float32)
        im=np.zeros((208,160),dtype=np.uint8)
        points=np.full((478,3),80.,dtype=np.float64)
        for branch in REGIONAL:
            p=apply(branch,regions(branch,x,im,points))
            self.assertEqual(len(p),7)
            self.assertTrue(np.isfinite(p).all())
            self.assertAlmostEqual(p.sum(),1.,places=4)

    def test_personal_separation(self):
        with tempfile.TemporaryDirectory() as folder:
            model=Profile(Path(folder)/"profile.json")
            c=dict.fromkeys(SCALES,0.)
            scores=dict.fromkeys(ACTIONS,0.)
            scores.update(smile=.01,neutral=.99)
            for k,v in (("smile",.9),("open",.2),("neutral",0.)):
                model.means[k]=vector(dict(c,smile=v))
                model.counts[k]=1
            query=dict(c,smile=.8)
            fixed=model.apply(scores,query)
            self.assertGreater(fixed["smile"],.5)
            self.assertAlmostEqual(sum(fixed.values()),1.)
            model.means["open"]=vector(query)
            self.assertEqual(model.apply(scores,query),scores)
            del model.means["neutral"]
            model.means["open"]=vector(c)
            scores.update(smile=.45,neutral=.55)
            self.assertEqual(model.apply(scores,query),scores)

    def test_same_observations(self):
        for name,keys in [("v7_rows",("file","target","condition")),
                          ("combined_rows",("file","target")),
                          ("stress_rows",("file","target","case")),
                          ("holdout_rows",("file","target","condition")),
                          ("ck_predictions",("file","target","sha256"))]:
            def observations(folder):
                with (folder/(name+".csv")).open() as f:
                    return [tuple(row[k] for k in keys) for row in csv.DictReader(f)]
            root=ROOT/"results"
            self.assertEqual(observations(root),observations(root/"v8"))

    def test_regional_guards(self):
        # 眼睛被挡时，不允许局部模型凭空产生单眼动作。
        src=np.array([.52,0,0,0,0,.48,0])
        aux=np.array([.01,0,0,0,0,.99,0])
        np.testing.assert_equal(fuse_regions("glare",src,aux,{}),src)
        # 嘴被挡而眼眉没有动作时，不用弱证据推翻中性。
        src=np.array([.62,0,.38,0,0,0,0])
        aux=np.array([.42,0,.58,0,0,0,0])
        cues=dict(brow_inner=.02,brow_down=.07)
        np.testing.assert_equal(fuse_regions("mouth",src,aux,cues),src)
        cues["brow_down"]=.6
        np.testing.assert_equal(fuse_regions("mouth",src,aux,cues),aux)

    def test_conflicting_votes(self):
        src=np.array([.55,0,.33,0,0,0,.12])
        aux=np.array([.30,0,.05,0,0,0,.65])
        # 局部第一名不在原结果的两名候选里，保持原判。
        for branch in ("eye","glare","mouth","fabric"):
            np.testing.assert_equal(fuse_regions(branch,src,aux,{}),src)
