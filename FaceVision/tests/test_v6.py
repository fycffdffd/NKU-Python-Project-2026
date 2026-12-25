"""V6 回归，无相机或网络访问。"""
import csv,json,tempfile,unittest
from pathlib import Path
from xml.etree import ElementTree
import numpy as np
from vision.scene import SceneVision
from vision.sources import read_image
from vision.events import EventDetector
from vision.personal import Profile,SCALES
from vision.temporal import TemporalGate,features
from vision.visibility import visible_only
from vision.reference import ACTIONS,metrics
from vision.trials import Trials
from vision.dashboard import dashboard
from charts import build

ROOT=Path(__file__).resolve().parents[1]


def state(tag="neutral",shut=False,i=1):
    return dict(track_id=i,adjusted=dict(blink_min=.85 if shut else .02,
                ear_max=.08 if shut else .31),tags=[tag],intensity={tag:.9})


class Events(unittest.TestCase):
    def test_debounce(self):
        e=EventDetector()
        e.step(0,[state("smile")])
        self.assertFalse(e.step(160,[state()]))
        self.assertFalse(e.flush())

    def test_peak_and_end(self):
        e=EventDetector()
        for t,v in [(0,.71),(100,.95),(200,.69)]:
            e.step(t,[dict(state("smile"),intensity={"smile":v})])
        event,=e.step(320,[state()])
        self.assertEqual((event["peak_ms"],event["duration_ms"],event["reason"]),(100,200,"release"))

    def test_flush_and_lost(self):
        e=EventDetector()
        for t in [0,90,180]:
            e.step(t,[state("wink"),state("open",i=2)])
        self.assertEqual(e.step(260,[state("wink")])[0]["track_id"],2)
        self.assertEqual(e.flush()[0]["reason"],"eof")
        self.assertEqual(e.flush(),[])

    def test_blink_pair(self):
        e=EventDetector()
        events=[]
        for t in range(0,500,50):
            events+=e.step(t,[state(shut=t in (50,100,300,350))])
        self.assertEqual([v["action"] for v in events],["blink","blink","double_blink"])

    def test_interrupted_blink(self):
        e=EventDetector()
        for t in [0,50,100]:
            e.step(t,[state(shut=t>0)])
        self.assertFalse(e.step(160,[]))
        self.assertFalse(e.step(250,[state()]))

    def test_gap(self):
        e=EventDetector()
        for t in [0,100,200]:
            e.step(t,[state("pout")])
        self.assertEqual(e.step(999,[state("pout")])[0]["reason"],"gap")
        self.assertFalse(e.flush())


class Models(unittest.TestCase):
    def test_temporal_invariance(self):
        x=np.random.default_rng(12).random((5,7))
        np.testing.assert_allclose(features(x),features(x[:,::-1]))

    def test_neural_gate(self):
        g=TemporalGate()
        scores=dict.fromkeys(ACTIONS,0.)
        scores["smile"]=1.
        self.assertEqual(g.update(0,scores,75),(1.,None))
        a,v=g.update(40,scores,75)
        self.assertTrue(0<a<1 and 0<v<1)
        self.assertEqual(g.update(999,scores,75),(1.,None))

    def test_profile(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"p.json"
            profile=Profile(path)
            c=dict.fromkeys(SCALES,0.)
            q=dict(pose=dict(yaw=0,pitch=0,roll=0),span=80,personal_input=c)
            profile.teach("neutral",q)
            profile.teach("smile",dict(q,personal_input=dict(c,smile=.9)))
            profile.teach("smile",dict(q,personal_input=dict(c,smile=.7)))
            other=Profile(path)
            self.assertEqual(other.counts,dict(neutral=1,smile=2))
            x=dict.fromkeys(ACTIONS,0.)
            x.update(smile=.4,neutral=.6)
            self.assertGreater(other.apply(x,dict(c,smile=.8))["smile"],.5)
            self.assertEqual(x["smile"],.4)
            for bad in [dict(q,occlusion_risk=True),{},dict(q,calibrating=True)]:
                with self.assertRaises(ValueError):
                    other.teach("smile",bad)
            self.assertEqual(Profile(path).counts,other.counts)

    def test_profile_protection(self):
        with self.assertRaises(ValueError):
            SceneVision(profile="p.json",max_faces=2)
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"existing.json"
            p.write_text("{}")
            with self.assertRaises(ValueError):
                Profile(p)
            self.assertEqual(p.read_text(),"{}")

    def test_combined_mask(self):
        scores,levels=visible_only(["right_eye","mouth"],dict.fromkeys(ACTIONS,1.),{})
        self.assertIsNone(scores)
        self.assertEqual(sum(levels.values()),0.)

    def test_real_pipeline(self):
        im=read_image(ROOT/"examples/astronaut.png")
        with tempfile.TemporaryDirectory() as d, SceneVision(profile=Path(d)/"p.json") as m:
            for i in range(5):
                r=m.process(im,i*60)
            self.assertTrue(r.detected)
            json.dumps(r.to_dict(),allow_nan=False)
            self.assertIn("temporal",r.quality)
            self.assertEqual(dashboard(im,[r],m).shape[0],654)
            m.process(np.zeros_like(im),360)
            self.assertFalse(m.detector.states)


class Report(unittest.TestCase):
    def test_event_chart(self):
        from event_chart import render
        from vision.events import FIELDS
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            with (path/"events.csv").open("w",encoding="utf-8-sig",newline="") as f:
                w=csv.writer(f)
                w.writerow(FIELDS)
                w.writerow([1,"smile",0,120,200,200,.8,5,"eof"])
            render(path,0,200)
            output=(path/"events.html").read_text(encoding="utf8")
            self.assertIn("微笑",output)
            self.assertIn("流结束",output)

    def test_visible_model(self):
        from vision.visibility import model
        params=model()
        for mask,region,allowed in [(["mouth"],"upper",{"frown","wink"}),
                                    (["left_eye"],"lower",{"smile","open","pout"})]:
            c=dict(zip(params[region+"_keys"],params[region+"_mean"]))
            _,levels=visible_only(mask,dict.fromkeys(ACTIONS,.6),c)
            self.assertEqual({k for k,v in levels.items() if v},allowed)

    def test_trial_report(self):
        with tempfile.TemporaryDirectory() as d:
            t=Trials(Path(d),1)
            t.pairs=[("neutral","no_face"),("open","open")]
            t.done=True
            t.save()
            self.assertIn("50.00%",(Path(d)/"report.html").read_text(encoding="utf8"))
            ElementTree.parse(Path(d)/"charts/七类混淆矩阵.svg")

    def test_external(self):
        with (ROOT/"results/ck_predictions.csv").open() as f:
            data=list(csv.DictReader(f))
        m=metrics([(r["target"],r["prediction"]) for r in data])
        original=json.loads((ROOT/"results/cross.json").read_text())
        self.assertEqual(m["confusion"],original["confusion"])
        self.assertEqual(len({r["sha256"] for r in data}),320)
        self.assertEqual(len({r["file"].split("_")[0] for r in data}),123)
