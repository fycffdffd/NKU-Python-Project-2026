"""针对复核器、校准和分折隔离的回归测试。"""
from unittest import TestCase
import numpy as np
from vision.adaptive import REST
from vision.review import redistribute,relative,refine
from vision.signals import ACTIONS
from train_review import train_subset,template

LOCAL={"inner":0.,"outer":0.,"wide":0.}
C=dict(REST,press=.03,eye_ratio=.92,funnel=.02)


class TestReview(TestCase):
    def test_preserves_pair_mass(self):
        z=np.log([.1,.4,.5])
        redistribute(z,1,2,-3.)
        self.assertAlmostEqual(np.exp(z[1:]).sum(),.9)
        self.assertAlmostEqual(np.exp(z[0]),.1)

    def test_relative_without_motion(self):
        value=relative(C,REST)
        self.assertGreater(value[0],0)
        self.assertEqual(value[1:].sum(),0)

    def test_relative_brow(self):
        c=dict(C,brow_down=.46,ear_min=.24,ear_max=.25,brow=.20)
        scores=dict(zip(ACTIONS,[.80,.01,.14,.01,.01,.01,.02]))
        initial=refine(scores,c,LOCAL,None,{})
        q={}
        calibrated=refine(scores,c,LOCAL,REST,q)
        self.assertEqual(max(initial,key=initial.get),"neutral")
        self.assertEqual(max(calibrated,key=calibrated.get),"frown")
        self.assertIn("calibration_shift",q)
        self.assertAlmostEqual(sum(calibrated.values()),1.)

    def test_closed_veto(self):
        scores=dict.fromkeys(ACTIONS,1/7)
        self.assertEqual(refine(scores,C,LOCAL,REST,{"both_closed":True}),scores)

    def test_holdout_not_used(self):
        rng=np.random.default_rng(99)
        pool={"people":np.repeat(["A","B","C"],4),
              "labels":np.tile(["neutral","pout","surprise","open"],3),
              "h64":rng.normal(size=(12,12)), "h80":rng.normal(size=(12,16)),
              "anchors":rng.normal(size=(12,14,3))}
        fitted=train_subset(pool,["C"])
        pose=template(pool,["C"])
        for k in ("h64","h80","anchors"):
            pool[k][-4:]+=200
        for k,v in train_subset(pool,["C"]).items():
            np.testing.assert_array_equal(v,fitted[k])
        np.testing.assert_array_equal(template(pool,["C"]),pose)

    def test_texture_gate(self):
        scores=dict(zip(ACTIONS,[.86,.03,.01,.01,.01,.01,.07]))
        # 嘴部纹理偏向嘟嘴，若几何特征缺乏证据仍保留中性。
        out=refine(scores,C,dict(LOCAL,inner=1.,outer=1.),None,{})
        self.assertEqual(max(out,key=out.get),"neutral")
