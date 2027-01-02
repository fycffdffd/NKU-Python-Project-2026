"""纹理复核边界、数值实现和逐张对照。"""
import csv
from pathlib import Path
from unittest import TestCase
from unittest.mock import patch
import cv2
import numpy as np
from vision import occluded as oc
from vision.robust import masked_features

ROOT=Path(__file__).resolve().parents[1]


class OcclusionReview(TestCase):
    def test_direction_wrapping(self):
        z=np.random.default_rng(7).normal(size=(120,160)).astype("f")
        mag,ang=cv2.cartToPolar(cv2.Sobel(z,5,1,0),cv2.Sobel(z,5,0,1))
        a=ang*4/np.pi
        expected=np.hstack([oc.pooled(oc.symmetric(np.maximum(0,1-np.abs((a-i+4)%8-4))*mag),10)
                            for i in range(8)])
        np.testing.assert_allclose(oc.direction(z),expected,atol=1e-6)

    def test_all_binary_patterns(self):
        codes=oc.uniform_codes()
        for i in range(256):
            b=f"{i:08b}"
            edges=sum(b[j]!=b[j-1] for j in range(8))
            self.assertEqual(int(codes[i]),b.count("1") if edges<=2 else 9)

    def test_finite_flat_frame(self):
        im=np.full((208,160),128,np.uint8)
        base=masked_features(np.zeros(595),im,np.zeros((478,3)))
        for v,shape in [(oc.opinions(im,base),(5,7)),(oc.opinions(im),(3,))]:
            self.assertEqual(v.shape,shape)
            self.assertTrue(np.isfinite(v).all())
        self.assertEqual(oc.weights()["face_fer_bank"].shape,(1024,512))

    def test_veto_without_eye_evidence(self):
        cues=dict(eye_wide=.01,brow_inner=.1,brow_outer=.1,ear_max=.3,eye_ratio=.9)
        views=np.zeros((5,7))
        views[:,oc.SURPRISE]=.8
        for k in (oc.OPEN,oc.NEUTRAL):
            s=np.zeros(7)
            s[k],s[oc.SURPRISE]=.53,.45
            self.assertIsNone(oc.mouth_choice(s,views,cues))

    def test_unaffected_routes(self):
        s=np.array([.8,0,0,.2,0,0,0])
        with patch.object(oc,"opinions",side_effect=AssertionError):
            for k in ("mouth","eye","glare"):
                self.assertIs(oc.review_texture(k,s,s,None,None,{}),s)
            low=np.full(7,1/7)
            self.assertIs(oc.review_texture("fabric",low,low,None,None,{}),low)

    def test_preserve_margin_and_original(self):
        s=np.array([0,0,.42,0,0,0,.58])
        q={}
        with patch.object(oc,"opinions",return_value=np.array([.7,0,0])):
            out=oc.review_texture("glare",s,s,None,None,q)
        self.assertEqual(s.argmax(),oc.POUT)
        self.assertEqual(out.argmax(),oc.FROWN)
        np.testing.assert_equal(np.sort(s),np.sort(out))
        self.assertEqual(q["texture_review"]["cue"],"detail")

    def test_matched_evaluation(self):
        def read(name):
            with (ROOT/"results"/name).open(encoding="utf8") as f:
                return list(csv.DictReader(f))
        prev=read("v9/variable_rows.csv")
        curr=read("variable_rows.csv")
        to_key=lambda r:(r["condition"],r["file"],r["target"],r["V9"])
        self.assertCountEqual(map(to_key,prev),map(to_key,curr))
        expected={(r["file"],r["target"]) for r in prev}
        self.assertEqual(len(expected),160)
        extra=read("extra_seeds.csv")
        self.assertEqual(len(extra),6*2*160)
        self.assertEqual(len(set(r["seed"] for r in extra)),6)
        for seed in set(r["seed"] for r in extra):
            for k in ("lip","eye"):
                self.assertEqual({(r["file"],r["target"]) for r in extra
                                  if r["condition"]==k and r["seed"]==seed},expected)
