from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import json
import cv2
import numpy as np

from vision import FaceVision, draw_face
from vision.core import TemporalFilter, prepare, geometry
from vision.draw import preview
from vision.reference import ACTIONS, predict, vote, metrics
from vision.trials import Trials
from vision.sources import open_stream, read_image

IMAGE = Path(__file__).resolve().parents[1]/"examples"/"astronaut.png"


class Logic(TestCase):
    def test_separate_sets(self):
        from evaluate import validate
        validate()

    def test_closed(self):
        sample = SimpleNamespace(detected=True, action_scores={"wink":1.},quality={"both_closed":True})
        self.assertEqual(predict(sample),"uncertain")

    def test_short_test(self):
        with TemporaryDirectory() as tmp:
            quiz = Trials(tmp,10)
            self.assertEqual(len(quiz.plan),70)
            self.assertTrue(all(quiz.plan.count(k)==10 for k in ACTIONS))
            quiz.begin(0)
            quiz.step(4,None)
            self.assertEqual(quiz.pairs[0][1],"uncertain")
            self.assertRaises(ValueError,Trials,tmp,0)

    def test_score_priority(self):
        sample = SimpleNamespace(detected=True,action_scores={"neutral":.2,"smile":.3,"frown":.5})
        self.assertEqual(predict(sample),"frown")
        sample.detected = False
        self.assertEqual(predict(sample),"no_face")

    def test_color_size_dark(self):
        bgr = np.zeros((320, 640, 3), np.uint8)
        bgr[:, :, 0] = 100
        rgb, gray, quality = prepare(bgr, 320, False)
        self.assertEqual(gray.shape, (160, 320))
        self.assertEqual(rgb[0, 0].tolist(), [0, 0, 100])
        self.assertFalse(quality["enhanced"])
        self.assertTrue(prepare(bgr, 320, True)[2]["enhanced"])

    def test_distance(self):
        pts = np.zeros((478, 3))
        pts[33, 0], pts[291, 1] = .5, .5
        self.assertAlmostEqual(geometry(pts, 640, 320)["mouth_width"], .5)
        self.assertFalse(geometry(pts*0, 640, 320))

    def test_ema(self):
        smooth = TemporalFilter(75)
        a = np.zeros((478, 3))
        smooth.update(0, a, {"x":0})
        p, s = smooth.update(75, a+.05, {"x":1})
        self.assertAlmostEqual(s["x"], 1-np.exp(-1))
        self.assertAlmostEqual(p[0, 1], .05*s["x"])
        self.assertEqual(smooth.update(500, a, {"x":1})[1]["x"], 1)
        self.assertEqual(smooth.update(520, a+1, {"x":0})[1]["x"], 0)

    def test_vote(self):
        self.assertEqual(vote(["smile", "frown"]), "uncertain")
        self.assertEqual(vote(["no_face"]*3+["neutral"]), "no_face")
        self.assertEqual(metrics([("neutral","neutral"), ("smile","no_face")])["accuracy"], .5)

    def test_guided(self):
        with TemporaryDirectory() as tmp:
            quiz = Trials(tmp)
            quiz.begin(0)
            for i, target in enumerate(quiz.plan):
                r = SimpleNamespace(timestamp_ms=i, detected=True, quality={"flags":[]},
                                    action_scores={target:1.})
                for j in range(10):
                    quiz.step(4*i+2+j/10, r)
                quiz.step(4*i+4, r)
            self.assertTrue(quiz.done)
            score = json.loads((Path(tmp)/"score.json").read_text())
            self.assertEqual(score["correct"], 21)

    @patch("vision.sources.cv2.VideoCapture")
    def test_camera_mock(self, factory):
        # 不打开真实硬件
        cap = factory.return_value
        cap.get.return_value = 30.
        cap.read.return_value = (True, np.zeros((10, 10, 3), np.uint8))
        with open_stream(0) as (frames, fps):
            self.assertLess(next(frames)[0], next(frames)[0])
        cap.release.assert_called_once()

    @patch("vision.sources.cv2.VideoCapture")
    def test_error_close(self, factory):
        factory.return_value.isOpened.return_value = False
        with self.assertRaises(OSError):
            with open_stream("missing.mp4"):
                pass
        factory.return_value.release.assert_called_once()


class ModelIntegration(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frame = read_image(IMAGE)
        cls.model = FaceVision(video=False)

    @classmethod
    def tearDownClass(cls):
        cls.model.close()

    def test_real_face(self):
        r = self.model.process(self.frame, 0)
        self.assertEqual(r.landmarks.shape, (478, 3))
        self.assertEqual(len(r.blendshapes), 52)
        self.assertEqual(set(r.action_scores), set(ACTIONS))
        self.assertAlmostEqual(sum(r.action_scores.values()),1.,places=5)
        guide=Trials("unused").step(0,r)
        self.assertEqual(preview(self.frame,r,30,"off",guide,True).shape,(600,912,3))
        self.assertEqual(predict(r), "smile")
        json.dumps(r.to_dict(raw=True), allow_nan=False)
        self.assertNotIn("landmarks", r.to_dict(points=False))
        self.assertGreater(r.features["mouth_width"], 0)
        for mode in ("contour", "mesh"):
            self.assertFalse(np.array_equal(draw_face(self.frame, r, mode), self.frame))
        self.assertEqual(preview(self.frame, r, 0, "contour").shape, (600, 912, 3))

    def test_blank(self):
        r = self.model.process(np.zeros_like(self.frame), 0)
        self.assertEqual(predict(r), "no_face")
        self.assertFalse(r.blendshapes)
        self.assertEqual(r.landmarks.shape, (0, 3))

    def test_invalid(self):
        for bad in (None, np.zeros((0,0,3), np.uint8), self.frame[:,:,0], self.frame/255):
            with self.assertRaises(ValueError):
                self.model.process(bad)

    def test_video(self):
        with FaceVision() as model:
            self.assertTrue(model.process(self.frame, 0).detected)
            with self.assertRaises(ValueError):
                model.process(self.frame, 0)
            self.assertFalse(model.process(np.zeros_like(self.frame), 40).detected)
            self.assertIsNone(model.filter.last)
            self.assertTrue(model.process(self.frame, 80).detected)
