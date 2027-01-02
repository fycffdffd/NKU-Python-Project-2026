"""用内存输入和模拟按键驱动采集窗口，保留 V9 EventDetector 与文件回读。"""
from contextlib import nullcontext
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from algorithm.contracts import CUE_KEYS
from algorithm.study import load_study
from vision import FrameResult
from vision.events import EventDetector

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from collect_samples import collect
sys.path.pop(0)


class Camera:
    def __init__(self):
        self.detector = EventDetector()

    def process_all(self, frame, t):
        action = "smile" if 2000 <= t <= 3350 else "neutral"
        cues = dict.fromkeys(CUE_KEYS, 0.)
        cues.update(smile=.6 if action == "smile" else 0., ear_max=.3)
        q = dict(track_id=1, adjusted=cues, rejection=[], intensity={action: .9}, tags=[action])
        self.events = self.detector.step(t, [q])
        points = np.zeros((478, 3))
        return [FrameResult(t,160,120,True,points,points,{},{},{},q,5.,{action:.95})]

    def finish_events(self):
        return self.detector.flush()


class CaptureTest(TestCase):
    def test_camera_save_only_on_manual_confirm(self):
        for confirm in (True, False):
            with TemporaryDirectory() as d:
                folder = Path(d)
                args = SimpleNamespace(split="train", camera=0, person="P01", actions=["smile"], repeats=1)
                image = np.zeros((120,160,3), np.uint8)
                frames = ((t, image) for t in range(0, 4050, 50))
                keys = iter([32]+[255]*76+[13 if confirm else 81])
                with patch("vision.scene.SceneVision", return_value=nullcontext(Camera())), \
                        patch("vision.sources.open_stream", return_value=nullcontext((frames,20.))), \
                        patch.object(cv2, "imshow") as show, patch.object(cv2, "waitKey", side_effect=lambda _: next(keys)), \
                        patch.object(cv2, "getWindowProperty", return_value=1), patch.object(cv2,"destroyAllWindows"):
                    collect(args,folder)
                    self.assertGreater(show.call_count, 70)
                self.assertEqual((folder/"manifest.csv").exists(), confirm)
                self.assertFalse(list(folder.rglob("*.png")))
                self.assertFalse(list(folder.rglob("*.mp4")))
                if confirm:
                    clips, skip = load_study([folder/"manifest.csv"])
                    self.assertEqual(len(clips), 1)
                    self.assertFalse(skip)
