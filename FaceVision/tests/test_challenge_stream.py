"""真实 V9 事件器、导出与回放联调，无需访问摄像头或启动桌面窗口。"""
from contextlib import nullcontext
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np

from algorithm import replay
from algorithm.contracts import ActionEvent, CUE_KEYS
from algorithm import adapt_frame
from algorithm.features import extract_demo
from algorithm.templates import build_template, save_templates
from algorithm.plan import load_plan
from algorithm.session import SessionScorer
from challenge_stream import ChallengeRun
from main import process_stream
from vision import FrameResult, SceneVision
from vision.events import EventDetector
from vision.sources import read_image
from v1_fixture import matcher


class SimulatedCamera:
    """替代图像推理，保留原始 EventDetector、窗口渲染、按键处理和日志路径。"""
    max_faces = 1
    video = True
    cal = SimpleNamespace(active=False)

    def __init__(self):
        self.detector = EventDetector()
        self.flushes = 0

    def process_all(self, image, t):
        action = "smile" if 2000 <= t <= 3200 else "neutral"
        cues = dict.fromkeys(CUE_KEYS, 0.)
        cues.update(ear_max=.3, smile=.6 if action == "smile" else 0.)
        q = dict(track_id=1, tags=[action], intensity={action: .8}, adjusted=cues,
                 rejection=[], flags=[], calibrated=False)
        self.events = self.detector.step(t, [q])
        pts = np.zeros((478, 3))
        return [FrameResult(t, 160, 120, True, pts, pts, {}, {}, {}, q, 5., {action: .95})]

    def finish_events(self):
        self.flushes += 1
        return self.detector.flush()


class StreamTest(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.out = self.root/"output"
        p = self.root/"plan.json"
        p.write_text('{"actions":["smile"]}')
        self.args = SimpleNamespace(camera=0, video=None, test=False, headless=False, faces=1,
                                    teach=None, no_reject=False, report=False, challenge=p,
                                    draw="off", export=True, save_video=False, full=False, limit=None)

    def camera(self, quit_at=10000):
        args = self.args
        run = ChallengeRun(args, self.out)
        model = SimulatedCamera()
        image = np.zeros((120, 160, 3), np.uint8)
        frames = ((t, image) for t in range(0, 7501, 50))

        def key(_):
            if run.state.phase == "READY" or run.state.done:
                return 32
            if run.last_ms is not None and run.last_ms >= quit_at:
                return ord("Q")
            return ord("C")  # 处于挑战中，不能意外触发校准

        with patch("main.open_stream", return_value=nullcontext((frames, 20.))), \
                patch.object(cv2, "namedWindow"), patch.object(cv2, "destroyAllWindows"), \
                patch.object(cv2, "imshow"), patch.object(cv2, "waitKey", side_effect=key), \
                patch.object(cv2, "getWindowProperty", return_value=1):
            process_stream(args, self.out, model, run)
        self.assertEqual(model.flushes, 1)
        return run

    def verify_replay(self):
        expected = json.loads((self.out/"result/score.json").read_text(encoding="utf8"))
        r = replay(self.out, SessionScorer(*load_plan(self.args.challenge)))
        self.assertEqual(dict(r, demo=False), expected)
        return r

    def test_camera_preview_export_and_replay(self):
        self.camera()
        r = self.verify_replay()
        self.assertEqual((r["mode"], r["status"], r["sequence_score"]), ("guided", "sequence_only", 100))
        self.assertEqual(len(r["attempts"]), 1)
        self.assertGreaterEqual(r["attempts"][0]["start_ms"], 1550)

    def test_v1_camera_export_and_replay(self):
        matcher().save(self.root/"v1.json")
        self.args.challenge.write_text('{"actions":["smile"],"matcher":"v1.json"}')
        self.camera()
        report = self.verify_replay()
        decision = report["attempts"][0]["classification"][0]
        self.assertEqual(report["matcher"], "expression-v1")
        self.assertEqual(decision["action"], "smile")
        self.assertEqual(len(decision["examples"]["smile"]), 2)
        self.assertIn("V1 轨迹复核", (self.out/"result/report.html").read_text(encoding="utf8"))

    def test_abort_flushes_tail_once_without_score(self):
        self.camera(2400)
        self.assertFalse((self.out/"result").exists())
        with (self.out/"events.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([e["reason"] for e in rows], ["eof"])

    def test_full_template_and_score_match_after_export(self):
        source = SimulatedCamera()
        frames = [adapt_frame(source.process_all(None, t)[0],
                              "smile" if 2000 <= t <= 3200 else "neutral")
                  for t in range(0, 4001, 50)]
        e = ActionEvent(1, "smile", 2000, 2000, 3200, "release")
        template = build_template([extract_demo(frames, e)], source="synthetic", template_id="test-v1")
        save_templates(self.root/"test.json", [template])
        self.args.challenge.write_text('{"actions":["smile"], "templates":"test.json"}')
        run = self.camera()
        r = self.verify_replay()
        self.assertEqual(r["status"], "complete")
        self.assertGreater(r["total"], 90)
        self.assertEqual(r["operations"][0]["scores"]["hold"], 100)
        self.assertEqual(run.state.phase, "DONE")

    def test_bad_options_rejected_before_camera_access(self):
        for opts in (dict(faces=2), dict(test=True), dict(no_reject=True), dict(headless=True),
                     dict(teach="smile"), dict(camera=None)):
            with self.assertRaises(ValueError):
                ChallengeRun(SimpleNamespace(**{**vars(self.args), **opts}), self.out)

    def test_real_scenevision_video_and_tail(self):
        # 直接在内存中送入随包样图，保留完整视觉推理和日志写入，不依赖视频编码器。
        self.args.camera = None
        self.args.video = Path("fixture.mp4")
        self.args.headless = True
        run = ChallengeRun(self.args, self.out)
        img = read_image(Path(__file__).resolve().parents[1]/"examples"/"astronaut.png")
        frames = ((t, img.copy()) for t in range(0, 601, 50))
        with SceneVision(video=True, max_faces=1) as model, \
                patch("main.open_stream", return_value=nullcontext((frames, 20.))), \
                patch.object(model, "finish_events", wraps=model.finish_events) as flush:
            process_stream(self.args, self.out, model, run)
            flush.assert_called_once()
        r = self.verify_replay()
        self.assertEqual(r["mode"], "replay")
        self.assertIsNone(r["matched_means"]["response"])
        self.assertIn("eof", str(r["issues"]))
        self.assertIsNone(r["total"])
