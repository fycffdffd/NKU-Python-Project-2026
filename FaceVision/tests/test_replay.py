import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from algorithm import ReplayInspector, replay

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples/replay_demo"


class ReplayTest(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.folder = Path(d.name)
        self.frames = self.folder / "frames.jsonl"
        self.events = self.folder / "events.csv"
        self.prompts = self.folder / "prompts.csv"
        self.rows = (DEMO / "frames.jsonl").read_text(encoding="utf8").splitlines()
        self.header, self.lost, self.eof = (DEMO / "events.csv").read_text(
            encoding="utf8").splitlines()
        self.frames.write_text("\n".join(self.rows), encoding="utf8")
        self.events.write_text(self.header + "\n", encoding="utf-8-sig")

    def test_demo_delivers_each_event_once(self):
        seen = []
        engine = ReplayInspector(lambda sample, events: seen.append((sample.t_ms, events)))
        report = replay(DEMO, engine)
        self.assertEqual([t for t, events in seen if events], [300])
        self.assertEqual(report["eof_events"], 1)
        self.assertEqual([e["reason"] for e in report["events"]], ["lost", "eof"])
        self.assertEqual(report["prompts"][1], {"step_id": 2, "shown_ms": 600})
        self.assertEqual(report["valid_frames"], 8)
        self.assertAlmostEqual(report["coverage"], 2/3)
        self.assertIs(report, engine.finish(900, ()))
        self.assertEqual(report, replay(DEMO, ReplayInspector()))

    def test_csv_is_authoritative_and_deduplicated(self):
        record = json.loads(self.rows[0])
        record["quality"]["events"] = [{"action": "frown"}]
        self.rows[0] = json.dumps(record)
        self.frames.write_text("\n".join(self.rows), encoding="utf-8-sig")
        self.events.write_text("\n".join([self.header, self.eof, self.lost, self.lost]),
                               encoding="utf-8-sig")
        report = replay(self.folder, ReplayInspector())
        self.assertEqual([e["action"] for e in report["events"]], ["smile", "open"])
        self.assertEqual(report["prompts"], [])

    def test_prompt_sent_before_next_frame(self):
        self.prompts.write_text("step_id,shown_ms\n1,51\n", encoding="utf8")
        seen = []
        engine = ReplayInspector(lambda s, _: seen.append(len(engine.prompts)))
        replay(self.folder, engine)
        self.assertEqual(seen[:2], [0, 1])

    def test_end_of_stream_checks(self):
        self.prompts.write_text("step_id,shown_ms\n1,1000\n", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "prompts.csv"):
            replay(self.folder, ReplayInspector())

    def test_empty_single_frame_no_events(self):
        self.frames.write_text("", encoding="utf8")
        with self.assertRaisesRegex(ValueError, "没有帧记录"):
            replay(self.folder, ReplayInspector())
        self.frames.write_text(self.rows[4], encoding="utf8")
        report = replay(self.folder, ReplayInspector())
        self.assertIsNone(report["coverage"])
        self.assertEqual(report["events"], [])
        self.assertEqual(report["valid_frames"], 0)

    def test_bad_frame_has_line_number_and_cancels(self):
        for bad in ("{", self.rows[0], '{"faces":[]}'):
            self.frames.write_text(self.rows[0] + "\n" + bad, encoding="utf8")
            engine = ReplayInspector()
            with self.assertRaisesRegex(ValueError, "frames.jsonl:2"):
                replay(self.folder, engine)
            self.assertEqual(engine.cancelled, "replay_error")

    def test_bad_csv_or_wrong_track(self):
        for data in ("bad_header", self.header + "\nbad", self.header + "\n2" + self.lost[1:],
                     "\n".join([self.header, self.lost, self.lost.replace("lost", "eof")])):
            self.events.write_text(data, encoding="utf8")
            with self.assertRaisesRegex(ValueError, "events.csv"):
                replay(self.folder, ReplayInspector())

    def test_coverage_excludes_track_calibration_and_time_gaps(self):
        records = [json.loads(self.rows[0]) for _ in range(4)]
        for r, t, track, calibrated in zip(records, (0, 100, 200, 600),
                                           (1, 2, 2, 2), (False, False, True, True)):
            r["timestamp_ms"] = t
            r["quality"].update(track_id=track, calibrated=calibrated)
        self.frames.write_text("\n".join(map(json.dumps, records)), encoding="utf8")
        report = replay(self.folder, ReplayInspector())
        self.assertEqual(report["track_ids"], [1, 2])
        self.assertEqual(report["valid_ms"], 0)

    def test_cli_without_site_packages_and_no_overwrite(self):
        path = self.folder / "回放.json"
        cmd = [sys.executable, "-S", str(ROOT / "experiments/replay_challenge.py"),
               "--demo", "--output", str(path)]
        first = subprocess.run(cmd, cwd=self.folder, capture_output=True,
                               env={**os.environ, "PYTHONIOENCODING": "cp1252"})
        self.assertEqual(first.returncode, 0, first.stderr)
        self.assertIn("有效 8", first.stdout.decode("utf8"))
        self.assertEqual(json.loads(path.read_text(encoding="utf8"))["frames"], 10)
        self.assertNotEqual(subprocess.run(cmd, cwd=self.folder, capture_output=True).returncode, 0)
