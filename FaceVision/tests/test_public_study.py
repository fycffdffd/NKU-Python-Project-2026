"""只用固定的内存曲线，不需要下载真人数据。"""
from dataclasses import replace
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"experiments"))
from public_study import analyze, compact_demo, compare, mouth_example, short_clip, strict_screen, train_bank
from public_videos import identify, record, write_rows
from dataclasses import asdict
from study_fixture import generate
sys.path.pop(0)


class PublicStudyTest(TestCase):
    def test_identity_and_view(self):
        for person, role in ((21, "train"), (26, "train"), (27, "test"),
                             (30, "test"), (31, "demo"), (32, "demo")):
            for variant in ("normal", "wig", "cap"):
                m = identify(f"famed_part3/{person}/{variant}/anger_ff.mov")
                self.assertEqual((m["person"], m["split"], m["action"]), (f"F{person}", role, "frown"))
        for path in ("21/cap/smile_tq.mov", "20/normal/smile_ff.mov", "../cap/anger_ff.mov"):
            self.assertIsNone(identify("famed_part3/"+path))

    def test_uncut_unobstructed_only(self):
        s = "MMM/video_no-cut/99_1N/99_1N_schaede_07_Lip-Pucker.mp4"
        self.assertEqual(identify(s)["action"], "pout")
        for invalid in (s.replace("1N","1S"), s.replace("no-cut","noelec"), s.replace("_no-cut","")):
            self.assertIsNone(identify(invalid))
        self.assertEqual(identify(s.replace("1N","2N"))["person"], "M99")

    def test_quality_and_strict_remain_separate(self):
        c = next(generate(42))
        e = replace(c.event, reason="eof")
        self.assertIsNone(strict_screen(c.frames, [e], c.action, True)[0])
        self.assertIsNotNone(strict_screen(c.frames, [c.event], c.action, True)[0])
        subset = c.frames[:20]+c.frames[24:]
        with self.assertRaisesRegex(ValueError, "150ms"):
            short_clip({}, subset)
        with self.assertRaisesRegex(ValueError, "换轨"):
            short_clip({}, [replace(c.frames[0], track_id=2)]+c.frames[1:])

    def test_test_label_cannot_select_window_or_train(self):
        clips = []
        for c in generate(42, persons=0):
            if c.action in ("smile", "frown"):
                meta = dict(action=c.action, person=c.person, split="train")
                clips.append(short_clip(meta, c.frames))
        c = next(generate(2026))
        original = short_clip({"action": "smile"}, c.frames)
        wrong = short_clip(dict(action="frown", person="other", split="test"),
                           [replace(f, label="open", tags=()) for f in c.frames])
        np.testing.assert_array_equal(original.delta, wrong.delta)
        bank, refs, first = train_bank(clips+[wrong])
        self.assertEqual([t.sample_count for t in bank.values()], [3,3])
        pairs, items = compare([wrong], bank, refs, first, "test", 1)
        self.assertEqual((len(pairs), len(items)), (2, 1))
        self.assertFalse(train_bank([clips[0]]*4)[0])

    def test_compact_requires_real_release_and_rest(self):
        c = next(generate(2026))
        short = [f for f in c.frames if f.t_ms >= 1700]
        self.assertIsNone(strict_screen(short, [c.event], c.action, True)[0])
        demo, duration = compact_demo(short, c.event)
        self.assertEqual(demo.action, "smile")
        self.assertGreaterEqual(duration, 200)
        with self.assertRaisesRegex(ValueError, "复位"):
            compact_demo([f for f in short if f.t_ms<=c.event.end_ms], c.event)
        with self.assertRaisesRegex(ValueError, "release"):
            compact_demo(short, replace(c.event, reason="eof"))
        with self.assertRaisesRegex(ValueError, "中性"):
            compact_demo([f for f in short if f.t_ms>=1950], c.event)

    def test_mouth_extension_only_bridges_external_blink(self):
        c = next(x for x in generate(2026) if x.action=="pout")
        e = c.event
        blink = lambda f: replace(f, invalid=("uncertain","both_closed","closed"))
        frames = [blink(f) if 0<f.t_ms-e.end_ms<=100 else f for f in c.frames]
        self.assertIsNone(strict_screen(frames, [e], "pout", True)[0])
        self.assertGreater(mouth_example(frames, e)[1][1], e.end_ms+100)
        with self.assertRaises(ValueError):
            mouth_example([blink(f) if f.t_ms==e.peak_ms else f for f in frames], e)
        with self.assertRaises(ValueError):
            mouth_example([blink(f) if f.t_ms>e.end_ms else f for f in frames], e)

    def test_offline_study_contract_in_sandbox(self):
        # 写入临时模拟的 V9 导出，仅测试实验文件间的约定。
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            source = list(generate(2026, persons=0))
            files = []
            for j, pid in enumerate([21,22,23,27,31]):
                for k, task in enumerate(["smile","anger","surprise"]):
                    files.append((f"famed_part3/{pid}/normal/{task}_ff.mov",source[j%3*6+k]))
            for session in ("1N","2N"):
                for k, task in ((0,"Smile-Closed"),(5,"Lip-Pucker")):
                    for i in range(3):
                        files.append((f"MMM/video_no-cut/99_{session}/99_{session}_schaede_{i}_{task}.mp4",
                                      source[i*6+k]))
            for ds in ["famed","mmm"]:
                entries = []
                for name, c in files:
                    if name.lower().startswith(ds):
                        info = dict(member=name, selected=1, **identify(name))
                        entries.append(info)
                        path = root/"features"/info["key"]
                        path.mkdir(parents=True)
                        meta = dict(**info, sha256=name, frames=len(c.frames), events=1,
                                    valid=len(c.frames), last_ms=c.frames[-1].t_ms)
                        (path/"done.json").write_text(json.dumps(meta),encoding="utf8")
                        (path/"frames.jsonl").write_text("\n".join(json.dumps(record(f)) for f in c.frames),
                                                        encoding="utf8")
                        write_rows(path/"events.csv",[asdict(c.event)])
                write_rows(root/(ds+"_inventory.csv"),entries)
            out = root/"report"
            result = analyze(root,out,1)
            self.assertEqual(result["test"]["people"], ["F27"])
            self.assertEqual(len(result["test"]["methods"]), 6)
            self.assertEqual(len(result["compact_scores"]), 3)
            self.assertEqual(result["mmm"]["scored"], 6)
            self.assertNotIn("__PUBLIC_DATA__", (out/"report.html").read_text(encoding="utf8"))
            self.assertTrue((out/"test_alignment/report.html").is_file())
            with self.assertRaises(ValueError):
                analyze(root,out,1)
