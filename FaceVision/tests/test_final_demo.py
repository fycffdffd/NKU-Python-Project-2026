"""答辩页的离线完整性、数据来源、章节联动与复算检查。"""
from html.parser import HTMLParser
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase

ROOT = Path(__file__).resolve().parents[1]


class OfflinePage(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.links, self.payload = [], ""
        self.target = False
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        props = dict(attrs)
        if tag == "script" and props.get("type") == "application/json":
            self.target = True
        for key in ("src", "href", "poster", "action"):
            if props.get(key) and not props[key].startswith(("#", "data:")):
                self.links.append(props[key])

    def handle_endtag(self, tag):
        if tag == "script":
            self.target = False

    def handle_data(self, data):
        if self.target:
            self.payload += data


class DefenseTest(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.html = (ROOT/"demo/index.html").read_text(encoding="utf8")
        cls.page = OfflinePage(cls.html)
        cls.data = json.loads(cls.page.payload)
        cls.reports = [OfflinePage(p) for p in cls.data["pages"]]

    def test_offline_no_resources_or_user_directories(self):
        self.assertEqual(len(self.reports), 3)
        for p in (self.page, *self.reports):
            self.assertEqual(p.links, [])
        self.assertNotRegex(self.html, r"(?i)([a-z]:[\\/]+users[\\/]|file:///|fetch\(|getUserMedia\()")
        self.assertNotIn("__DEFENSE_DATA__", self.html)
        self.assertEqual(self.html, (ROOT/"experiments/defense.html").read_text(
            encoding="utf8").replace("__DEFENSE_DATA__", self.page.payload))

    def test_all_pages_match_scoring_contract(self):
        score, curves, study = [json.loads(p.payload) for p in self.reports]
        self.assertEqual(score, self.data["score"])
        self.assertTrue(score["demo"] and curves["demo"])
        self.assertEqual(score["template_sources"], ["synthetic"])
        self.assertEqual((score["retries"], score["matched"], round(score["total"], 2)), (1, 4, 73.87))
        self.assertEqual(curves["results"][2]["worst_region"]["feature"], "eye_wide")
        self.assertEqual(study["config"]["source"], "synthetic")
        self.assertEqual((len(study["items"]), study["quality"][0]["pairs"]), (378, 216))
        self.assertTrue(all(i["rater1"] is None and i["rater2"] is None for i in study["items"]))

    def test_replay_covers_key_points(self):
        frames, states = self.data["frames"], self.data["states"]
        self.assertEqual([f[0] for f in frames], list(range(0, 31001, 50)))
        self.assertEqual(sum(f[3] is None for f in frames), 12)
        self.assertEqual([s["step"] for s in states if s["phase"]=="CUE"], [1,2,2,3,4,5])
        self.assertEqual(states[-1]["phase"], "DONE")
        self.assertTrue(all(0 <= f[2] <= 1 and f[1] < len(states) for f in frames))
        self.assertEqual({s["label"] for s in states if s["phase"]=="PERFORM" and s["label"]},
                         {"smile","neutral","frown","open","wink","pout"})

    def test_recompute_with_fresh_state_machine(self):
        code = ("import sys; sys.path.insert(0,'..'); import final_demo,json; data=final_demo.replay_data(); "
                "print(json.dumps(data, ensure_ascii=True,allow_nan=False))")
        result = subprocess.run([sys.executable, "-c", code], cwd=ROOT/"experiments",
                                capture_output=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        actual = json.loads(result.stdout.splitlines()[-1])
        self.assertEqual(actual["states"], self.data["states"])
        self.assertEqual(actual["frames"], self.data["frames"])
        self.assertAlmostEqual(actual["score"]["total"], self.data["score"]["total"], places=7)

    def test_build_refuses_existing_directory(self):
        with TemporaryDirectory() as out:
            marker = Path(out)/"index.html"
            marker.write_text("keep", encoding="utf8")
            run = subprocess.run([sys.executable, str(ROOT/"experiments/final_demo.py"),
                                  "--output", out], cwd=out, capture_output=True)
            self.assertNotEqual(run.returncode, 0)
            self.assertEqual(marker.read_text(encoding="utf8"), "keep")
