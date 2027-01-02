"""命令行与预览共用同一份自包含结果报告。"""
import json
from pathlib import Path


def export(folder, report):
    text = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    page = (Path(__file__).resolve().parents[1]/"experiments"/"score_report.html").read_text(encoding="utf8")
    page = page.replace("__SESSION_REPORT__", text.replace("<", r"\u003c"))
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"score.json").write_text(text + "\n", encoding="utf8")
    (folder/"report.html").write_text(page, encoding="utf8")
