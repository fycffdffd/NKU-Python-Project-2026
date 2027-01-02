"""从 FaceVision 目录全量发现测试，保存可复核的分模块结果与环境。"""
import argparse
from collections import Counter, defaultdict
from importlib.metadata import PackageNotFoundError, version
import json
import os
from pathlib import Path
import platform
import sys
from time import perf_counter
import unittest

ROOT = Path(__file__).resolve().parents[1]


class Results(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = []

    def startTest(self, test):
        self.started = perf_counter()
        super().startTest(test)

    def stopTest(self, test):
        outcomes = [("failed", self.failures), ("error", self.errors), ("skipped", self.skipped),
                    ("expected_failure", self.expectedFailures)]
        status = next((k for k, group in outcomes if any(
            entry is test or getattr(entry, "test_case", None) is test for entry, _ in group)), "passed")
        if test in self.unexpectedSuccesses:
            status = "unexpected_success"
        self.rows.append(dict(name=test.id(), status=status, seconds=round(perf_counter()-self.started, 5)))
        super().stopTest(test)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True, help="新的本地回归报告目录")
    args = p.parse_args()
    folder = args.output.resolve()
    if folder.exists():
        p.error("请使用新的输出目录")
    os.chdir(ROOT)
    os.environ.update(PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1", FACEVISION_DEVICE="cpu")
    sys.path.insert(0, str(ROOT))
    sys.dont_write_bytecode = True
    deps = {}
    for line in (ROOT/"requirements.txt").read_text(encoding="utf8").splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        key, pin = line.strip().split("==")
        try:
            actual = version(key)
        except PackageNotFoundError:
            actual = None
        deps[key] = dict(required=pin, actual=actual)
    folder.mkdir(parents=True)
    suite = unittest.defaultTestLoader.discover(str(ROOT/"tests"))
    start = perf_counter()
    with (folder/"unittest.log").open("x", encoding="utf8") as log:
        result = unittest.TextTestRunner(stream=log, verbosity=2, resultclass=Results).run(suite)
    modules = defaultdict(Counter)
    for row in result.rows:
        modules[row["name"].split(".")[0]][row["status"]] += 1
    ok = (result.testsRun > 0 and result.wasSuccessful()
          and all(r["status"] == "passed" for r in result.rows))
    report = dict(passed=ok, tests=result.testsRun, seconds=round(perf_counter()-start, 3),
                  python=platform.python_version(), platform=platform.system(), device="cpu",
                  dependencies=deps, modules=modules, results=result.rows)
    (folder/"regression.json").write_text(json.dumps(report, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
    print(f"{result.testsRun} tests / {len(modules)} modules / {report['seconds']}s / "
          f"{'PASS' if ok else 'CHECK FAILURES OR SKIPS'}")
    print(folder)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
