"""对单人、单动作的 V9 导出使用冻结的三类短片匹配器。"""
import argparse
import json
from pathlib import Path
import sys

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from algorithm.fast_match import FastExpressionMatcher
from algorithm.surprise_refinement import predict_refined
from algorithm.replay import read_frames
from public_study import short_clip


def predict(folder, model, *, refined=False):
    frames = list(read_frames(Path(folder)/"frames.jsonl"))
    clip = short_clip({}, frames)
    return predict_refined(model, clip.delta) if refined else model.predict(clip.delta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path, help="含 frames.jsonl 的目录")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--refined", action="store_true", help="启用第二轮惊讶候选复核")
    args = parser.parse_args()
    try:
        print(json.dumps(predict(args.session, FastExpressionMatcher.load(args.model),
                                 refined=args.refined), indent=2))
    except (KeyError, OSError, ValueError) as exc:
        parser.error(str(exc))
