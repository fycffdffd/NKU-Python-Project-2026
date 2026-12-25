"""同一视频分别以 CPU 与自动后端运行，计时不包括解码和显示。"""
import argparse
import json
import os
from pathlib import Path
import cv2
import numpy as np
from vision import SceneVision
from vision.sources import open_stream
from vision.reference import predict


def measure(path, device):
    os.environ["FACEVISION_DEVICE"] = device
    elapsed, labels = [], []
    with SceneVision() as model, open_stream(path) as (frames, _):
        for t, bgr in frames:
            result = model.process(bgr, t)
            elapsed.append(result.process_ms)
            labels.append(predict(result))
        backend = model.head.encoder.backend
    if len(labels) <= 5:
        raise ValueError("请使用至少 6 帧的视频")
    return dict(backend=backend, frames=len(labels), detected=len(labels)-labels.count("no_face"),
                warmup=5, median_ms=round(float(np.median(elapsed[5:])),2),
                p95_ms=round(float(np.percentile(elapsed[5:],95)),2)), labels


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video",type=Path)
    parser.add_argument("--output",type=Path,default=Path("runs/timing.json"))
    args=parser.parse_args()
    cv2.setNumThreads(4)
    cpu, a=measure(args.video,"opencv")
    auto, b=measure(args.video,"auto")
    report=dict(video=args.video.name,cpu=cpu,auto=auto,same_predictions=a==b)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2),encoding="utf8")
    print(report)
