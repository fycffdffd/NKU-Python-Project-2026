"""从本地 FAMED Part 3 / MMM 原包筛选正面录像，逐视频独立运行 V9。"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from algorithm.adapter import adapt_frame
from collect_samples import record

ARCHIVES = {"famed": "famed_part3.zip", "mmm": "MMM.zip", "holdout": "famed_part1.zip"}
LABELS = dict(smile="smile", surprise="surprise", anger="frown", conversation="control")


def identify(name, dataset=None):
    """动作由原片任务决定。anger 仅为皱眉候选，不能直接当作人工标注。"""
    if dataset == "holdout":
        match = re.fullmatch(r"(?:famed_part1/)?(0?[1-9]|10)/(normal|cap|wig)/(smile|surprise|anger)_ff\.mov", name)
        if not match:
            return None
        pid, condition, task = match.groups()
        person = f"F{int(pid):02}"
        return dict(person=person, split="holdout", condition=condition, task=task,
                    action=LABELS[task], key=f"{person}_{condition}_{task}")
    m = re.fullmatch(r"famed_part3/(2[1-9]|3[0-2])/(normal|cap|wig)/(smile|surprise|anger|conversation)_ff\.mov", name)
    if m:
        pid, condition, task = m.groups()
        if task == "conversation" and condition != "normal":
            return None
        split = "train" if int(pid) <= 26 else "test" if int(pid) <= 30 else "demo"
        return dict(person="F"+pid, split=split, condition=condition,
                    task=task, action=LABELS[task], key=f"F{pid}_{condition}_{task}")
    # N 为无电极实拍，排除 S、电极去除生成版及已裁剪副本。
    m = re.fullmatch(r"MMM/video_no-cut/(99_[12]N)/(\1_[a-zA-Z]+_\d+_[-a-zA-Z0-9_]+)\.mp4", name)
    if m:
        session, key = m.groups()
        task = key.split("_", 4)[-1].lower().lstrip("-")
        action = {"happy": "smile", "angry": "frown", "surprised": "surprise",
                  "lip-pucker": "pout", "face-at-rest": "rest"}.get(task, "control")
        if task.startswith("smile"):
            action = "smile"
        return dict(person="M99", split="supplement", condition=session,
                    task=task, action=action, key=key)


def inventory(root, dataset):
    archive = root/ARCHIVES[dataset]
    with archive.open("rb") as f:
        sha = hashlib.file_digest(f, "sha256").hexdigest()
    if dataset == "mmm":
        with archive.open("rb") as f:
            if hashlib.file_digest(f, "md5").hexdigest() != "c06be9faec8d3dc9bcf5cb71095806c9":
                raise ValueError("MMM 官方校验不匹配")
    rows, seen = [], set()
    with zipfile.ZipFile(archive) as z:
        bad = z.testzip()
        if bad:
            raise ValueError(f"ZIP 校验失败 {bad}")
        for member in sorted(z.namelist()):
            if not member.lower().endswith((".mp4", ".mov")):
                continue
            info = identify(member, dataset)
            if info:
                if info["key"] in seen:
                    raise ValueError("原片编号重复")
                seen.add(info["key"])
            rows.append(dict(member=member, selected=int(bool(info)), **(info or {})))
    if not seen:
        raise ValueError("压缩包中没有匹配的视频")
    print(archive.name, sha, len(rows), len(seen), flush=True)
    (root/(dataset+"_sha256.txt")).write_text(sha+"  "+archive.name+"\n", encoding="ascii")
    write_rows(root/(dataset+"_inventory.csv"), rows)
    return [r for r in rows if r["selected"]]


def write_rows(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def infer(root, dataset, item):
    import cv2
    from vision.scene import SceneVision
    from vision.sources import open_stream
    from vision.reference import predict
    from vision.events import FIELDS

    cv2.setNumThreads(1)
    out = root/"features"/item["key"]
    out.mkdir(exist_ok=True, parents=True)
    member = item["member"]
    with zipfile.ZipFile(root/ARCHIVES[dataset]) as z:
        data = z.read(member)
    digest = hashlib.sha256(data).hexdigest()
    marker = out/"done.json"
    if marker.exists() and all((out/x).is_file() for x in ("frames.jsonl", "events.csv")):
        info = json.loads(marker.read_text(encoding="utf8"))
        if info["sha256"] == digest and info["member"] == member:
            return info
        raise ValueError("已有同名来源不同的缓存，请换目录")
    video = out/("input"+Path(member).suffix)
    video.write_bytes(data)
    events, counts = [], Counter()
    valid = 0
    try:
        with open_stream(video) as (stream, fps), SceneVision(video=True) as model, \
                (out/"frames.jsonl").open("w", encoding="utf8") as frames:
            for stamp, image in stream:
                result = model.process_all(image, stamp)[0]
                sample = adapt_frame(result, predict(result))
                counts[sample.label] += 1
                valid += int(sample.valid)
                frames.write(json.dumps(record(sample), allow_nan=False, separators=(",", ":"))+"\n")
                events.extend(model.events)
            events.extend(model.finish_events())
        with (out/"events.csv").open("w", newline="", encoding="utf8") as f:
            writer = csv.DictWriter(f, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(events)
        info = dict(**item, sha256=digest, frames=sum(counts.values()), valid=valid,
                    fps=round(fps, 3), last_ms=stamp, labels=dict(counts), events=len(events))
        marker.write_text(json.dumps(info, ensure_ascii=False), encoding="utf8")
        return info
    finally:
        video.unlink(missing_ok=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--dataset", choices=list(ARCHIVES), required=True)
    p.add_argument("--workers", type=int, choices=range(1, 13), default=4)
    args = p.parse_args()
    root = args.directory.resolve()
    os.environ.update(FACEVISION_DEVICE="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    items = inventory(root, args.dataset)
    results, errors = [], []
    with ProcessPoolExecutor(args.workers) as pool:
        jobs = {pool.submit(infer, root, args.dataset, r): r for r in items}
        for future in as_completed(jobs):
            try:
                row = future.result()
                results.append(row)
                print(len(results), row["key"], row["frames"], row["valid"], row["events"], flush=True)
            except Exception as exc:
                errors.append(dict(key=jobs[future]["key"], error=str(exc)))
                print(errors[-1], flush=True)
    write_rows(root/(args.dataset+"_processed.csv"), sorted(results, key=lambda x:x["key"]))
    if errors:
        write_rows(root/(args.dataset+"_errors.csv"), errors)
        raise SystemExit("部分导出失败，检查错误记录后重跑")


if __name__ == "__main__":
    main()
