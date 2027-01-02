"""FAMED Part 2 独立确认样本。沿用上一轮完全相同的 V9 导出方式。"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import os
from pathlib import Path
import re
import sys
import zipfile

if __name__=="__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from public_videos import ARCHIVES, LABELS, infer, write_rows
from surprise_study import digest

ARCHIVES["confirmation"]="famed_part2.zip"


def inventory(root):
    archive = root/ARCHIVES["confirmation"]
    rows = []
    with zipfile.ZipFile(archive) as z:
        if z.testzip() is not None:
            raise ValueError("Part 2 校验失败")
        for name in sorted(z.namelist()):
            m = re.fullmatch(r"(1[1-9]|20)/(normal|cap|wig)/(smile|surprise|anger)_ff\.mov",name)
            if m:
                pid, variant, task = m.groups()
                rows.append(dict(person="F"+pid, split="confirmation", condition=variant, task=task,
                                 action=LABELS[task], key=f"F{pid}_{variant}_{task}", member=name))
    if len(rows)!=90 or len({r["key"] for r in rows})!=90:
        raise ValueError("Part 2 缺少指定任务或原片重复")
    return rows


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--workers",type=int,default=5,choices=range(1,13))
    a=p.parse_args()
    os.environ.update(FACEVISION_DEVICE="cpu", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    work=inventory(a.root)
    write_rows(a.root/"confirmation_inventory.csv",work)
    print(digest(a.root/ARCHIVES["confirmation"]),flush=True)
    with ProcessPoolExecutor(a.workers) as pool:
        jobs=[pool.submit(infer,a.root.resolve(),"confirmation",m) for m in work]
        for n,f in enumerate(as_completed(jobs),1):
            print(n,f.result()["key"],flush=True)
