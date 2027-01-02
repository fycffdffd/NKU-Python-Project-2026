"""人审示范与留出测试集。训练集和测试集按参与者、来源和片段检查交叉。"""
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re

from .contracts import ActionEvent, CUE_KEYS, FrameSample
from .features import SPECS, Motion, extract_demo, extract_motion, hold_indices
from .replay import read_events, read_frames
from .templates import build_template, save_templates

FIELDS = ("split", "person", "directory", "action", "start_ms", "condition",
          "approved", "rater1", "rater2")


@dataclass
class Clip:
    person: str
    split: str
    condition: str
    frames: list[FrameSample]
    event: ActionEvent
    motion: Motion
    ratings: tuple = (None, None)
    origin: str = "v9_export"

    @property
    def action(self):
        return self.event.action

    def series(self, keys, *, center=True):
        x = self.motion.delta[:, [CUE_KEYS.index(key) for key in keys]]
        return x if center else x + [self.motion.base.center[key] for key in keys]


def check_clip(frames, event, train):
    """同一条时轴投影到所有候选模板，不能用测试标签挑特征。"""
    m = extract_motion(frames, event, feature_keys=CUE_KEYS)
    if train:
        extract_demo(frames, event)
        mask, fallback = hold_indices(m.active, event.action, hold_ms=SPECS[event.action].hold_ms)
        times = [f.t_ms for f, use in zip(m.active, mask) if use]
        if fallback or len(times) < 3 or times[-1]-times[0] < .75*SPECS[event.action].hold_ms:
            raise ValueError("示范保持段不足目标的 75% 或缺少强度，请重新示范")
    return m


def _rating(value):
    if not value.strip():
        return None
    x = float(value)
    if not math.isfinite(x) or not 0 <= x <= 100:
        raise ValueError("盲评分应为 0–100，未评分请留空")
    return x


def load_study(paths, *, allow_same_person=False):
    clips, skipped = [], []
    origins, seen, people = {}, set(), {}
    for path in map(Path, paths):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            rows = csv.DictReader(stream, strict=True)
            if not set(FIELDS[:-2]).issubset(rows.fieldnames or []):
                raise ValueError(f"{path.name} 缺少采集清单列")
            for row in rows:
                source = f"{path.name} 第 {rows.line_num} 行"
                if None in row or None in row.values():
                    raise ValueError(f"{source} 列数不符")
                split, person, action = row["split"], row["person"].upper(), row["action"]
                if (split not in ("train", "test") or action not in SPECS
                        or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", person)
                        or not re.fullmatch(r"[A-Za-z0-9_-]{1,40}", row["condition"])
                        or row["approved"] not in ("0", "1")):
                    raise ValueError(f"{source} 组别、匿名编号、动作或审核标记不合法")
                if row["approved"] != "1":
                    skipped.append(dict(person=person, action=action, split=split, reason="未获人工确认"))
                    continue
                folder = (path.parent / row["directory"]).resolve()
                if not allow_same_person and people.setdefault(person, split) != split:
                    raise ValueError(f"{person} 同时出现在示范和验证组")
                if origins.setdefault(folder, (person, split)) != (person, split):
                    raise ValueError(f"{source} 同一导出目录不能跨人或跨组")
                start = int(row["start_ms"])
                frames = list(read_frames(folder/"frames.jsonl"))
                events = [e for e in read_events(folder/"events.csv")
                          if e.action == action and e.start_ms == start]
                if len(events) != 1:
                    raise ValueError(f"{source} 找不到唯一事件，请核对动作及起始时间")
                event = events[0]
                # 识别复制目录、改文件名或平移时间戳后的重复片段。
                payload = [(f.t_ms-start, [f.cues.get(k) for k in CUE_KEYS])
                           for f in frames if start <= f.t_ms <= event.end_ms]
                fingerprint = sha256(json.dumps(payload).encode()).digest()
                if fingerprint in seen:
                    raise ValueError(f"{source} 动作片段重复，不能重复计入或跨组复用")
                seen.add(fingerprint)
                try:
                    motion = check_clip(frames, event, split == "train")
                except ValueError as exc:
                    skipped.append(dict(person=person, action=action, split=split, reason=str(exc)))
                    continue
                ratings = tuple(_rating(row.get(name, "")) for name in ("rater1", "rater2"))
                clips.append(Clip(person, split, row["condition"], frames, event, motion, ratings))
    if len({c.motion.base.calibrated for c in clips}) > 1:
        raise ValueError("示范与测试不能混用不同校准模式")
    return clips, skipped


def fit_bank(clips):
    groups = {}
    if len({c.origin for c in clips}) > 1:
        raise ValueError("不能混合真人与合成输入")
    for c in clips:
        if c.split == "train":
            groups.setdefault(c.action, []).append(c)
    if not groups:
        raise ValueError("没有合格训练示范")
    bank, refs = {}, {}
    for action, group in groups.items():
        if len(group) < 3:
            raise ValueError(f"{action} 只有 {len(group)} 段合格示范，至少需要 3 段")
        demos = [extract_demo(c.frames, c.event) for c in group]
        t = build_template(demos, source=group[0].origin, template_id=f"{action}-study-v1")
        bank[action] = t
        refs[action] = group[t.representative_index]
    return bank, refs


def write_bank(folder, bank):
    save_templates(folder/"templates.json", list(bank.values()))
    plan = dict(actions=list(bank), templates="templates.json", response_limit_ms=1500)
    with (folder/"challenge.json").open("x", encoding="utf8") as stream:
        json.dump(plan, stream, ensure_ascii=False, indent=2)
