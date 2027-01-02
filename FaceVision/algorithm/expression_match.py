"""三类短片轨迹判别。只使用去基线的特征，不接收测试标签、人物或视觉层分类。"""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .contracts import CUE_KEYS
from .dtw import distance
from .features import DT_MS

ACTIONS = ("frown", "smile", "surprise")
KEYS = ("smile", "width", "brow_down", "brow", "brow_inner", "brow_outer", "eye_wide", "jaw", "gap")
COLS = [CUE_KEYS.index(k) for k in KEYS]
SIGN = np.array([1., 1., 1., -1., 1., 1., 1., 1., 1.])
FLOOR = np.array([.05, .02, .05, .02, .05, .05, .05, .05, .02])
WEIGHTS = np.array([.20, .10, .20, .10, .10, .10, .08, .06, .06])


def signals(delta):
    x = np.asarray(delta, dtype=float)
    if x.ndim != 2 or len(x)<2 or x.shape[1]!=len(CUE_KEYS) or not np.isfinite(x).all():
        raise ValueError("需要完整、有限的 24 维去基线轨迹")
    return np.maximum(x[:, COLS]*SIGN, 0.)


def transform(delta, scale):
    curve = np.minimum(signals(delta)/scale, 3.)
    energy = np.sqrt(curve**2 @ WEIGHTS)
    return curve / max(.5, float(np.percentile(energy,90)))


@dataclass(frozen=True)
class Example:
    key: str
    person: str
    action: str
    curve: np.ndarray


@dataclass
class ExpressionMatcher:
    scale: np.ndarray
    examples: list[Example]

    @classmethod
    def fit(cls, clips):
        clips = list(clips)
        if not clips or any(c.meta["split"]!="train" or c.meta["action"] not in ACTIONS for c in clips):
            raise ValueError("仅接受三个目标动作的训练样本")
        peaks = [np.percentile(signals(c.delta), 90, axis=0) for c in clips]
        scale = np.maximum(FLOOR, np.percentile(peaks, 85, axis=0))
        examples = [Example(c.meta["key"], c.meta["person"], c.meta["action"],
                            transform(c.delta, scale)) for c in clips]
        return cls(scale, examples)

    def __post_init__(self):
        if (self.scale.shape != (len(KEYS),) or not np.isfinite(self.scale).all()
                or (self.scale < FLOOR).any()):
            raise ValueError("特征尺度不合法")
        if len({e.key for e in self.examples}) != len(self.examples):
            raise ValueError("重复示范")
        for e in self.examples:
            if (e.action not in ACTIONS or e.curve.ndim!=2 or len(e.curve)<2
                    or e.curve.shape[1]!=len(KEYS) or not np.isfinite(e.curve).all()):
                raise ValueError("示范轨迹不合法")
        for action in ACTIONS:
            if len({e.person for e in self.examples if e.action==action})<2:
                raise ValueError("每个类别至少需要两位训练者")

    def distances(self, delta):
        query = transform(delta, self.scale)
        return {e.key:distance(query,e.curve,WEIGHTS) for e in self.examples}

    def aggregate(self, costs, neighbors=2):
        """同一人的不同造型只保留最近一次，再取不同人的距离均值。"""
        if neighbors not in (1,2):
            raise ValueError("需选择一位或两位邻居")
        best = {k:{} for k in ACTIONS}
        for e in self.examples:
            choices = best[e.action]
            candidate = (float(costs[e.key]), e.key)
            choices[e.person] = min(choices.get(e.person,candidate), candidate)
        chosen = {k:sorted(group.values())[:neighbors] for k,group in best.items()}
        scores = {k:sum(d for d,_ in rows)/len(rows) for k,rows in chosen.items()}
        hits = [k for k,d in scores.items() if d-min(scores.values()) <= 1e-10]
        return dict(action=hits[0] if len(hits)==1 else "tie", distances=scores,
                    examples={k:[name for _,name in rows] for k,rows in chosen.items()})

    def predict(self, delta):
        return self.aggregate(self.distances(delta))

    def save(self, path):
        obj = dict(schema=1, dt_ms=DT_MS, keys=KEYS, weights=WEIGHTS.tolist(), scale=self.scale.tolist(),
                   examples=[dict(key=e.key,person=e.person,action=e.action,curve=e.curve.tolist())
                             for e in self.examples])
        with Path(path).open("x",encoding="utf8") as f:
            json.dump(obj,f,allow_nan=False,separators=(",",":"))

    @classmethod
    def load(cls, path):
        obj = json.loads(Path(path).read_text(encoding="utf8"))
        if (obj["schema"]!=1 or obj["dt_ms"]!=DT_MS or tuple(obj["keys"])!=KEYS
                or obj["weights"]!=WEIGHTS.tolist()):
            raise ValueError("模板版本或特征定义不匹配")
        return cls(np.array(obj["scale"],float), [
            Example(e["key"],e["person"],e["action"],np.array(e["curve"],float))
            for e in obj["examples"]])
