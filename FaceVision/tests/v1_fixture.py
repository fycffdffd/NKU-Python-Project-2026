"""无外部文件的三类 V1 训练样本。每类两名虚拟示范者。"""
from types import SimpleNamespace

import numpy as np

from algorithm.contracts import CUE_KEYS
from algorithm.fast_match import FastExpressionMatcher


def matcher():
    clips = []
    for action, cue in (("smile", "smile"), ("frown", "brow_down"), ("surprise", "brow_inner")):
        for i in range(2):
            delta = np.zeros((35+i, len(CUE_KEYS)))
            delta[5:-5, CUE_KEYS.index(cue)] = .6
            meta = dict(key=action+str(i), person=str(i), action=action, split="train")
            clips.append(SimpleNamespace(meta=meta, delta=delta))
    return FastExpressionMatcher.fit(clips)
