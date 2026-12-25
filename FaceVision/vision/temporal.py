"""因果时间窗神经网络，估计当前帧相对历史的可信程度。"""
from collections import deque
from functools import lru_cache
from pathlib import Path
import math
import numpy as np
from .signals import ACTIONS

WEIGHTS=Path(__file__).resolve().parents[1]/"models/temporal.npz"

@lru_cache(maxsize=1)
def weights():
    with np.load(WEIGHTS,allow_pickle=False) as f:
        return tuple(f[k] for k in ("W","b","V","c"))


def features(window):
    # (...,5,7) 对类别重排不敏感。只用当前和过去四帧。
    idx=window[...,-1,:].argmax(-1)
    same=np.take_along_axis(window,idx[...,None,None],axis=-1)[...,0]
    ranks=np.sort(window,axis=-1)
    return np.concatenate((same,ranks[...,-1],ranks[...,-1]-ranks[...,-2],
                           (window.argmax(-1)==idx[...,None]).astype(float)),axis=-1)


class TemporalGate:
    def __init__(self):
        self.window=deque(maxlen=5)
        self.last=None

    def reset(self):
        self.window.clear()
        self.last=None

    def update(self,t,scores,tau):
        if self.last is None or not 0<t-self.last<=400:
            self.reset()
        self.window.append([scores[k] for k in ACTIONS])
        prev=self.last
        self.last=t
        if prev is None or not tau:
            return 1.,None
        w=np.array([self.window[0]]*(5-len(self.window))+list(self.window))
        W,b,V,c=weights()
        logit=(np.maximum(0,features(w)@W+b)@V+c).item()
        trust=1/(1+math.exp(-max(-40.,min(40.,logit))))
        # 置信度高且变化持续时快速响应，瞬时离群值降低更新率。
        alpha=1-math.exp(-(t-prev)/tau*(.08+3.5*trust**2))
        return alpha,trust
