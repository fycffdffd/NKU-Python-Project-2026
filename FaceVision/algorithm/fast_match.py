"""V1 的 NumPy 批量 DTW。与逐条匹配共用模型、特征和近邻聚合。"""
import ctypes
from functools import lru_cache
import os
from pathlib import Path

import numpy as np

from .expression_match import ExpressionMatcher, WEIGHTS, transform


def _native_kernel():
    if os.environ.get("FACEVISION_NUMPY_ONLY") == "1":
        return None
    path = Path(__file__).resolve().parent / "build" / ("match_v1.dll" if os.name == "nt" else "match_v1.so")
    try:
        func = ctypes.CDLL(str(path)).match_v1
    except (OSError, AttributeError):
        return None
    matrix = np.ctypeslib.ndpointer(dtype=np.float64, ndim=2, flags="C_CONTIGUOUS")
    vector = np.ctypeslib.ndpointer(dtype=np.float64, ndim=1, flags="C_CONTIGUOUS")
    sizes = np.ctypeslib.ndpointer(dtype=np.int64, ndim=1, flags="C_CONTIGUOUS")
    func.argtypes = [matrix, ctypes.c_int, matrix, sizes, ctypes.c_int, vector, vector]
    func.restype = ctypes.c_int
    return func


class FastExpressionMatcher(ExpressionMatcher):
    def __post_init__(self):
        super().__post_init__()
        # 每条曲线前留一个不可达的哨兵列，杜绝横向跨示范转移。
        self._sizes = np.array([len(e.curve) for e in self.examples], dtype=np.int64)
        self._kernel = _native_kernel()
        self._ends = np.cumsum(self._sizes + 1) - 1
        self._starts = self._ends - self._sizes
        self._refs = np.zeros((int(self._ends[-1])+1, len(WEIGHTS)))
        for start, end, e in zip(self._starts, self._ends, self.examples):
            self._refs[start+1:end+1] = e.curve
        # 只缓存依赖长度的下标，不缓存用户轨迹。
        self._schedule = lru_cache(maxsize=4)(self._schedule)

    def _schedule(self, m):
        n = np.repeat(self._sizes, self._sizes+1)
        j = np.arange(len(n)) - np.repeat(self._starts, self._sizes+1)
        band = np.maximum(.20, 1/np.minimum(m, n))
        progress = np.arange(1, m+1)[:, None] / m
        rows, cols = np.nonzero((j > 0) & (j >= (progress-band-1e-12)*n)
                                & (j <= (progress+band+1e-12)*n))
        # 同一反对角线内的所有格子互不依赖，可同时递推。
        levels = rows + j[cols]
        order = np.argsort(levels, kind="stable")
        rows, cols = rows[order], cols[order]
        cells = (rows+1)*len(n) + cols
        boundaries = np.bincount(levels).cumsum()
        return rows, cols, cells, boundaries

    def distances(self, delta):
        width = len(self._refs)
        query = transform(delta, self.scale)
        m = len(query)
        if (self._kernel is not None and query.shape[1] == self._refs.shape[1] == len(WEIGHTS) == 9
                and max(width, m) < 100_000_000):
            out = np.empty(len(self._sizes))
            if self._kernel(np.ascontiguousarray(query), m, self._refs, self._sizes,
                            len(out), WEIGHTS, out) and np.isfinite(out).all():
                return {e.key: float(v) for e, v in zip(self.examples, out)}
        if m*width > 400_000:
            return super().distances(delta)
        rows, cols, cells, boundaries = self._schedule(m)
        diff = query[rows] - self._refs[cols]
        np.square(diff, out=diff)
        local = np.sqrt(diff @ WEIGHTS)
        cost = np.full((m+1)*width, np.inf)
        length = np.zeros(cost.size, dtype=np.int32)
        cost[self._starts] = 0.
        for lo, hi in zip(boundaries, boundaries[1:]):
            idx = cells[lo:hi]
            diag = cost[idx-width-1]
            up, left = cost[idx-width]+.02, cost[idx-1]+.02
            # 平局按对角、上、左取舍，否则路径长度可能不同。
            best = np.minimum(diag, np.minimum(up, left))
            pred = np.where(diag == best, idx-width-1, np.where(up <= left, idx-width, idx-1))
            cost[idx] = best + local[lo:hi]
            length[idx] = length[pred]+1
        last = m*width + self._ends
        if not np.isfinite(cost[last]).all():
            raise ValueError("窗口内不存在可行对齐路径")
        return {e.key: float(v) for e, v in zip(self.examples, cost[last]/length[last])}
