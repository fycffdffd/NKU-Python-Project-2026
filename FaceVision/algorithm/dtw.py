"""多维约束 DTW。路径索引从 0 开始，先用户轨迹，后模板轨迹。"""
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Alignment:
    path: tuple[tuple[int, int], ...]
    total_cost: float
    distance: float
    score: float
    stretch_steps: int
    stretch_cost: float
    band: float


def _inputs(user, template, weights):
    x, y, w = (np.asarray(a, dtype=float) for a in (user, template, weights))
    if (x.ndim != 2 or y.ndim != 2 or not x.size or not y.size or
            x.shape[1] != y.shape[1] or w.shape != (x.shape[1],)):
        raise ValueError("两条轨迹须为非空的时间 × 特征矩阵，特征维度须与权重一致")
    if not all(np.isfinite(a).all() for a in (x, y, w)):
        raise ValueError("轨迹和权重必须是有限数值")
    if (w < 0).any() or not np.isclose(w.sum(), 1.):
        raise ValueError("权重须非负且和为 1")
    return x, y, w


def shape_curve(curve, weights):
    """消除整体幅度对形状的影响，保留各部位间的相对强弱。"""
    x, _, w = _inputs(curve, curve, weights)
    amplitude = np.percentile(np.sqrt((x ** 2) @ w), 90)
    return x / max(float(amplitude), .20)


def _solve(x, y, weights, band, penalty, trace):
    """最小化累计代价，用该路径的格数归一化。只在需要回溯时保存带内前驱。"""
    m, n = len(x), len(y)
    if band is None:
        band = max(.20, 1 / min(m, n))
    if not 0 <= band <= 1 or not math.isfinite(penalty) or penalty < 0:
        raise ValueError("进度窗口须在 [0, 1]，拉伸代价须非负且有限")
    unreachable = (math.inf, 0)
    prev = {0: (0., 0)}
    parents = []
    for i, point in enumerate(x, 1):
        lo = max(1, math.ceil((i / m - band - 1e-12) * n))
        hi = min(n, math.floor((i / m + band + 1e-12) * n))
        if lo > hi:
            raise ValueError("窗口内不存在可行对齐路径")
        local = np.sqrt(((point - y[lo-1:hi]) ** 2) @ weights)
        row = {}
        if trace:
            directions = bytearray(hi - lo + 1)
            parents.append((lo, directions))
        for j in range(lo, hi + 1):
            # 平局优先对角，然后向上，最后向左；与第二阶段选代表曲线的顺序一致。
            best, length = prev.get(j-1, unreachable)
            direction = 0
            up, count = prev.get(j, unreachable)
            if up + penalty < best:
                best, length, direction = up + penalty, count, 1
            left, count = row.get(j-1, unreachable)
            if left + penalty < best:
                best, length, direction = left + penalty, count, 2
            if math.isfinite(best):
                row[j] = (best + float(local[j-lo]), length + 1)
                if trace:
                    directions[j-lo] = direction
        prev = row
    cost, length = prev.get(n, unreachable)
    if not math.isfinite(cost):
        raise ValueError("窗口内不存在可行对齐路径")
    path = []
    if trace:
        i, j = m, n
        while i and j:
            path.append((i-1, j-1))
            offset, directions = parents[i-1]
            step = directions[j-offset]
            if step != 2:
                i -= 1
            if step != 1:
                j -= 1
        path.reverse()
    return cost, length, tuple(path), band


def distance(user, template, weights, *, band=None, penalty=.02) -> float:
    """已预处理轨迹的路径平均距离。仅选模板时使用，省去回溯内存。"""
    cost, length, _, _ = _solve(*_inputs(user, template, weights), band, penalty, False)
    return cost / length


def align(user, template, weights, *, band=None, penalty=.02, sigma=.50) -> Alignment:
    """对已预处理轨迹求解。显式 band=0 只允许相对进度完全一致的格子。"""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("评分参数 sigma 必须为正且有限")
    x, y, w = _inputs(user, template, weights)
    cost, length, path, band = _solve(x, y, w, band, penalty, True)
    stretch = 2 * length - len(x) - len(y)
    d = cost / length
    return Alignment(path, cost, d, 100 * math.exp(-d / sigma), stretch, stretch * penalty, band)
