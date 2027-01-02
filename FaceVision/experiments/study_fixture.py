"""按连续函数产生受控轨迹，采样前先固定个体、动作与扰动。"""
from math import cos, pi, sin

import numpy as np

from algorithm.contracts import ActionEvent, CUE_KEYS, FrameSample
from algorithm.features import SPECS
from algorithm.study import Clip, check_clip

CHANGES = {
    "smile": (.70, .12, .31, .05), "frown": (.54, -.05, -.04, -.06),
    "surprise": (.58, .49, .21, .27, .38), "open": (.45, .70, .05, .06, .04),
    "wink": (.80, -.75, -.04, .02), "pout": (.73, -.12, .43, .04),
}
CONDITIONS = ("normal", "fast", "slow", "weak", "short", "jitter", "distort")


def generate(seed, persons=3):
    rng = np.random.default_rng(seed)
    for i in range(3+persons):
        train = i < 3
        rest = {k: float(rng.uniform(.015, .14)) for k in CUE_KEYS}
        rest.update(width=float(rng.uniform(.47, .64)), ear_max=.32, eye_ratio=.95,
                    inner_gap=.35, brow=.23)
        for action, spec in SPECS.items():
            scales = rng.uniform(.86, 1.14, len(spec.keys))
            phase = float(rng.uniform(0, pi))
            for fps in ([20] if train else [10, 20, 30]):
                for condition in (["standard"] if train else CONDITIONS):
                    ramp = 260+40*i if train else {"fast": 160, "slow": 620}.get(condition, 300)
                    hold = spec.hold_ms*(.45 if condition=="short" else 1)
                    end = 2000+2*ramp+hold
                    frames, active = [], []
                    for n in range(int((end+500)*fps/1000)):
                        t = round(1000*n/fps)
                        u = max(0., min(1., (t-2000)/ramp, (end-t)/ramp))
                        h = (1-cos(pi*u))/2
                        strength = h*(.55 if condition=="weak" else 1.)
                        if condition=="jitter":
                            strength *= 1+.16*sin(t*.022+phase)
                        cues = rest.copy()
                        for j, (k, delta) in enumerate(zip(spec.keys, CHANGES[action])):
                            z = strength
                            if condition=="distort" and j==0 and t < 2000+ramp+hold*.35:
                                z *= .25
                            cues[k] += float(delta*scales[j]*z + .003*sin(t*.014+j+phase))
                        label = action if 2000 <= t <= end else "neutral"
                        if label == action:
                            active.append(t)
                        frames.append(FrameSample(t, 1, label, cues, {action: float(strength)},
                                                  (label,), False, ()))
                    peak = min(active, key=lambda t: abs(t-2000-ramp))
                    event = ActionEvent(1, action, active[0], peak, active[-1], "release")
                    motion = check_clip(frames, event, train)
                    yield Clip(f"S{i+1:02}", "train" if train else "test", condition,
                               frames, event, motion, origin="synthetic")
