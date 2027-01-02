"""根据对齐和实测偏差给出可追溯的动作建议，不推断情绪或动机。"""
from collections import defaultdict

import numpy as np

from .features import hold_indices

NAMES = dict(neutral="自然表情", smile="微笑", frown="皱眉", surprise="惊讶",
             open="张嘴", wink="单眼闭合", pout="嘟嘴")
# 每对文案依次对应指标低于、高于模板。只对方向可靠的特征给动作指令。
DIRECTIONS = {
    "smile": ("把嘴角再向两侧提一点", "把嘴角稍微放松一点"),
    "width": ("嘴角再向两侧展开一点", "嘴唇再向中间收一点"),
    "cheek": ("微笑时稍微提起脸颊", "脸颊稍微放松一点"),
    "brow_down": ("眉头再向下压一点", "稍微放松眉头"),
    "inner_gap": ("两眉稍微分开一点", "两眉再向中间靠一点"),
    "brow_inner": ("眉头再抬高一点", "眉头稍微放低一点"),
    "brow_outer": ("眉尾再抬高一点", "眉尾稍微放低一点"),
    "eye_wide": ("双眼再睁大一点", "眼睛稍微放松一点"),
    "gap": ("上下唇再分开一点", "上下唇稍微靠近一点"),
    "jaw": ("下颌再放低一点", "下颌稍微收回一点"),
    "blink_diff": ("闭上一只眼，另一只眼保持睁开", "放松眼周，避免用力挤眼"),
    "eye_ratio": ("闭合的眼睛稍微放松", "闭上一只眼，另一只眼保持睁开"),
    "pucker": ("双唇再向前收拢一点", "双唇稍微放松一点"),
    "funnel": ("把唇形再收圆一点", "唇形稍微放松一点"),
}


def quality_hint(reasons):
    reasons = set(reasons)
    if "no_face" in reasons:
        return "请回到画面中央，正对镜头"
    if reasons & {"occlusion_risk", "partial", "carried", "occlusion"}:
        return "请露出眉眼和嘴部，移开遮挡"
    if "light" in reasons:
        return "请让面部光线更均匀"
    if "pose" in reasons:
        return "请正对镜头，减小头部偏转"
    if reasons & {"closed", "both_closed"}:
        return "请睁开双眼，恢复自然表情"
    return "暂时无法判断，请正对镜头并稍作保持"


def _note(code, text, feature=None, observed=None, reference=None):
    return dict(code=code, feature=feature, observed=observed, reference=reference, text=text)


def _details(s, template):
    d = s["hold_detail"]
    if (not d["fallback"] and d["hold_frames"] >= 3 and d["hold_ms"] >= 100
            and not s["interpolated_ms"]):
        errors = d["deviations"]
        ranked = sorted(zip(template.keys, template.weights, template.hold_center),
                        key=lambda item: item[1]*errors[item[0]]**2, reverse=True)
        for key, _, ref in ranked:
            if key in DIRECTIONS and abs(errors[key]) > 1:
                yield _note("amplitude", DIRECTIONS[key][int(errors[key] > 0)],
                            key, d["center"][key], ref)
                break
    if d["duration_ratio"] < .90:
        yield _note("duration", f"保持了 {d['hold_ms']} ms，下次尽量保持 {d['target_ms']} ms",
                    "hold_ms", d["hold_ms"], d["target_ms"])
    if d["stability"] < 80 and d["hold_ms"] >= 150 and not d["fallback"]:
        yield _note("stability", "达到目标表情后，尽量保持同一幅度再放松",
                    "stability", d["stability"], 80)
    worst = s["worst_region"]
    if s["dynamic"] < 80 and worst and worst["end_ms"]-worst["start_ms"] >= 100:
        advice = dict(onset="起势时逐渐加大幅度", hold="保持阶段尽量减少变化",
                      release="结束时逐渐放松，回到自然表情")
        yield _note("trajectory", advice[worst["phase"]], worst["feature"],
                    worst["observed"], worst["reference"])
    if s["response"] is not None and s["response"] < 70:
        yield _note("response", f"系统在提示后 {s['response_ms']} ms 检测到动作，下次可稍早开始",
                    "response_ms", s["response_ms"], 300)


def _surprise(row, frames, base, template, end):
    """仅当张嘴平台上眉和眼均明显低于惊讶示范时，才给出具体提示。"""
    e = row["event"]
    active = [f for f in frames if e["start_ms"] <= f.t_ms <= e["end_ms"] and f.t_ms < end]
    if not active or any(not f.valid or f.track_id != base.track_id or
                         f.calibrated != base.calibrated for f in active):
        return
    mask, fallback = hold_indices(active, "open", hold_ms=template.hold_ms)
    kept = [f for f, use in zip(active, mask) if use]
    if (fallback or len(kept) < 3 or kept[-1].t_ms-kept[0].t_ms < 100
            or any(b.t_ms-a.t_ms > 150 for a, b in zip(kept, kept[1:]))):
        return
    center = np.median([template.transform(f, base) for f in kept], axis=0)
    keys = ("brow_inner", "eye_wide")
    indices = [template.keys.index(k) for k in keys]
    if all(center[i] < template.hold_center[i]-template.tolerance[i] for i in indices):
        yield _note("surprise_eyes", "保持张口，同时抬眉、睁大眼睛", list(keys),
                    [float(center[i]) for i in indices], [template.hold_center[i] for i in indices])


def feedback(report, frames, base, templates):
    """每步最多两条，优先采集问题、顺序错误，最后处理动作细节。"""
    if report["issues"]:
        # 只查看最终无效的尝试，避免把已补测成功的旧问题带到下一轮。
        latest = {a["step_id"]: a for a in report["attempts"]}
        for step, a in latest.items():
            if not a["issues"]:
                continue
            reasons = {key for f in frames if a["start_ms"] <= f.t_ms < a["end_ms"]
                       for key in f.invalid}
            if a["max_gap_ms"] > 400 or a["coverage"] < .70:
                if a["max_gap_ms"] > 400:
                    feature, value, limit = "max_gap_ms", a["max_gap_ms"], 400
                    message = f"连续缺测 {value} ms"
                else:
                    feature, value, limit = "coverage", a["coverage"], .70
                    message = f"有效采集时间仅占 {value:.0%}"
                hint = quality_hint(reasons) if reasons else "请检查视频流是否连续"
                return [dict(step_id=step, **_note("capture", message+"，"+hint, feature, value, limit))]
        return [dict(step_id=None, **_note("capture", report["issues"][0]+"。请检查采集后重试"))]
    ends = {a["step_id"]: a["end_ms"] for a in report["attempts"]}
    notes = defaultdict(list)
    for row in report["operations"]:
        step, op = row["step_id"], row["op"]
        expected, actual = row["expected"], row["observed"]
        if op == "match":
            continue
        if op == "substitute":
            text = f"目标是{NAMES[expected]}，系统识别为{NAMES[actual]}"
        elif op == "delete":
            text = f"未检测到{NAMES[expected]}，请按提示完成并保持"
        else:
            text = f"额外检测到{NAMES[actual]}，每次只做一个动作"
        notes[step].append(_note(op, text, "action", actual, expected))
        if expected == "surprise" and actual == "open" and base is not None:
            notes[step].extend(_surprise(row, frames, base, templates[expected],
                                         ends.get(step, frames[-1].t_ms+1)))
    for row in report["operations"]:
        if row["scores"]:
            group = notes[row["step_id"]]
            for note in _details(row["scores"], templates[row["expected"]]):
                if note["code"] == "response" and group:
                    continue
                group.append(note)
    return [dict(step_id=step, **note) for step, group in notes.items() for note in group[:2]]
