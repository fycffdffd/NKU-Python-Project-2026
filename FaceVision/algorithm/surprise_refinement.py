"""三类短片的二次判别。仅在惊讶接近首选、唇间距和另一项特征同时提供证据时改判。"""
import numpy as np

from .expression_match import ACTIONS, KEYS, signals


def refine(delta, prediction):
    """返回增强后的结果和触发原因。保留原 DTW 距离，以便解释重排。"""
    scores = prediction["distances"]
    if set(scores)!=set(ACTIONS) or not all(np.isfinite(v) and v>=0 for v in scores.values()):
        raise ValueError("需要三类有效距离")
    amps = dict(zip(KEYS, np.percentile(signals(delta), 90, axis=0)))
    evidence = [k for k, threshold in (("brow_inner",.10), ("brow_outer",.10),
                                        ("eye_wide",.05), ("jaw",.25)) if amps[k]>=threshold]
    close = scores["surprise"]<=1.25*min(scores.values())
    change = (prediction["action"] in ("smile","frown") and close and amps["gap"]>=.10
              and bool(evidence))
    return {**prediction,
        "action":"surprise" if change else prediction["action"],
        "first_choice":prediction["action"], "reordered":change,
        "evidence":(["gap"]+evidence if change else []),
    }


def predict_refined(model, delta):
    return refine(delta, model.predict(delta))
