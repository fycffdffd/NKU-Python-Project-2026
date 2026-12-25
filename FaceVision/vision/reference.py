"""七类动作的统一名称、决策与评分。"""
from collections import Counter
from .signals import ACTIONS

NAMES=dict(zip(ACTIONS,("中性","微笑","皱眉","惊讶","张嘴","单眼眨眼","嘟嘴")))
NAMES.update(no_face="未检出人脸",uncertain="无法判定")


def predict(result):
    if not result.detected:
        return "no_face"
    if any(getattr(result, 'quality', {}).get(k) for k in ('both_closed','rejection')):
        return 'uncertain'
    scores = result.action_scores
    return max(scores,key=scores.get) if scores else "uncertain"


def vote(labels):
    if not labels:
        return "uncertain"
    name,count=Counter(labels).most_common(1)[0]
    return name if count > len(labels)/2 else "uncertain"


def metrics(pairs):
    table={k:dict.fromkeys(NAMES,0) for k in ACTIONS}
    for target,output in pairs:
        table[target][output]+=1
    total=len(pairs)
    correct=sum(table[k][k] for k in ACTIONS)
    counts={}
    for k in ACTIONS:
        tp=table[k][k]
        pos=sum(table[k].values())
        pred=sum(row[k] for row in table.values())
        counts[k]=dict(n=pos,correct=tp,predicted=pred,recall=tp/pos if pos else None,
                       precision=tp/pred if pred else None, f1=2*tp/(pos+pred) if pos+pred else None)
    return dict(n=total,correct=correct,accuracy=correct/total if total else None,
                per_class=counts,confusion=table)

