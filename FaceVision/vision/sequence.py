"""按轨迹维护时间滤波、迟滞阈值、动作起止和峰值。"""
from collections import deque
from .signals import ACTIONS

THRESHOLDS=dict(smile=.55,frown=.57,surprise=.70,open=.68,wink=.53,pout=.64)


def tags_for(primary,levels,previous=()):
    if primary not in ACTIONS:
        return []
    active=[k for k,v in THRESHOLDS.items() if levels[k]>=v-(.10 if k in previous else 0.)]
    # 张嘴和惊讶共享下颌信号，只有强证据才共同输出。
    if primary=="open" and "surprise" in active and levels["surprise"]<.90:
        active.remove("surprise")
    if primary=="surprise" and "open" in active and levels["open"]<.86:
        active.remove("open")
    if primary=="open" and "smile" in active and levels["smile"]<.80:
        active.remove("smile")
    if primary=="neutral" and (not active or max(levels[k] for k in active)<.78):
        return ["neutral"]
    return ([primary] if primary!="neutral" else [])+[k for k in active if k!=primary]


class Timeline:
    def __init__(self):
        self.history=deque(maxlen=2000)
        self.running={}
        self.last=None

    def reset(self):
        self.__init__()

    def step(self,t,primary,levels,partial=False):
        if self.last is not None and t-self.last>400:
            self.reset()
        self.last=t
        tags=([primary] if primary in ACTIONS else []) if partial else tags_for(primary,levels,self.running)
        self.history.append((t,dict(levels) if tags else {}))
        while self.history and self.history[0][0]<t-10000:
            self.history.popleft()
        ended=[]
        for k in list(self.running):
            if k not in tags:
                item=self.running.pop(k)
                ended.append(dict(item,action=k,end_ms=t,duration_ms=t-item["start_ms"]))
        ongoing={}
        for k in tags:
            v=levels[k]
            item=self.running.setdefault(k,dict(start_ms=t,peak=v,peak_ms=t))
            if v>item["peak"]:
                item.update(peak=v,peak_ms=t)
            phase="onset" if t-item["start_ms"]<160 else (
                "falling" if v<item["peak"]-.14 else "hold")
            ongoing[k]=dict(item,duration_ms=t-item["start_ms"],phase=phase)
        return tags,ongoing,ended
