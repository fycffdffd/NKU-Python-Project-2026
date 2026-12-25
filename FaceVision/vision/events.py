"""独立于单帧分类的动作片段和双眼眨动检测。所有时间均为流内毫秒。"""
from .signals import ACTIONS

FIELDS=("track_id","action","start_ms","peak_ms","end_ms","duration_ms","peak","frames","reason")


class EventDetector:
    def __init__(self):
        self.states={}
        self.blinks={}
        self.last={}
        self.previous={}

    def finish(self,key,why):
        s=self.states.pop(key)
        s.pop("paused",None)
        dt=s["end_ms"]-s["start_ms"]
        minimum=60 if key[1]=="wink" else 150
        if s["frames"]>=3 and dt>=minimum:
            return [dict(s,duration_ms=dt,reason=why)]
        return []

    def flush(self,why="eof",track=None):
        out=[]
        for key in list(self.states):
            if track is None or track==key[0]:
                out+=self.finish(key,why)
        for cache in (self.last,self.blinks,self.previous):
            for i in list(cache):
                if track is None or track==i:
                    del cache[i]
        return out

    def step(self,t,faces):
        out=[]
        visible={q["track_id"] for q in faces if q.get("track_id") is not None}
        for i in set(self.last)-visible:
            out+=self.flush("lost",i)
        for q in faces:
            i=q.get("track_id")
            if i is None:
                continue
            if i in self.last and not 0<t-self.last[i]<=400:
                out+=self.flush("gap",i)
            bad=set(q.get("rejection",[]))
            c=q["adjusted"]
            shut=q.get("both_closed") or (c["blink_min"]>.58 and c["ear_max"]<.17)
            # 双眼闭合会让七类动作拒判，但闭合本身是眨眼所需的证据。
            # 只有这一种状态可忽略 closed / confidence，姿态、遮挡等仍截断。
            disallowed=bad-{"closed","confidence"} if shut else bad
            if disallowed or q.get("occlusion_risk"):
                out+=self.flush("quality",i)
                continue
            self.last[i]=t
            # 只有观察到睁开、闭合、重新睁开才能登记一次眨眼。
            if shut and i in self.previous:
                b=self.blinks.setdefault(i,dict(start_ms=t,peak_ms=t,peak=0.,frames=0))
                b["frames"]+=1
                if c["blink_min"]>b["peak"]:
                    b.update(peak=c["blink_min"],peak_ms=t)
            elif not shut and c["ear_max"]>.17 and c["blink_min"]<.35:
                b=self.blinks.pop(i,None)
                if b and 40<=t-b["start_ms"]<=500 and b["frames"]>=2:
                    event=dict(b,track_id=i,action="blink",reason="reopen",
                               end_ms=t,duration_ms=t-b["start_ms"])
                    out.append(event)
                    first=self.previous.get(i)
                    if first and 60<=b["start_ms"]-first["end_ms"]<=450:
                        peak=max([first,event],key=lambda e:e["peak"])
                        out.append(dict(event,action="double_blink",start_ms=first["start_ms"],
                                        duration_ms=t-first["start_ms"],peak=peak["peak"],
                                        peak_ms=peak["peak_ms"],frames=first["frames"]+b["frames"]))
                        event=None
                    self.previous[i]=event
                else:
                    self.previous.setdefault(i,None)
            active=[] if shut else q["tags"]
            for k in ACTIONS[1:]:
                key=(i,k)
                if k not in active:
                    if key in self.states and t-self.states[key]["end_ms"]>=100:
                        out+=self.finish(key,"release")
                    elif key in self.states:
                        self.states[key]["paused"]=True
                    continue
                if key in self.states and self.states[key].get("paused") and t-self.states[key]["end_ms"]>160:
                    out+=self.finish(key,"release")
                if key in self.states:
                    self.states[key].pop("paused",None)
                v=q["intensity"][k]
                s=self.states.setdefault(key,dict(track_id=i,action=k,start_ms=t,
                                         peak_ms=t,peak=v,frames=0))
                s.update(frames=s["frames"]+1,end_ms=t)
                if v>s["peak"]:
                    s.update(peak_ms=t,peak=v)
        return out
