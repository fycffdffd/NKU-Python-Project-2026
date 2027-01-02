"""完整视觉管线。返回按短期轨迹编号排列的 FrameResult 列表。"""
import time
from itertools import count
import cv2
import numpy as np
from .core import FaceVision, TemporalFilter, geometry
from .adaptive import (Calibration, exposure, pose, infer, intensities,
                       attribution, reject)
from .reference import predict
from .sequence import Timeline
from .visibility import hidden,visible_only
from .robust import BriefMemory,review,recover,second_opinion,align_face
from .temporal import TemporalGate
from .personal import Profile
from .events import EventDetector
from .signals import signals
from .review import load_weights


class Track:
    def __init__(self,idx,tau):
        self.idx=idx
        self.faces=TemporalFilter(tau)
        self.actions=TemporalFilter(tau)
        self.timeline=Timeline()
        self.gate=TemporalGate()
        self.memory=BriefMemory()
        self.mask=()
        self.carrying=False
        self.latest=None
        self.center=None
        self.scale=0.
        self.seen=-1

    def clear(self,keep=False):
        if not keep:
            self.memory.reset()
        self.faces.reset()
        self.actions.reset()
        self.timeline.reset()
        self.carrying=False
        self.latest=None
        self.gate.reset()


def match(tracks,frames,t,next_id,tau):
    """局部中心距离与尺寸约束，逐对一一分配。编号不做身份识别。"""
    parts=[]
    candidates=[]
    for i,r in enumerate(frames):
        pts=r.raw_landmarks[:,:2]*(r.width,r.height)
        center=(pts[234]+pts[454])/2
        span=max(1.,float(np.linalg.norm(pts[33]-pts[263])))
        parts.append((center,span))
        for key,tr in tracks.items():
            distance=float(np.linalg.norm(center-tr.center))/max(span,tr.scale)
            ratio=abs(np.log(span/tr.scale))
            if t-tr.seen<=400 and distance<.92 and ratio<.5:
                candidates.append((distance+.4*ratio,i,key))
    assigned={}
    used=set()
    for _,i,key in sorted(candidates):
        if i not in assigned and key not in used:
            assigned[i]=tracks[key]
            used.add(key)
    for i,(center,span) in enumerate(parts):
        if i not in assigned:
            assigned[i]=Track(next(next_id),tau)
        tr=assigned[i]
        tr.center,tr.scale,tr.seen=center,span,t
    return assigned


class SceneVision(FaceVision):
    def __init__(self, *, video=True, max_faces=1, tau_ms=75., adaptive=True,
                 compensate=True, rejection=True, explain=True, temporal=True,
                 profile=None, robust=True, **kwargs):
        self.robust=robust
        self.detail=None
        if not 1<=max_faces<=6:
            raise ValueError("人数上限在 1 至 6 之间")
        if profile is not None and max_faces!=1:
            raise ValueError("个人学习仅支持单人")
        self.profile=Profile(profile) if profile is not None else None
        self.temporal=temporal
        self.detector=EventDetector()
        self.events=[]
        self.notice=""
        super().__init__(video=video,max_faces=max_faces,tau_ms=tau_ms,**kwargs)
        if not self.head:
            self.close()
            raise ValueError("SceneVision 需要启用分类器")
        self.head.review=load_weights()
        self.pose_template=None
        self.max_faces=max_faces
        self.next_id=count(1)
        self.tracks={}
        self.cal=Calibration()
        self.adaptive=adaptive
        self.compensate=compensate
        self.rejection=rejection
        self.explain=explain
        self.tau=tau_ms if video else 0.
        self.missing_since=None

    def close(self):
        if hasattr(self,"cal"):
            self.cal.reset()
        if self.detail is not None:
            self.detail.close()
            self.detail=None
        super().close()

    def check_small(self,im,r,scores):
        """仅复查小脸。使用独立静态定位器，保持视频跟踪状态和输出坐标系。"""
        q=r.quality
        pts=r.raw_landmarks[:,:2]*(r.width,r.height)
        axis=pts[263]-pts[33]
        roll=float(np.degrees(np.arctan2(axis[1],axis[0])))
        span=float(np.linalg.norm(axis))
        if (not 30<=span<82 or abs(roll)<6 or abs(roll)>40 or
                (span>=34 and max(scores.values())>.92) or q.get("both_closed") or
                not q.get("pose") or q.get("calibrating") or "clipped" in q["flags"]):
            return scores
        mid=(pts[263]+pts[33])*.5
        matrix=cv2.getRotationMatrix2D(tuple(mid),roll,120/span)
        matrix[:,2]+=[180,125]-mid
        crop=cv2.warpAffine(im,matrix,(360,400),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_REFLECT_101)
        if self.detail is None:
            self.detail=FaceVision(video=False,fusion=False)
        src=exposure(crop)[0] if self.adaptive else crop
        face=self.detail.process(src,0)
        if not face.detected or hidden(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),face):
            return scores
        xy=face.raw_landmarks[[33,263],:2]*(360,400)
        if np.linalg.norm(xy.mean(0)-[180,125])>22 or not 90<np.linalg.norm(xy[0]-xy[1])<150:
            return scores
        angles,frontal=pose(face,self.compensate,self.pose_template)
        c=signals(frontal)
        alt,x,adj=infer(self.head,src,face,c,self.cal.base)
        face.quality.update(adjusted=adj,span=120)
        alt=second_opinion(review(alt,x,crop,face),x,crop,face)
        if reject(face,angles,alt,True):
            return scores
        new=max(alt,key=alt.get)
        old=max(scores,key=scores.get)
        confidence=alt[new]
        agree=old==new
        used=(confidence>=.75 and (agree or confidence>scores[old]+.075))
        # 低于常规尺寸阈值时，两个视角均有清晰证据才接受。
        if span<34:
            used=used and agree and scores[old]>=.75
        q["small_review"]=dict(first=old,second=new,support=float(confidence),used=used)
        return alt if used else scores

    def teach(self,k,result):
        if self.profile is None:
            raise ValueError("请先指定个人档案")
        self.profile.teach(k,result.quality)
        for tr in self.tracks.values():
            tr.clear()

    def finish_events(self):
        return self.detector.flush()

    def calibrate(self):
        if self.max_faces!=1 or not self.video:
            raise ValueError("在线校准仅支持单人视频")
        self.cal.begin()
        for tr in self.tracks.values():
            tr.clear()

    def set_reference(self,image):
        if self.max_faces!=1:
            raise ValueError("校准仅支持单人")
        with FaceVision(video=False,fusion=False,max_side=self.max_side) as model:
            r=model.process(exposure(image)[0] if self.adaptive else image,0)
        if not r.detected:
            raise ValueError("校准图未检出人脸")
        if hidden(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),r) or set(r.quality["flags"]) & {"clipped","dark","bright"}:
            raise ValueError("校准图存在遮挡、出框或曝光问题")
        angles,frontal=pose(r,self.compensate,self.pose_template)
        cues=signals(frontal)
        if not self.usable(cues,angles):
            raise ValueError("请使用正面、睁眼、自然合唇的校准照片")
        self.cal.reset()
        self.cal.base=cues
        self.cal.anchor=align_face(image,r)[0]
        self.cal.progress=1.
        for tr in self.tracks.values():
            tr.clear()

    @staticmethod
    def usable(c,a):
        return (a is not None and max(abs(a[k]) for k in ("yaw","pitch","roll"))<22
                and c["smile"]<.45 and c["gap"]<.09
                and (c["pucker"]<.5 or (c["pucker"]<.72 and c["width"]>.50
                     and c["funnel"]<.04 and c["jaw"]<.05 and c["gap"]<.03))
                and c["ear_min"]>.11 and c["brow_down"]<.62)

    def process(self,bgr,timestamp_ms=None):
        """与单人接口兼容。多人请使用 process_all。"""
        return self.process_all(bgr,timestamp_ms)[0]

    def process_all(self,bgr,timestamp_ms=None):
        start=time.perf_counter()
        if (not isinstance(bgr,np.ndarray) or bgr.ndim!=3 or bgr.shape[2]!=3
                or bgr.dtype!=np.uint8 or not bgr.size):
            raise ValueError("需要非空的 uint8 H×W×3 BGR 画面")
        self.events=[]
        before=self.size
        im,gain=exposure(bgr) if self.adaptive else (bgr,1.)
        frames=self._locate(im,timestamp_ms)
        t=frames[0].timestamp_ms
        if not self.video or self.size!=before:
            self.events+=self.detector.flush("resize")
            self.tracks.clear()
            if not self.video:
                self.next_id=count(1)
        if not frames[0].detected:
            self.cal.update(t,None,False)
            if self.missing_since is None:
                self.missing_since=t
            if self.video and t-self.missing_since>1200 and not self.cal.active:
                self.cal.reset()
            for tr in self.tracks.values():
                tr.clear()
            self.tracks={k:v for k,v in self.tracks.items() if t-v.seen<=400}
            frames[0].quality.update(track_id=None,tags=[],rejection=["no_face"],
                                     backend=self.head.encoder.backend)
        else:
            if self.video and self.missing_since is not None and t-self.missing_since>1200:
                if not self.cal.active:
                    self.cal.reset()
            self.missing_since=None
            assigned=match(self.tracks,frames,t,self.next_id,self.tau)
            if self.video and self.tracks and self.max_faces==1 and assigned[0].idx not in self.tracks:
                if self.cal.active:
                    self.cal.begin()
                else:
                    self.cal.reset()
            self.tracks={tr.idx:tr for tr in assigned.values()}
            gray=cv2.cvtColor(bgr,cv2.COLOR_BGR2GRAY)
            for i,r in enumerate(frames):
                self.analyze(im,gray,r,assigned[i],gain,bgr)
            frames.sort(key=lambda v:v.quality["track_id"])
        if self.video:
            self.events+=self.detector.step(t,[r.quality for r in frames])
        for r in frames:
            r.quality["events"]=[e for e in self.events if e["track_id"]==r.quality.get("track_id")]
            if self.video and r.detected:
                tr=self.tracks[r.quality["track_id"]]
                if r.quality["events"]:
                    tr.latest=(t,r.quality["events"][-1])
                if tr.latest and t-tr.latest[0]<1400:
                    r.quality["last_event"]=tr.latest[1]
        ms=(time.perf_counter()-start)*1000
        for r in frames:
            r.process_ms=ms
        return frames

    def analyze(self,im,gray,r,tr,gain,original):
        t=r.timestamp_ms
        q=r.quality
        mask=hidden(gray,r,strict=self.robust)
        q["hidden_regions"]=mask
        if tr.mask!=tuple(mask):
            tr.clear(keep=bool(mask) and not tr.mask)
            tr.mask=tuple(mask)
        q.update(track_id=tr.idx,span=round(tr.scale,2),exposure_gain=round(gain,3),
                 enhanced=bool(q["enhanced"] or gain!=1.),occlusion_risk=bool(mask))
        if q["occlusion_risk"]:
            q["flags"].append("occlusion")
        if gain!=1.:
            x,y,w,h=cv2.boundingRect((r.raw_landmarks[:,:2]*(r.width,r.height)).astype('int32'))
            roi=gray[max(y,0):max(0,y+h),max(x,0):max(0,x+w)]
            if roi.size:
                q["original_face_luma"]=round(float(roi.mean()),2)
        angles,frontal=pose(r,self.compensate,self.pose_template)
        q["pose"]=angles
        c=signals(frontal)
        if self.cal.active:
            valid=(self.usable(c,angles) and tr.scale>=40 and not q["occlusion_risk"]
                   and not set(q["flags"])&{"dark","bright","blur","clipped"})
            self.cal.update(t,c,valid)
            if not self.cal.active:
                # 校准结束的最后一帧已通过静息、遮挡与曝光检查。
                self.cal.anchor=align_face(original,r)[0]
                tr.clear()
        q["calibrated"]=self.cal.base is not None
        q["calibrating"]=self.cal.active
        q["progress"]=self.cal.progress
        r.landmarks,r.blendshapes=tr.faces.update(t,r.raw_landmarks,r.raw_blendshapes)
        r.features=geometry(r.landmarks,r.width,r.height)
        scores,x,adjusted=infer(self.head,im,r,c,self.cal.base)
        if self.robust and not mask:
            # 笑时眯眼和单侧眨眼均可能使眼裂很小。结合双侧闭合系数和嘴部状态。
            winner=max(scores,key=scores.get)
            symmetric=c["blink_diff"]<.20
            resting=(winner=="neutral" and c["gap"]<.06 and c["smile"]<.38
                     and c["ear_max"]<.14 and c["blink_min"]>.40)
            tight=(winner=="smile" and c["brow_down"]>.65 and c["gap"]<.025
                   and c["ear_max"]<.12 and c["eye_ratio"]>.8 and c["blink_min"]>.2)
            if symmetric and (resting or tight):
                q["both_closed"]=True
        lv=intensities(adjusted)
        q["backend"]=self.head.encoder.backend
        q["adjusted"]=adjusted
        q["partial"]=False
        if self.robust and not mask:
            scores=review(scores,x,original,r)
            scores=second_opinion(scores,x,original,r)
            if tr.scale<82:
                scores=self.check_small(original,r,scores)
        if self.profile is not None:
            q["personal_input"]=c
            q["personal_counts"]=self.profile.counts.copy()
            if not mask and not self.cal.active:
                q["before_personal"]=max(scores,key=scores.get)
                scores=self.profile.apply(scores,c)
        prior=None
        if mask and self.rejection:
            if self.robust:
                valid,lv=recover(mask,x,original,r,scores,lv,
                                 self.cal.anchor if self.cal.base is not None else None)
                # 同时眯眼时，须由收眉和强局部皱眉证据共同支持。
                if (mask==["mouth"] and valid and valid["frown"]>.85 and c["brow_down"]>.4
                        and c["ear_max"]>.09 and c["blink_max"]<.55 and c["blink_diff"]<.09):
                    q.pop("both_closed",None)
                    q["squint_review"]=True
                if self.video and self.tau and not self.cal.active and not q.get("both_closed"):
                    prior=tr.memory.bridge(t,mask,gray,r)
                    if prior is not None:
                        valid=prior
            else:
                valid,lv=visible_only(mask,lv,c)
            if valid is not None:
                q["partial"]=True
                scores=valid
                if any(k.endswith("_eye") for k in mask):
                    q.pop("both_closed",None)
            else:
                scores=dict.fromkeys(scores,0.)
        carrying=prior is not None
        if tr.carrying!=carrying:
            # 沿用到期或可见区域改变，不能再将旧分数平滑进当前预测。
            tr.actions.reset()
            tr.gate.reset()
            tr.carrying=carrying
        rejected=reject(r,angles,scores,self.rejection)
        if self.cal.active:
            rejected.append("calibrating")
        # 不让被拒识帧污染下一帧或动作历史。
        if rejected or q.get("both_closed"):
            tr.gate.reset()
            tr.actions.reset()
            r.action_scores=scores
        else:
            joined={**scores,**{"level_"+k:v for k,v in lv.items()}}
            alpha=None
            if self.temporal and self.tau and not mask:
                alpha,trust=tr.gate.update(t,scores,self.tau)
                q["temporal"]={"alpha":alpha,"trust":trust}
            _,out=tr.actions.update(t,r.raw_landmarks,joined,alpha)
            r.action_scores={k:out[k] for k in scores}
            lv={k:out["level_"+k] for k in lv}
            reject(r,angles,r.action_scores,self.rejection)
        primary=predict(r)
        if self.robust and self.video and self.tau:
            if not mask and not q.get("rejection") and not q.get("both_closed"):
                tr.memory.observe(t,scores,gray,r)
            elif q.get("rejection") or q.get("both_closed"):
                tr.memory.reset()
        q["primary"]=primary
        q["intensity"]=lv
        q["tags"],q["ongoing"],q["ended"]=tr.timeline.step(t,primary,lv,partial=q["partial"])
        if self.explain and q["tags"] and not mask:
            q["logit_delta"]=attribution(self.head.p,x,primary)
