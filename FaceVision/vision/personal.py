"""只保存用户显式标注的动作特征均值和样本数，绝不自动把预测作为标签。"""
import json,os,tempfile
from pathlib import Path
import numpy as np
from .signals import ACTIONS

SCALES=dict(smile=.4,brow_down=.32,brow=.055,brow_inner=.5,brow_outer=.48,
            eye_wide=.18,ear_max=.13,ear_min=.13,blink_diff=.42,eye_ratio=.38,
            jaw=.45,gap=.28,width=.14,pucker=.47,funnel=.52,press=.35)


def vector(c):
    return np.array([c[k]/s for k,s in SCALES.items()])


class Profile:
    def __init__(self,path):
        self.path=Path(path)
        self.means={}
        self.counts={}
        if self.path.exists():
            try:
                data=json.loads(self.path.read_text(encoding="utf8"))
                if data["schema"]!=1 or data["keys"]!=list(SCALES):
                    raise ValueError("个人数据版本不匹配")
                for k,v in data["classes"].items():
                    n=v["n"]
                    a=np.asarray(v["mean"],float)
                    if (k not in ACTIONS or type(n)!=int or n<1 or a.shape!=(len(SCALES),)
                            or not np.isfinite(a).all() or (np.abs(a)>100).any()):
                        raise ValueError("个人数据不合法")
                    self.means[k]=a
                    self.counts[k]=n
            except (KeyError,AttributeError,TypeError,json.JSONDecodeError) as e:
                raise ValueError("个人数据格式无效") from e

    def teach(self,k,q):
        pose=q.get("pose")
        if (k not in ACTIONS or not pose or q.get("both_closed") or q.get("occlusion_risk")
                or q.get("calibrating") or set(q.get("rejection",[]))-{"confidence"}
                or q.get("span",0)<40 or max(abs(pose[j]) for j in ("yaw","pitch","roll"))>26):
            raise ValueError("请正对镜头，保持面部清晰、完整")
        v=vector(q["personal_input"])
        if not np.isfinite(v).all() or (np.abs(v)>100).any():
            raise ValueError("输入超出范围")
        n=self.counts.get(k,0)
        new=(self.means.get(k,0)*n+v)/(n+1)
        classes={j:dict(n=self.counts[j],mean=a.tolist()) for j,a in self.means.items()}
        classes[k]=dict(n=n+1,mean=new.tolist())
        self.path.parent.mkdir(exist_ok=True,parents=True)
        with tempfile.NamedTemporaryFile("w",dir=self.path.parent,delete=False,encoding="utf8") as f:
            json.dump(dict(schema=1,keys=list(SCALES),classes=classes),f,allow_nan=False)
        try:
            os.replace(f.name,self.path)
        finally:
            Path(f.name).unlink(missing_ok=True)
        self.means[k]=new
        self.counts[k]=n+1

    def apply(self,scores,c):
        if len(self.means)<2:
            return scores
        current=vector(c)
        dist=sorted((float(np.linalg.norm(current-a)),k) for k,a in self.means.items())
        d,best=dist[0]
        if d>1.6 or dist[1][0]-d<.35:
            return scores
        winner=max(scores,key=scores.get)
        if winner not in self.means:
            # 档案不含当前候选时，没有足够依据比较两种动作。
            return scores
        # 只有在两类都登记过、原型距离很近且远离次近类别时才允许纠正高分错判。
        # 档案仍使用原有 16 维均值，未登记样本和预测结果不参与更新。
        if (len(dist)>=3 and d<.75 and dist[1][0]-d>.85 and d<.40*dist[1][0]):
            share=.55+.06*(1.-d/.75)
            return {k:float((1.-share)*v+share*(k==best)) for k,v in scores.items()}
        # 其他匹配沿用有限加分。
        weight=min(1.,(dist[1][0]-d)/1.2)*(1-d/1.6)
        values=scores.copy()
        values[best]+=weight*(.48+.10*min(3,self.counts[best]))
        total=sum(values.values())
        return {k:v/total for k,v in values.items()}
