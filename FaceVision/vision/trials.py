"""按轮统计。每轮准备 2 秒、保持 2 秒，提示标签不参与推理。"""
from pathlib import Path
import csv
import json
import random
from .reference import predict, metrics, vote, NAMES, ACTIONS

GUIDE = {
    "neutral":"放松眉眼，自然闭合双唇",
    "smile":"嘴角向两侧上扬，保持微笑",
    "frown":"眉头向内、向下收紧",
    "surprise":"抬眉睁大眼，嘴唇略张成圆形",
    "open":"尽量张大嘴，眉眼保持放松",
    "wink":"闭住一只眼，另一只眼睁开",
    "pout":"双唇收拢向前，做亲吻口型",
}


class Trials:
    def __init__(self, folder, repeats=3):
        if not 1<=repeats<=50:
            raise ValueError("每类测试次数需在 1 至 50 之间")
        self.folder=Path(folder)
        self.start=None
        self.samples=[]
        self.conditions=[]
        self.labels=[]
        self.pairs=[]
        self.done=False
        self.plan=[]
        rng=random.Random(714)
        for _ in range(repeats):
            block=list(ACTIONS)
            rng.shuffle(block)
            if self.plan and block[0]==self.plan[-1]:
                block.reverse()
            self.plan.extend(block)

    def begin(self,now):
        if self.start is None:
            self.start=now

    def step(self,now,result):
        total=len(self.plan)
        if self.done:
            m=metrics(self.pairs)
            return ("测试完成",f"正确 {m['correct']}/{total}    {m['accuracy']:.1%}","各类结果已写入 score.json")
        if self.start is None:
            return ("动作测试","正对镜头，按空格开始",f"共 {total} 轮，每轮准备和保持各 2 秒")
        i=len(self.pairs)
        name=self.plan[i]
        elapsed=now-self.start
        if elapsed>=4:
            answer=vote(self.labels) if len(self.labels)>=5 else "uncertain"
            self.pairs.append((name,answer))
            self.labels=[]
            self.start=now
            self.done=len(self.pairs)==total
            self.save()
            return self.step(now,result)
        if elapsed>=2:
            pred=predict(result)
            self.labels.append(pred)
            q=result.quality
            angles=q.get("pose") or {}
            self.conditions.append([i+1,result.timestamp_ms,q.get("calibrated",False),
                                    q.get("confidence",""),q.get("margin",""),
                                    " ".join(q.get("rejection",[]))," ".join(q.get("tags",[])),
                                    *(angles.get(k,"") for k in ("yaw","pitch","roll"))])
            self.samples.append((i+1,result.timestamp_ms,name,pred,
                                 " ".join(result.quality["flags"]),
                                 *(result.action_scores.get(k,"") for k in ACTIONS)))
        phase="准备" if elapsed<2 else "保持"
        left=(2 if elapsed<2 else 4)-elapsed
        return NAMES[name],f"第 {i+1}/{total} 轮    {phase} {left:.1f} 秒",GUIDE[name]

    def save(self):
        self.folder.mkdir(parents=True,exist_ok=True)
        with (self.folder/"samples.csv").open("w",newline="",encoding="utf-8-sig") as f:
            writer=csv.writer(f)
            writer.writerow(["trial","ms","target","prediction","flags",*ACTIONS])
            writer.writerows(self.samples)
        with (self.folder/"quality.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f)
            w.writerow(["trial","ms","calibrated","top","margin","rejection","tags","yaw","pitch","roll"])
            w.writerows(self.conditions)
        accepted=sum(p in ACTIONS for _,p in self.pairs)
        out=dict(complete=self.done,trials=self.pairs,**metrics(self.pairs))
        out.update(coverage=accepted/len(self.pairs),accepted_accuracy=out["correct"]/accepted if accepted else None,
                   no_face=sum(p=="no_face" for _,p in self.pairs),
                   uncertain=sum(p=="uncertain" for _,p in self.pairs))
        (self.folder/"score.json").write_text(json.dumps(out,indent=2),encoding="utf8")
        with (self.folder/"各类成绩.csv").open("w",newline="",encoding="utf-8-sig") as f:
            w=csv.writer(f)
            w.writerow(["动作","总轮数","正确轮数","召回率","精确率","F1"])
            for k,values in out["per_class"].items():
                w.writerow([NAMES[k],values["n"],values["correct"],
                            *(f'{values[n]:.1%}' if values[n] is not None else "—"
                              for n in ("recall","precision","f1"))])
        if self.done:
            from charts import build
            build(self.folder,trial=True)
