"""从指定划分提取静态分数，再合成带噪时序。训练只读取 train。"""
import argparse,json
from pathlib import Path
import numpy as np
from extract import rows,ensure,load,ROOT
from vision.scene import SceneVision
from vision.temporal import features,TemporalGate,WEIGHTS,ACTIONS


def bank(data,split):
    group={}
    with SceneVision(video=False,explain=False) as model:
        for row in rows(split):
            if row["label"] not in ACTIONS or not row["file"].startswith(("impa/","yale/")):
                continue
            r=model.process(load(ensure(data,row,False)),0)
            if r.detected:
                group.setdefault(row["person"],{})[ACTIONS.index(row["label"])]=[
                    r.action_scores[k] for k in ACTIONS]
    return group


def simulate(group,n,seed):
    rng=np.random.default_rng(seed)
    people=sorted(group)
    y=[]; clean=[]
    for _ in range(n):
        person=group[rng.choice(people)]
        k=int(rng.choice(sorted(set(person)-{0})))
        start=int(rng.integers(6,16))
        end=start+int(rng.integers(6,19))
        seq=[0]*start+[k]*(end-start)+[0]*(42-end)
        y.append(seq)
        clean.append([person[j] for j in seq])
    x=np.array(clean)
    noise=rng.dirichlet(np.ones(7)*.14,x.shape[:2])
    alpha=rng.uniform(.02,.35,x.shape[:2]+(1,))
    spikes=rng.random(alpha.shape)<.13
    alpha=np.where(spikes,rng.uniform(.65,1.,alpha.shape),alpha)
    return x*(1-alpha)+noise*alpha,np.array(y)


def train(data):
    from sklearn.neural_network import MLPClassifier
    from threadpoolctl import threadpool_limits
    x,y=simulate(bank(data,"train"),1200,513)
    windows=np.lib.stride_tricks.sliding_window_view(x,5,axis=1).swapaxes(-1,-2)
    target=x[:,4:].argmax(-1)==y[:,4:]
    model=MLPClassifier(hidden_layer_sizes=(24,),random_state=39,max_iter=70,early_stopping=True)
    with threadpool_limits(limits=1):
        model.fit(features(windows).reshape(-1,20),target.ravel())
    np.savez(WEIGHTS,W=model.coefs_[0],b=model.intercepts_[0],
             V=model.coefs_[1],c=model.intercepts_[1])
    print("train windows",target.size,WEIGHTS)


def evaluate(data):
    group=bank(data,"test")
    x,y=simulate(group,300,514)
    ema=x.copy(); net=x.copy()
    for i,seq in enumerate(x):
        gate=TemporalGate()
        for j,v in enumerate(seq):
            a,_=gate.update(j*40,dict(zip(ACTIONS,v)),75)
            if j:
                ema[i,j]=v+(ema[i,j-1]-v)*np.exp(-40/75)
                net[i,j]=a*v+(1-a)*net[i,j-1]
    summary=dict(people=len(group),sequences=len(x),frames=y.size,seed=514)
    for name,p in zip(("raw","ema","net"),(x,ema,net)):
        labels=p.argmax(-1)
        changes=(labels[:,1:]!=labels[:,:-1])&(y[:,1:]==y[:,:-1])
        summary[name]=dict(accuracy=float((labels==y).mean()),extra_switches=int(changes.sum()))
    print(summary)
    (ROOT/"results/temporal.json").write_text(json.dumps(summary,indent=2),encoding="utf8")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode",choices=["train","test"])
    parser.add_argument("--data",type=Path,default=ROOT/"samples")
    args=parser.parse_args()
    (train if args.mode=="train" else evaluate)(args.data)
