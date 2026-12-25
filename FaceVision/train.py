"""用 PyTorch 批量拟合 12 个小型分类器，仅发布 NumPy 参数。"""
import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

CLASSES=("neutral","smile","frown","surprise","open","wink","pout","closed")


def train(data, out):
    torch.manual_seed(711)
    device="cuda" if torch.cuda.is_available() else "cpu"
    if device=="cpu":
        torch.set_num_threads(4)
    x=torch.as_tensor(data["x"],device=device,dtype=torch.float32)
    y=torch.tensor([CLASSES.index(s) for s in data["y"]],device=device)
    # 每份原始照片的总权重相同，降低情绪图中动作标注歧义的影响。
    _,inverse,count=np.unique(data["files"],return_inverse=True,return_counts=True)
    weight=np.where(np.char.startswith(data["files"],"data/"),.20,1.)/count[inverse]
    weight=torch.tensor(weight,device=device,dtype=torch.float32)
    label=F.one_hot(y,8).float()
    weight/=((weight@label)[y])**.85
    weight/=weight.mean()
    mu=x.mean(0)
    std=x.std(0).clamp_min(.06)
    x=((x-mu)/std).clamp(-4,4)
    settings=[[a,.8,b,1.25] for a in (.45,1.,1.7) for b in (.35,.8) for _ in range(2)]
    m=len(settings)
    k=torch.tensor(settings,device=device).repeat_interleave(torch.tensor([512,7,52,24],device=device),dim=1)
    k/=torch.tensor([512**.5]*512+[7**.5]*7+[52**.5]*52+[24**.5]*24,device=device)
    scaled=x[None]*k[:,None]
    def var(*shape):
        return (torch.randn(m,*shape,device=device)*.09).requires_grad_()
    w1,b1,w2,b2=var(x.shape[1],64),var(1,64),var(64,8),var(1,8)
    opt=torch.optim.AdamW([w1,b1,w2,b2],lr=.018,weight_decay=.08)
    for i in range(175):
        opt.zero_grad()
        noisy=F.dropout(scaled,.23,True)
        mid=F.dropout(torch.relu(noisy@w1+b1),.25,True)
        scores=mid@w2+b2
        ce=F.cross_entropy(scores.transpose(1,2),y.expand(m,-1),label_smoothing=.035,reduction="none")
        loss=(ce*weight).mean()
        loss.backward()
        opt.step()
    params=dict(mu=mu,std=std,w1=w1*k[:,:,None],b1=b1,w2=w2,b2=b2)
    np.savez_compressed(out,classes=CLASSES,**{k:v.detach().cpu().numpy() for k,v in params.items()})
    print("训练完成",device,len(count),"张图片",len(x),"个视图组",float(loss.detach()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("features",type=Path)
    p.add_argument("--out",type=Path,default=Path("models/seven.npz"))
    args=p.parse_args()
    data=np.load(args.features,allow_pickle=False)
    if "cv" in data and data["cv"]:
        raise ValueError("交叉验证池不能直接用于训练")
    train(data,args.out)
