"""Fair duration and joint-window forecasts with one nested survival experiment."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.special import expit, logit, softmax
import torch
from torch import nn

from online_data import ROOT

SEED=271201
EPOCHS=6
GRID=(.65,.8,1.,1.25,1.55,2.)


class DurationGRU(nn.Module):
    def __init__(self,survival):
        super().__init__()
        self.survival=survival
        self.encoder=nn.GRU(2,24,batch_first=True)
        self.embed=nn.Sequential(nn.Linear(38,24),nn.SiLU())
        self.duration=nn.Linear(24,5 if survival else 6)
        self.joint=nn.Linear(24,1)

    def forward(self,x,c):
        _,state=self.encoder(x)
        features=self.embed(torch.cat([state[-1],c],dim=-1))
        raw=self.duration(features)
        if self.survival:
            survived=nn.functional.logsigmoid(raw)
            cumulative=survived.cumsum(1)
            before=nn.functional.pad(cumulative[:,:-1],(1,0))
            duration=torch.cat([before+nn.functional.logsigmoid(-raw),cumulative[:,-1:]],dim=1)
        else:
            duration=raw.log_softmax(dim=1)
        return duration,self.joint(features).squeeze(1)


def tabular(x,c):
    return np.column_stack([x.reshape(len(x),-1),c])


def fit_nn(x,c,y,j,survival,path):
    device="cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(SEED)
    torch.set_num_threads(5)
    model=DurationGRU(survival).to(device)
    x,c,y,j=[torch.from_numpy(a).to(device) for a in (x,c,y,j.astype("f4"))]
    optimizer=torch.optim.AdamW(model.parameters(),lr=.002,weight_decay=.001)
    for _ in range(EPOCHS):
        for i in torch.randperm(len(x),device=device).split(768):
            optimizer.zero_grad(set_to_none=True)
            z,q=model(x[i],c[i])
            loss=nn.functional.nll_loss(z,y[i])+.5*nn.functional.binary_cross_entropy_with_logits(q,j[i])
            loss.backward()
            optimizer.step()
    torch.save({"state":model.cpu().state_dict(),"survival":survival,"seed":SEED,"epochs":EPOCHS,"device":device},path)


def fit(x,c,y,j,folder):
    from lightgbm import LGBMClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    folder.mkdir(parents=True,exist_ok=True)
    f=tabular(x,c)
    scaler=StandardScaler()
    scaled=scaler.fit_transform(f)
    model=LogisticRegression(max_iter=180).fit(scaled,y)
    joint=LogisticRegression(max_iter=180).fit(scaled,j)
    assert np.array_equal(model.classes_,np.arange(6))
    np.savez_compressed(folder/"logistic.npz",mean=scaler.mean_,scale=scaler.scale_,duration_coef=model.coef_,
                        duration_intercept=model.intercept_,joint_coef=joint.coef_,joint_intercept=joint.intercept_)
    for name,target in (("duration",y),("joint",j)):
        booster=LGBMClassifier(n_estimators=145,learning_rate=.07,num_leaves=31,n_jobs=7,
                               random_state=SEED,verbosity=-1).fit(f,target)
        booster.booster_.save_model(str(folder/f"lightgbm_{name}.txt"))
    for name,survival in (("flat_gru",False),("survival_gru",True)):
        fit_nn(x,c,y,j,survival,folder/f"{name}.pt")
        print("model",name,"trained",flush=True)


def predict(name,x,c,folder,local=None):
    if name=="logistic":
        p=np.load(folder/"logistic.npz",allow_pickle=False)
        f=(tabular(x,c)-p["mean"])/p["scale"]
        d=softmax(f@p["duration_coef"].T+p["duration_intercept"],axis=1)
        j=expit(f@p["joint_coef"].T+p["joint_intercept"]).ravel()
        return d,j
    if name=="lightgbm":
        from lightgbm import Booster
        f=tabular(x,c)
        d=Booster(model_file=str(folder/"lightgbm_duration.txt")).predict(f,num_threads=7)
        j=Booster(model_file=str(folder/"lightgbm_joint.txt")).predict(f,num_threads=7)
        return d,j
    if name=="frozen_p06_hierarchical_15min_scope":
        if local is None:
            raise ValueError("The frozen P06 model needs its original phase/gap inputs")
        sys.path.insert(0,str(ROOT/"P06"))
        from star_joint import Joint,SEEDS,update
        stage=ROOT/"P06/star"
        clock=2*np.pi*(local.hour+local.minute/60)/24
        ctx=np.column_stack([np.sin(clock),np.cos(clock),np.ones(len(x))]).astype("f4")
        output=[]
        torch.set_num_threads(5)
        for seed in SEEDS:
            lock=torch.load(stage/f"hierarchy_{seed}.pt",weights_only=True,map_location="cpu")
            model=Joint(True).eval()
            model.load_state_dict(lock["state"])
            with torch.inference_mode():
                q=torch.cat([model(a,b).exp() for a,b in zip(torch.from_numpy(x).split(1024),
                                                               torch.from_numpy(ctx).split(1024))]).numpy()
            output.append(q)
        config=json.loads((stage/"run.json").read_text(encoding="utf-8"))
        pred=update(np.mean(output,axis=0),config["calibrations"]["hierarchy"])
        return pred[:,2:].sum(1),pred[:,3]
    lock=torch.load(folder/f"{name}.pt",weights_only=True,map_location="cpu")
    model=DurationGRU(lock["survival"]).eval()
    model.load_state_dict(lock["state"])
    torch.set_num_threads(5)
    with torch.inference_mode():
        v=[model(a,b) for a,b in zip(torch.from_numpy(x).split(1024),torch.from_numpy(c).split(1024))]
        return torch.cat([a for a,_ in v]).exp().numpy(),torch.cat([b for _,b in v]).sigmoid().numpy()


def tempered(d,j,t):
    return softmax(np.log(d.clip(1e-7,1))/t[0],axis=1),expit(logit(j.clip(1e-7,1-1e-7))/t[1])


def calibrate(d,j,y,z):
    i=np.arange(len(y))
    dt=min(GRID,key=lambda t:-np.log(softmax(np.log(d.clip(1e-7,1))/t,axis=1)[i,y]).mean())
    jt=min(GRID,key=lambda t:np.mean((z-expit(logit(j.clip(1e-7,1-1e-7))/t))**2))
    return dt,jt


def endurance(p):
    return np.cumsum(p[:,::-1],axis=1)[:,::-1][:,1:]
