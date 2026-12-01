"""Frozen hierarchical GRU used as the single- and paired-window comparator."""
import numpy as np
from scipy.special import expit, logit, softmax
from torch import nn
import torch

SEEDS = (261101, 261102, 261103)

class Joint(nn.Module):
    def __init__(self, hierarchical):
        super().__init__()
        self.hierarchical=hierarchical
        self.encoder=nn.GRU(2,20,batch_first=True)
        self.head=nn.Sequential(nn.Linear(23,20),nn.SiLU(),nn.Linear(20,4))

    def logits(self,x,context):
        _,s=self.encoder(x)
        return self.head(torch.cat([s[-1],context],dim=1))

    def forward(self,x,context):
        q=self.logits(x,context)
        if not self.hierarchical:
            return q.log_softmax(1)
        log_event=nn.functional.logsigmoid(q[:,3:4])
        log_complement=nn.functional.logsigmoid(-q[:,3:4])
        return torch.cat((q[:,:3].log_softmax(1)+log_complement,log_event),dim=1)


def update(p,scales):
    p=np.asarray(p).clip(1e-7,1-1e-7)
    a=expit(logit(p[:,3])/scales[0])
    q=softmax(np.log(p[:,:3])/scales[1],axis=1)
    return np.c_[q*(1-a[:,None]),a]
