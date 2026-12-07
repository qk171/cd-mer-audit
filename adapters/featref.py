"""Study implementation of Zhou et al.'s expression-refinement model."""
from __future__ import annotations
import torch
from torch import nn
from torch.nn import functional as F

class InceptionBlock(nn.Module):
    def __init__(self,in_ch:int,out_ch:int):
        super().__init__()
        if out_ch==6:
            b=(2,2,1,1)
        elif out_ch==16:
            b=(4,4,4,4)
        else:
            q=out_ch//4; b=(q,q,q,out_ch-3*q)
        b1,b2,b3,b4=b
        self.b1=nn.Conv2d(in_ch,b1,1)
        self.b2=nn.Sequential(nn.Conv2d(in_ch,b2,1),nn.ReLU(inplace=True),nn.Conv2d(b2,b2,3,padding=1))
        self.b3=nn.Sequential(nn.Conv2d(in_ch,b3,1),nn.ReLU(inplace=True),nn.Conv2d(b3,b3,5,padding=2))
        self.b4=nn.Sequential(nn.MaxPool2d(3,stride=1,padding=1),nn.Conv2d(in_ch,b4,1))
        self.bn=nn.BatchNorm2d(out_ch)
        self.act=nn.ReLU(inplace=True)
    def forward(self,x):
        return self.act(self.bn(torch.cat([self.b1(x),self.b2(x),self.b3(x),self.b4(x)],1)))

class FeatRef(nn.Module):
    """Independent paper-specification audit implementation, not author code.

    The two streams use u and v; the strain channel in the common container is ignored.
    """
    def __init__(self,num_classes=3,z_dim=1120,dropout=0.5,lam=0.85):
        super().__init__(); self.num_classes=num_classes; self.z_dim=z_dim; self.lam=lam
        self.s1=nn.Sequential(InceptionBlock(1,6),nn.MaxPool2d(2),InceptionBlock(6,16),nn.MaxPool2d(2))
        self.s2=nn.Sequential(InceptionBlock(1,6),nn.MaxPool2d(2),InceptionBlock(6,16),nn.MaxPool2d(2))
        self.shared=nn.Sequential(nn.Flatten(),nn.Linear(32*7*7,z_dim),nn.ReLU(inplace=True))
        self.attn=nn.ModuleList([nn.Linear(z_dim,z_dim) for _ in range(num_classes)])
        self.detectors=nn.ModuleList([nn.Sequential(nn.Linear(z_dim,64),nn.ReLU(inplace=True),nn.Linear(64,1)) for _ in range(num_classes)])
        self.classifier=nn.Sequential(nn.Linear(z_dim,4096),nn.ReLU(inplace=True),nn.Dropout(dropout),nn.Linear(4096,num_classes))
    def encode(self,x):
        if x.ndim!=4 or x.shape[1]!=3: raise ValueError(f'FeatRef expects B,3,H,W, got {tuple(x.shape)}')
        a=self.s1(x[:,0:1]); b=self.s2(x[:,1:2]); return self.shared(torch.cat([a,b],1))
    def forward(self,x,return_aux=False):
        z=self.encode(x)
        zs=[]; props=[]
        for a,d in zip(self.attn,self.detectors):
            w=F.softmax(a(z),dim=1); zk=w*z; zs.append(zk); props.append(d(zk).squeeze(1))
        fused=torch.stack(zs,dim=0).sum(0)
        logits=self.classifier(fused)
        if return_aux: return logits,torch.stack(props,1)
        return logits
    def loss(self,x,y):
        logits,props=self.forward(x,True)
        cls=F.cross_entropy(logits,y)
        targets=F.one_hot(y,num_classes=self.num_classes).float()
        prop=F.binary_cross_entropy_with_logits(props,targets)
        return cls+self.lam*prop,cls.detach(),prop.detach()

