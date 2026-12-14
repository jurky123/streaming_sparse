"""Three legal proposals per Q64/head; label one swap at a time by actual step replay."""
import numpy as np
import torch

def proposals(risk,base,reader,own,l,s,anchor_pages=24,current_pages=72,last_layer=29,special_heads=(8,11),*,layer_fraction=None):
    page=torch.arange(risk.size(-1),device=risk.device)
    cur=page>=risk.size(-1)-current_pages
    actions=[]
    for region in ((page>=anchor_pages)&~cur,cur):
        rm=base & region & (page!=own[...,None])
        ad=~base & region
        r=risk.masked_fill(~rm,torch.inf).argmin(-1)
        a=risk.masked_fill(~ad,-torch.inf).argmax(-1)
        actions.append((r,a,rm.any(-1)&ad.any(-1)))
    rm=base & ~reader;ad=reader & ~base
    actions.append((rm.int().argmax(-1),ad.int().argmax(-1),rm.any(-1)&ad.any(-1)))
    r,a,valid=[torch.stack(x,-1) for x in zip(*actions)]
    return r,a,valid,proposal_features(risk,r,a,valid,l,current_pages,last_layer,special_heads,layer_fraction)

def proposal_features(risk,r,a,valid,l,current_pages,last_layer,special_heads,layer_fraction):
    low=risk.gather(-1,r);high=risk.gather(-1,a)
    scale=risk.std(-1,keepdim=True).clamp_min(1.e-6)
    gap=(low-high)/scale
    mean=risk.mean(-1,keepdim=True)
    isreader=((a==a[:,:,2:]) & (r==r[:,:,2:]) & valid[:,:,2:]).float()
    current=(a>=risk.size(-1)-current_pages).float()
    head=torch.arange(risk.size(0),device=risk.device)[:,None,None].expand_as(gap)
    position=torch.full_like(gap,l/last_layer) if layer_fraction is None else torch.ones_like(gap)*layer_fraction
    feat=torch.stack([torch.ones_like(gap),gap,(high-mean)/scale,isreader,current,
                      gap*isreader,gap*current,position,
                      (head==special_heads[0]).float(),(head==special_heads[1]).float()],-1)
    return feat

class Swap:
    def __init__(self,model=None):
        self.model=model;self.target=None;self.option=None;self.record=None;self.counts=None;self.total=0
    def best_action(self,s,f,ok):
        mu,sd,w=self.model[s]
        score=((f-mu)/sd)@w[:-1]+w[-1]
        return score.masked_fill(~ok,-torch.inf).max(-1,keepdim=True)
    def route(self,risk,m,reader,own,l,s,*,anchor_pages=24,current_pages=72,last_layer=29,special_heads=(8,11)):
        if self.model is None and self.target is None:return m
        if self.model is None and l!=self.target[0]:return m
        r,a,ok,f=proposals(risk,m,reader,own,l,s,anchor_pages,current_pages,last_layer,special_heads,
                           layer_fraction=getattr(self,"graph_layer_fraction",None))
        if self.model is None:
            _,h,t=self.target
            self.record=(f[h,t].tolist(),ok[h,t].tolist())
            j=self.option
            if j is not None and bool(ok[h,t,j]):
                m[h,t,r[h,t,j]]=False;m[h,t,a[h,t,j]]=True
            return m
        val,j=self.best_action(s,f,ok)
        if self.counts is not None:
            self.counts.add_(torch.stack([((val>0)&(j==i)).sum() for i in range(3)]))
            self.total+=val.numel()
        return torch.where(val>0,m.scatter(-1,r.gather(-1,j),False).scatter(-1,a.gather(-1,j),True),m)
