"""Temporary interventions for the target-native A100 backend."""
from contextlib import contextmanager, ExitStack
from unittest.mock import patch
import math
import torch
import triton
import triton.language as tl
import multihead as mh
import packed
from local_experiments.review_v1.ops import Summary
from local_experiments.video_runtime_v1.grouping_dataflow import balanced, group_features
from local_experiments.video_runtime_v1.stream_attention import update
from paging import PageLayout

@triton.jit
def exact_only(Q,K,V,IDS,START,LENGTH,OUT,H:tl.constexpr,T:tl.constexpr,C:tl.constexpr):
    t=tl.program_id(0)
    h=tl.program_id(1)
    row=t*64+tl.arange(0,64)
    c=tl.arange(0,64)
    d=tl.arange(0,128)
    addr=(row[:,None]*H+h)*128+d[None,:]
    q=tl.load(Q+addr)
    m=tl.full((64,),-float('inf'),tl.float32)
    l=tl.zeros((64,),tl.float32)
    out=tl.zeros((64,128),tl.float32)
    for i in range(C):
        p=tl.load(IDS+(h*T+t)*C+i)
        n=tl.load(LENGTH+p)
        begin=tl.load(START+p)
        off=((c[:,None]+begin)*H+h)*128+d[None,:]
        k=tl.load(K+off,c[:,None]<n,0)
        v=tl.load(V+off,c[:,None]<n,0)
        z=tl.dot(q,tl.trans(k))*(1.4426950408889634/11.313708498984761)
        m,l,out=update(tl.where(c[None,:]<n,z,-float('inf')),v,m,l,out,False)
    tl.store(OUT+addr,out/l[:,None])

def means(x,lengths):
    pages=[]
    start=0
    for n in lengths:
        full,tail=divmod(n,64)
        if full:
            pages.append(x[0,start:start+64*full].reshape(full,64,*x.shape[2:]).mean(1,dtype=torch.float32))
        if tail:
            pages.append(x[0,start+64*full:start+n].mean(0,keepdim=True,dtype=torch.float32))
        start+=n
    return torch.cat(pages).transpose(0,1).to(x.dtype)

def mean_summary(s,k,v,lengths):
    keys=means(k,lengths)[:,:,None].expand_as(s.keys).contiguous()
    return Summary(keys,means(v,lengths).contiguous(),torch.zeros_like(s.detail),s.stats)

def factors(n):
    ret=[]
    for d in (3,2,5):
        while n%d==0 and n>1:
            ret.append(d)
            n//=d
    if n>1: ret.append(n)
    return ret or [1]

def gather(x,ids):
    return x.gather(1,ids[:,:,None].expand(-1,-1,x.size(-1)))

def permute(model,q,k,v,layout):
    kh,vh=k[0].transpose(0,1),v[0].transpose(0,1)
    feat=group_features(model,kh.float()[:,None],vh.float()[:,None]).squeeze(1)
    h,n,_=feat.shape
    ids=balanced(feat,factors(n//math.gcd(n,64)))
    anchor=layout.anchor_tokens
    current=n-q.size(1)
    region=(ids>=anchor).long()+(ids>=current).long()
    ids=ids.gather(1,region.argsort(dim=1,stable=True))
    parts=[]
    for ix in ids.split(layout.lengths,1):
        full,tail=divmod(ix.size(1),64)
        if full:
            page=ix[:,:64*full]
            inner=balanced(gather(feat,page).reshape(-1,64,feat.size(-1)),[2,2])
            parts.append(page.reshape(h,full,64).gather(2,inner.reshape(h,full,64)).flatten(1))
        if tail:
            part=ix[:,64*full:]
            order=balanced(gather(feat,part),factors(tail//math.gcd(tail,16)))
            parts.append(part.gather(1,order))
    ids=torch.cat(parts,1)
    pos=ids[:,current:]-current
    def native(x):return x.transpose(0,1)[None].contiguous()
    return native(gather(q[0].transpose(0,1),pos)),native(gather(kh,ids)),native(gather(vh,ids)),pos

class Reader:
    def route(self,risk,mask,reader,*args,**kwargs):
        return reader

@contextmanager
def intervention(rt,arm,spec,scorer):
    rt.reset()
    rt.layers=set(spec['layers'])
    rt.scorer=scorer
    rt.current_share=spec['current_share']
    if arm in ('off','h11_off'):rt.layers=set()
    if arm.startswith('h11_') and arm!='h11_off':
        rt.layers={17}
        rt.scorer=Reader()
    if arm=='uniform42':rt.current_share=.42
    if arm in ('all','reader_step1'):rt.layers=set(range(1,rt.depth))
    if arm.startswith('reader'):rt.scorer=Reader()
    full=mh.attention
    select=mh.select
    summarize=mh.summarize
    prepare=packed.prepare
    current_layout=None
    def run(rt,q,k,v,layer,chunk,step,layout):
        nonlocal current_layout
        current_layout=layout
        if arm=='whole_window':
            rt.history.pop(layer,None)
            rt.page_packs.pop(layer,None)
            q,k,v,order=permute(rt.parameters[layer][0],q,k,v,layout)
        layers=rt.layers
        if arm=='reader_step1' and step!='1':rt.layers=set()
        if arm.startswith('h11_') and arm not in ('h11_all','h11_off') and step!=arm[4:]:
            rt.layers=set()
        try:
            out=full(rt,q,k,v,layer,chunk,step,layout)
        finally:
            rt.layers=layers
        if arm=='whole_window':
            out=gather(out[0].transpose(0,1),order.argsort(1)).transpose(0,1)[None].contiguous()
        return out
    def summary(model,k,v,lengths,current):
        s=summarize(model,k,v,lengths,current)
        return mean_summary(s,k,v,lengths)
    def mass(q,s,theta,layout,fraction,share,**kw):
        _,_,probes,logits=select(q,s,theta,layout,fraction,share,**kw)
        prob=logits.logsumexp(-1).softmax(-1)
        risk=prob.mean(2)
        count=min(16,(q.size(1)-1)%64+1)
        risk[:,-1]=prob[:,-1,:count].mean(1)
        mask,_=layout.route(risk,fraction,share)
        n=layout.pages[0]+sum(layout.slots(fraction,share))
        ids=(~mask).int().argsort(dim=-1,stable=True)[...,:n].contiguous()
        # Keep the native within-region ranking order used by the exact kernel.
        a,h,t=layout.pages
        nh,nc=layout.slots(fraction,share)
        pos=torch.arange(t,device=q.device)[None,:,None].expand(q.size(2),-1,-1)
        hist=risk[:,:,a:a+h].argsort(dim=-1,descending=True,stable=True)[...,:nh]+a
        curr=risk[:,:,-t:].scatter(-1,pos,torch.inf).argsort(dim=-1,descending=True,stable=True)[...,:nc]+a+h
        return torch.cat((ids[...,:a],hist,curr),-1),risk,probes,logits
    def readout(q,k,v,s,basis,ids,sizes,**kw):
        if arm=='mean_tail':
            return prepare(q,k,v,mean_summary(s,k,v,current_layout.lengths),basis,ids,sizes,**kw)
        start,length,_=packed.page_geometry(sizes)
        def call():
            out=torch.empty_like(q)
            exact_only[(q.size(1)//64,q.size(2))](q,k.contiguous(),v.contiguous(),ids.contiguous(),start,length,out,q.size(2),q.size(1)//64,ids.size(-1),num_warps=4)
            return out,None
        return call
    with ExitStack() as stack:
        stack.enter_context(patch.object(mh,'attention',run))
        if arm.startswith('h11_') and arm!='h11_off':
            import multihead_correction,batched_correction
            compact=multihead_correction.correct
            batched=batched_correction.route
            def one_compact(rt,layer,step,layout,s,basis,rep,ids,*args):
                result=compact(rt,layer,step,layout,s,basis,rep,ids.clone(),*args)
                ids[11].copy_(result[11])
                return ids
            def one_batched(*args):
                return batched(*args) if args[-2]==11 else args[3]
            stack.enter_context(patch.object(multihead_correction,'correct',one_compact))
            stack.enter_context(patch.object(batched_correction,'route',one_batched))
        if arm=='mean':stack.enter_context(patch.object(mh,'summarize',summary))
        if arm=='mass':stack.enter_context(patch.object(mh,'select',mass))
        if arm in ('mean_tail','no_tail'):stack.enter_context(patch.object(packed,'prepare',readout))
        yield
    rt.reset()
