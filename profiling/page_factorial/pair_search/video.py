import sys,itertools
from pathlib import Path
import torch
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parents[1]/'module_ablation'))
import run as experiment
import interventions,policy
from local_experiments.review_v1.ops import haar

def install(rt,case):
    parts=[(0,*a) for a in itertools.combinations(range(1,8),3)]
    parts=[a for a in parts if len(set(a)&set(range(4)))!=2]
    dev=rt.offsets.device
    order=torch.tensor([(*a,*(j for j in range(8) if j not in a)) for a in parts],device=dev)
    signs=torch.full((17,8),-1.,device=dev).scatter_(1,order[:,:4],1.)
    offsets=torch.arange(36,device=dev)[:,None]*128
    indices=torch.arange(16,device=dev)
    def pack(inputs):
        output=[]
        for model,k,v in inputs:
            kg,vg=[x[0].transpose(0,1).contiguous().view(12,72,64,128) for x in (k,v)]
            probes=model.bank[:,::4].float()
            key,val=[x.reshape(12,36,8,16,128).float() for x in (kg,vg)]
            logits=torch.einsum('hrd,hngtd->hnrgt',probes,key)/128**0.5
            off=logits.amax((-2,-1),keepdim=True)
            w=(logits-off).exp()
            mass=w.sum(-1)
            feat=mass.transpose(2,3)
            if case=='residual':
                ss=rt.summary_graph(model,kg,vg)
                ex=torch.einsum('hnrgt,hngtd->hnrgd',w,val)
                ctx=ex.sum(3)/mass.sum(3)[...,None]
                rep=ss.keys.float().reshape(12,36,8,128)
                ap=16*(torch.einsum('hrd,hngd->hnrg',probes,rep)/128**0.5-off[...,0]).exp()
                vrep=(ss.mean[:,:,None].float()+torch.einsum('ar,hpak,hdk->hprd',haar(k),ss.detail.float(),model.basis.bfloat16().float())).reshape(12,36,8,128)
                residual=ex-ap[...,None]*vrep[:,:,None]-(mass-ap)[...,None]*ctx[:,:,:,None]
                feat=residual.transpose(2,3).flatten(3)
            chosen=(signs@feat).square().sum(-1).argmax(-1)
            ids=((offsets+16*order[chosen])[...,None]+indices).reshape(12,4608)
            def take(t):return t.view(12,4608,128).gather(1,ids[...,None].expand(-1,-1,128)).view_as(t)
            output.append((take(kg),take(vg),ids))
        return output
    rt.batched_group=pack

experiment.attach=lambda rt,e,index,case:policy.attach(rt,e,index,'uniform')
experiment.apply_selected=lambda rt,folder:rt.set_pset_schedule({})
experiment.outdir=folder
if sys.argv[1]!='natural':
    interventions.install=install
else:
    original=interventions.install
    interventions.install=lambda rt,case:original(rt,'ungrouped')
experiment.run('video',sys.argv[1])
