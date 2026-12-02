"""Evaluate one fixed adjacent historical pair per layer on later query chunks."""
import itertools,json,sys
from pathlib import Path
import torch
folder=Path(__file__).resolve().parent
sys.path.insert(0,str(folder.parent))
from local_experiments.review_v1.ops import haar
from teacher import terms,Summary,Engine,config,configure,make_runtime,load_weights,repo
sys.path.insert(0,str(repo/'profiling/module_ablation'))
import policy,interventions
fields=('keys','mean','detail','stats')
parts=[(0,*a) for a in itertools.combinations(range(1,8),3)]
@torch.no_grad()
def run(prompt,seed):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    cfg=config('intersection_fast',local_assets=repo);configure(cfg)
    e=Engine()
    for b in e.wrapper.model.blocks:b.self_attn.sink_size=1
    rt=make_runtime(e,*load_weights(cfg)[:4],cfg);rt.sparse_clean=True
    gen=policy.attach(rt,e,10,'uniform')
    interventions.install(rt,'ungrouped');rt.set_pset_schedule({})
    results=[]
    choices={}
    def probe(l,s,q,k,v,y):
        dense=e.dense(q,k,v);c=e.current['chunk']
        if c not in (2,3,4) or l not in (3,8) or s not in (0,2,4):return dense
        model=rt.model[l];bg=rt.batch_graph
        hp=72*c;own=torch.arange(hp,hp+72,device=q.device).expand(12,-1)
        probes=bg.select_probes(q[0].transpose(0,1).reshape(12,72,64,128),rt.offsets)
        p=72+2*((seed+7*l)%36)
        kg,vg=[t[0].transpose(0,1).reshape(12,-1,64,128).clone() for t in (k,v)]
        summary=Summary(*(getattr(rt.slabs[l].slice(0,hp+72),f).clone() for f in fields))
        def candidates(t):
            ids=[i for a in parts for i in (*a,*(j for j in range(8) if j not in a))]
            z=t[:,p:p+2].reshape(12,8,16,128)[:,ids].reshape(12,70,64,128)
            return torch.cat([z,z[:,:2]],1).contiguous()
        ks,vs=candidates(kg),candidates(vg)
        ss=rt.summary_graph(model,ks,vs)
        if c==2 and s==0:
            for h in (3,8):
                probes8=model.bank[h,::4].float()
                key=kg[h,p:p+2].reshape(8,16,128).float()
                val=vg[h,p:p+2].reshape_as(key).float()
                logits=torch.einsum('rd,gtd->rgt',probes8,key)/128**0.5
                offset=logits.amax((1,2),keepdim=True)
                w=(logits-offset).exp()
                ctx=torch.einsum('rgt,gtd->rd',w,val)/w.sum((1,2))[:,None]
                rep=ss.keys[h,:2].reshape(8,128).float()
                approx=16*(probes8@rep.T/128**0.5-offset[:,:,0]).exp()
                vrep=(ss.mean[h,:2,None].float()+torch.einsum('ar,pak,dk->prd',haar(q).float(),ss.detail[h,:2].float(),model.basis[h].bfloat16().float())).reshape(8,128)
                residual=torch.einsum('rgt,gtd->rgd',w,val)-approx[:,:,None]*vrep
                residual-=(w.sum(2)-approx)[:,:,None]*ctx[:,None,:]
                valid=[i for i,a in enumerate(parts) if len(set(a)&set(range(4)))!=2]
                for name,feat in [('response',w.sum(2).T),('residual',residual.transpose(0,1).reshape(8,-1))]:
                    # Balanced two-cluster within-group SSE is minimized by maximizing centroid separation.
                    scores=[(2*feat[list(parts[i])].sum(0)-feat.sum(0)).square().sum() for i in valid]
                    choices[f'{l}_{h}_{name}']=valid[int(torch.stack(scores).argmax())]
        entry=bg.get(probes,summary,{},model.theta,model.basis,own,False)
        for j in range(35):
            kg[:,p:p+2]=ks[:,2*j:2*j+2];vg[:,p:p+2]=vs[:,2*j:2*j+2]
            for f in fields:getattr(summary,f)[:,p:p+2]=getattr(ss,f)[:,2*j:2*j+2]
            bg.stage(entry,summary,{},model.theta,model.basis)
            _,mask,_,_=bg.replay(entry,probes,own)
            for h in (3,8):
                sh=Summary(*(getattr(summary,f)[h].float() for f in fields))
                for tile in ((seed+l+c)%72,(seed+l+c+37)%72):
                    sl=slice(64*tile,64*(tile+1))
                    ex,ap=terms(q[0,sl,h].float(),kg[h].float(),vg[h].float(),sh,model.basis[h].bfloat16().float())
                    m=mask[h,tile];delta=ex-ap
                    total=ap.sum(1)+delta[:,m].sum(1)
                    def normalize(t):return t[:,:-1]/t[:,-1:]
                    target=normalize(ex.sum(1))
                    def error(t):return float((normalize(t)-target).square().sum())
                    risk=error(total);oracle=risk
                    if m[p]!=m[p+1]:
                        sign=1 if m[p] else -1
                        oracle=min(risk,error(total+sign*(delta[:,p+1]-delta[:,p])))
                    replay=float((normalize(total)-y[0,sl,h].float()).square().sum()) if j==0 else None
                    results.append([l,h,c,s,tile,j,risk,oracle,float(target.square().sum()),replay,int(m[p:p+2].sum())])
        return dense
    rt.sparse_output_probe=probe
    path=repo/'profiling/clean_forward/embeddings/city_walk.pt' if prompt=='city_walk' else repo.parent/'.tools/streaming-sparse-vbench-smoke/embeddings/short_721.pt'
    gen(torch.load(path,weights_only=True).cuda(),seed,5)
    (folder/f'signatures-{prompt}-{seed}.json').write_text(json.dumps(choices))
    (folder/f'{prompt}_{seed}.json').write_text(json.dumps(results))
run(sys.argv[1],int(sys.argv[2]))
