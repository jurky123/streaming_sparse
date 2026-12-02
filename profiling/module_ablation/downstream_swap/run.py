"""Single Q64/head swap, exact sparse execution through step and chunk end."""
import json,sys
from pathlib import Path
import torch
out=Path(__file__).resolve().parent
repo=out.parents[2]
sys.path[:0]=[str(out.parent),str(repo/'profiling/clean_forward'),str(repo/'reproduction/vbench_current')]
import policy,interventions
from quota_mask import quota_mask
from quota_pool import pool
from local_experiments.broad_common import Engine,noise
from local_experiments.video_runtime_v1.accepted_tiers import config
from local_experiments.video_runtime_v1.deployment import configure,load_weights,make_runtime

@torch.no_grad()
def run(prompt,seed):
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
    cfg=config('intersection_fast',local_assets=repo);configure(cfg)
    e=Engine()
    for b in e.wrapper.model.blocks:b.self_attn.sink_size=1
    rt=make_runtime(e,*load_weights(cfg)[:4],cfg);rt.sparse_clean=True
    gen=policy.attach(rt,e,10,'uniform')
    interventions.install(rt,'ungrouped')
    positions=[(7,8),(17,11)]
    rt.set_pset_schedule({f'{l}:{s}':[h] for l,h in positions for s in (0,2)})
    emb=torch.load(repo/'profiling/clean_forward/embeddings/city_walk.pt' if prompt=='city_walk' else repo.parent/'.tools/streaming-sparse-vbench-smoke/embeddings/short_721.pt',weights_only=True).cuda()
    bg=rt.batch_graph;replay=bg.replay
    event=None;action=None;collect=False;mode='sparse'
    def route(entry,q,own):
        ids,mask,risk,stats=replay(entry,q,own)
        if not entry['full_pset']:return ids,mask,risk,stats
        m=quota_mask(risk,own,bg.current_slots,bg.n)
        if event and (e.current['chunk'],e.current['layer'],e.current['step'])==event[:3]:
            h,t=event[3:]
            if collect:
                minus=(m[h,t]&~mask[h,t]).nonzero().flatten()
                plus=(~m[h,t]&mask[h,t]).nonzero().flatten()
                reader=(int(minus[0]),int(plus[0])) if len(minus) else None
                r,a,legal=pool(risk[h:h+1,t:t+1],m[h:h+1,t:t+1],own[h:h+1,t:t+1])
                pairs=[(int(r.flatten()[i]),int(a.flatten()[j])) for i,j in legal[0,0].nonzero().tolist()]
                # Equal spacing in Risk-ordered legal pool, plus Reader's action.
                candidates[:]=list(dict.fromkeys([None,reader]+[pairs[i] for i in torch.linspace(0,len(pairs)-1,12).round().long().tolist()]))
                metadata.update(reader=reader,legal=len(pairs))
            if action is not None:
                r,a=action
                assert m[h,t,r] and not m[h,t,a]
                m[h,t,r]=False;m[h,t,a]=True
        ids=risk.masked_fill(~m,-torch.inf).scatter(-1,own[...,None],torch.inf).topk(ids.shape[-1],dim=-1).indices.int()
        return ids,m,risk,stats
    bg.replay=route
    def probe(l,s,q,k,v,y):
        if mode=='dense':return e.dense(q,k,v)
        if event and (e.current['chunk'],l,s)==event[:3]:
            h,t=event[3:];sl=slice(64*t,64*t+64)
            yy=y[:,sl].float()
            if collect:target[:]=[e.dense(q[:,sl].contiguous(),k,v).float()]
            err=yy-target[0]
            proj=err.flatten(2)@e.wrapper.model.blocks[l].self_attn.o.weight.float().T
            measured[:]=[float(err[:,:,h].square().mean()),float(proj.square().mean())]
        return y
    rt.sparse_output_probe=probe
    def advance(z,c,s):
        return e.wrapper.scheduler.add_noise(z.flatten(0,1),noise(seed,c,s).flatten(0,1),torch.full((3,),e.steps[s],device='cuda',dtype=torch.float32)).unflatten(0,(1,3))
    def remainder(z,c,s):
        for next_s in range(s+1,4):z=e.forward(advance(z,c,next_s),emb,c,next_s)
        return z
    def mse(a,b):return float((a.double()-b.double()).square().mean())
    # Dense trajectory, same natural layout and full first-frame sink; no eviction before c=4.
    refs={};forward=e.forward
    def capture(x,emb,c,s):
        z=forward(x,emb,c,s)
        if c in (2,4) and s<4:refs[c,s]=z.clone()
        return z
    e.forward=capture;mode='dense';rt.reset();gen(emb,seed,5)
    e.forward=forward;mode='sparse'
    if len(sys.argv)>3 and sys.argv[3]=='video':
        import numpy as np
        import lpips
        from local_experiments.stream_eval_common import decode,native_vae
        import torch.nn.functional as F
        clean=repo/'profiling/clean_forward'
        ref=np.load(clean/'module_sensitivity'/f'ref_{prompt}_{seed}.npy',mmap_mode='r')
        rz=torch.load(clean/f'sensitivity_ref_{prompt}_{seed}.pt',weights_only=True).cuda()
        metric=lpips.LPIPS(net='alex').cuda().eval()
        vae=native_vae()
        def intervention(x,emb,c,s):
            nonlocal event,action,collect
            if c not in (2,4) or s not in (0,2) or method=='off':return forward(x,emb,c,s)
            l,h=positions[0 if s==0 else 1]
            event=(c,l,s,h,(seed+c*7+l*3+s*13)%72)
            action=None;collect=True
            z=forward(x,emb,c,s).clone()
            collect=False
            choices=[(None,z,measured[1],mse(z,refs[c,s]))]
            opts=([metadata['reader']] if metadata['reader'] else []) if method=='reader' else candidates[1:]
            for action in opts:
                z=forward(x,emb,c,s).clone()
                choices.append((action,z,measured[1],mse(z,refs[c,s])))
            if method=='reader':chosen=choices[-1]
            else:chosen=min(choices,key=lambda item:item[2 if method=='projected' else 3])
            action=chosen[0]
            z=forward(x,emb,c,s).clone()
            assert torch.equal(z,chosen[1])
            event=None;action=None
            return z
        candidates=[];metadata={};target=[];measured=[]
        e.forward=intervention;output={}
        for method in ('off','reader','projected','step'):
            rt.reset();z=gen(emb,seed,7)
            pixels=np.concatenate(decode(vae,z,80))
            scores=[]
            for i in range(0,80,4):
                def tensor(a):
                    v=torch.tensor(a[i:i+4].copy(),device='cuda').permute(0,3,1,2).float()/255
                    return F.interpolate(v,(256,384),mode='bilinear',align_corners=False)*2-1
                scores.extend(metric(tensor(pixels),tensor(ref)).flatten().tolist())
            output[method]=dict(lpips=float(np.mean(scores)),mse=mse(z,rz))
            (out/f'video-{prompt}-{seed}.json').write_text(json.dumps(output))
        return
    records=[]
    for c in (2,4):
        rt.reset();gen(emb,seed,c)
        x=noise(seed,c,0)
        for s in range(3):
            if s in (0,2):
                mode='dense';teacher=e.forward(x,emb,c,s).clone()
                mode='sparse'
                for l,h in positions:
                    t=(seed+c*7+l*3+s*13)%72
                    event=(c,l,s,h,t);action=None;collect=True
                    candidates=[];metadata={};target=[];measured=[]
                    baseline=e.forward(x,emb,c,s).clone()
                    collect=False
                    rows=[]
                    for action in candidates:
                        z=e.forward(x,emb,c,s).clone()
                        local,projected=measured
                        if action is None:assert torch.equal(z,baseline)
                        end=remainder(z,c,s)
                        rows.append(dict(action=action,local=local,projected=projected,step=mse(z,refs[c,s]),same_step=mse(z,teacher),chunk=mse(end,refs[c,3])))
                    records.append(dict(event=event,**metadata,rows=rows))
                    (out/f'{prompt}_{seed}.json').write_text(json.dumps(records))
                    print(event,len(rows),flush=True)
                    event=None;action=None
            if s<2:x=advance(e.forward(x,emb,c,s),c,s+1)
run(sys.argv[1],int(sys.argv[2]))
