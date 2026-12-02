"""Fit a deployable step-wise swap policy using full-step latent replay."""
import json,sys,time
from pathlib import Path
import numpy as np
import torch
out=Path(__file__).resolve().parent
repo=out.parents[2]
sys.path[:0]=[str(out.parent),str(repo/'reproduction/vbench_current')]
import policy,interventions
from quota_mask import quota_mask
from local_experiments.broad_common import Engine
from local_experiments.video_runtime_v1.accepted_tiers import config
from local_experiments.video_runtime_v1.deployment import configure,make_runtime,load_weights
from local_experiments.stream_eval_common import decode,native_vae

@torch.no_grad()
def main(phase,p,seed,scope='layer7'):
    dest=out/scope if scope=='all_layers' else out
    dest.mkdir(exist_ok=True)
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False
    cfg=config('intersection_fast',local_assets=repo);configure(cfg)
    e=Engine()
    for b in e.wrapper.model.blocks:b.self_attn.sink_size=1
    rt=make_runtime(e,*load_weights(cfg)[:4],cfg);rt.sparse_clean=True
    gen=policy.attach(rt,e,10,'uniform');interventions.install(rt,'ungrouped')
    layers=range(1,30) if scope=='all_layers' else [7]
    full={f'{l}:{s}':list(range(12)) for l in layers for s in range(4)}
    rt.set_pset_schedule(full)
    embpath=repo/'profiling/clean_forward/embeddings'/f'{p}.pt' if p!='short_721' else repo.parent/'.tools/streaming-sparse-vbench-smoke/embeddings/short_721.pt'
    emb=torch.load(embpath,weights_only=True).cuda()
    bg=rt.batch_graph;original=bg.replay
    rules=('off','reader','hist','current','reader_hist','reader_current')
    schedule=['reader']*4
    from pair import Swap
    swap=Swap()
    if phase in ('pairtest','sensitivity'):
        params=json.loads((out/'weights.json').read_text())
        swap.model=[[torch.tensor(x,device='cuda',dtype=torch.float32) for x in params[str(s)]] for s in range(4)]
    def route(entry,q,own):
        ids,mask,risk,stats=original(entry,q,own)
        if not entry['full_pset']:return ids,mask,risk,stats
        rule=schedule[e.current['step']]
        if rule=='reader':return ids,mask,risk,stats
        m=quota_mask(risk,own,bg.current_slots,bg.n)
        if rule=='pair':
            changed=swap.route(risk,m,mask,own,e.current['layer'],e.current['step'])
            heads=entry.get('active_heads')
            m=changed if heads is None else m.index_copy(0,heads,changed.index_select(0,heads))
        elif rule!='off':
            page=torch.arange(risk.size(-1),device=risk.device)
            hist=(page>=24)&(page<risk.size(-1)-72)
            region=hist if 'hist' in rule else page>=risk.size(-1)-72
            if rule.startswith('reader_'):m=torch.where(region,mask,m)
            else:
                removable=m & region & (page!=own[...,None])
                addable=~m & region
                valid=removable.any(-1,keepdim=True)&addable.any(-1,keepdim=True)
                r=risk.masked_fill(~removable,torch.inf).argmin(-1,keepdim=True)
                a=risk.masked_fill(~addable,-torch.inf).argmax(-1,keepdim=True)
                changed=m.scatter(-1,r,False).scatter(-1,a,True)
                m=torch.where(valid,changed,m)
        new_ids=risk.masked_fill(~m,-torch.inf).scatter(-1,own[...,None],torch.inf).topk(ids.size(-1),dim=-1).indices.int()
        return new_ids,m,risk,stats
    bg.replay=route
    if phase in ('sensitivity','scope_reader'):
        from sensitivity_scan import evaluate
        schedule=['reader' if phase=='scope_reader' else 'pair']*4
        evaluate(rt,e,gen,emb,p,seed,out,reader=phase=='scope_reader')
        return
    if phase in ('fit','pairfit'):
        count=9
        refs={};forward=e.forward
        def capture(x,emb,c,s):
            z=forward(x,emb,c,s)
            if c>=2 and s<4:refs[c,s]=z.clone()
            return z
        rt.sparse_output_probe=lambda l,s,q,k,v,y:e.dense(q,k,v)
        e.forward=capture;rt.reset();gen(emb,seed,count)
        rt.sparse_output_probe=None;rows=[]
        def collect(x,emb,c,s):
            if c<2 or s==4:return forward(x,emb,c,s)
            if phase=='pairfit':
                schedule[s]='pair'
                ref=refs[c,s].float()
                swap.target=None
                baseline=forward(x,emb,c,s).clone()
                loss0=float((baseline.double()-ref).square().mean())
                for l in sorted({7,1+(seed+11*c+7*s)%29}):
                    h=(seed+3*c+5*s+l)%12
                    tile=(seed+7*c+13*s+3*l)%72
                    swap.target=(l,h,tile)
                    for j in range(3):
                        swap.option=j
                        z=forward(x,emb,c,s)
                        feat,ok=swap.record
                        if ok[j]:
                            gain=(loss0-float((z.double()-ref).square().mean()))/max(loss0,1.e-12)
                            rows.append(dict(chunk=c,step=s,layer=l,head=h,tile=tile,proposal=j,x=feat[j],gain=gain))
                swap.target=None
                z=forward(x,emb,c,s)
                assert torch.equal(z,baseline)
                return z
            errors={}
            ref=refs[c,s].float()
            for rule in rules:
                schedule[s]=rule
                z=forward(x,emb,c,s)
                errors[rule]=float((z.float()-ref).square().mean())
                if rule=='off':base=z.clone()
            schedule[s]='off'
            z=forward(x,emb,c,s)
            assert torch.equal(z,base)
            rows.append(dict(chunk=c,step=s,errors=errors))
            return z
        if phase=='pairfit':schedule=['pair']*4
        e.forward=collect;rt.reset();gen(emb,seed,count)
        (dest/f'{phase}-{p}-{seed}.json').write_text(json.dumps(rows))
        return
    import lpips
    import torch.nn.functional as F
    vae=native_vae();metric=lpips.LPIPS(net='alex').cuda().eval()
    chosen=json.loads((dest/'selected.json').read_text())
    rows=[]
    for chunks,frames in [(7,80),(41,480)]:
        rt.sparse_output_probe=lambda l,s,q,k,v,y:e.dense(q,k,v)
        rt.set_pset_schedule({});rt.reset()
        cache=out/f'dense-{p}-{seed}-{frames}.pt'
        if cache.exists():rz=torch.load(cache,weights_only=True).cuda()
        else:
            rz=gen(emb,seed,chunks)
            torch.save(rz.cpu(),cache)
        ref=np.concatenate(decode(vae,rz,frames))
        rt.sparse_output_probe=None
        for name in (['pair'] if phase=='pairtest' else ['off','reader','latent']):
            schedule=chosen if name=='latent' else [name]*4
            rt.set_pset_schedule({k:v for k,v in full.items() if schedule[int(k[-1])]!='off'})
            if name=='pair':swap.counts=torch.zeros(3,device='cuda',dtype=torch.long);swap.total=0
            rt.reset();torch.cuda.synchronize();t=time.perf_counter()
            z=gen(emb,seed,chunks);torch.cuda.synchronize();elapsed=time.perf_counter()-t
            pix=np.concatenate(decode(vae,z,frames));scores=[]
            for i in range(0,frames,4):
                def img(im):
                    x=torch.from_numpy(im[i:i+4].copy()).cuda().permute(0,3,1,2).float()/255
                    return F.interpolate(x,(256,384),mode='bilinear',align_corners=False)*2-1
                scores.extend(metric(img(pix),img(ref)).flatten().tolist())
            rows.append(dict(method=name,frames=frames,lpips=np.mean(scores),mse=float((z.float()-rz.float()).square().mean()),seconds=elapsed))
            if name=='pair':rows[-1].update(execution=swap.counts.tolist(),opportunities=swap.total)
            (dest/f'{phase}-{p}-{seed}.json').write_text(json.dumps(rows))
            print(p,seed,rows[-1],flush=True)
main(sys.argv[1],sys.argv[2],int(sys.argv[3]),*sys.argv[4:])
