"""Joint correction on three layers, all heads and all noisy steps."""
import json,sys
from pathlib import Path
import numpy as np
import torch
out=Path(__file__).resolve().parent
clean=out.parent/'clean_forward'
repo=out.parents[1]
sys.path[:0]=[str(clean),str(repo/'reproduction/vbench_current')]
from clean_policy import attach
from local_experiments.broad_common import Engine
from local_experiments.video_runtime_v1.accepted_tiers import config
from local_experiments.video_runtime_v1.deployment import configure,make_runtime,load_weights
from local_experiments.stream_eval_common import decode,native_vae
import torch.nn.functional as F
import lpips

@torch.no_grad()
def run(seed):
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    cfg=config('intersection_fast',local_assets=repo);configure(cfg)
    e=Engine()
    for b in e.wrapper.model.blocks:b.self_attn.sink_size=1
    from local_experiments.video_runtime_v1.backbone_ops import install
    from local_experiments.rollout_suite import generate_chunk
    from types import SimpleNamespace
    from phase import set_phase
    import time
    folder=out/'head11_holdout'
    scenes=['bird_flight','snow_ski','kitchen_cook']
    if sys.argv[2]=='reference':
        install(e,cfg)
        proxy=SimpleNamespace(engine=e,stores={})
        for scene in scenes:
            emb=torch.load(clean/'embeddings'/f'{scene}.pt',weights_only=True).cuda()
            e.reset()
            chunks=[]
            for c in range(41):
                if c==6:canonical=torch.cat([x['k'][:,:1536] for x in e.cache])
                if c>=6:set_phase(proxy,canonical,3*c-15)
                chunks.append(generate_chunk(e,emb,seed,c))
            torch.save(torch.cat(chunks,1).cpu(),folder/f'{scene}_{seed}.pt')
        return
    rt=make_runtime(e,*load_weights(cfg)[:4],cfg);rt.sparse_clean=True
    gen=attach(rt,e,10);torch._dynamo.config.recompile_limit=1024
    vae=native_vae();metric=lpips.LPIPS(net='alex').cuda().eval()
    if sys.argv[2]=='local':
        for scene in scenes:
            emb=torch.load(clean/'embeddings'/f'{scene}.pt',weights_only=True).cuda()
            for name,layers in [('off',[]),('all',range(1,30))]:
                sums=torch.zeros((30,2),device='cuda',dtype=torch.float64)
                def probe(l,step,q,k,v,y):
                    target=e.dense(q,k,v)
                    if 0<=step<4 and l>0:
                        rows=slice((l*13+e.current['chunk']*11)%64,None,64)
                        t=target[:,rows,11].float()
                        sums[l,0]+=(y[:,rows,11].float()-t).square().sum()
                        sums[l,1]+=t.square().sum()
                    return target
                rt.set_pset_schedule({f'{l}:{step}':[11] for l in layers for step in range(4)})
                rt.sparse_output_probe=probe
                rt.reset()
                gen(emb,seed,41)
                np.save(folder/f'{scene}_{seed}_{name}.npy',sums.cpu().numpy())
        return
    cases=[('off',[]),('all',list(range(1,30)))]+[(f'layer_{l}',[l]) for l in range(1,30)]
    for scene in scenes:
        emb=torch.load(clean/'embeddings'/f'{scene}.pt',weights_only=True).cuda()
        rz=torch.load(folder/f'{scene}_{seed}.pt',weights_only=True).cuda()
        ref=np.concatenate(decode(vae,rz,480))
        for name,layers in cases:
            path=folder/f'{scene}_{seed}_{name}.json'
            if path.exists():continue
            rt.set_pset_schedule({f'{l}:{step}':[11] for l in layers for step in range(4)})
            rt.reset()
            if scene==scenes[0] and name in ('off','all','layer_1'):
                gen(emb,seed,41)
                rt.reset()
            torch.cuda.synchronize()
            start=time.perf_counter()
            z=gen(emb,seed,41)
            torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            pixels=np.concatenate(decode(vae,z,480))
            scores=[]
            for i in range(0,480,4):
                def batch(a):
                    t=torch.from_numpy(a[i:i+4].copy()).cuda().permute(0,3,1,2).float()/255
                    return F.interpolate(t,(256,384),mode='bilinear',align_corners=False)*2-1
                scores.extend(metric(batch(pixels),batch(ref)).flatten().cpu().tolist())
            path.write_text(json.dumps(dict(lpips=float(np.mean(scores)),latent_mse=float((z.float()-rz.float()).square().mean()),seconds=seconds)))
            print(path.name,flush=True)
run(int(sys.argv[1]))
