"""One active layer per closed-loop movie. Fixed deployed heads and noisy step."""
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
    rt=make_runtime(e,*load_weights(cfg)[:4],cfg);rt.sparse_clean=True
    gen=attach(rt,e,10);torch._dynamo.config.recompile_limit=1024
    vae=native_vae();metric=lpips.LPIPS(net='alex').cuda().eval()
    for p in ('city_walk','short_721'):
        folder=out/f'{p}_{seed}';folder.mkdir(exist_ok=True)
        emb=torch.load(clean/'embeddings/city_walk.pt' if p=='city_walk' else repo.parent/'.tools/streaming-sparse-vbench-smoke/embeddings/short_721.pt',weights_only=True).cuda()
        for active in (False,True):
            f=folder/f'local_{int(active)}.npy'
            if f.exists():continue
            rt.set_pset_schedule({f'{l}:0':[3,4,9] for l in range(1,30)} if active else {})
            sums=torch.zeros((30,2),device='cuda',dtype=torch.float64)
            def probe(l,s,q,k,v,y):
                target=e.dense(q,k,v)
                if s==0:
                    rows=slice((l*13+e.current['chunk']*11)%64,None,64)
                    t=target[:,rows,[3,4,9]].float()
                    sums[l,0]+=(y[:,rows,[3,4,9]].float()-t).square().sum()
                    sums[l,1]+=t.square().sum()
                return target
            rt.sparse_output_probe=probe;rt.reset();gen(emb,seed,41)
            np.save(f,sums.cpu().numpy())
        rt.sparse_output_probe=None
        ref=np.load(clean/'module_sensitivity'/f'ref_{p}_{seed}_30s.npy',mmap_mode='r')
        rz=torch.load(clean/f'sensitivity_ref_{p}_{seed}_30s.pt',weights_only=True).cuda()
        for l in range(30):
            f=folder/f'{l}.json'
            if f.exists():continue
            rt.set_pset_schedule({f'{l}:0':[3,4,9]} if l else {})
            rt.reset();z=gen(emb,seed,41)
            pixels=np.concatenate(decode(vae,z,480))
            assert len(pixels)==len(ref)==480 and z.isfinite().all()
            scores=[]
            for i in range(0,480,4):
                def batch(a):
                    t=torch.from_numpy(a[i:i+4].copy()).cuda().permute(0,3,1,2).float()/255
                    return F.interpolate(t,(256,384),mode='bilinear',align_corners=False)*2-1
                scores.extend(metric(batch(pixels),batch(ref)).flatten().cpu().tolist())
            f.write_text(json.dumps(dict(lpips=float(np.mean(scores)),latent_mse=float((z.float()-rz.float()).square().mean()))))
            print(p,seed,l,flush=True)
run(int(sys.argv[1]))
