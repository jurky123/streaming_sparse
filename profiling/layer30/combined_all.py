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
    rt=make_runtime(e,*load_weights(cfg)[:4],cfg);rt.sparse_clean=True
    gen=attach(rt,e,10);torch._dynamo.config.recompile_limit=1024
    vae=native_vae();metric=lpips.LPIPS(net='alex').cuda().eval()
    import subprocess
    folder=out/'combined_all_heads_steps'
    folder.mkdir(exist_ok=True)
    emb=torch.load(clean/'embeddings/city_walk.pt',weights_only=True).cuda()
    ref=np.load(clean/'module_sensitivity/ref_city_walk_721_30s.npy',mmap_mode='r')
    rz=torch.load(clean/'sensitivity_ref_city_walk_721_30s.pt',weights_only=True).cuda()
    def save(name,pixels):
        n,h,w,c=pixels.shape
        assert n==480 and c==3 and pixels.dtype==np.uint8
        with subprocess.Popen(['ffmpeg','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','16','-i','-','-c:v','libx264','-threads','4','-crf','17','-pix_fmt','yuv420p',str(folder/f'{name}.mp4')],stdin=subprocess.PIPE) as proc:
            for frame in pixels: proc.stdin.write(frame.tobytes())
            proc.stdin.close()
            assert proc.wait()==0
    layers=[1,5,26]
    schedule={f'{l}:{step}':list(range(12)) for l in layers for step in range(4)}
    results={}
    for name in ['expanded']:
        rt.set_pset_schedule(schedule)
        assert all(rt.correction_scope(l,step)==(True,None) for l in layers for step in range(4))
        rt.reset()
        z=gen(emb,seed,41)
        pixels=np.concatenate(decode(vae,z,480))
        save(name,pixels)
        scores=[]
        for i in range(0,480,4):
            def batch(a):
                t=torch.from_numpy(a[i:i+4].copy()).cuda().permute(0,3,1,2).float()/255
                return F.interpolate(t,(256,384),mode='bilinear',align_corners=False)*2-1
            scores.extend(metric(batch(pixels),batch(ref)).flatten().cpu().tolist())
        results[name]=dict(lpips=float(np.mean(scores)),latent_mse=float((z.float()-rz.float()).square().mean()))
        (folder/'metrics.json').write_text(json.dumps(results,indent=2))
    for name,scope in [('off',{}),('expanded',schedule)]:
        sums=torch.zeros((30,4,2),device='cuda',dtype=torch.float64)
        def probe(l,step,q,k,v,y):
            target=e.dense(q,k,v)
            if l in layers and 0<=step<4:
                rows=slice((l*13+e.current['chunk']*11)%64,None,64)
                t=target[:,rows].float()
                sums[l,step,0]+=(y[:,rows].float()-t).square().sum()
                sums[l,step,1]+=t.square().sum()
            return target
        rt.set_pset_schedule(scope)
        rt.sparse_output_probe=probe
        rt.reset()
        gen(emb,seed,41)
        np.save(folder/f'local_{name}.npy',sums.cpu().numpy())
run(721)
