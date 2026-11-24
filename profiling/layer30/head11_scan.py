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
    folder=out/'head11_layers'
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
    layers=list(range(1,30))
    heads=list(range(12))
    steps=list(range(4))
    def schedule(ls,hs,ss):
        return {f'{l}:{step}':hs for l in ls for step in ss}
    cases=[]
    for axis,items in [('layer',layers),('head',heads),('step',steps)]:
        for i in items:
            cases.append((f'{axis}_{i}',schedule([i] if axis=='layer' else layers,
                         [i] if axis=='head' else heads,[i] if axis=='step' else steps)))
    if sys.argv[1]=='local':
        for name,scope in [('off',{}),('full',schedule(layers,heads,steps))]:
            sums=torch.zeros((30,4,12,2),device='cuda',dtype=torch.float64)
            def probe(l,step,q,k,v,y):
                target=e.dense(q,k,v)
                if l in layers and step in steps:
                    rows=slice((l*13+e.current['chunk']*11)%64,None,64)
                    t=target[:,rows].float()
                    sums[l,step,:,0]+=(y[:,rows].float()-t).square().sum((0,1,3))
                    sums[l,step,:,1]+=t.square().sum((0,1,3))
                return target
            rt.set_pset_schedule(scope)
            rt.sparse_output_probe=probe
            rt.reset()
            gen(emb,seed,41)
            np.save(folder/f'local_{name}.npy',sums.cpu().numpy())
        return
    if sys.argv[1]=='select':
        selected={}
        for axis,n in [('layer',7),('head',3),('step',1)]:
            ranks=sorted((json.loads((folder/f'{name}.json').read_text())['lpips'],int(name.split('_')[1]))
                         for name,_ in cases if name.startswith(axis+'_'))
            selected[axis]=[i for _,i in ranks[:n]]
        (folder/'selected.json').write_text(json.dumps(selected))
        cases=[('intersection',schedule(selected['layer'],selected['head'],selected['step']))]
    else:
        cases=[(f'layer_{l}',schedule([l],[11],steps)) for l in layers][int(sys.argv[1])::2]
    for name,scope in cases:
        result=folder/f'{name}.json'
        if result.exists():continue
        rt.set_pset_schedule(scope)
        rt.reset()
        z=gen(emb,seed,41)
        pixels=np.concatenate(decode(vae,z,480))
        if name=='intersection':save(name,pixels)
        scores=[]
        for i in range(0,480,4):
            def batch(a):
                t=torch.from_numpy(a[i:i+4].copy()).cuda().permute(0,3,1,2).float()/255
                return F.interpolate(t,(256,384),mode='bilinear',align_corners=False)*2-1
            scores.extend(metric(batch(pixels),batch(ref)).flatten().cpu().tolist())
        result.write_text(json.dumps(dict(lpips=float(np.mean(scores)),latent_mse=float((z.float()-rz.float()).square().mean()))))
        print(name,result.read_text(),flush=True)
run(721)
