import sys
from pathlib import Path
repo=Path('/home/iflab/models/streaming_sparse')
out=Path('/home/iflab/models/vbench_seed_a_20261129/sink113')
emb_file=Path('/home/iflab/models/vbench_seed_a_20261129/embeddings/long_113.pt')
sys.path[:0]=[str(repo/'reproduction/vbench_current'),str(repo/'profiling/unified')]
from local_experiments.stream_eval_common import decode,native_vae,save_video
import json,sys,time
from pathlib import Path
from types import SimpleNamespace
import torch

sys.path.insert(0,str(repo/'reproduction/vbench_current'))
from phase import set_phase
from queue_policy import attach
from local_experiments.broad_common import Engine
from local_experiments.rollout_suite import generate_chunk
from local_experiments.video_runtime_v1.accepted_tiers import config
from local_experiments.video_runtime_v1.deployment import configure,make_runtime,load_weights
from local_experiments.video_runtime_v1.backbone_ops import install
@torch.no_grad()
def main(method):
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    native=method in ('dense','lightforcing','pisa','svgear','solattn')
    cfg=config('base' if native else method,local_assets=repo)
    if native:cfg.mode='dense_native'
    configure(cfg)
    engine=Engine()
    if native:
        install(engine,cfg)
        rt=SimpleNamespace(engine=engine,stores={},reset=engine.reset)
    else:
        rt=make_runtime(engine,*load_weights(cfg)[:4],cfg)
    if method=='step':
        from anchor_policy import install as install_anchor
        install_anchor(rt,'frame_fixed15')
    for b in engine.wrapper.model.blocks:b.self_attn.sink_size=1
    emb=torch.load(emb_file,weights_only=True).cuda()
    def gen(embedding,seed,chunks):
        parts=[]
        for c in range(chunks):
            if c==6:canonical=torch.cat([x['k'][:,:1536] for x in engine.cache])
            if c>=6:set_phase(rt,canonical,3*c-15)
            parts.append(generate_chunk(engine,embedding,seed,c))
        return torch.cat(parts,1)
    if method.startswith('intersection'):gen=attach(rt,engine,10)
    rt.reset()
    z=gen(emb,701,41)
    save_video(out/(method+'.mp4'),decode(native_vae(),z,480))
main(sys.argv[1])
