import sys,json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
import lpips
out=Path(__file__).resolve().parent
repo=out.parents[2]
clean=repo/'profiling/clean_forward'
sys.path[:0]=[str(out.parent),str(clean),str(repo/'reproduction/vbench_current')]
import policy
from interventions import install
from local_experiments.broad_common import Engine
from local_experiments.video_runtime_v1.accepted_tiers import config
from local_experiments.video_runtime_v1.deployment import configure,make_runtime,load_weights
from local_experiments.stream_eval_common import decode,native_vae

def scope(ls,hs,ss):
    return {f'{l}:{s}':list(hs) for l in ls for s in ss}
L,H,S=list(range(1,30)),list(range(12)),list(range(4))
presets={'off':{},'old':scope([3,4,5,8,14,17,27],[3,4,9],[0]),'17h11':scope([17],[11],S)}
def mean_lp(rows):return np.mean([r['lpips'] for r in rows])
@torch.no_grad()
def run(budget,phase):
    cfg=config('intersection_fast',local_assets=repo);configure(cfg)
    torch.set_num_threads(3);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    e=Engine()
    for b in e.wrapper.model.blocks:b.self_attn.sink_size=1
    rt=make_runtime(e,*load_weights(cfg)[:4],cfg);rt.sparse_clean=True
    if budget in ['total','split','both']:
        src=Path(policy.__file__).read_text().replace("Path(__file__).resolve().parents[1]/'page_factorial/calibration'/case[6:]/'table.npy'","out/(case[6:]+'.npy')")
        ctx={**vars(policy),'out':out};exec(compile(src,policy.__file__,'exec'),ctx)
        gen=ctx['attach'](rt,e,10,'refit_'+budget)
    else:gen=policy.attach(rt,e,10,budget)
    install(rt,'ungrouped')
    vae=native_vae();metric=lpips.LPIPS(net='alex').cuda().eval()
    def evaluate(name,sch,seed,long):
        label=f'{budget}_{name}_{seed}_{30 if long else 5}'
        path=out/(label+'.json')
        if path.exists():return json.loads(path.read_text())
        rt.set_pset_schedule(sch)
        rows=[]
        for p in ['city_walk','short_721']:
            emb=torch.load(clean/'embeddings/city_walk.pt' if p=='city_walk' else repo.parent/'.tools/streaming-sparse-vbench-smoke/embeddings/short_721.pt',weights_only=True).cuda()
            suffix='_30s' if long else ''
            ref=np.load(clean/'module_sensitivity'/f'ref_{p}_{seed}{suffix}.npy',mmap_mode='r')
            rz=torch.load(clean/f'sensitivity_ref_{p}_{seed}{suffix}.pt',weights_only=True).cuda()
            rt.reset();z=gen(emb,seed,41 if long else 7)
            pixels=np.concatenate(decode(vae,z,len(ref))); scores=[]
            for i in range(0,len(ref),4):
                def batch(a):
                    t=torch.from_numpy(a[i:i+4].copy()).cuda().permute(0,3,1,2).float()/255
                    return F.interpolate(t,(256,384),mode='bilinear',align_corners=False)*2-1
                scores.extend(metric(batch(pixels),batch(ref)).flatten().cpu().tolist())
            rows.append(dict(prompt=p,lpips=float(np.mean(scores)),latent_mse=float((z.float()-rz.float()).square().mean())))
        path.write_text(json.dumps(rows));return rows
    if phase=='budget':
        for seed in [721,722]:evaluate('off',{},seed,False)
        return
    def score(n,sc):return mean_lp(evaluate(n,sc,721,False))
    ranks={}
    for axis,items in [('head',H),('step',S),('layer',L)]:
        ranks[axis]=sorted(items,key=lambda i:score(f'{axis}{i}',scope([i] if axis=='layer' else L,[i] if axis=='head' else H,[i] if axis=='step' else S)))
    best_h=ranks['head'][0]
    combos=sorted(L,key=lambda l:score(f'h{best_h}l{l}',scope([l],[best_h],S)))
    l=combos[0]
    pool={**presets,'top_quarter':scope(ranks['layer'][:7],ranks['head'][:3],ranks['step'][:1]),'head_all':scope(L,[best_h],S),'head_layer':scope([l],[best_h],S)}
    for st in S:pool[f'conditional_step{st}']=scope([l],[best_h],[st])
    chosen=min(pool,key=lambda n:score(n,pool[n]))
    (out/'scope_selection.json').write_text(json.dumps(dict(budget=budget,rankings=ranks,conditional_layers=combos,candidate=chosen,schedule=pool[chosen]),indent=2))
    for n in dict.fromkeys(['off','old',chosen]):
        for long in [False,True]:evaluate(n,pool[n],722,long)
if __name__=='__main__':run(*sys.argv[1:])
