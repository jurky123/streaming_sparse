import importlib.util,sys
from pathlib import Path
import torch
dest=Path(__file__).resolve().parent
from quota_counts import counts
from anchor_policy import install
from phase import set_phase
from local_experiments.video_runtime_v1 import pipeline_graph as base
from local_experiments.rollout_suite import generate_chunk

def attach(rt,engine,index):
    install(rt,'frame_fixed15')
    spec=importlib.util.spec_from_file_location(base.__package__+'.quota_ablation',dest/'graph.py')
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    mod.CACHED_LOGMASS=base.CACHED_LOGMASS
    bg=rt.batch_graph
    import numpy as np
    policy=np.load(dest/'policies.npz')[f'{index}_window_step_layer_head']
    schedule=np.empty((*policy.shape,2),dtype=np.int64)
    for c in range(2,41): schedule[c-2]=np.asarray(counts(min(432,72*(c+1))))[policy[c-2]]
    totals=schedule.sum(-1)
    assert (totals==totals[...,0,None]).all()
    slots=torch.from_numpy(schedule[...,0].copy()).cuda()
    bg.current_slots=torch.zeros(12,device='cuda',dtype=torch.long)
    def get(*args,**kwargs):
        c,l,step=[engine.current[k] for k in ('chunk','layer','step')]
        if c<2:
            bg.n=(4,12)[c]
            bg.current_slots.fill_((4,7)[c])
        else:
            bg.n=int(totals[c-2,step,l-1,0])
            bg.current_slots.copy_(slots[c-2,step,l-1])
        return mod.BatchGraphs.get(bg,*args,**kwargs)
    bg.get=get
    bg.compute=torch.compile(mod.BatchGraphs.compute.__get__(bg,type(bg)),fullgraph=True,dynamic=False,options={'triton.cudagraphs':False})
    replay=bg.replay
    seen=set()
    def audit(e,q,own):
        ids,mask,risk,stats=replay(e,q,own)
        key=(mask.size(-1),bg.n,e['full_pset'])
        if key not in seen:
            current_count = mask[..., -72:].sum(-1)
            expected = bg.current_slots[:, None] + (24 if mask.size(-1) == 72 else 0)
            valid = mask[..., :24].all(-1) & (current_count == expected)
            if not valid.all():
                head, tile = (~valid).nonzero()[0].tolist()
                bad = risk[head, tile]
                raise AssertionError(dict(chunk=engine.current['chunk'], layer=engine.current['layer'],
                    step=engine.current['step'], pages=mask.size(-1), head=head, tile=tile,
                    full_pset=e['full_pset'], first=int(mask[head,tile,:24].sum()),
                    selected_current=int(current_count[head,tile]), expected_current=int(expected[head,0]),
                    selected_total=int(mask[head,tile].sum()), expected_total=24+bg.n,
                    own=int(own[head,tile]), selected_current_ids=mask[head,tile,-72:].nonzero().flatten().tolist(),
                    nonfinite_risk=int((~bad.isfinite()).sum()), risk_min=float(bad.min()), risk_max=float(bad.max()),
                    nonfinite_inputs={k:int((~v.isfinite()).sum()) for k,v in
                        [('q',q[head,tile]),('keys',e['s'].keys[head]),('stats',e['s'].stats[head]),('theta',e['theta'][head])]}))
            assert (ids[...,0]==own).all() and mask.gather(-1,ids.long()).all() and (ids.sort().values.diff()>0).all()
            assert ids.shape[-1]==24+bg.n
            seen.add(key)
        return ids,mask,risk,stats
    bg.replay=audit
    def generate(emb,seed,chunks,*,chunk_fn=generate_chunk):
        zs=[]
        for c in range(chunks):
            if c>=6:
                if c==6: canonical=torch.cat([x['k'][:,:1536] for x in engine.cache],0)
                set_phase(rt,canonical,3*c-15)
            zs.append(chunk_fn(engine,emb,seed,c))
        return torch.cat(zs,1)
    return generate

REFERENCE = {0: 'ccacf3205dfcc50fe337df0abc45d5088c046c928d6ad82a720a9407c71d6fab', 1: '8a6ac39945be35c5bd904183cde7646efbe26bbeaca1d20f1360a27ba2d9a9a0'}

def verify_reference(z,scene,index):
    import hashlib
    assert index == 10
    data=z.detach().cpu().contiguous().view(torch.uint8).numpy()
    assert hashlib.sha256(data).hexdigest()==REFERENCE[scene], f'latent mismatch for scene {scene}'
