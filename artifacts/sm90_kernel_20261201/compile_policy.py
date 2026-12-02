"""Compile the production LUT sizes for SM90 on the CPU with Triton 3.2."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
import triton
from triton.backends.compiler import AttrsDescriptor, GPUTarget
from triton.compiler import ASTSource
from local_experiments.video_runtime_v1 import sm90_attention as kernel

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root/'reproduction/vbench_current'))
from quota_counts import counts

policy = np.load(root/'reproduction/vbench_current/policies.npz')['10_window_step_layer_head']
target = GPUTarget('cuda',90,32)
ptr = torch.empty(1, device='cpu')

def compile_kernel(fn, types, const, stages):
    args = [ptr if t.startswith('*') else object() for t in types.values()]
    attrs = AttrsDescriptor(fn.params, args + list(const.values()))
    obj = triton.compile(ASTSource(fn,types,const,attrs),target=target,
                         options=dict(num_warps=4,num_stages=stages,enable_fp_fusion=False))
    ptx = obj.asm['ptx']
    return dict(bytes=len(obj.asm['cubin']),shared_bytes=obj.metadata.shared,
                wgmma=ptx.count('wgmma.mma_async'),tma_loads=ptx.count('cp.async.bulk.tensor'),
                cubin_sha256=hashlib.sha256(obj.asm['cubin']).hexdigest())

shapes = set()
for pos, window in enumerate(policy):
    pages = min(432,(pos+3)*72)
    total = 24 + np.asarray(counts(pages))[window].sum(-1)
    assert np.all(total == total[..., :1])
    shapes.update((pages,int(k)) for k in np.unique(total))
rows = []
types = dict(Q='*bf16',K='*bf16',V='*bf16',IDS='*i32',KEY='*bf16',
             MEAN='*bf16',DETAIL='*bf16',PART='*fp32',LSE='*fp32')
source = hashlib.sha256(Path(kernel.__file__).read_bytes()).hexdigest()
out = Path(__file__).parent/'policy_compile.json'
for tma in (False,True):
    for pages,size in sorted(shapes):
        types.update(K='nvTmaDesc' if tma else '*bf16',V='nvTmaDesc' if tma else '*bf16')
        const = dict(N=4608,H=12,P=pages,HP=432,COUNT=size,SPLITS=2,EXACT_BLOCK=64,TMA=tma)
        compiled = compile_kernel(kernel._partial, types, const, 2)
        assert compiled['wgmma'] and bool(compiled['tma_loads']) == tma
        rows.append(dict(pages=pages, selected=size, tma=tma, **compiled))
        print('compiled', pages, size, tma, flush=True)
reduce = compile_kernel(kernel._reduce, dict(PART='*fp32',LSE='*fp32',BASIS='*fp32',OUT='*bf16'),
                        dict(N=4608,H=12,SPLITS=2), 3)
out.with_suffix('.tmp').write_text(json.dumps(dict(scope='offline SM90 cubins only',source=source,
    distinct_policy_shapes=len(shapes),rows=rows,reduce=reduce),indent=2)+'\n')
out.with_suffix('.tmp').replace(out)
