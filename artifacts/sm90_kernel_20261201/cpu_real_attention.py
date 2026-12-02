"""Check the ordinary-load SM90 kernel logic on saved model activations on CPU."""
import os
import sys
from pathlib import Path
from unittest.mock import patch

os.environ['TRITON_INTERPRET'] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['OPENBLAS_NUM_THREADS'] = '1'
OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
sys.path.insert(0, str(REPO))

import numpy as np
import torch
import triton.language as tl
from triton.runtime.interpreter import InterpreterBuilder, TensorHandle

from local_experiments.learned_cache.io import atomic, digest
from local_experiments.review_v1.model import Layer
from local_experiments.review_v1.ops import AttentionOps, SummaryOps
from local_experiments.video_runtime_v1 import sm90_attention as impl
from local_experiments.video_runtime_v1.accepted_tiers import config


def interpreter_dot():
    # Triton 3.2's CPU interpreter stores BF16 as uint16 and passes the raw
    # integers to numpy.matmul. Expand their IEEE bit patterns for dot only.
    original = InterpreterBuilder.create_dot
    def expand(x):
        if x.dtype.scalar == tl.bfloat16:
            value = (x.data.astype(np.uint32) << 16).view(np.float32)
            return TensorHandle(value, tl.float32)
        return x
    def dot(builder, a, b, *args):
        return original(builder, expand(a), expand(b), *args)
    return patch.object(InterpreterBuilder, 'create_dot', dot)


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    folder = REPO/'artifacts/cache_research_20261029/capture_fullhead/qkv'
    history_path, current_path = folder/'c20_l14_history.pt', folder/'c20_l14_s2.pt'
    load = lambda p:torch.load(p, map_location='cpu', weights_only=True, mmap=True)
    history, current = load(history_path), load(current_path)
    weight_path = Path(config('intersection').checkpoint)
    state = load(weight_path)['model']
    assert current['history_unchanged'] and history['chunk'] == current['chunk'] == 20
    n, p = 64, 432
    rows = []
    with interpreter_dot():
        for head, tile in [(0,0),(5,35),(11,71)]:
            layer = Layer({key.split('.')[-1]:value[head:head+1].float() for key,value in state.items()
                           if key.startswith('layers.14.')})
            q = current['q'][head:head+1, tile*n:(tile+1)*n].contiguous()
            k,v = [torch.cat((history[key][head:head+1], current[key][head:head+1]),1).reshape(1,p,64,128)
                   for key in ('k','v')]
            summary = SummaryOps.build(layer, k, v)
            own = 360 + tile
            available = torch.arange(24,p)
            available = available[available != own]
            ordered = available[torch.randperm(len(available), generator=torch.Generator().manual_seed(101+head))]
            for count in (44,64,105):
                ids = torch.cat((torch.tensor([own]),torch.arange(24),ordered[:count-25])).int()
                mask = torch.zeros(p,dtype=torch.bool)
                mask[ids.long()] = True
                assert mask.sum() == count
                reference, _ = AttentionOps.evaluate(q,k,v,summary,layer.basis,mask.expand(1,n,p))
                gap = reference.square().sum().clamp_min(1.e-20)
                for splits in (1,2,4):
                    partial = torch.empty(splits,1,n,144)
                    lse = torch.empty(splits,1,n)
                    result = torch.empty_like(q)
                    impl._partial[(1,1,splits)](q,k,v,ids,summary.keys,summary.mean,summary.detail,
                                                partial,lse,n,1,p,p,count,splits,64,False)
                    impl._reduce[(4,1)](partial,lse,layer.basis,result,n,1,splits)
                    diff = result.float() - reference
                    rows.append(dict(head=head,tile=tile,selected=count,splits=splits,
                                     nmse=float(diff.square().sum()/gap),max_abs=float(diff.abs().max())))
    report = dict(scope='CPU Triton interpreter. Ordinary loads, real capture, trained pooled summaries, '
                  'raw page order and fixed diagnostic page IDs. BF16 dot operands decoded for numpy.matmul. '
                  'Device rounding, production routing, TMA and GPU timing are outside this check.',
                  captured=[str(p.relative_to(REPO)) for p in (history_path,current_path)],
                  checkpoint=digest(weight_path),kernel=digest(impl.__file__),rows=rows,
                  nmse_limit=2e-5,passed=all(r['nmse'] < 2e-5 for r in rows))
    atomic(OUT/'cpu_real_attention.json',report)
    print(len(rows),'cases, worst NMSE',max(r['nmse'] for r in rows),'passed',report['passed'])
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
