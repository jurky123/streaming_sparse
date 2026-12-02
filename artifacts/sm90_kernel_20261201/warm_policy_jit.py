"""Populate the video worker's Inductor-selected Triton cache on CPU."""
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
import triton
from torch._inductor.runtime.cache_dir_utils import triton_cache_dir
from torch._inductor.runtime.compile_tasks import _set_triton_ptxas_path
from triton.backends.compiler import GPUTarget
from triton.runtime.cache import get_cache_manager
from triton.runtime.driver import driver

from local_experiments.video_runtime_v1.reader_split import scalar_kernel, vector_kernel
from local_experiments.video_runtime_v1 import sm90_attention

OUT = Path(__file__).resolve().parent
POLICY = OUT.parents[1] / 'reproduction/vbench_current'
sys.path.insert(0, str(POLICY))
from quota_counts import counts
from quota_mask import _mask


def main():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Run this compilation with CUDA hidden')
    os.environ.setdefault('TRITON_CACHE_DIR', triton_cache_dir(0))
    _set_triton_ptxas_path()
    target = GPUTarget('cuda', 90, 32)
    host = SimpleNamespace(get_current_target=lambda: target, get_current_device=lambda: 0,
                           get_current_stream=lambda unused: 0)
    f32, bf16, f64, boolean, i32, i64 = [torch.empty(1, dtype=t, device='cpu') for t in
        (torch.float32, torch.bfloat16, torch.float64, torch.bool, torch.int32, torch.int64)]
    shapes = set()
    with np.load(POLICY/'policies.npz') as policy:
        for i, window in enumerate(policy['10_window_step_layer_head'][:7]):
            pages = min(432, (i+3)*72)
            selected = np.asarray(counts(pages))[window].sum(-1)
            assert np.all(selected == selected[..., :1])
            shapes.update((pages, int(n)) for n in np.unique(selected))
    assert len(shapes) == 24
    rows = []

    def warm(fn, args, pages, quota=None, **kw):
        start = time.time()
        # The same JIT binder determines pointer alignment, default constexpr
        # arguments and launch options as during an actual invocation. warmup
        # compiles for the explicit target without initializing device handles.
        obj = fn.warmup(*args, grid=(1,), **kw)
        path = Path(get_cache_manager(obj.hash).get_file(fn.fn.__name__+'.cubin'))
        rows.append(dict(kernel=fn.fn.__name__, pages=pages, extra_pages=quota,
                         hit=path.stat().st_mtime < start,
                         sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                         seconds=round(time.time()-start, 4)))

    with patch.object(driver, 'active', host):
        for pages in sorted({p for p,_ in shapes}):
            shard = 128
            const = (72, 16, pages, 48, shard, triton.cdiv(pages, shard))
            warm(scalar_kernel, (f32,bf16,bf16,f32,f64,boolean,i32,f32,f32,f32,*const),
                 pages, num_warps=4, enable_fp_fusion=False)
            warm(vector_kernel, (bf16,f64,f64,boolean,i32,f32,f32,f32,*const),
                 pages, VD=16, VP=False, num_warps=4, enable_fp_fusion=False)
        for pages,n in sorted(shapes):
            warm(_mask, (f32,i64,i64,boolean,pages,n,triton.next_power_of_2(pages-96)), pages,n)
            warm(sm90_attention._partial, (bf16,bf16,bf16,i32,bf16,bf16,bf16,f32,f32,
                 4608,12,pages,432,n+24,2,64,False), pages,n, num_warps=4, num_stages=2,
                 enable_fp_fusion=False)
        warm(sm90_attention._reduce,(f32,f32,f32,bf16,4608,12,2),None,
             num_warps=4,enable_fp_fusion=False)
    assert not torch.cuda.is_initialized()
    path = OUT/'policy_jit_cache.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(cache=os.environ['TRITON_CACHE_DIR'], cuda_initialized=False,
        source='real router graph and nine-chunk policy', rows=rows), indent=2)+'\n')
    tmp.replace(path)
    print('specializations',len(rows),'previous hits',sum(r['hit'] for r in rows),
          'seconds',round(sum(r['seconds'] for r in rows),2),flush=True)


if __name__ == '__main__':
    main()
