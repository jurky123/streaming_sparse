"""Check every head quota in the nine-chunk run against stable CPU selection."""
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import triton

OUT = Path(__file__).resolve().parent
POLICY = OUT.parents[1] / 'reproduction/vbench_current'
sys.path.insert(0, str(POLICY))
from quota_counts import counts
from quota_mask import _mask


def check(pages, current, history, risk, own):
    mask = torch.empty(pages, dtype=torch.bool)
    _mask[(1,)](risk, torch.tensor([own]), torch.tensor([current]), mask,
                pages, current + history, triton.next_power_of_2(pages - 96))
    # Stable ranking within each partition, with the query's own page mandatory.
    cut = pages - 72
    expected = torch.zeros_like(mask)
    expected[:24] = True
    expected[own] = True
    hist = torch.arange(24, cut)
    tail = torch.arange(cut, pages)
    tail = tail[tail != own]
    for ids, budget in [(hist, history), (tail, current - 1)]:
        order = torch.argsort(risk[ids], descending=True, stable=True)
        expected[ids[order[:budget]]] = True
    assert torch.equal(mask, expected), (pages, current, history, own)


def main():
    assert os.environ.get('TRITON_INTERPRET') == '1' and os.environ['CUDA_VISIBLE_DEVICES'] == ''
    distinct = set()
    with np.load(POLICY / 'policies.npz') as data:
        for chunk, window in enumerate(data['10_window_step_layer_head'][:7], 2):
            pages = min(432, 72 * (chunk + 1))
            distinct.update((pages, *counts(pages)[i]) for i in np.unique(window))
    gen = torch.Generator().manual_seed(101)
    for i, (pages, current, history) in enumerate(sorted(distinct)):
        risk = torch.randn(pages, generator=gen)
        if i % 3 == 0:
            risk = risk.round()
        if i % 3 == 1:
            risk.zero_()
            risk[::2] = -0.0
        risk[24] = torch.finfo(torch.float32).min
        risk[pages - 73] = torch.finfo(torch.float32).max
        own = pages - 72 + (i * 17) % 72
        check(pages, current, history, risk, own)
    assert not torch.cuda.is_initialized()
    result = dict(head_quotas_exact=len(distinct), kernel_shapes=len({(p,c+h+24) for p,c,h in distinct}),
                  pages=sorted({p for p,_,_ in distinct}), torch=str(torch.__version__), triton=triton.__version__,
                  source_sha256=hashlib.sha256((POLICY / 'quota_mask.py').read_bytes()).hexdigest(),
                  reference='stable descending FP32 sort per partition, mandatory query page',
                  tested='finite random scores, ties, signed zero and finite extremes', cuda_initialized=False)
    path = OUT / 'quota_sort_check.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2)+'\n')
    tmp.replace(path)
    print(json.dumps(result))


if __name__ == '__main__':
    main()
