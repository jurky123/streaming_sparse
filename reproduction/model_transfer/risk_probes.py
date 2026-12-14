"""Gather the sixteen Risk probes directly into the head-major BMM input."""
import torch
import triton
import triton.language as tl


@triton.jit
def _gather(Q, INDEX, OUT, N: tl.constexpr, S0: tl.constexpr, S1: tl.constexpr,
            S2: tl.constexpr, ROWS: tl.constexpr):
    h = tl.program_id(1)
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    token = tl.load(INDEX + row, row < N, 0)
    d = tl.arange(0, 128)
    probe = tl.load(Q + token[:, None] * S0 + h * S1 + d[None, :] * S2)
    tl.store(OUT + (h * N + row[:, None]) * 128 + d[None, :], probe, row[:, None] < N)


def gather(q, index):
    n = index.numel()
    heads = q.size(2)
    out = torch.empty((heads, n, 128), device=q.device, dtype=q.dtype)
    _gather[(triton.cdiv(n, 8), heads)](q, index, out, n, *q.stride()[1:], 8)
    return out
