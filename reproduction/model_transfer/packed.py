"""Use the original SM80 MMA attention with target-native page sizes and head counts."""

import ctypes
from functools import lru_cache

import torch
import triton
import triton.language as tl

from local_experiments.video_runtime_v1.fixed15_attention import library
from local_experiments.video_runtime_v1.fixed15_layout import encode, pack_range


@lru_cache(None)
def kernel(own_scale=False):
    launch = (
        library().transfer_scaled_attention
        if own_scale
        else library().transfer_attention
    )
    launch.argtypes = (
        [ctypes.c_void_p] * (11 if own_scale else 10)
        + [ctypes.c_int] * 4
        + [ctypes.c_void_p]
    )
    launch.restype = ctypes.c_int
    return launch


@lru_cache(None)
def pack_kernel(fused=False):
    launch = library().transfer_encode if fused else library().transfer_pack
    launch.argtypes = (
        [ctypes.c_void_p] * (10 if fused else 6)
        + [ctypes.c_int] * 3
        + [ctypes.c_void_p]
    )
    launch.restype = ctypes.c_int
    return launch


@lru_cache(maxsize=16)
def page_geometry(sizes):
    lengths = sizes.sum(-1).int()
    starts = lengths.cumsum(0, dtype=torch.int32) - lengths
    return starts, lengths, (sizes.float() / 16).log2()


@triton.jit
def _own_peak(
    Q, K, START, LENGTH, PEAK, H: tl.constexpr, T: tl.constexpr, P: tl.constexpr
):
    t, h = tl.program_id(0), tl.program_id(1)
    page = P - T + t
    begin = tl.load(START + page)
    length = tl.load(LENGTH + page)
    r = tl.arange(0, 64)
    d = tl.arange(0, 128)
    q = tl.load(Q + (((t * 64 + r[:, None]) * H + h) * 128) + d[None, :])
    k = tl.load(
        K + (((begin + r[None, :]) * H + h) * 128) + d[:, None], r[None, :] < length, 0
    )
    peak = tl.max(tl.where(r[None, :] < length, tl.dot(q, k), -float("inf")), 1)
    tl.store(PEAK + (h * T + t) * 64 + r, peak * 0.12751743082459868)


def prepare(
    q,
    k,
    v,
    s,
    basis,
    ids,
    sizes,
    *,
    mask=None,
    cache=None,
    version=None,
    current_pages=None,
    fast_pack=False,
    own_scale=False,
    joint_pack=False,
):
    _, n, heads, _ = q.shape
    pages = sizes.shape[0]
    starts, lengths, logs = page_geometry(sizes)
    k, v = k.contiguous(), v.contiguous()
    blocks = (pages + 15) // 16
    summaries = None
    first = 0
    if cache and cache[0] == version:
        _, pk, pv, summaries, packed_basis = cache
        first = pages - current_pages
    else:
        packed_basis = basis.bfloat16().contiguous()
        shape = (pages, heads, 8192)
        pk, pv = (k.new_empty(shape) for _ in range(2))
        if cache is not None:
            if joint_pack:
                summaries = q.new_empty((heads, blocks, 10624))
            cache[:] = [version, pk, pv, summaries, packed_basis]
    if joint_pack:
        if summaries is None:
            summaries = q.new_empty((heads, blocks, 10624))
        args = [
            t.data_ptr()
            for t in (
                k,
                v,
                pk,
                pv,
                s.keys,
                s.mean,
                s.detail,
                summaries,
                starts,
                lengths,
            )
        ]
        status = pack_kernel(True)(
            *args, first, pages, heads, torch.cuda.current_stream(k.device).cuda_stream
        )
        if status:
            raise RuntimeError(f"SM80 fused prepare returned {status}")
    elif fast_pack:
        args = [t.data_ptr() for t in (k, v, pk, pv, starts, lengths)]
        status = pack_kernel()(
            *args, first, pages, heads, torch.cuda.current_stream(k.device).cuda_stream
        )
        if status:
            raise RuntimeError(f"SM80 page pack returned {status}")
    else:
        pack_range[(pages - first, heads, 16)](
            k, v, pk, pv, first, heads, starts, lengths
        )
    if not joint_pack:
        blocks = (pages + 15) // 16
        summaries = q.new_empty((heads, blocks, 10624))
        encode[(heads, blocks, 42)](
            s.keys, s.mean, s.detail, summaries, pages, pages, blocks, True
        )
    out = torch.empty_like(q)
    flags = torch.empty(ids.shape[:2], device=q.device, dtype=torch.int32)
    tensors = (
        q,
        pk,
        pv,
        ids.int(),
        out,
        summaries,
        packed_basis,
        flags,
        lengths,
        logs,
    )
    if own_scale:
        peak = torch.empty((heads, n // 64, 64), device=q.device, dtype=torch.float32)
        _own_peak[(n // 64, heads)](q, k, starts, lengths, peak, heads, n // 64, pages)
        tensors += (peak,)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    ptrs = [x.data_ptr() for x in tensors]
    launch = kernel(own_scale)
    from packed_retry import retry

    def run():
        status = launch(*ptrs, heads, n // 64, pages, ids.size(-1), stream)
        if status:
            raise RuntimeError(f"SM80 transfer attention launch returned {status}")
        if mask is not None:
            inputs = (
                flags,
                q,
                k,
                v,
                tensors[3],
                mask,
                starts,
                lengths,
                tensors[9],
                s.keys,
                s.mean,
                s.detail,
                tensors[6],
                out,
                heads,
                n // 64,
                pages,
                ids.size(-1),
            )
            retry[(n // 64, heads)](*inputs, num_warps=4)
        return tensors[4], tensors[7]

    return run
