"""Use the original SM80 MMA attention with target-native page sizes and head counts."""

import ctypes
import os
from functools import lru_cache

import torch
import triton
import triton.language as tl

from local_experiments.video_runtime_v1.fixed15_attention import library
from local_experiments.video_runtime_v1.fixed15_layout import encode, pack_range


@lru_cache(None)
def kernel(own_scale=False, prefetch_128=False, native=False, aligned=False, planes=False):
    lib = library(prefetch_128=True) if prefetch_128 else library()
    if planes:
        launch = lib.transfer_plane_attention
    elif aligned:
        launch = lib.transfer_aligned_native_attention if native else lib.transfer_aligned_attention
    elif native:
        launch = lib.transfer_native_attention
    else:
        launch = lib.transfer_scaled_attention if own_scale else lib.transfer_attention
    launch.argtypes = (
        [ctypes.c_void_p] * (11 if own_scale or native else 10)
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


def encode_summary(s):
    heads, pages = s.keys.shape[:2]
    blocks = (pages + 15) // 16
    out = s.keys.new_empty((heads, blocks, 10624))
    encode[(heads, blocks, 42)](s.keys, s.mean, s.detail, out, pages, pages, blocks, True)
    return out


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
    anchor_pages=0,
    aligned8=False,
    encoded_summary=None,
):
    _, n, heads, _ = q.shape
    pages = sizes.shape[0]
    starts, lengths, logs = page_geometry(sizes)
    k, v = k.contiguous(), v.contiguous()
    blocks = (pages + 15) // 16
    summaries = None
    first = 0
    # Only the CausVid specialization skips the first 24 summary pages.
    # LongLive reads token-major KV and keeps the original padded summary bias.
    native5 = (heads == 24 and aligned8 and mask is not None and not own_scale
               and os.getenv("TRANSFER_NATIVE_5B") == "1")
    native = native5 or (
        cache is None and not own_scale and heads == 40 and anchor_pages >= 24
        and os.getenv("TRANSFER_NATIVE_KV") == "1"
    )
    if native:
        pk, pv = k, v
        packed_basis = basis.bfloat16().contiguous()
        joint_pack = False
    elif cache and cache[0] == version and (cache[3] is not None) == joint_pack:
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
    elif not native and fast_pack:
        args = [t.data_ptr() for t in (k, v, pk, pv, starts, lengths)]
        status = pack_kernel()(
            *args, first, pages, heads, torch.cuda.current_stream(k.device).cuda_stream
        )
        if status:
            raise RuntimeError(f"SM80 page pack returned {status}")
    elif not native:
        pack_range[(pages - first, heads, 16)](
            k, v, pk, pv, first, heads, starts, lengths
        )
    if not joint_pack:
        summaries = encoded_summary if encoded_summary is not None else encode_summary(s)
    aligned8 = aligned8 and (heads == 24 or native) and not own_scale and mask is not None
    planes = aligned8 and native and heads == 40 and os.getenv("TRANSFER_PLANES_14B") == "1"
    bias = summary_bias(mask, logs) if aligned8 and (planes or native5 or not native) else logs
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
        bias,
    )
    if own_scale:
        peak = torch.empty((heads, n // 64, 64), device=q.device, dtype=torch.float32)
        _own_peak[(n // 64, heads)](q, k, starts, lengths, peak, heads, n // 64, pages)
        tensors += (peak,)
    if native:
        tensors += (starts,)
    stream = torch.cuda.current_stream(q.device).cuda_stream
    ptrs = [x.data_ptr() for x in tensors]
    launch = kernel(own_scale, os.getenv("TRANSFER_PREFETCH_128") == "1", native, aligned8, planes)
    from packed_retry import online, retry
    retry_rows = 32 if os.getenv("TRANSFER_SPLIT_RETRY") == "1" else 64
    retry_options = {"num_stages": 2} if os.getenv("TRANSFER_RETRY_TWO") == "1" else {}
    use_online = (native and aligned8 and retry_rows == 32 and n // 64 <= 128
                  and ids.size(-1) <= 80 and os.getenv("TRANSFER_ONLINE_RETRY") == "1")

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
                logs,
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
            if use_online:
                online(*inputs)
            else:
                retry[(n // retry_rows, heads)](*inputs, ROWS=retry_rows, num_warps=4, **retry_options)
        return tensors[4], tensors[7]

    return run


@triton.jit
def _summary_bias(MASK, LOG, OUT, P: tl.constexpr, N: tl.constexpr):
    b = tl.program_id(1)
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    a = tl.arange(0, 4)
    skip = tl.load(MASK + b * P + i, i < P, 1)
    v = tl.load(LOG + 4 * i[:, None] + a[None, :], i[:, None] < P, -float("inf"))
    tl.store(
        OUT + (b * N + i[:, None]) * 4 + a[None, :],
        tl.where(skip[:, None], -float("inf"), v),
        i[:, None] < N,
    )


def summary_bias(mask, logs):
    """One float4 per page and Q tile; masked pages have zero mass."""
    p = mask.size(-1)
    count = mask.numel() // p
    width = triton.cdiv(p, 16) * 16
    buf = logs.new_empty(count, width, 4)
    _summary_bias[(triton.cdiv(p, 128), count)](mask, logs, buf, p, width, num_warps=4)
    return buf
