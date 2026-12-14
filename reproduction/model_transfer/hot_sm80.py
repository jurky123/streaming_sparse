"""CUDA helpers for the experimental SM80 transfer path."""

import ctypes
from functools import lru_cache
import hashlib
import os
from pathlib import Path
import subprocess

from filelock import FileLock
import torch
import triton as tr
import triton.language as tl
from triton.language.extra.cuda import libdevice


@lru_cache(None)
def library(backbone=False):
    source = Path(__file__).parent / "csrc" / ("backbone_sm80.cu" if backbone else "hot_sm80.cu")
    inputs = ("backbone_sm80.cu", "../../../local_experiments/video_runtime_v1/csrc/layernorm_mod.cu") if backbone else (
        "hot_sm80.cu", "page_features.cuh", "short_tail.cuh", "history_tail.cuh",
        "joint_risk.cuh", "inline_tail.cuh", "candidate_state.cuh", "guarded_scores.cuh", "page_rank.cuh",
    )
    key = hashlib.sha256(b"".join((source.parent / f).read_bytes() for f in inputs)).hexdigest()[:16]
    folder = Path("/tmp/streaming_sparse-0/transfer_hot") / key
    folder.mkdir(exist_ok=True, parents=True)
    binary = folder / "kernel.so"
    with FileLock(str(folder / "build.lock")):
        if not binary.exists():
            tmp = binary.with_suffix(".tmp.so")
            subprocess.run(
                [
                    "/usr/local/cuda/bin/nvcc",
                    "-O3",
                    "--fmad=false",
                    "-std=c++17",
                    "-arch=sm_80",
                    "--shared",
                    "-Xcompiler",
                    "-fPIC",
                    str(source),
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(binary)
    return ctypes.CDLL(str(binary))


@lru_cache(None)
def entry(name, tensors, integers):
    fn = getattr(library(name.startswith("bb_")), name)
    fn.argtypes = (
        [ctypes.c_void_p] * tensors + [ctypes.c_int] * integers + [ctypes.c_void_p]
    )
    fn.restype = ctypes.c_int
    return fn


def launch(name, arrays, *sizes):
    stream = torch.cuda.current_stream(arrays[0].device).cuda_stream
    fn = entry(name, len(arrays), len(sizes))
    status = fn(*(a.data_ptr() for a in arrays), *sizes, stream)
    if status:
        raise RuntimeError(f"SM80 {name} returned {status}")


def gather(q, index):
    n, heads = index.numel(), q.size(2)
    probes = q.new_empty((heads, n, 128))
    q2 = q.new_empty((heads, n, 8), dtype=torch.float32)
    qn = q2.new_empty((heads, n))
    vector = (os.getenv("TRANSFER_VECTOR_PROBES") == "1" and n % 8 == 0 and
              q.data_ptr() % 16 == 0 and all(s % 8 == 0 for s in q.stride()[1:3]))
    launch("vector_probes" if vector else "risk_probes",
           (q, index, probes, q2, qn), n, heads, *q.stride()[1:3])
    return probes, q2, qn


def coefficients(s, reader, phi):
    # Per-page normalization stays in FP32. The transfer Reader only needs
    # the first two outputs of page.encode, rounded to BF16 at this point.
    h, p = s.mean.shape[:2]
    features = s.mean.new_empty((h * p, 712), dtype=torch.float32)
    src = [x.contiguous() for x in (s.keys, s.mean, s.detail, s.stats)]
    launch("reader_features", (*src, features), h * p)
    co = reader.page(features).reshape(h, p, 5, 17).bfloat16()
    a = phi.page(features).reshape(h, p, 8, 4).bfloat16()
    return co, a


@tr.jit
def _coef(
    CO, A, MEAN, DETAIL, POS, VAL, P: tl.constexpr, S: tl.constexpr, B: tl.constexpr
):
    shard = tl.program_id(0)
    h = shard // S
    t = tl.arange(0, 64)
    d = tl.program_id(1) * B + tl.arange(0, B)
    p = (shard % S) * 64 + t
    r = h * P + p[:, None]
    # Interleave pages 0/32 ... 31/63 for one 32-bit (or 64-bit) load per lane.
    ix = (t % 32) * 2 + t // 32
    slot = d[None, :] * 64 + ix[:, None]
    valid = p[:, None] < P
    co = tl.load(CO + r * 85 + d[None, :], valid & (d[None, :] < 85), 0.0)
    a = tl.load(
        A + r * 32 + d[None, :] - 85,
        valid & (d[None, :] >= 85) & (d[None, :] < 117),
        0.0,
    )
    tl.store(
        POS + shard * 117 * 64 + slot,
        tl.where(d[None, :] < 85, co, a),
        d[None, :] < 117,
    )
    if tl.program_id(1) * B < 64:
        mu = tl.load(MEAN + r * 16 + d[None, :], valid & (d[None, :] < 16), 0.0)
        det = tl.load(
            DETAIL + r * 48 + d[None, :] - 16, valid & (d[None, :] >= 16), 0.0
        )
        tl.store(VAL + shard * 64 * 64 + slot, tl.where(d[None, :] < 16, mu, det))


def _prepack(en, pairs=False):
    co = en["co"]
    h, p = co.shape[:2]
    s = 2 * tr.cdiv(p, 128) if pairs else tr.cdiv(p, 64)
    pos = torch.empty(h, s, 117, 64, device=co.device, dtype=torch.bfloat16)
    val = co.new_empty((h, s, 64, 64), dtype=torch.float32)
    _coef[(h * s, 8)](
        co.contiguous(),
        en["A"].contiguous(),
        en["mean"].contiguous(),
        en["detail"].contiguous(),
        pos,
        val,
        p,
        s,
        16,
        num_warps=4,
    )
    return pos, val


def query_first():
    return int(os.getenv("TRANSFER_QUERY_GRID") == "1")


def reader_states(u, en, z, mask, mapping, k, *, tiled=False):
    h, t, m, p = z.shape[:4]
    ns = tr.cdiv(p, 64)
    # en only lives for the two segments of one correction. Their page
    # coefficients are identical, including the final partial Q64 tile.
    if os.getenv("TRANSFER_GROUP_POLICY") == "1":
        if "packed" not in en:
            en["packed"] = _prepack(en)
        pos, val = en["packed"]
    else:
        pos, val = _prepack(en)
    state = z.new_empty((h * t, m, ns, 2, 16))
    logs = z.new_empty((h * t, m, ns, 2))
    cand = z.new_empty((h * t, m, k, 34))
    arrays = (
        u.contiguous(),
        pos,
        val,
        z,
        mask.contiguous(),
        mapping.contiguous(),
        state,
        logs,
        cand,
    )
    mode = () if tiled else (int(os.getenv("TRANSFER_WARP_FOLD") == "1"),)
    narrow = (tiled and p == 518 and m == 16 and h * t * m % 32 == 0 and
              os.getenv("TRANSFER_NARROW_STATES") == "1")
    kernel = "tiled_states" if tiled else "reader_states"
    if narrow:
        kernel = "narrow_states"
    if tiled and os.getenv("TRANSFER_STATE_DIV") == "1":
        kernel, mode = "shard_states", (int(narrow),)
    launch(
        kernel,
        arrays,
        h,
        t,
        m,
        p,
        k,
        ns,
        4,
        z.stride(0) // 4 - t * m * p,
        query_first(),
        *mode,
    )
    return state, logs, cand


def precise(u, en, z, lm, mask, mapping, state, logs, cand, split, *, short=False):
    h, t, m, p = z.shape[:4]
    pos, val = _prepack(en, pairs=True)
    arrays = (
        u.contiguous(),
        pos,
        val,
        z.contiguous(),
        lm.contiguous(),
        mask.contiguous(),
        mapping,
        state,
        logs,
        cand,
    )
    launch(
        "short_states" if short else "exact_states",
        arrays,
        h,
        t,
        m,
        p,
        2 * split if short else cand.size(2),
        split,
        state.size(2),
        4,
        query_first(),
    )


@tr.jit
def _mass(CAND, LOGZ, MASS, N: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr, STRIDE: tl.constexpr = 34):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(LOGZ + i // K, i < N, 0.0)
    log_mass = tl.load(CAND + i * STRIDE, i < N, 0.0) - z
    beta = tl.load(CAND + i * STRIDE + 1, i < N, 0.0).to(tl.float64)
    a = libdevice.exp(log_mass)
    e = libdevice.exp(log_mass + beta)
    d = tl.where(tl.abs(beta) < 0.5, a * libdevice.expm1(beta), e - a)
    tl.store(MASS + i, e, i < N)
    tl.store(MASS + N + i, d, i < N)


def gains(cand, h, err, logz, heads, tiles, *, tiled=False):
    # Both 8-by-16 pools use the same 48 endpoint masses.
    n = logz.numel() * 48
    mass = logz.new_empty((2, n))
    _mass[(tr.cdiv(n, 256),)](
        cand, logz, mass, n, 48, 256, 2 if tiled else 34, num_warps=4, enable_fp_fusion=False
    )
    if tiled:
        kernel = "paired_gains" if os.getenv("TRANSFER_PAIRED_GAINS") == "1" else "rotated_gains"
        cand = cand.flatten()[2 * n:]
    else:
        kernel = "warp_gains" if os.getenv("TRANSFER_WARP_GAINS") == "1" else "pair_gains"
    results = []
    for start in (0, 24):
        out = logz.new_empty((heads, tiles, 8, 16))
        launch(kernel, (cand, h, err, mass, out), heads * tiles, start)
        results.append(out)
    return results


@tr.jit
def _probe_mm(Q, K, LOG_SIZE, Z, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr):
    # One CTA owns the output through all four D32 slices. Apply the original
    # FP32 multiply and add before storing, without contracting them into an FMA.
    pid = tl.program_id(0)
    h = tl.program_id(1)
    m = (pid // tl.cdiv(N, 128)) * BM + tl.arange(0, BM)
    n = (pid % tl.cdiv(N, 128)) * 128 + tl.arange(0, 128)
    acc = tl.full((BM, 128), 0., tl.float32)
    for kk in range(4):
        d = kk * 32 + tl.arange(0, 32)
        q = tl.load(Q + ((h * M + m % M) * 128)[:, None] + d[None, :])
        k = tl.load(K + ((h * N + n % N) * 128)[:, None] + d[None, :])
        acc = tl.dot(q, tl.trans(k), acc)
    bias = tl.load(LOG_SIZE + n, n < N, 0.)
    acc = acc * 0.08838834764831845 + bias[None, :]
    tl.store(Z + ((h * M + m) * N)[:, None] + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))


def scaled_probes(q, keys, logsize, out):
    from local_experiments.video_runtime_v1.risk_online import matched_normalizer

    h, m, _ = q.shape
    p = keys.size(1)
    bm = 128 if h == 24 else 64
    if out is None:
        out = q.new_empty((h, m, p * 4), dtype=torch.float32)
    _probe_mm[(tr.cdiv(m, bm) * tr.cdiv(p, 32), h)](
        q, keys.contiguous(), logsize, out, m, p * 4, bm,
        num_warps=4, num_stages=3, enable_fp_fusion=False,
    )
    logits = out.view(h, m // 16, 16, p, 4)
    if p <= 256:
        return logits, matched_normalizer(logits)
    norm = logits.new_empty((h, m // 16, 16, 2))
    launch("ready_norm", (logits, norm), h * m, p)
    return logits, norm


def page_features(model, k, v, feat, page_out, cheap):
    h, p = k.shape[:2]
    if not hasattr(model, "_packed_features"):
        packed = []
        for weight in (model.bank, model.group_v.transpose(1, 2)):
            buf = weight.new_empty((h, 8192))
            launch("weight_pack", (weight.contiguous(), buf), h)
            packed.append(buf)
        model._packed_features = packed
    bank, gv = model._packed_features
    fields = (k, v, bank, model.pool_feature.contiguous(), feat, page_out, gv, model.group_gate.contiguous())
    name = "vector_features" if os.getenv("TRANSFER_VECTOR_FEATURES") == "1" else "page_features"
    launch(name, fields, p, h, int(cheap))
