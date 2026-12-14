"""Compute both disjoint swap pools from the same Reader states and exact-set mass."""

import os

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice
from local_experiments.video_runtime_v1 import reader_reduce


@triton.jit
def _gains(
    CAND,
    H,
    ERROR,
    LOGZ,
    OUT,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    A: tl.constexpr,
    R0: tl.constexpr,
    A0: tl.constexpr,
):
    b = tl.program_id(0)
    action = tl.program_id(1)
    m = tl.arange(0, M)
    d = tl.arange(0, 16)
    offset = (b * M + m) * K * 34
    left = CAND + offset + (R0 + action // A) * 34
    right = CAND + offset + (A0 + action % A) * 34
    h = tl.load(H + (b * M + m[:, None]) * 16 + d[None, :])
    err = tl.load(ERROR + (b * M + m[:, None]) * 16 + d[None, :])
    logz = tl.load(LOGZ + b * M + m)
    lr = tl.load(left) - logz
    la = tl.load(right) - logz
    br = tl.load(left + 1)
    ba = tl.load(right + 1)
    er = libdevice.exp(lr + br)
    ea = libdevice.exp(la + ba)
    dr = tl.where(
        tl.abs(br) < 0.5,
        libdevice.exp(lr) * libdevice.expm1(br),
        er - libdevice.exp(lr),
    )
    da = tl.where(
        tl.abs(ba) < 0.5,
        libdevice.exp(la) * libdevice.expm1(ba),
        ea - libdevice.exp(la),
    )
    den = (1.0 - dr) + da
    cr = tl.load(left[:, None] + 2 + d[None, :])
    ca = tl.load(right[:, None] + 2 + d[None, :])
    pr = tl.load(left[:, None] + 18 + d[None, :])
    pa = tl.load(right[:, None] + 18 + d[None, :])
    delta = (
        da[:, None] * (ca - h)
        + ea[:, None] * pa
        - dr[:, None] * (cr - h)
        - er[:, None] * pr
    ) / den[:, None]
    gain = tl.sum(2.0 * err * delta - delta * delta, 1)
    total = tl.sum(gain, 0) / M
    safe = tl.min((den > 1.0e-7 * (1.0 + tl.abs(da) + tl.abs(dr))).to(tl.int32), 0)
    tl.store(OUT + b * R * A + action, tl.where(safe != 0, total, float("nan")))

@triton.jit
def _grouped_gains(
    CAND,
    H,
    ERROR,
    LOGZ,
    OUT,
    M: tl.constexpr,
    K: tl.constexpr,
    R: tl.constexpr,
    A: tl.constexpr,
    R0: tl.constexpr,
    A0: tl.constexpr,
    GROUP: tl.constexpr = 1,
):
    b = tl.program_id(0)
    group = tl.program_id(1)
    rm = group // triton.cdiv(A, GROUP)
    add = group % triton.cdiv(A, GROUP) * GROUP + tl.arange(0, GROUP)
    m = tl.arange(0, M)
    d = tl.arange(0, 16)
    offset = (b * M + m) * K * 34
    left = CAND + offset + (R0 + rm) * 34
    right = CAND + offset[:, None] + (A0 + tl.minimum(add, A - 1)[None, :]) * 34
    h = tl.load(H + (b * M + m[:, None]) * 16 + d[None, :])
    err = tl.load(ERROR + (b * M + m[:, None]) * 16 + d[None, :])
    logz = tl.load(LOGZ + b * M + m)
    lr = tl.load(left) - logz
    la = tl.load(right) - logz[:, None]
    br = tl.load(left + 1).to(tl.float64)
    ba = tl.load(right + 1).to(tl.float64)
    er = libdevice.exp(lr + br)
    ea = libdevice.exp(la + ba)
    dr = tl.where(
        tl.abs(br) < 0.5,
        libdevice.exp(lr) * libdevice.expm1(br),
        er - libdevice.exp(lr),
    )
    da = tl.where(
        tl.abs(ba) < 0.5,
        libdevice.exp(la) * libdevice.expm1(ba),
        ea - libdevice.exp(la),
    )
    den = (1.0 - dr[:, None]) + da
    cr = tl.load(left[:, None] + 2 + d[None, :])
    ca = tl.load(right[:, :, None] + 2 + d[None, None, :])
    pr = tl.load(left[:, None] + 18 + d[None, :])
    pa = tl.load(right[:, :, None] + 18 + d[None, None, :])
    delta = (
        da[:, :, None] * (ca - h[:, None, :])
        + ea[:, :, None] * pa
        - dr[:, None, None] * (cr - h)[:, None, :]
        - er[:, None, None] * pr[:, None, :]
    ) / den[:, :, None]
    gain = tl.sum(2.0 * err[:, None, :] * delta - delta * delta, 2)
    total = tl.sum(gain, 0) / M
    safe = tl.min((den > 1.0e-7 * (1.0 + tl.abs(da) + tl.abs(dr[:, None]))).to(tl.int32), 0)
    tl.store(OUT + b * R * A + rm * A + add, tl.where(safe != 0, total, float("nan")), add < A)


def page_coefficients(en, heads, compact=False):
    co, a = en['co'], en['A']
    if compact:
        # encode() already rounds both tensors to BF16 on the native path.
        co = co.bfloat16()
        vectors = co[..., :16].transpose(1, 2)
        a = a.bfloat16().permute(0, 2, 1, 3).contiguous()
    else:
        vectors = co[..., :16]
        a = a.permute(0, 2, 3, 1).contiguous()
    coeff = torch.cat((vectors.reshape(heads, -1),
                       co[..., 16].transpose(1, 2).reshape(heads, -1)), dim=1)
    return coeff, a

def shared_states(u, en, z, lm, mask, mapping, k, *, raw=False):
    """Read page coefficients in page-contiguous order and store only the two used mixtures."""
    from local_experiments.video_runtime_v1.reader_layout import reader_kernel
    heads, tiles, probes, pages = z.shape[:4]
    shard = 64
    blocks = triton.cdiv(pages, shard)
    compact_coeff = os.getenv("TRANSFER_READER_COEFF") == "1"
    if (raw and compact_coeff and lm is None and probes in (8, 16)
            and os.getenv("TRANSFER_WARP_READER") == "1"):
        from hot_sm80 import reader_states
        return reader_states(u, en, z, mask, mapping, k)
    co, a = page_coefficients(en, heads, compact=compact_coeff)
    state = z.new_empty((heads * tiles, probes, blocks, 2, 16))
    logs = z.new_empty((heads * tiles, probes, blocks, 2))
    cand = z.new_empty((heads * tiles, probes, k, 34))
    reader_kernel[(heads * tiles * probes, blocks)](
        u, co, a, en['mean'].contiguous(), en['detail'].contiguous(), z, lm,
        mask.contiguous(), mapping.contiguous(), state, logs, cand, tiles, probes,
        pages, k, shard, blocks, True, PACK_CO=True, PACK_A=True, SHARED=True, COMPACT_COEFF=compact_coeff,
        num_warps=4, enable_fp_fusion=False)
    if raw:
        return state, logs, cand
    return state.double(), logs.double(), cand


@triton.jit
def _finite_pools(A, B, OUT):
    # A block covers eight heads' worth of 8 x 16 gains. Only the final
    # reduction boundary matters for the eight-head fallback scope.
    b = tl.program_id(0)
    i = b * 1024 + tl.arange(0, 1024)
    good = (tl.abs(tl.load(A + i)) < float("inf")) & (tl.abs(tl.load(B + i)) < float("inf"))
    tl.store(OUT + b, tl.min(good.to(tl.int32), 0) > 0)


def pools(u, en, z, lm, mask, pairs, *, grouped=False, capture_checks=None, joint=False):
    heads, tiles, m, p = z.shape[:4]
    endpoints = torch.cat([x for pair in pairs for x in pair], -1)
    k = endpoints.size(-1)
    mapping = torch.full_like(mask, -1, dtype=torch.int32)
    mapping.scatter_(
        -1,
        endpoints,
        torch.arange(k, device=z.device, dtype=torch.int32).expand_as(endpoints),
    )
    compact = grouped and os.getenv('TRANSFER_COMPACT_STATES') == '1'
    merge_shards = compact and p <= 1024 and os.getenv('TRANSFER_MERGE_SHARDS') == '1'
    paired = (merge_shards and m == 16 and k == 48 and len(pairs) == 2
              and all((r.size(-1), a.size(-1)) == (8, 16) for r, a in pairs)
              and os.getenv("TRANSFER_PAIR_GAINS") == "1")
    tiled = (paired and lm is None and os.getenv("TRANSFER_TILED_READER") == "1"
             and os.getenv("TRANSFER_READER_COEFF") == "1" and os.getenv("TRANSFER_WARP_READER") == "1")
    if tiled:
        from hot_sm80 import reader_states
        state, logs, cand = reader_states(u, en, z, mask, mapping, k, tiled=True)
    elif merge_shards:
        state, logs, cand = shared_states(u, en, z, lm, mask, mapping, k, raw=True)
    elif compact:
        state, logs, cand = shared_states(u, en, z, lm, mask, mapping, k)
    else:
        state, logs, cand = reader_reduce.reader_reduce(
            u,
            en["co"],
            en["A"],
            en["mean"],
            en["detail"],
            z,
            lm,
            mask,
            mapping,
            k,
            64,
            4,
            True,
            1,
            False,
        )
    # Merge the initial selected and all-exact proxy responses once for both partitions.
    if merge_shards:
        from reader_merge import merge
        h, err, logz = merge(state, logs)
    else:
        weights = logs[:, :, :, :2].softmax(2)
        merged = (weights[..., None] * state[:, :, :, :2]).sum(2)
        h = merged[:, :, 0].contiguous()
        err = (merged[:, :, 1] - h).contiguous()
        logz = logs[:, :, :, 0].logsumexp(2)
    if paired:
        from hot_sm80 import gains
        results = gains(cand, h, err, logz, heads, tiles, tiled=tiled)
    else:
        results = []
        offset = 0
        for r, a in pairs:
            nr, na = r.size(-1), a.size(-1)
            gain = torch.empty((heads, tiles, nr, na), device=z.device, dtype=torch.float64)
            group = 8 if grouped else 1
            kernel = _grouped_gains if grouped else _gains
            kernel[(heads * tiles, nr * triton.cdiv(na, group))](
                cand,
                h,
                err,
                logz,
                gain,
                m,
                k,
                nr,
                na,
                offset,
                offset + nr,
                **({"GROUP": group} if grouped else {}),
                num_warps=4,
                enable_fp_fusion=False,
            )
            results.append(gain)
            offset += nr + na
    if joint:
        if paired and os.getenv("TRANSFER_GROUP_POLICY") == "1":
            flags = torch.empty((heads // 8, tiles), device=z.device, dtype=torch.bool)
            _finite_pools[(flags.numel(),)](*results, flags)
            checks = flags.all(-1)
        else:
            checks = torch.isfinite(torch.cat([x.reshape(heads // 8, -1) for x in results], -1)).all(-1)
        capture_checks.append(checks)
        return results
    finite = torch.isfinite(torch.cat([x.flatten() for x in results])).all()
    if capture_checks is not None:
        capture_checks.append(finite)
        return results
    if not finite.item():
        if lm is None:
            lm = z.logsumexp(-1)
        return [
            reader_reduce.compact_scores(u, en, z, lm, mask, r, a).reshape(
                heads, tiles, r.size(-1), a.size(-1)
            )
            for r, a in pairs
        ]
    return results

def exact_pools(u, en, z, lm, mask, pairs):
    """Reuse exact per-page responses while reproducing each pool's FP64 background."""
    from local_experiments.video_runtime_v1.reader_layout import reader_kernel

    h, t, m, p = z.shape[:4]
    endpoints = torch.cat([x for pair in pairs for x in pair], -1)
    k = endpoints.size(-1)
    split = sum(x.size(-1) for x in pairs[0])
    mapping = torch.full_like(mask, -1, dtype=torch.int32)
    mapping.scatter_(-1, endpoints, torch.arange(k, device=z.device, dtype=torch.int32).expand_as(endpoints))
    # encode() has already rounded these two inputs to BF16. Accumulate the
    # three backgrounds and both swap pools in the same FP64 order as before.
    compact = os.getenv("TRANSFER_FALLBACK_COEFF") == "1"
    shard = reader_reduce.SHARD
    ns = triton.cdiv(p, shard)
    if (compact and shard == 128 and m == 16 and k == 48 and len(pairs) == 2
            and all((r.size(-1), a.size(-1)) == (8, 16) for r, a in pairs)
            and os.getenv("TRANSFER_PRECISE_READER") == "1"
            and os.getenv("TRANSFER_DEFER_RETRY") == "1"
            and os.getenv("TRANSFER_SHORT_RETRY") == "1"):
        from retry_scores import paired
        scores = paired(u, en, z, lm, mask, mapping, ns)
        if scores is not None:
            return scores
    state = torch.empty((h*t, m, ns, 2, 3, 16), device=z.device, dtype=torch.float64)
    logs = state.new_empty((h*t, m, ns, 2, 4))
    cand = state.new_empty((h*t, m, k, 34))
    if (compact and shard == 128 and m in (8, 16)
            and os.getenv("TRANSFER_PRECISE_READER") == "1"):
        from hot_sm80 import precise
        precise(u, en, z, lm, mask, mapping, state, logs, cand, split)
    else:
        co, a = page_coefficients(en, h, compact=compact)
        reader_kernel[(h*t*m, ns)](
            u.contiguous(), co, a, en['mean'].contiguous(), en['detail'].contiguous(),
            z.contiguous(), lm.contiguous(), mask.contiguous(), mapping, state, logs, cand,
            t, m, p, k, shard, ns, False, PACK_CO=True, PACK_A=True, SECOND=split, COMPACT_COEFF=compact,
            num_warps=reader_reduce.WARPS, enable_fp_fusion=False)
    reduce_pool = reader_reduce.compact_from_states
    if os.getenv("TRANSFER_DEFER_RETRY") == "1":
        from retry_scores import compact as reduce_pool
    results = []
    for part, (r, add) in enumerate(pairs):
        offset = split if part else 0
        nr, na = r.size(-1), add.size(-1)
        result = reduce_pool(
            state.select(3, part).contiguous(), logs.select(3, part).contiguous(),
            cand[:, :, offset:offset+nr+na].contiguous(), nr, na)
        results.append(result.reshape(h, t, nr, na))
    return results
