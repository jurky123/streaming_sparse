"""Hopper split-K exact-page + summary attention on the resident KV layout.

Same Page64/Q64/R4/full-mean/rank8 algorithm as the conditional-budget
intersection. No packed duplicate of historical KV, routing change, or sparse
clean policy. Each partition accumulates exact and omitted-summary mass in one
online softmax; a small reduction combines partitions and projects rank8 once.
BF16 inputs, two-term BF16 probability AV, FP32 accumulators and partials.
The changed reduction order requires numerical and closed-loop acceptance.
"""
import torch
import triton as tr
import triton.language as tl


@tr.jit
def _av(prob, value):
    hi = prob.to(tl.bfloat16)
    lo = (prob - hi.to(tl.float32)).to(tl.bfloat16)
    return tl.dot(hi, value) + tl.dot(lo, value)


@tr.jit
def _partial(Q, K, V, IDS, KEY, MEAN, DETAIL, PART, LSE,
             N: tl.constexpr, H: tl.constexpr, P: tl.constexpr,
             HP: tl.constexpr, COUNT: tl.constexpr, SPLITS: tl.constexpr,
             EXACT_BLOCK: tl.constexpr, TMA: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    split = tl.program_id(2)
    rows = tile * 64 + tl.arange(0, 64)
    d = tl.arange(0, 128)
    token = tl.arange(0, EXACT_BLOCK)
    rank = tl.arange(0, 16)
    q = tl.load(Q + (rows[:, None] * H + head) * 128 + d[None, :])
    mx = tl.full((64,), -1.e30, tl.float32)
    den = tl.zeros((64,), tl.float32)
    accum = tl.zeros((64, 128), tl.float32)
    code = tl.zeros((64, 16), tl.float32)
    lut = IDS + (head * (N // 64) + tile) * COUNT

    # Partition the actual selected page list, never compute discarded raw KV.
    per_block: tl.constexpr = EXACT_BLOCK // 64
    groups: tl.constexpr = tr.cdiv(COUNT, per_block)
    span: tl.constexpr = tr.cdiv(groups, SPLITS)
    for group in range(split * span, tl.minimum((split + 1) * span, groups)):
        if TMA:
            tl.static_assert(EXACT_BLOCK == 64)
            page = tl.load(lut + group)
            k = tl.trans(tl._experimental_descriptor_load(K, [page * 64, head * 128], [64, 128], tl.bfloat16))
            v = tl._experimental_descriptor_load(V, [page * 64, head * 128], [64, 128], tl.bfloat16)
        else:
            slot = group * per_block + token // 64
            page = tl.load(lut + slot, slot < COUNT, 0)
            tokens = page * 64 + token % 64
            k = tl.load(K + (tokens[None, :] * H + head) * 128 + d[:, None], slot[None, :] < COUNT, 0)
            v = tl.load(V + (tokens[:, None] * H + head) * 128 + d[None, :], slot[:, None] < COUNT, 0)
        z = tl.dot(q, k) * 0.12751743082459868
        if EXACT_BLOCK > 64:
            z = tl.where(slot[None, :] < COUNT, z, -float('inf'))
        nm = tl.maximum(mx, tl.max(z, 1))
        fade = tl.exp2(mx - nm)
        prob = tl.exp2(z - nm[:, None])
        accum = tl.fma(accum, fade[:, None], _av(prob, v))
        den = tl.fma(den, fade, tl.sum(prob, 1))
        mx = nm

    # Every partition must exclude the entire exact set, not just its own part.
    slots = tl.arange(0, tr.next_power_of_2(COUNT))
    ids = tl.load(lut + slots, slots < COUNT, 0)
    bits = tl.where(slots < COUNT, 1 << (ids % 32), 0).to(tl.uint32)
    words = tl.sum(tl.where(tl.arange(0, 16)[:, None] == ids[None, :] // 32,
                           bits[None, :], 0), 1)
    reps = tl.arange(0, 64)
    pages = tl.arange(0, 16)
    rr = tl.arange(0, 4)
    tail_span: tl.constexpr = tr.cdiv(tr.cdiv(P, 16), SPLITS)
    for block in range(split * tail_span, tl.minimum((split + 1) * tail_span, tr.cdiv(P, 16))):
        rep = block * 64 + reps
        page = block * 16 + pages
        word = tl.sum(tl.where(tl.arange(0, 16) == block // 2, words, 0), 0)
        omitted = ((word >> (rep // 4 % 32)) & 1) == 0
        keys = tl.load(KEY + (head * HP * 4 + rep[None, :]) * 128 + d[:, None],
                       rep[None, :] < P * 4, 0)
        # One representative describes 16 tokens. Include its mass before
        # combining exact and summary contributions in the common softmax.
        z = tl.dot(q, keys) * 0.12751743082459868 + 4.
        z = tl.where((rep[None, :] < P * 4) & omitted[None, :], z, -float('inf'))
        nm = tl.maximum(mx, tl.max(z, 1))
        fade = tl.exp2(mx - nm)
        prob = tl.exp2(z - nm[:, None])
        w = tl.reshape(prob, (64, 16, 4))
        alpha = tl.sum(w, 2)
        c0 = tl.sum(w * tl.where(rr < 2, 1., -1.)[None, None, :], 2)
        c1 = tl.sum(w * tl.where(rr % 2 == 0, 1., -1.)[None, None, :], 2)
        c2 = tl.sum(w * tl.where((rr == 0) | (rr == 3), 1., -1.)[None, None, :], 2)
        mean = tl.load(MEAN + (head * HP + page[:, None]) * 128 + d[None, :], page[:, None] < P, 0)
        off = ((head * HP + page[:, None]) * 3) * 8 + rank[None, :]
        valid = (page[:, None] < P) & (rank[None, :] < 8)
        a = tl.load(DETAIL + off, valid, 0)
        b = tl.load(DETAIL + off + 8, valid, 0)
        c = tl.load(DETAIL + off + 16, valid, 0)
        accum = accum * fade[:, None] + _av(alpha, mean)
        code = code * fade[:, None] + _av(c0, a) + _av(c1, b) + _av(c2, c)
        den = den * fade + tl.sum(prob, 1)
        mx = nm

    safe = tl.maximum(den, 1.e-30)
    base = ((split * H + head) * N + rows[:, None]) * 144
    tl.store(PART + base + d[None, :], accum / safe[:, None])
    tl.store(PART + base + 128 + rank[None, :], code / safe[:, None])
    tl.store(LSE + (split * H + head) * N + rows,
             tl.where(den > 0, mx + tl.log2(safe), -float('inf')))


@tr.jit
def _reduce(PART, LSE, BASIS, OUT, N: tl.constexpr, H: tl.constexpr, SPLITS: tl.constexpr):
    rows = tl.program_id(0) * 16 + tl.arange(0, 16)
    head = tl.program_id(1)
    splits = tl.arange(0, tr.next_power_of_2(SPLITS))
    logs = tl.load(LSE + (splits[:, None] * H + head) * N + rows[None, :], splits[:, None] < SPLITS, -float('inf'))
    mx = tl.max(logs, 0)
    d = tl.arange(0, 128)
    r = tl.arange(0, 16)
    accum = tl.zeros((16, 128), tl.float32)
    code = tl.zeros((16, 16), tl.float32)
    den = tl.zeros((16,), tl.float32)
    for split in range(SPLITS):
        lse = tl.load(LSE + (split * H + head) * N + rows)
        weight = tl.exp2(lse - mx)
        base = ((split * H + head) * N + rows[:, None]) * 144
        value = tl.load(PART + base + d[None, :])
        detail = tl.load(PART + base + 128 + r[None, :])
        accum = accum + weight[:, None] * value
        code = code + weight[:, None] * detail
        den = den + weight
    code = code / den[:, None]
    basis = tl.load(BASIS + (head * 128 + d[None, :]) * 8 + r[:, None], r[:, None] < 8, 0)
    basis = basis.to(tl.bfloat16).to(tl.float32)
    result = accum / den[:, None] + tl.dot(code, basis, input_precision='tf32x3')
    tl.store(OUT + (rows[:, None] * H + head) * 128 + d[None, :], result)


@torch.no_grad()
def attention(q, k, v, summary, basis, ids, workspace, *, splits=2, warps=4, stages=2, exact_block=64, tma=False):
    """Explicit SM90 candidate. The caller's exact page LUT is used unchanged."""
    if torch.cuda.get_device_capability(q.device) != (9, 0):
        raise ValueError('sm90_attention requires a Hopper SM90 GPU')
    if q.dtype != torch.bfloat16 or k.dtype != q.dtype or v.dtype != q.dtype:
        raise ValueError('BF16 Q/K/V required')
    b, n, h, d = q.shape
    p = k.shape[1] // 64
    count = ids.shape[-1]
    if b != 1 or d != 128 or n == 0 or n % 64 or not 1 <= p <= 512:
        raise ValueError('Expected batch1, D128, Q64 and at most 512 pages')
    if not (q.is_contiguous() and k.is_contiguous() and v.is_contiguous() and ids.is_contiguous()):
        raise ValueError('Resident token-major contiguous KV and contiguous LUT required')
    if ids.shape != (h, n // 64, count) or ids.dtype != torch.int32 or not 1 <= count <= p:
        raise ValueError('Expected int32 [head,query_tile,exact_count] LUT')
    if splits not in (1, 2, 4, 8) or warps not in (4, 8) or exact_block not in (64, 128):
        raise ValueError('Unsupported partition/warp count')
    if k.shape != (1, p*64, h, d) or v.shape != k.shape:
        raise ValueError('Expected [1,pages*64,heads,128] resident KV')
    if tma and exact_block != 64:
        raise ValueError('One TMA load addresses one selected page')
    hp = summary.mean.stride(0) // 128
    for tensor, tail in ((summary.keys,(4,128)),(summary.mean,(128,)),(summary.detail,(3,8))):
        page_stride = tail[0] if len(tail)==1 else tail[0]*tail[1]
        inner_strides = (1,) if len(tail)==1 else (tail[1],1)
        if (tensor.shape != (h,p,*tail) or tensor.dtype != q.dtype or tensor.device != q.device
            or tensor.stride() != (hp*page_stride,page_stride,*inner_strides)):
            raise ValueError('Summary fields must use the same page capacity and contiguous page rows')
    if basis.shape != (h,128,8) or any(x.device != q.device for x in (k,v,basis,ids)):
        raise ValueError('Expected a rank8 basis and all arguments on the query device')
    keys, values = k, v
    if tma:
        from triton.tools.experimental_descriptor import create_2d_tma_descriptor
        if not hasattr(workspace, 'sm90_descriptors'):
            workspace.sm90_descriptors = {}
        key = (q.device, k.data_ptr(), v.data_ptr(), p, h)
        if key not in workspace.sm90_descriptors:
            workspace.sm90_descriptors[key] = tuple(create_2d_tma_descriptor(
                x.data_ptr(), p*64, h*128, 64, 128, 2) for x in (k,v))
        keys, values = workspace.sm90_descriptors[key]
    part = workspace.tensor('sm90_partial', (splits, h, n, 144), q.device, torch.float32)
    lse = workspace.tensor('sm90_lse', (splits, h, n), q.device, torch.float32)
    out = workspace.tensor('sm90_output', q.shape, q.device, q.dtype)
    kernel = _partial[(n // 64, h, splits)](q, keys, values, ids, summary.keys, summary.mean, summary.detail,
                                  part, lse, n, h, p, hp, count, splits, exact_block, tma,
                                  num_warps=warps, num_stages=stages, enable_fp_fusion=False)
    workspace.sm90_kernel = kernel
    _reduce[(n // 16, h)](part, lse, basis.contiguous(), out, n, h, splits,
                         num_warps=4, enable_fp_fusion=False)
    return out
