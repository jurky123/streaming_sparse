"""Replay the native masked-tail summary using reusable CUDA Graph staging buffers."""

from types import SimpleNamespace

import math
import os

import torch
from summary import build
from local_experiments.review_v1.ops import Summary, haar

_graphs = {}
_weight_names = (
    "bank",
    "group_v",
    "group_gate",
    "pool_k",
    "pool_v",
    "pool_feature",
    "basis",
)


@torch.inference_mode()
def summarize_tail(model, keys, values, valid, current, count):
    # Staging is stream-local. Later tails can reuse a graph within the same history.
    stream = torch.cuda.current_stream(keys.device)
    use_eight = count == 8 and keys.size(0) == 40 and os.getenv("TRANSFER_TAIL8") == "1"
    short = (use_eight and current and os.getenv("TRANSFER_SHORT_TAIL") == "1"
             and os.getenv("TRANSFER_TAIL_STATS") == "1"
             and not torch.backends.cuda.matmul.allow_tf32)
    history = (not current and count in (8, 16, 24, 48) and keys.shape[0] in (24, 40)
               and os.getenv("TRANSFER_HISTORY_TAIL") == "1"
               and not torch.backends.cuda.matmul.allow_tf32)
    signature = (
        keys.device,
        stream.cuda_stream,
        keys.shape[0],
        keys.dtype,
        count,
        current,
        torch.backends.cuda.matmul.allow_tf32,
        use_eight, short, history,
        os.getenv("TRANSFER_TAIL_STATS"),
    )
    weights = [getattr(model, name) for name in _weight_names]
    inputs = [keys, values, *weights]
    cached = _graphs.get(signature)
    stage = keys.size(2) < 64
    if cached is None:
        if stage:
            valid = torch.arange(64, device=keys.device)[None] < count
            buffers = [x.new_zeros((x.size(0), 1, 64, 128)) for x in inputs[:2]]
            buffers.extend(w.contiguous().clone() for w in weights)
        else:
            buffers = [x.contiguous().clone() for x in inputs]
        params = SimpleNamespace(**dict(zip(_weight_names, buffers[2:])))
        matrix = haar(keys)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            if short:
                out = _short_current(params, buffers[0], buffers[1], matrix)
            elif history:
                out = _short_history(params, buffers[0], buffers[1], valid, count, matrix)
            elif use_eight:
                out = _tail8(params, buffers[0], buffers[1], current, matrix)
            else:
                out, _ = build(
                    params,
                    buffers[0],
                    buffers[1],
                    valid,
                    int(current),
                    haar_matrix=matrix,
                )
        cached = buffers, graph, out, (valid, matrix)
        _graphs[signature] = cached
    buffers, graph, out, _valid = cached
    # The zero tail of the stream-local graph buffer is fixed by count.
    dst = [buffers[0][:, :, :count], buffers[1][:, :, :count], *buffers[2:]] if stage else buffers
    torch._foreach_copy_(dst, inputs)
    graph.replay()
    return Summary(
        *(getattr(out, name).clone() for name in Summary.__dataclass_fields__)
    )


def _tail8(model, keys, values, current, matrix):
    """Eight valid tokens. Retain all four groups for the Reader input."""
    # keys/values were zero-padded to 64 tokens by summarize().
    k, v = keys.float(), values.float()
    km = k.sum(2, keepdim=True) * 0.125
    vm = v.sum(2, keepdim=True) * 0.125
    projection = torch.einsum("hptd,hrd->hptr", k - km, model.bank) / math.sqrt(128)
    projection[:, :, 8:] = 0.0

    def normalize(x):
        rms = (x.square().sum((2, 3), keepdim=True) / 256).sqrt()
        return x / rms.clamp_min(1.0e-6)

    feature = normalize(projection)
    if not current:
        vp = torch.einsum("hptd,hdr->hptr", v, model.group_v)
        projection[:, :, 8:] = -torch.inf
        a = projection.softmax(2)
        response = normalize(a * 8.0 * (vp - (a * vp).sum(2, keepdim=True)))
        feature = feature + 0.1 * model.group_gate.tanh()[:, None, None] * response
    h = k.size(0)
    kg, vg = k.view(h, 4, 16, 128), v.view(h, 4, 16, 128)
    kg0 = kg - km
    vg0 = vg - vm
    # Keep H*4 batches. H alone changes the cuBLAS reduction for the 128-D dots.
    z = torch.einsum("hgtd,hgd->hgt", kg0, model.pool_k)
    z += torch.einsum("hgtd,hgd->hgt", vg0, model.pool_v)
    z = z[:, 0].contiguous()
    z += torch.bmm(feature[:, 0, :16], model.pool_feature[:, 0, :, None]).squeeze(-1)
    z[:, 8:] = 0.0
    z = 2 * ((z - z.sum(-1, keepdim=True) * 0.125) * 0.5).tanh()
    z[:, 8:] = -10000.0
    pool = z.softmax(-1)
    # Sum with the same [H,1,4,16,128] shape as the original, including zero lanes.
    first = pool[:, None, :, None]
    pk = (first * kg).sum(2)[:, 0:1]
    pv = (first * vg).sum(2)[:, 0:1]
    pk = torch.cat((pk - pk + km[:, 0], (km[:, 0] - pk).expand(-1, 3, -1)), 1)[
        :, None
    ].bfloat16()
    pv = torch.cat((pv, vm[:, 0].expand(-1, 3, -1)), 1)[:, None]
    mean = vm.squeeze(2).bfloat16()
    detail, approx = _reconstruct(model, matrix, pv, mean)
    if os.getenv("TRANSFER_TAIL_STATS") == "1":
        return _statistics(keys, values, km, vm, pk, mean, detail, approx)
    stats = k.new_zeros(h, 1, 4, 12)
    kg0 = kg0[:, 0].contiguous()
    vg0 = vg0[:, 0].contiguous()
    kg0[:, 8:] = 0.0
    vg0[:, 8:] = 0.0
    stats[:, 0, 0, :8] = (kg0.square().sum(1) / 8).unflatten(-1, (8, 16)).mean(-1)
    x = pk.float()
    x[:, :, 0] -= km[:, :, 0]
    stats[..., 8] = x.norm(dim=-1)
    approx[:, :, 0] -= vm[:, :, 0]
    stats[..., 9] = approx.norm(dim=-1)
    stats[:, 0, 0, 10] = (vg0.square().sum((1, 2)) / 8).sqrt()
    stats[:, :, 0, 11] = (vm.squeeze(2) - mean.float()).norm(dim=-1)
    stats[:, :, 1, 11] = v.norm(dim=-1).amax(-1)
    return Summary(pk, mean, detail, stats.bfloat16())


def inline_current(model, keys, values, out):
    """Write the last eight token-major rows directly to the current summary."""
    from hot_sm80 import launch

    h = keys.size(2)
    stride = out.mean.stride(0) // 128
    if not hasattr(model, "_inline_basis"):
        model._inline_basis = model.basis.bfloat16().float().contiguous()
    basis = model._inline_basis
    km = model.bank.new_empty(h, 128)
    pv = model.bank.new_empty(h, 4, 128)
    launch("inline_pool8", (keys, values, model.bank, model.pool_k, model.pool_v,
                            model.pool_feature, km, pv, out.keys, out.mean), h, stride)
    code = torch.bmm(pv, basis)
    launch("inline_stats8", (keys, values, km, pv, out.keys, code, basis,
                             out.detail, out.stats), h, stride)


def _short_current(model, keys, values, matrix):
    """Eight current tokens. Keep the same cuBLAS dot products for pooling."""
    from hot_sm80 import launch

    h = keys.size(0)
    empty = model.bank.new_empty
    km, vm = empty(h, 1, 1, 128), empty(h, 1, 1, 128)
    kg, vg = empty(h, 4, 16, 128), empty(h, 4, 16, 128)
    feature = empty(h, 16, 32)
    launch("front8", (keys, values, model.bank, km, vm, kg, vg, feature), h)
    zk = torch.einsum("hgtd,hgd->hgt", kg, model.pool_k)
    zv = torch.einsum("hgtd,hgd->hgt", vg, model.pool_v)
    zf = torch.bmm(feature, model.pool_feature[:, 0, :, None])
    pk = keys.new_empty(h, 1, 4, 128)
    pv = empty(h, 1, 4, 128)
    mean = keys.new_empty(h, 1, 128)
    launch("pool8", (keys, values, km, vm, zk, zv, zf, pk, pv, mean), h)
    detail, approx = _reconstruct(model, matrix, pv, mean)
    return _statistics(keys, values, km, vm, pk, mean, detail, approx)


def _reconstruct(model, matrix, pv, mean):
    basis = model.basis.bfloat16().float()
    code = torch.einsum("hpgd,hdk->hpgk", pv, basis)
    detail = (torch.einsum("ag,hpgk->hpak", matrix, code) / 4).bfloat16()
    approx = mean.float()[:, :, None] + torch.einsum(
        "ag,hpak,hdk->hpgd", matrix, detail.float(), basis
    )
    return detail, approx


def _statistics(keys, values, km, vm, pk, mean, detail, approx):
    h = keys.size(0)
    from hot_sm80 import launch
    stats = pk.new_empty((h, 1, 4, 12))
    launch("tail8_stats", (keys, values, km, vm, pk, approx.contiguous(), stats), h)
    return Summary(pk, mean, detail, stats)


def _short_history(model, keys, values, valid, count, matrix):
    from hot_sm80 import launch

    h = keys.size(0)
    empty = model.bank.new_empty
    km, vm = empty(h, 1, 1, 128), empty(h, 1, 1, 128)
    ka, va = empty(h, 1, 4, 128), empty(h, 1, 4, 128)
    kg, vg = empty(h, 4, 16, 128), empty(h, 4, 16, 128)
    projection, vp = empty(h, 1, 64, 32), empty(h, 1, 64, 32)
    args = keys, values, model.bank, model.group_v, km, vm, ka, va, kg, vg, projection, vp
    launch("part_center", args, h, count)
    # The response uses the same masked softmax and V weighting as summary.build().
    prob = projection.masked_fill(~valid[None, :, :, None], -torch.inf).softmax(2)
    response = prob * count * (vp - (prob * vp).sum(2, keepdim=True))
    feature = empty(h, 1, 64, 32)
    launch("part_scale", (projection, response, model.group_gate, feature), h, count)
    zk = torch.einsum("hgtd,hgd->hgt", kg, model.pool_k)
    zv = torch.einsum("hgtd,hgd->hgt", vg, model.pool_v)
    if count == 8:
        # Match the original eight-token GEMV batch size.
        zf = torch.bmm(feature[:, 0, :16], model.pool_feature[:, 0, :, None])
        zf = torch.nn.functional.pad(zf.squeeze(-1), (0, 48))
    else:
        zf = torch.einsum("hpgtr,hgr->hpgt", feature.unflatten(2, (4, 16)), model.pool_feature)
    pk = keys.new_empty(h, 1, 4, 128)
    pv = empty(h, 1, 4, 128)
    mean = keys.new_empty(h, 1, 128)
    launch("part_pool", (keys, values, km, vm, zk, zv, zf, pk, pv, mean), h, count)
    detail, approx = _reconstruct(model, matrix, pv, mean)
    stats = pk.new_empty(h, 1, 4, 12)
    launch("part_stats", (keys, values, ka, va, vm, pk, approx.contiguous(), stats), h, count)
    return Summary(pk, mean, detail, stats)
