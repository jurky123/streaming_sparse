"""Natural Page64 reference for variable-length anchor/history/current partitions."""

import math

import torch

from local_experiments.review_v1.ops import Summary, haar


def build(model, keys, values, valid, current_pages, *, haar_matrix=None):
    # H,P,64,D. All means, variances, softmaxes and ranges exclude padding.
    k = keys.float()
    v = values.float()
    weight = valid[None, :, :, None]
    count = weight.sum(2, keepdim=True)
    km = (k * weight).sum(2, keepdim=True) / count
    vm = (v * weight).sum(2, keepdim=True) / count
    projection = torch.einsum("hptd,hrd->hptr", k - km, model.bank) / math.sqrt(128)

    def normalize(x):
        rms = (
            (x.square() * weight).sum((2, 3), keepdim=True) / (count * x.size(-1))
        ).sqrt()
        return x / rms.clamp_min(1e-6)

    feature = normalize(projection)
    vp = torch.einsum("hptd,hdr->hptr", v, model.group_v)
    attn = projection.masked_fill(~weight, -torch.inf).softmax(2)
    response = normalize(attn * count * (vp - (attn * vp).sum(2, keepdim=True)))
    historical = torch.arange(k.size(1), device=k.device) < k.size(1) - current_pages
    feature = (
        feature
        + historical[None, :, None, None]
        * 0.1
        * model.group_gate.tanh()[:, None, None]
        * response
    )
    shape = (*k.shape[:2], 4, 16, 128)
    kg, vg = k.reshape(shape), v.reshape(shape)
    wg = weight.unflatten(2, (4, 16))
    size = wg.sum(3).clamp_min(1)
    kmean = (kg * wg).sum(3) / size
    vmean = (vg * wg).sum(3) / size
    z = torch.einsum("hpgtd,hgd->hpgt", kg - kmean.unsqueeze(3), model.pool_k)
    z += torch.einsum("hpgtd,hgd->hpgt", vg - vmean.unsqueeze(3), model.pool_v)
    z += torch.einsum(
        "hpgtr,hgr->hpgt", feature.unflatten(2, (4, 16)), model.pool_feature
    )
    present = wg.squeeze(-1)
    z = 2 * ((z - (z * present).sum(-1, keepdim=True) / size) / 2).tanh()
    pool = z.masked_fill(~present, -10000).softmax(-1) * present
    pk = (pool[..., None] * kg).sum(3)
    pv = (pool[..., None] * vg).sum(3)
    sizes = valid.reshape(-1, 4, 16).sum(-1)
    fraction = (sizes / sizes.sum(-1, keepdim=True))[None, :, :, None]
    pk = (pk - (pk * fraction).sum(2, keepdim=True) + km).bfloat16()
    mean = vm.squeeze(2).bfloat16()
    basis = model.basis.bfloat16().float()
    # Empty quadrants contribute no mass. Fill their value with the page mean.
    pv = torch.where((sizes > 0)[None, :, :, None], pv, vm)
    code = torch.einsum("hpgd,hdk->hpgk", pv, basis)
    if haar_matrix is None:
        haar_matrix = haar(k)
    detail = (torch.einsum("ag,hpgk->hpak", haar_matrix, code) / 4).bfloat16()
    approx = mean.float()[:, :, None] + torch.einsum(
        "ag,hpak,hdk->hpgd", haar_matrix, detail.float(), basis
    )
    stats = k.new_zeros(k.size(0), k.size(1), 4, 12)
    stats[..., :8] = (
        (((kg - kmean.unsqueeze(3)).square() * wg).sum(3) / size)
        .unflatten(-1, (8, 16))
        .mean(-1)
    )
    stats[..., 8] = (kmean - pk.float()).norm(dim=-1)
    stats[..., 9] = (vmean - approx).norm(dim=-1)
    stats[..., 10] = (
        ((vg - vmean.unsqueeze(3)).square() * wg).sum((3, 4)) / size.squeeze(-1)
    ).sqrt()
    stats[:, :, 0, 11] = (vm.squeeze(2) - mean.float()).norm(dim=-1)
    stats[:, :, 1, 11] = v.norm(dim=-1).masked_fill(~valid[None], 0).amax(-1)
    return Summary(pk, mean, detail, stats.bfloat16()), sizes


def page_terms(q, k, v, valid, s, sizes, basis):
    """Return exact and compressed per-page log masses and conditional outputs."""
    z = torch.einsum("hqd,hptd->hqpt", q.float(), k.float()) / math.sqrt(128)
    z = z.masked_fill(~valid[None, None], -torch.inf)
    logz = z.logsumexp(-1)
    exact = torch.einsum("hqpt,hptd->hqpd", z.softmax(-1), v.float())
    logits = torch.einsum("hqd,hprd->hqpr", q.float(), s.keys.float()) / math.sqrt(128)
    logits = logits + sizes.float().log()[None, None]
    logsummary = logits.logsumexp(-1)
    rep = s.mean.float()[:, :, None] + torch.einsum(
        "ar,hpak,hdk->hprd", haar(q), s.detail.float(), basis.bfloat16().float()
    )
    approx = torch.einsum("hqpr,hprd->hqpd", logits.softmax(-1), rep)
    return logz, exact, logsummary, approx


def risk_features(q, s, sizes):
    """Four deployed Risk features per probe, using real subgroup multiplicities."""
    q = q.float()
    logits = torch.einsum("hqd,hprd->hqpr", q, s.keys.float()) / math.sqrt(128)
    prob = (
        (logits + sizes.float().log()[None, None])
        .flatten(2)
        .softmax(-1)
        .reshape_as(logits)
    )
    alpha = prob.sum(-1)
    st = s.stats.float()
    q2 = q.square().unflatten(-1, (8, 16)).sum(-1) / 128
    u = torch.einsum("hqg,hprg->hqpr", q2, st[..., :8]).clamp_min(0)
    beta = (q.norm(dim=-1) / math.sqrt(128))[:, :, None, None] * st[:, None, :, :, 8]
    bp = st[:, :, 1, 11]
    c = (bp + bp.amax(1, keepdim=True))[:, None]
    uniform = sizes / sizes.sum(-1, keepdim=True)
    x0 = alpha * st[:, None, :, 0, 11] + (
        (prob - alpha[..., None] * uniform).abs() * st[:, None, :, :, 9]
    ).sum(-1)
    x1 = (prob * u.sqrt() * st[:, None, :, :, 10]).sum(-1)
    x2 = c * (prob * beta).sum(-1)
    x3 = c * (prob * (u + beta.square())).sum(-1)
    return torch.stack((x0, x1, x2, x3), -1)
