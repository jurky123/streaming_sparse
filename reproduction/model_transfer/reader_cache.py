"""Reuse the frozen full-window page encoding between steps of a single chunk."""

import torch
from torch.nn import functional as F
from local_experiments.review_v1.ops import haar
from hot_sm80 import coefficients, launch


def projection_weights(reader, phi):
    # These widths pick the same FP32 reduction order as the full-window
    # A100 GEMMs. Only the real output channels feed the original GELU.
    r, a = reader.page[0], phi.page[0]
    last = phi.page[2]
    first = (
        F.pad(torch.cat((r.weight, a.weight)), (0, 0, 0, 128)),
        F.pad(torch.cat((r.bias, a.bias)), (0, 128)),
    )
    second = F.pad(last.weight, (0, 0, 0, 64)), F.pad(last.bias, (0, 64))
    return first, second


def current_codes(s, reader, weights):
    h, p = s.mean.shape[:2]
    features = s.mean.new_empty((h * p, 712), dtype=torch.float32)
    src = [x.contiguous() for x in (s.keys, s.mean, s.detail, s.stats)]
    launch("reader_features", (*src, features), h * p)
    first, second = weights
    hidden = F.gelu(F.linear(features, *first)[:, :128].contiguous())
    c = reader.page[2](hidden[:, :64].contiguous())
    a = F.linear(hidden[:, 64:].contiguous(), *second)[:, :32]
    return c.reshape(h, p, 5, 17).bfloat16(), a.reshape(h, p, 8, 4).bfloat16()


def encode(rt, layer, layout, s, basis, rep):
    if not hasattr(rt, "_encoding_weights"):
        rt._encoding_weights = projection_weights(rt.reader, rt.phi)
        rt._encoding_haar = haar(rep)
    if not hasattr(rt, "_encoded_pages"):
        rt._encoded_pages = {}
    chunk = rt.history[layer][0]
    past = sum(layout.pages[:2])
    cached = rt._encoded_pages.get(layer)
    matrix = rt._encoding_haar
    if cached is None or cached[0] != chunk:
        co, a = coefficients(s, rt.reader, rt.phi)
        z = rep @ basis[:, None]
        detail = torch.einsum("ar,hprd->hpad", matrix, z) / 4
        values = co, a, z.mean(2), detail
        rt._encoded_pages[layer] = chunk, values
        return values

    co, a = current_codes(s.slice(past, None), rt.reader, rt._encoding_weights)
    z = rep[:, -layout.pages[-1]:].contiguous() @ basis[:, None]
    if z.size(0) == 40:
        # The 14B full-window einsum sums adjacent pairs before combining.
        terms = z[:, :, None] * matrix[..., None]
        x, y, u, v = terms.unbind(3)
        detail = ((x + y) + (u + v)) / 4
    else:
        detail = torch.einsum("ar,hprd->hpad", matrix, z) / 4
    for dst, src in zip(cached[1], (co, a, z.mean(2), detail)):
        dst[:, past:].copy_(src)
    return cached[1]
