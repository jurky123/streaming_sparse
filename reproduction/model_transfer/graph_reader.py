"""CUDA Graph replay for frozen, eight-head swap scoring with native fallback scopes."""
import copy
import os

import torch
from local_experiments.review_v1.ops import Summary, haar
from profiling.module_ablation.latent_policy.pair import Swap
from multihead_correction import correct


def logits_buffer(rt, layout, device):
    """Reuse the graph's FP32 input only on its own stream and window shape."""
    cache = getattr(rt, '_correction_graph', None)
    if cache is not None and cache[0][:2] == (layout, torch.cuda.current_stream(device).cuda_stream):
        return cache[1][cache[8]].flatten(1, 2).flatten(2, 3)
    return None


def reuse_pages(rt, layer, layout, heads):
    return (os.getenv("TRANSFER_PAGE_ENCODING") == "1" and
            os.getenv("TRANSFER_READER_FEATURES") == "1" and layer in rt.history
            and (heads, layout.pages) in ((24, (14, 317, 110)), (40, (25, 419, 74)))
            and not torch.backends.cuda.matmul.allow_tf32)


def decoded_slice(rt, layer, layout, s):
    """Only reconstruct changed values when the Reader uses its cached history."""
    cached = getattr(rt, "_encoded_pages", {}).get(layer)
    if (cached is not None and rt.compact_reader and rt.batch_reader_policy
            and rt.shared_reader and rt.candidate_observer is None
            and type(rt.scorer) is Swap and rt.scorer.model is not None and rt.scorer.counts is None
            and os.getenv("TRANSFER_GRAPH_READER") == "1"
            and reuse_pages(rt, layer, layout, s.mean.size(0)) and cached[0] == rt.history[layer][0]):
        return s.slice(sum(layout.pages[:2]), None)
    return s


@torch.inference_mode()
def graph_correct(rt, layer, step, layout, summary, basis, rep, ids, risk, probes, logits):
    if type(rt.scorer) is not Swap or rt.scorer.model is None or rt.scorer.counts is not None:
        return correct(rt, layer, step, layout, summary, basis, rep, ids, risk, probes, logits)
    fields = Summary.__dataclass_fields__
    params = rt.scorer.model[int(step)]
    reuse = reuse_pages(rt, layer, layout, ids.size(0))
    encoding = None
    if reuse:
        from reader_cache import encode
        encoding = encode(rt, layer, layout, summary, basis, rep)
        pages = list(encoding)
    else:
        pages = [*(getattr(summary, k) for k in fields), basis, rep]
    inputs = [*pages, ids, risk, probes, logits, *params]
    z_index = len(pages) + 3
    stream = torch.cuda.current_stream(ids.device)
    signature = (layout, stream.cuda_stream, rt.budget_fraction, rt.current_share, rt.special_heads,
                 rt.depth, torch.backends.cuda.matmul.allow_tf32, os.getenv('TRANSFER_COMPACT_STATES'),
                 os.getenv('TRANSFER_INLINE_MASS'), os.getenv('TRANSFER_PAGE_TOPK'), os.getenv('TRANSFER_MERGE_SHARDS'),
                 os.getenv('TRANSFER_READER_COEFF'), os.getenv('TRANSFER_COMPACT_POLICY'), os.getenv('TRANSFER_POLICY_FEATURES'),
                 os.getenv('TRANSFER_READER_FEATURES'), os.getenv('TRANSFER_WARP_READER'),
                 os.getenv('TRANSFER_PAIR_GAINS'), os.getenv('TRANSFER_QUERY_GRID'),
                 os.getenv('TRANSFER_JOINT_READER'), reuse, os.getenv('TRANSFER_WARP_FOLD'),
                 os.getenv('TRANSFER_WARP_GAINS'), os.getenv('TRANSFER_TILED_READER'),
                 os.getenv('TRANSFER_PAIRED_GAINS'), os.getenv('TRANSFER_NARROW_STATES'),
                 os.getenv('TRANSFER_WARP_RANK'), os.getenv('TRANSFER_STATE_DIV'),
                 os.getenv('TRANSFER_GROUP_POLICY'))
    cache = getattr(rt, '_correction_graph', None)
    if cache is None or cache[0] != signature:
        rt._correction_graph = None
        del cache
        buffers = [x.contiguous().clone() for x in inputs]
        coded = buffers[:4] if reuse else None
        s = None if reuse else Summary(*buffers[:4])
        b, v = (None, None) if reuse else buffers[4:6]
        initial, scores, q, z = buffers[len(pages):z_index + 1]
        fraction = torch.full((), layer / (rt.depth - 1), device=ids.device, dtype=torch.float32)
        proxy = copy.copy(rt)
        proxy.scorer = Swap([buffers[z_index + 1:]])
        proxy.scorer.graph_layer_fraction = fraction
        proxy.reader_haar = haar(rep)
        proxy.capture_checks = []
        proxy.joint_reader = (os.getenv("TRANSFER_JOINT_READER") == "1" and rt.shared_reader
                              and os.getenv("TRANSFER_COMPACT_POLICY") == "1"
                              and os.getenv("TRANSFER_PAGE_TOPK") == "1"
                              and ids.size(0) in (24, 40))
        # Warm shape-dependent libraries before stream capture.
        correct(proxy, 0, '0', layout, s, b, v, initial, scores, q, z, encoding=coded)
        initial.copy_(ids)
        proxy.capture_checks.clear()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            chosen = correct(proxy, 0, '0', layout, s, b, v, initial, scores, q, z, encoding=coded)
            checks = torch.stack(proxy.capture_checks)
            if proxy.joint_reader:
                # Back to (eight-head group, full/tail interval) order for retry.
                checks = checks.T.contiguous().flatten()
            valid = checks.all()
        cache = signature, buffers, fraction, graph, chosen, checks, valid, proxy.reader_haar, z_index
        rt._correction_graph = cache
    _, buffers, fraction, graph, chosen, checks, valid, _matrix, _ = cache
    if buffers[z_index].data_ptr() == logits.data_ptr():
        torch._foreach_copy_(buffers[:z_index] + buffers[z_index+1:],
                             inputs[:z_index] + inputs[z_index+1:])
    else:
        torch._foreach_copy_(buffers, inputs)
    fraction.fill_(layer / (rt.depth - 1))
    graph.replay()
    result = chosen.clone()
    if valid.item():
        return result
    # Match the scope of the reference numerical fallback. A difficult tile
    # switches its eight-head group and its full/tail interval to compact_scores.
    tail = min(16, (layout.current_tokens - 1) % 64 + 1)
    intervals = [slice(None)] if tail == 16 else [slice(0, -1), slice(-1, None)]
    scopes = [(h, i) for h in range(0, ids.size(0), 8) for i, ix in enumerate(intervals)
              if ids[h:h+8, ix].numel()]
    bad = {scope for scope, ok in zip(scopes, checks.tolist(), strict=True) if not ok}
    exact = correct(rt, layer, step, layout, summary, basis, rep, ids.clone(), risk, probes, logits,
                    only_scopes=bad, encoding=encoding)
    for first, i in bad:
        span = slice(first, first + 8), intervals[i]
        result[span] = exact[span]
    return result
