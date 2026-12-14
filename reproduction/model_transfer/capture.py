"""Capture BF16 dense teacher data from the native, single-prompt inference pipelines."""

from contextlib import contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch
import os
import sys

import torch


@contextmanager
def capture_dense(
    generator, directory, chunks, steps, layers, adapter=None, save_predictions=False,
    first_sparse_layer=1, first_sparse_chunk=2,
):
    """Record one Q64 tile per selected call, with its full visible KV and dense output.

    Use a fresh directory per prompt and seed. Native clean calls are indexed as
    'clean'. The generator wrapper supplies absolute position even after KV eviction.
    """
    if directory is not None:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
    blocks = generator.model.blocks
    module = sys.modules[type(blocks[0].self_attn).__module__]
    dense = module.attention
    state = dict(layer=None, start=None, chunk=-1, index=0)

    def start_call(_, args, kw):
        start = kw.get("rope_start", kw.get("current_start"))
        if start is None or kw.get("kv_cache") is None:
            raise ValueError("capture requires native cached generation")
        if start != state["start"]:
            state.update(start=start, chunk=state["chunk"] + 1, index=0)
        clean = not kw["timestep"].any().item()
        state["step"] = "clean" if clean else str(state["index"])
        state["index"] += int(not clean)

    def enter(layer):
        def hook(_, args):
            state["layer"] = layer

        return hook

    def leave(_, args, result):
        state["layer"] = None

    def capture(q, k, v, *args, **kwargs):
        l, c, s = state["layer"], state["chunk"], state["step"]
        if adapter is not None and l is not None and l >= first_sparse_layer and c >= first_sparse_chunk:
            y = adapter(q, k, v, l, c, s)
        else:
            y = dense(q, k, v, *args, **kwargs)
        if l in layers and c in chunks and s in steps:
            if q.size(0) != 1:
                raise ValueError("use batch size one for per-trajectory capture")
            tiles = (q.size(1) + 63) // 64
            first = 64 * ((13 * l + 11 * c + state["index"]) % tiles)
            rows = slice(first, first + 64)
            name = directory / f"chunk{c}_step{s}_layer{l}.pt"
            if name.exists():
                raise ValueError(
                    "duplicate record; use one prompt, CFG 1 and one rollout per capture"
                )
            torch.save(
                dict(
                    q=q[:, rows].cpu(),
                    k=k.cpu(),
                    v=v.cpu(),
                    dense=y[:, rows].cpu(),
                    query_start=first,
                    current_tokens=q.size(1),
                    token_start=state["start"],
                    chunk=c,
                    layer=l,
                    step=s,
                ),
                name,
            )
        return y

    hooks = [generator.register_forward_pre_hook(start_call, with_kwargs=True)]
    if save_predictions:

        def prediction(_, args, result):
            c, s = state["chunk"], state["step"]
            if c >= 2 and s != "clean":
                pred = result[1] if isinstance(result, tuple) else result
                torch.save(pred.detach().cpu(), directory / f"x0_chunk{c}_step{s}.pt")

        hooks.append(generator.register_forward_hook(prediction))
    try:
        for layer in range(len(blocks)) if adapter is not None else layers:
            attn = blocks[layer].self_attn
            hooks.append(attn.register_forward_pre_hook(enter(layer)))
            hooks.append(attn.register_forward_hook(leave))
        history_context = nullcontext()
        if (adapter is not None and hasattr(adapter, "reuse_history")
                and getattr(generator, "whole_block_history_shift", False)
                and os.getenv("TRANSFER_REUSE_HISTORY") == "1"):
            history_context = patch.object(adapter, "reuse_history", True)
        with patch.object(module, "attention", capture), history_context:
            yield
    finally:
        for hook in hooks:
            hook.remove()
