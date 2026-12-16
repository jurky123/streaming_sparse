"""Separate per-window CUDA traces for the 480-frame transfer benchmark."""

from collections import Counter
from contextlib import ExitStack
import math
import sys
from unittest.mock import patch

import torch

from capture import capture_dense
from paging import PageLayout


class Grid:
    """Wrap a Triton launch, leaving compile and specialization keys untouched."""

    def __init__(self, jit, wrapper):
        self.jit, self.wrapper = jit, wrapper

    def __getitem__(self, grid):
        return self.wrapper(self.jit[grid])


class KernelCounts(ExitStack):
    """Check actual fused launches on warmups, off the official timing path."""

    def __enter__(self):
        import transfer_pointwise as point
        from local_experiments.video_runtime_v1 import native_rope

        self.calls = Counter()
        if "transfer_linear" in sys.modules:
            import transfer_linear
            execute = transfer_linear.execute

            def counted_linear(lib, plan, w, x, out):
                self.calls[f"lt_{x.size(1)}x{w.size(0)}x{w.size(1)}"] += 1
                return execute(lib, plan, w, x, out)

            self.enter_context(patch.object(transfer_linear, "execute", counted_linear))
        if "transfer_backbone" in sys.modules:
            import hot_sm80
            import transfer_backbone

            launch = hot_sm80.launch

            def counted_launch(name, *a, **kw):
                if name in ("vector_probes", "vector_features", "tail6_risk"):
                    self.calls[name] += 1
                if name.startswith("bb_"):
                    label = name if name != "bb_norm" else name + str(a[-1])
                    self.calls[label] += 1
                return launch(name, *a, **kw)

            for module in (hot_sm80, transfer_backbone):
                self.enter_context(patch.object(module, "launch", counted_launch))
        kernels = [
            (point, "fused", "rms"),
            (point, "_values", "reader_values"),
            (native_rope, "_rope_single", "rope14"),
        ]
        if "transfer_adaln" in sys.modules:
            kernels.append((sys.modules["transfer_adaln"], "add_norm", "add_norm5"))
        for mod, name, label in kernels:

            def count(fn, key=label):
                def counted(*a, **kw):
                    self.calls[key] += 1
                    return fn(*a, **kw)

                return counted

            original = getattr(mod, name)
            wrapped = count(original) if name == "fused" else Grid(original, count)
            self.enter_context(patch.object(mod, name, wrapped))
        return self


class WindowTrace(ExitStack):
    """Time disjoint stages. Reader retry is a subset of Reader, never an extra charge."""

    def __init__(self, pipe, rt, method):
        super().__init__()
        self.pipe, self.rt, self.method = pipe, rt, method
        self.data, self.events, self.flags = {}, [], []
        self.chunk = -1
        self.inside_summary = False

    def __enter__(self):
        # Pre-initialize events outside generation, reusing them after each chunk.
        self.pool = [
            torch.cuda.Event(enable_timing=True) for _ in range(10000 if self.method == "ours" else 1000)
        ]
        for e in self.pool:
            e.record()
        self.pool[-1].synchronize()
        if self.method == "dense":
            module = sys.modules[type(self.pipe.generator.model.blocks[0].self_attn).__module__]
            native = module.attention

            def record(q, k, v, layer, chunk, step):
                self.begin(chunk, layer, step, q, k)
                return self.measure("dense", native, q, k, v)

            self.enter_context(capture_dense(self.pipe.generator, None, (), (), (), record))
            return self

        import graph_reader
        import multihead as mh
        import packed
        import packed_retry
        import transfer_pointwise as point

        def replace(module, name, fn):
            self.enter_context(patch.object(module, name, fn))

        attention, history, summarize, join = mh.attention, mh.history_summary, mh.summarize, mh.join

        def sparse(rt, q, k, v, layer, chunk, step, layout):
            self.begin(chunk, layer, step, q, k)
            return self.measure("sparse", attention, rt, q, k, v, layer, chunk, step, layout)

        def grouped(label, fn, *a, **kw):
            if self.inside_summary:
                return fn(*a, **kw)
            self.inside_summary = True
            try:
                return self.measure(label, fn, *a, **kw)
            finally:
                self.inside_summary = False

        replace(mh, "attention", sparse)
        replace(mh, "history_summary", lambda *a, **kw: grouped("history", history, *a, **kw))
        replace(mh, "summarize", lambda *a, **kw: grouped("current", summarize, *a, **kw))
        replace(mh, "join", lambda *a: grouped("join", join, *a))
        replace(mh, "reserve_current", self.timed("join", mh.reserve_current))
        for mod, name, label in [
            (mh, "select", "risk"),
            (mh, "early_encode", "early_encode"),
            (point, "values", "values"),
            (graph_reader, "graph_correct", "reader"),
            (packed, "prepare", "pack"),
        ]:
            replace(mod, name, self.timed(label, getattr(mod, name)))
        # Count actual Python dispatch and graph construction, off the timed path.
        # The tiled state's kernel is captured once per shape, not once per replay.
        import hot_sm80
        import retry_scores
        import tail_summary

        def count(name):
            row = self.data[self.chunk]
            row.setdefault("implementations", Counter())[name] += 1

        launch = hot_sm80.launch

        def count_dispatch(name, *args):
            if name in ("vector_probes", "vector_features", "local_risk", "split_risk", "tail6_risk", "ranked"):
                count(name)
            elif name in ("paired_gains", "narrow_states", "ranked_pool", "shard_states") and torch.cuda.is_current_stream_capturing():
                count(name + "_captured")
            return launch(name, *args)

        replace(hot_sm80, "launch", count_dispatch)

        def traced(fn, label):
            def call(*a, **kw):
                if label == "tiled_graphs":
                    if kw.get("tiled") and torch.cuda.is_current_stream_capturing():
                        count(label)
                elif label == "history_tails":
                    if not a[4] and a[1].size(2) < 64:
                        count(label)
                elif label == "current_values":
                    if a[0].mean.size(1) == self.data[self.chunk]["pages"][-1]:
                        count(label)
                else:
                    count(label)
                result = fn(*a, **kw)
                if label == "short_retries" and result is None:
                    count("full_retry_after_short")
                return result
            return call

        for mod, name, label in [
            (tail_summary, "inline_current", "inline_tails"),
            (tail_summary, "summarize_tail", "history_tails"),
            (hot_sm80, "reader_states", "tiled_graphs"),
            (retry_scores, "paired", "short_retries"),
            (point, "values", "current_values"),
        ]:
            replace(mod, name, traced(getattr(mod, name), label))

        # Graph capture calls correct() internally. Time only actual out-of-graph fallback.
        correct = graph_reader.correct

        def correction(*a, **kw):
            if kw.get("only_scopes") is not None:
                row = self.data[self.chunk]
                row.setdefault("reader_retry_scopes", []).append(
                    dict(layer=a[1], step=a[2], scopes=sorted(kw["only_scopes"]))
                )
                return self.measure("reader_retry", correct, *a, **kw)
            return correct(*a, **kw)

        replace(graph_reader, "correct", correction)
        kernel = packed.kernel

        def select_kernel(*args):
            if len(args) >= 3 and args[2]:
                row = self.data[self.chunk]
                row["native_kv_calls"] = row.get("native_kv_calls", 0) + 1
            if len(args) >= 5 and args[4]:
                count("plane_attention")
            return self.timed("main", kernel(*args))

        replace(packed, "kernel", select_kernel)

        def retry(fn, online=False):
            def run(flags, *a, **kw):
                self.flags.append(flags)
                if online:
                    count("online_retry")
                return self.measure("retry", fn, flags, *a, **kw)

            return run

        replace(packed_retry, "retry", Grid(packed_retry.retry, retry))
        replace(packed_retry, "online", retry(packed_retry.online, online=True))
        return self

    def begin(self, chunk, layer, step, q, k):
        if chunk != self.chunk:
            self.flush()
            self.chunk = chunk
            nq, nk, heads = q.size(1), k.size(1), q.size(2)
            layout = PageLayout(self.rt.frame, nk - nq - self.rt.frame, nq)
            anchor, hist, cur = layout.pages
            nh, nc = layout.slots(self.rt.budget_fraction, self.rt.current_share)
            # Fixed comparison workload. Only native 14B calls skip 16 pages
            # of compensation plus the QK products of eight more anchor pages.
            dense = heads * 4 * nq * nk * 128
            sparse = (
                heads
                * 64
                * math.ceil(nq / 64)
                * (
                    6 * 64 * (anchor + nh + nc) * 128
                    + 32 * math.ceil((anchor + hist + cur) / 16) * (6 * 128 + 6 * 16)
                )
            )
            self.data[chunk] = dict(
                kv=nk,
                q=nq,
                heads=heads,
                pages=layout.pages,
                exact=(anchor, nh, nc),
                dense_flop=dense,
                sparse_flop=sparse,
                seconds=Counter(),
                calls=Counter(),
                steps=Counter(),
                corrected=0,
            )
        entry = self.data[chunk]
        entry["steps"][step] += 1
        if layer in self.rt.layers and step != "clean":
            entry["corrected"] += 1

    def measure(self, label, fn, *a, **kw):
        i = len(self.events) * 2
        start, end = self.pool[i], self.pool[i + 1]
        self.events.append((label, start, end))
        start.record()
        result = fn(*a, **kw)
        end.record()
        return result

    def timed(self, label, fn):
        return lambda *a, **kw: self.measure(label, fn, *a, **kw)

    def flush(self):
        if not self.events:
            return
        entry = self.data[self.chunk]
        torch.cuda.current_stream().synchronize()
        for key, start, end in self.events:
            if key == "early_encode":
                entry["seconds"]["pack"] += start.elapsed_time(end) * 0.001
                entry["early_encode_calls"] = entry.get("early_encode_calls", 0) + 1
                continue
            entry["seconds"][key] += start.elapsed_time(end) * 0.001
            entry["calls"][key] += 1
        if self.flags:
            flags = torch.stack(self.flags)
            counts = torch.count_nonzero(flags.flatten(1), dim=1).tolist()
            entry.update(retried_tiles=sum(counts), tiles=flags.numel(),
                         retry_histogram=dict(sorted(Counter(counts).items())))
        self.events.clear()
        self.flags.clear()

    def report(self):
        self.flush()
        for row in self.data.values():
            calls = row["calls"]
            if self.method == "ours":
                assert all(
                    calls[key] == calls["sparse"] for key in ("current", "risk", "pack", "main", "retry")
                )
                assert calls["values"] == calls["reader"] == row["corrected"]
                assert calls["history"] == self.rt.depth - 1
            else:
                assert calls["dense"] == sum(row["steps"].values())
        return {"by_chunk": self.data}
