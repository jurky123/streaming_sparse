"""Run the original 14B layer scan with per-prompt text KV and native rolling self KV."""
import argparse
from pathlib import Path
import sys
import fcntl
import os

here = Path(__file__).resolve().parent
worker_lock = (here / "causvid/worker.lock").open("a")
try:
    fcntl.flock(worker_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
except BlockingIOError:
    sys.exit(0)
if (here / "causvid/scope_results.csv").exists():
    sys.exit(0)
os.environ["CUDA_VISIBLE_DEVICES"] = "GPU-8df5e331-8f9a-3cdc-af30-42b94f908018"
import torch
print("14B GPU", os.environ["CUDA_VISIBLE_DEVICES"], "pid", os.getpid(), flush=True)
base = here.parents[1]
repo = base / "streaming_sparse"
sys.path.insert(0, str(repo / "reproduction/model_transfer"))
import select_layers as study
from teacher import TextEmbedding

original = study.causvid

def build(*args):
    pipe, generate, shape = original(*args)
    pipe.to(device="cuda", dtype=torch.bfloat16).eval()
    model = pipe.generator.model
    paths = [repo / "profiling/clean_forward/embeddings" / (scene + ".pt")
             for scene in ("city_walk", "bird_flight", "snow_ski")]
    paths.append(base / ".tools/streaming-sparse-vbench-smoke/embeddings/short_721.pt")
    by_prompt = []
    for path in paths:
        embedding = TextEmbedding(path).cuda().bfloat16().embedding
        padded = torch.nn.functional.pad(embedding, (0, 0, 0, model.text_len - embedding.shape[1]))
        context = model.text_embedding(padded)
        cache = []
        for block in model.blocks:
            att = block.cross_attn
            k = att.norm_k(att.k(context)).reshape(1, -1, 40, 128)
            v = att.v(context).reshape(1, -1, 40, 128)
            cache.append((k.cpu(), v.cpu()))
        by_prompt.append((embedding.cpu(), cache))

    # The caller performs a second pipe.to(cuda). Move the unused projections
    # off device afterwards, on the first generation.
    moved = False
    def cross(**kwargs):
        active = pipe.text_encoder.embedding.cpu()
        cache = next(c for e, c in by_prompt if torch.equal(e, active))
        pipe.crossattn_cache = [dict(k=k.cuda(), v=v.cuda(), is_init=True) for k,v in cache]
    pipe._initialize_crossattn_cache = cross
    def run(noise, chunks):
        nonlocal moved
        if not moved:
            for block in model.blocks:
                block.cross_attn.k.cpu()
                block.cross_attn.v.cpu()
            moved = True
        z = generate(noise, chunks)
        pipe.kv_cache1 = None
        pipe.crossattn_cache = None
        return z
    return pipe, run, shape

study.causvid = build
study.run(argparse.Namespace(root=base/"CausVid-Plus", checkpoint=base/"CausVid-Plus-14B/causal_model.pt",
                             run=here/"causvid", chunks=4, model="causvid", select_quota=False))
