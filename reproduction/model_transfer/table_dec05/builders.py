from pathlib import Path
import torch
from teacher import longlive, causvid, TextEmbedding
base=Path("/home/iflab/models")
repo=base/"streaming_sparse"

def build_longlive(*args):
    pipe, generate, shape = longlive(*args)
    assert pipe.guidance_scale == 1
    def alloc(batch_size, dtype, device):
        tokens = pipe.local_attn_size * pipe.frame_seq_length
        block = pipe.num_frame_per_block * pipe.frame_seq_length
        def index(value):
            return torch.tensor([value], device=device, dtype=torch.long)
        def cache():
            size = (batch_size, tokens, 24, 128)
            return dict(k=torch.zeros(size, device=device, dtype=dtype),
                        v=torch.zeros(size, device=device, dtype=dtype), quantized=False,
                        block_token_size=block, max_blocks=tokens // block, num_heads=24,
                        num_filled_blocks=0, global_end_index=index(0), local_end_index=index(0),
                        pinned_start=index(-1), pinned_len=index(0))
        pipe.kv_cache_pos = [cache() for _ in pipe.generator.model.blocks]
    def cross(**kwargs):
        pipe.crossattn_cache_pos = [dict(is_init=False) for _ in pipe.generator.model.blocks]
        pipe.crossattn_cache_neg = [dict(is_init=False) for _ in pipe.generator.model.blocks]
    pipe._initialize_kv_cache = alloc
    pipe._initialize_crossattn_cache = cross
    def run(noise, chunks):
        out = generate(noise, chunks)
        pipe.kv_cache_pos = None
        return out
    return pipe, run, shape

def build_causvid(*args):
    pipe, generate, shape = causvid(*args)
    pipe.to(device="cuda", dtype=torch.bfloat16).eval()
    model = pipe.generator.model
    paths = [repo / "profiling/clean_forward/embeddings" / (scene + ".pt")
             for scene in ("city_walk", "bird_flight", "snow_ski")]
    paths.append(base / ".tools/streaming-sparse-vbench-smoke/embeddings/short_721.pt")
    if __import__("os").environ.get("TABLE_SUPPLEMENT")=="1":
        paths.extend(repo/"profiling/clean_forward/embeddings"/(scene+".pt") for scene in ("forest_run","kitchen_cook"))
        paths.extend(repo/"profiling/conditional_scope/neighbors"/(scene+".pt") for scene in ("portrait_turn","reef_fish","tennis_match"))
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
