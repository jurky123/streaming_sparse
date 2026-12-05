"""Run the target's original scorer-by-scope study on the packed SM80 backend."""
from pathlib import Path
import sys
import torch

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parents[1] / "streaming_sparse/reproduction/model_transfer"))
import correction_study as study

original = study.longlive

def build(*args):
    pipe, generate, shape = original(*args)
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

study.longlive = build
study.OUT = here / "longlive"
study.main()
