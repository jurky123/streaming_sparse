"""Collect target-native dense teacher trajectories using frozen UMT5 embeddings."""

import argparse
import os
from pathlib import Path
import sys
from unittest.mock import patch

import torch
from accelerate import init_empty_weights
from omegaconf import OmegaConf

from capture import capture_dense


class TextEmbedding(torch.nn.Module):
    def __init__(self, source):
        super().__init__()
        if isinstance(source, torch.Tensor):
            tensor = source
        else:
            tensor = torch.load(source, map_location="cpu", weights_only=True)
        self.register_buffer("embedding", tensor.reshape(1, -1, 4096))

    def forward(self, text_prompts):
        return {"prompt_embeds": self.embedding.expand(len(text_prompts), -1, -1)}


def encode_prompt(model, root, prompt):
    cwd = Path.cwd()
    try:
        os.chdir(root)
        if model == "longlive":
            from utils.wan_5b_wrapper import WanTextEncoder

            encoder = WanTextEncoder()
        else:
            from causvid.models.wan.wan_wrapper import WanTextEncoder

            encoder = WanTextEncoder("T2V-14B")
        encoder = encoder.cuda().bfloat16().eval()
        return TextEmbedding(encoder(text_prompts=[prompt])["prompt_embeds"].cpu())
    finally:
        os.chdir(cwd)


def configure_cross_attention(base_module, causal_module):
    import importlib

    ops = importlib.import_module(base_module.rsplit(".", 1)[0] + ".attention")
    if ops.FLASH_ATTN_2_AVAILABLE or ops.FLASH_ATTN_3_AVAILABLE:
        return

    def cross(q, k, v, k_lens=None):
        if k_lens is not None:
            if q.size(0) != 1:
                raise ValueError("teacher collection uses a single trajectory")
            length = int(k_lens[0])
            k, v = k[:, :length], v[:, :length]
        y = torch.nn.functional.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        )
        return y.transpose(1, 2).contiguous()

    for name in (base_module, causal_module):
        module = importlib.import_module(name)
        if hasattr(module, "flash_attention"):
            module.flash_attention = cross


def load_model(cls, config, weights):
    with init_empty_weights():
        model = cls.from_config(config)
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval()


def longlive(root, weights, text):
    from utils.config import normalize_config
    from utils.wan_5b_wrapper import WanDiffusionWrapper, CausalWanModel
    from pipeline.causal_diffusion_inference import CausalDiffusionInferencePipeline

    configure_cross_attention("wan_5b.modules.model", "wan_5b.modules.causal_model")
    cfg = normalize_config(OmegaConf.load(root / "configs/inference.yaml"))
    cfg.inference.sink_size = 1
    cfg.inference.multi_shot_sink = False
    cfg.use_relative_rope = True
    cfg.inference.vae_device = "cuda"
    cfg.model_kwargs.sink_size = 1
    model_cfg = CausalWanModel.load_config(root / "wan_models/Wan2.2-TI2V-5B")
    model_cfg.update(local_attn_size=32, sink_size=1, num_frame_per_block=8)
    raw = {k.removeprefix("model."): v for k, v in weights["generator"].items()}
    model = load_model(CausalWanModel, model_cfg, raw)
    with patch.object(CausalWanModel, "from_pretrained", return_value=model):
        gen = WanDiffusionWrapper(**cfg.model_kwargs, is_causal=True)
    pipe = CausalDiffusionInferencePipeline(
        cfg, "cuda", generator=gen, text_encoder=text, vae=torch.nn.Identity()
    )

    def generate(noise, chunks):
        return pipe.inference(
            noise, [["training prompt"] * chunks], return_latents=True
        )

    if os.getenv("TRANSFER_BACKBONE_RMS") == "1":
        from transfer_pointwise import install_rms
        install_rms(pipe.generator)
    if any(os.getenv("TRANSFER_" + key) == "1" for key in ("STREAM_KV5", "BLOCK_NORM", "TEXT_KV5")):
        from transfer_backbone import install
        install(pipe.generator, five=True)
    return pipe, generate, (8, 48, 44, 80)


def causvid(root, weights, text):
    from causvid.models.wan import causal_inference, wan_wrapper

    configure_cross_attention(
        "causvid.models.wan.wan_base.modules.model", "causvid.models.wan.causal_model"
    )
    cfg = OmegaConf.load(root / "configs/wan_14b_causal_dmd.yaml")
    model = load_model(
        wan_wrapper.CausalWanModel,
        dict(dim=5120, ffn_dim=13824, num_heads=40, num_layers=40),
        weights,
    )

    class LatentOutput(torch.nn.Module):
        def decode_to_pixel(self, latent):
            self.latent = latent
            return latent.new_zeros(())

    output = LatentOutput()
    with (
        patch.object(
            wan_wrapper.WanModel, "from_pretrained", return_value=torch.nn.Identity()
        ),
        patch.object(wan_wrapper.CausalWanModel, "from_pretrained", return_value=model),
        patch.object(
            causal_inference, "get_text_encoder_wrapper", return_value=lambda **kw: text
        ),
        patch.object(
            causal_inference, "get_vae_wrapper", return_value=lambda **kw: output
        ),
    ):
        pipe = causal_inference.InferencePipeline(
            cfg, "cuda", model_type="T2V-14B", num_frames=21
        )
    canonical = []

    def shift():
        if pipe.rope_start == pipe.window_size:
            canonical.clear()
        frame = pipe.frame_seq_length
        evict = pipe.shift_blocks * pipe.num_frame_per_block * frame
        if not canonical:
            canonical.extend(b["k"][:, :frame].clone() for b in pipe.kv_cache1)
        displacement = (pipe.rope_start - pipe.kv_start + evict) // frame
        if (os.getenv("TRANSFER_STREAM_KV14") == "1" and frame == 1560 and evict == 4680
                and canonical[0].dtype == torch.bfloat16 and pipe.window_size == 32760
                and canonical[0].size(0) == 1 and model.freqs.dtype == torch.complex128):
            from hot_sm80 import launch

            freq = model.freqs[displacement]
            for first, cache in zip(canonical, pipe.kv_cache1):
                launch("bb_roll14", (cache["k"], cache["v"], first, freq))
            pipe.kv_start -= evict
            return evict
        for first, cache in zip(canonical, pipe.kv_cache1):
            for tensor in cache.values():
                tensor[:, frame:-evict] = tensor[:, frame + evict :].clone()
                tensor[:, -evict:].zero_()
            width = first.size(-1) // 2
            temporal = width - 2 * (width // 3)
            original = torch.view_as_complex(
                first[..., : 2 * temporal].double().unflatten(-1, (-1, 2))
            )
            rotated = original * model.freqs[displacement, :temporal]
            cache["k"][:, :frame, :, : 2 * temporal] = torch.view_as_real(
                rotated
            ).flatten(-2)
        pipe.kv_start -= evict
        return evict

    pipe._shift_kv_cache = shift
    pipe.generator.whole_block_history_shift = True

    def generate(noise, chunks):
        if os.getenv("TRANSFER_BACKBONE_ROPE") == "1":
            from causvid.models.wan import causal_model
            from transfer_pointwise import native_rope14
            with patch.object(causal_model, "causal_rope_apply", native_rope14(causal_model.causal_rope_apply)):
                pipe.inference(noise, ["training prompt"], infer_blocks=chunks)
        else:
            pipe.inference(noise, ["training prompt"], infer_blocks=chunks)
        return output.latent

    if os.getenv("TRANSFER_BACKBONE_RMS") == "1":
        from transfer_pointwise import install_rms
        install_rms(pipe.generator)
    if os.getenv("TRANSFER_DIRECT_QKV14") == "1" or os.getenv("TRANSFER_BLOCK_NORM") == "1":
        from transfer_backbone import install
        install(pipe.generator, five=False)
    return pipe, generate, (3, 16, 60, 104)


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=["longlive", "causvid"])
    for name in ("root", "checkpoint", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    prompt_input = parser.add_mutually_exclusive_group(required=True)
    prompt_input.add_argument("--embedding", type=Path)
    prompt_input.add_argument("--prompt")
    parser.add_argument("--chunks", type=int, default=3)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--layers", nargs="+", type=int, default=[])
    parser.add_argument("--record-chunks", nargs="+", type=int, default=[2])
    parser.add_argument("--steps", nargs="+", default=["0", "clean"])
    parser.add_argument(
        "--modules", type=Path, help="target-specific calibrated module directory"
    )
    parser.add_argument(
        "--policy",
        type=Path,
        help="target-specific calibrated step scoring and layer scope",
    )
    parser.add_argument(
        "--fit-swaps", type=Path, help="dense target trajectory with per-step x0 labels"
    )
    parser.add_argument(
        "--video",
        type=Path,
        help="also decode the generated latent with the native VAE",
    )
    parser.add_argument("--legacy", action="store_true", help="Use the earlier inference backend")
    a = parser.parse_args()
    optimized = False
    if a.modules and a.policy and not a.legacy and not a.fit_swaps:
        from transfer_preset import install_default
        optimized = install_default(a.model == "longlive")
    root = a.root.resolve()
    sys.path.insert(0, str(root))
    weights = torch.load(a.checkpoint, map_location="cpu", mmap=True, weights_only=True)
    builder = longlive if a.model == "longlive" else causvid
    text = (
        TextEmbedding(a.embedding)
        if a.embedding
        else encode_prompt(a.model, root, a.prompt)
    )
    pipe, generate, (frames, c, h, w) = builder(root, weights, text)
    pipe.eval().to(device="cuda", dtype=torch.bfloat16)
    torch.manual_seed(a.seed)
    noise = torch.randn(
        1, a.chunks * frames, c, h, w, device="cuda", dtype=torch.bfloat16
    )
    adapter = None
    if a.modules:
        from attention import TargetAttention, Swap

        adapter = TargetAttention(
            a.modules, h * w // 4, len(pipe.generator.model.blocks)
        )
        import json

        if optimized and a.model == "causvid":
            adapter.packed_cache_last_layer = 2
        quota = a.modules.parent / "quota.json"
        if quota.is_file():
            selected = json.loads(quota.read_text())
            adapter.current_share = selected["current_share"]
            adapter.budget_fraction = selected["budget_fraction"]
        if a.policy:
            spec = json.loads(a.policy.read_text())
            adapter.current_share = spec["current_share"]
            adapter.budget_fraction = spec["budget_fraction"]
            adapter.layers = set(spec["layers"])
            adapter.special_heads = tuple(spec["special_heads"])
            adapter.scorer = Swap(
                [[torch.tensor(v, device="cuda") for v in p] for p in spec["steps"]]
            )
            if "paired_steps" in spec:
                from correction_study import PairedSwap
                adapter.scorer = PairedSwap(spec["paired_steps"])
                adapter.candidate_observer = adapter.scorer
    if a.fit_swaps:
        from step_fit import install

        collection = install(
            pipe.generator, adapter, a.fit_swaps, a.seed, frames * h * w // 4
        )
    with capture_dense(
        pipe.generator,
        a.output,
        a.record_chunks,
        a.steps,
        a.layers,
        adapter,
        save_predictions=adapter is None,
    ):
        z = generate(noise, a.chunks)
    torch.save(z.cpu(), a.output / "latent.pt")
    if a.video:
        import subprocess

        path = a.video.resolve()
        old = Path.cwd()
        try:
            os.chdir(root)
            if a.model == "longlive":
                from utils.wan_5b_wrapper import WanVAEWrapper

                vae = WanVAEWrapper()
                fps = 24
            else:
                from causvid.models.wan.wan_wrapper import WanVAEWrapper

                vae = WanVAEWrapper("T2V-14B")
                fps = 16
            pixels = vae.cuda().bfloat16().decode_to_pixel(z)[0]
        finally:
            os.chdir(old)
        rgb = (
            ((pixels.clamp(-1, 1) + 1) * 127.5)
            .round()
            .byte()
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            [
                "ffmpeg",
                "-y",
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{rgb.shape[2]}x{rgb.shape[1]}",
                "-r",
                str(fps),
                "-i",
                "-",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(path),
            ],
            input=rgb.tobytes(),
            check=True,
        )
    if a.fit_swaps:
        import json

        (a.output / "swaps.json").write_text(json.dumps(collection))


if __name__ == "__main__":
    main()
