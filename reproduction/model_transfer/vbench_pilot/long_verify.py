"""Decode saved seed 701 latents with the pilot VAE and compare the encoded videos."""

from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import torch

from generate import BASE, RUN, write_video


@torch.inference_mode()
def main(folder):
    name = folder.name
    five = name == "longlive"
    root = BASE / ("LongLive/LongLive2.0" if five else "CausVid-Plus")
    sys.path.insert(0, str(root))
    os.chdir(root)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    if five:
        from utils.wan_5b_wrapper import WanVAEWrapper

        vae = WanVAEWrapper()
    else:
        from causvid.models.wan.wan_wrapper import WanVAEWrapper

        vae = WanVAEWrapper("T2V-14B")
    vae = vae.bfloat16().eval()
    out = folder / "video_check"
    out.mkdir(exist_ok=True)
    for path in sorted(folder.glob("timed_*_701_*.pt")):
        _, i, seed, method = path.stem.split("_")
        archived = RUN / "videos" / name / method / "long" / f"{i}_{seed}.mp4"
        video = out / (path.stem + ".mp4")
        check = video.with_suffix(".json")
        if check.exists():
            continue
        z = torch.load(path, weights_only=True, map_location="cuda")
        pix = vae.cuda().decode_to_pixel(z)[0, :480]
        assert len(pix) == 480 and torch.isfinite(pix).all()
        pix = ((pix + 1) * 127.5).clamp(0, 255).byte().permute(0, 2, 3, 1).cpu()
        vae.cpu()
        write_video(video, pix)
        old, new = (sha256(p.read_bytes()).hexdigest() for p in (archived, video))
        check.write_text(json.dumps(dict(archived=old, optimized=new, same_file=old == new)))
        print(name, path.stem, "same file", old == new, flush=True)


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
