"""Resume the denoising of one sparse video chunk between short GPU leases."""
import faulthandler
import time
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch

from ..learned_cache.io import atomic


@contextmanager
def resume_denoising(engine, chunk, progress, identity, checked_clean):
    """Keep the last slow block output and the completed denoiser step outputs.

    Earlier clean chunks recreate the committed history. During steps 0..3
    each attention layer overwrites its own current K/V before reading it.
    Step 4 always runs in full to commit K/V for the next chunk.
    """
    blocks = engine.wrapper.model.blocks
    completed = []
    next_block = 0
    hidden = None
    if progress.is_file():
        state = torch.load(progress, map_location='cpu', weights_only=True)
        if (state['chunk'], state['identity']) != (chunk, identity):
            raise ValueError(f'Incompatible in-chunk checkpoint at {progress}')
        completed = [checked_clean(z) for z in state['completed']]
        next_block, hidden = state['next_block'], state['hidden']
        if (len(completed) > 4 or not 0 <= next_block < len(blocks)
                or (next_block == 0) != (hidden is None) or (len(completed) == 4 and next_block)):
            raise ValueError(f'Invalid denoising position at {progress}')
        print(f'resuming chunk {chunk} at step {len(completed)}, block {next_block}', flush=True)

    def save(after, activation):
        atomic(progress, dict(identity=identity, chunk=chunk, completed=completed,
                              next_block=after, hidden=activation), tensor=True)

    original = engine.forward
    def forward(x, condition, index, step):
        nonlocal next_block, hidden
        if index != chunk:
            raise ValueError('In-chunk checkpoint used for a different chunk')
        if step == 4:
            return original(x, condition, index, step)
        if step < len(completed):
            return completed[step].to(x.device)
        if step != len(completed):
            raise ValueError('Denoising steps must be consecutive')
        last_save = time.monotonic()
        def capture(after):
            def hook(module, args, output):
                nonlocal last_save
                if time.monotonic() - last_save >= 2.0:
                    save(after, output.detach().cpu().contiguous())
                    last_save = time.monotonic()
            return hook

        def restore_hidden(x, **kwargs):
            if hidden.shape != x.shape or hidden.dtype != x.dtype or not torch.isfinite(hidden).all():
                raise ValueError(f'Invalid denoiser activation at {progress}')
            return hidden.to(x.device)

        with ExitStack() as scope:
            for layer, block in enumerate(blocks):
                if layer < next_block:
                    replacement = restore_hidden if layer + 1 == next_block else lambda x, **kwargs: x
                    scope.enter_context(patch.object(block, 'forward', replacement))
                elif layer + 1 < len(blocks):
                    scope.callback(block.register_forward_hook(capture(layer + 1)).remove)
            if next_block:
                trace = scope.enter_context((progress.parent/'denoise_resume.log').open('a'))
                print(f'chunk {index}, step {step}, resuming block {next_block}', file=trace, flush=True)
                faulthandler.dump_traceback_later(5, repeat=True, file=trace)
                scope.callback(faulthandler.cancel_dump_traceback_later)
            result = original(x, condition, index, step)
        completed.append(checked_clean(result))
        next_block, hidden = 0, None
        save(0, None)
        return result

    with patch.object(engine, 'forward', forward):
        yield
