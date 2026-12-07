"""Compare SM80 preparation, mixed attention and retry with same-input Flash SDPA."""
import argparse
import json
import math
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from attention import TargetAttention
import multihead
from packed import prepare
from paging import PageLayout


def timed(fn):
    times = []
    for _ in range(5):
        torch.cuda.synchronize()
        start = perf_counter()
        fn()
        torch.cuda.synchronize()
        times.append(1000 * (perf_counter() - start))
    return median(times)


@torch.inference_mode()
def benchmark(args):
    frame, last, steps = (880, 4, 4) if args.model == 'longlive' else (1560, 7, 9)
    folder = args.data / args.model
    runtime = TargetAttention(folder / 'modules', frame, 2)
    model, theta, _ = runtime.parameters[1]
    quota = json.loads((folder / 'quota.json').read_text())
    for chunk in (2, last):
        cache = []
        samples = []
        for step in [*map(str, range(steps)), 'clean']:
            stem = folder / args.case / f'chunk{chunk}_step{step}'
            full = torch.load(stem.with_suffix('.pt'), mmap=True, weights_only=True)
            kv = full if 'k' in full else torch.load(
                stem.with_name(stem.name + '_layer1.pt'), mmap=True, weights_only=True
            )
            q, k, v = full['q'].cuda(), kv['k'].cuda(), kv['v'].cuda()
            n = q.size(1)
            split = k.size(1) - n
            layout = PageLayout(frame, split - frame, n)
            sizes = multihead.geometry(layout, q.device)[2]
            if step == '0':
                hist = multihead.summarize(model, k[:, :split], v[:, :split], layout.lengths[:-1], False)
            cur = multihead.summarize(model, k[:, split:], v[:, split:], (n,), True)
            summary = multihead.join((hist, cur))
            ids, *_ = multihead.select(q, summary, theta, layout, quota['budget_fraction'], quota['current_share'])
            mask = torch.zeros((*ids.shape[:2], len(sizes)), dtype=torch.bool, device=q.device).scatter_(-1, ids, True)
            qp = F.pad(q, (0, 0, 0, 0, 0, (-n) % 64)).contiguous()
            inputs = (qp, k, v, summary, model.basis, ids, sizes)

            def dense():
                with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                    return F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))

            def original():
                return prepare(*inputs, mask=mask)()

            def candidate():
                if step == '0':
                    cache.clear()
                return prepare(*inputs, mask=mask, fast_pack=True, own_scale=args.own_scale,
                               joint_pack=args.own_scale, cache=cache, version=chunk,
                               current_pages=layout.pages[-1])()

            dense()
            ref, ref_flags = original()
            out, flags = candidate()
            if not args.own_scale:
                assert torch.equal(out, ref) and torch.equal(flags, ref_flags), (chunk, step)
            diff = out.float() - ref.float()
            funcs = [('dense', dense), ('original', original), ('candidate', candidate)]
            ms = {name: [] for name, _ in funcs}
            for order in (funcs, funcs[::-1], funcs, funcs[::-1]):
                for name, fn in order:
                    ms[name].append(timed(fn))
            samples.append({name: median(values) for name, values in ms.items()})
            print(json.dumps(dict(chunk=chunk, step=step, ms=samples[-1], retry=int(flags.sum()),
                                  nmse=float(diff.square().sum()/ref.float().square().sum()))), flush=True)
        ms = {name: mean(row[name] for row in samples) for name in samples[0]}
        dense_work = 4 * n * k.size(1) * 128
        mixed_work = qp.size(1) * (6 * 64 * ids.size(-1) * 128 + 32 * math.ceil(len(sizes)/16) * (6*128 + 6*16))
        theory = dense_work / mixed_work
        speedup = ms['dense'] / ms['candidate']
        print(json.dumps(dict(model=args.model, case=args.case, chunk=chunk, own_scale=args.own_scale,
                              ms=ms, speedup=speedup, theory=theory, efficiency=speedup/theory)), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('model', choices=('longlive', 'causvid'))
    parser.add_argument('--data', type=Path, required=True, help='Directory containing per-model kernel inputs')
    parser.add_argument('--case', default='forest_run_113')
    parser.add_argument('--own-scale', action='store_true', help='Test the experimental own-page peak scaling')
    benchmark(parser.parse_args())
