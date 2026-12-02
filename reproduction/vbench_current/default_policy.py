"""Generate with the accepted natural-page, seven-layer latent swap policy."""
import argparse
import json
from pathlib import Path

import torch

from profiling.module_ablation import interventions, policy
from profiling.module_ablation.latent_policy.pair import Swap
from quota_mask import quota_mask

ROOT = Path(__file__).resolve().parents[2]
LAYERS = (1, 4, 7, 9, 12, 14, 26)


def attach(rt, engine):
    for block in engine.wrapper.model.blocks:
        block.self_attn.sink_size = 1
    rt.sparse_clean = True
    generate = policy.attach(rt, engine, 10, 'uniform')
    interventions.install(rt, 'ungrouped')
    rt.set_pset_schedule({f'{l}:{s}': list(range(12)) for l in LAYERS for s in range(4)})
    weights = ROOT / 'profiling/module_ablation/latent_policy/weights.json'
    params = json.loads(weights.read_text())
    scorer = Swap([[torch.tensor(x, device=rt.offsets.device, dtype=torch.float32)
                    for x in params[str(s)]] for s in range(4)])
    graph = rt.batch_graph
    original = graph.replay

    def replay(entry, q, own):
        ids, reader, risk, stats = original(entry, q, own)
        if not entry['full_pset']:
            return ids, reader, risk, stats
        base = quota_mask(risk, own, graph.current_slots, graph.n)
        mask = scorer.route(risk, base, reader, own, engine.current['layer'], engine.current['step'])
        ranked = risk.masked_fill(~mask, -torch.inf).scatter(-1, own[..., None], torch.inf)
        return ranked.topk(ids.size(-1), dim=-1).indices.int(), mask, risk, stats

    graph.replay = replay
    return generate


@torch.no_grad()
def main():
    from local_experiments.broad_common import Engine
    from local_experiments.stream_eval_common import decode, native_vae, save_video
    from local_experiments.video_runtime_v1.accepted_tiers import config
    from local_experiments.video_runtime_v1.deployment import configure, load_weights, make_runtime
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--embedding', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--seed', type=int, default=721)
    parser.add_argument('--seconds', type=int, choices=(5, 30), default=5)
    args = parser.parse_args()
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = False
    cfg = config('intersection_fast', local_assets=ROOT)
    configure(cfg)
    engine = Engine()
    rt = make_runtime(engine, *load_weights(cfg)[:4], cfg)
    generate = attach(rt, engine)
    rt.reset()
    emb = torch.load(args.embedding, weights_only=True).cuda()
    z = generate(emb, args.seed, 7 if args.seconds == 5 else 41)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_video(args.output, decode(native_vae(), z, 16 * args.seconds))


if __name__ == '__main__':
    main()
