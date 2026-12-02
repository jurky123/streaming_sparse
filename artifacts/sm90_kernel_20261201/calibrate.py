"""Recompute the first SM90 kernel's empirical full-window calibration on CPU."""
import gzip
import json
import sys
from pathlib import Path
from statistics import median

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
sys.path.insert(0, str(REPO))

from local_experiments.video_runtime_v1.bench_sm90 import policy_shapes
from local_experiments.video_runtime_v1.theoretical_cost import (
    page_lut_throughput, weighted_page_lut_throughput,
)


def dense_trace(path):
    with gzip.open(REPO / path, 'rt') as stream:
        trace = json.load(stream)
    kernels = sorted((e for e in trace['traceEvents'] if e.get('cat') == 'kernel'
                      and e.get('ph') == 'X' and 'pytorch_flash::flash_fwd_kernel' in e['name']),
                     key=lambda e: e['ts'])
    # Both profilers capture one saturated chunk. Each of five forwards runs
    # self- then cross-attention in each of the 30 transformer layers.
    self_ms = [e['dur'] / 1000 for e in kernels[::2]]
    cross_ms = [e['dur'] / 1000 for e in kernels[1::2]]
    assert len(self_ms) == len(cross_ms) == 150 and min(self_ms) > max(cross_ms)
    assert trace['deviceProperties'][0]['name'] == 'NVIDIA H200 NVL'
    return dict(source=path, self_calls=len(self_ms), self_median_ms=median(self_ms),
                cross_median_ms=median(cross_ms))


def main():
    primary = dense_trace('artifacts/gap_profile_20261031/dense.trace.json.gz')
    repeat = dense_trace('artifacts/gap_group_fused_20261101/profile/dense.trace.json.gz')
    event_path = 'artifacts/cache_research_20261029/microbenchmark_interleaved.json'
    events = json.loads((REPO / event_path).read_text())
    assert events['shape'] == [1, 4608, 12, 128] and events['history_tokens'] == 360 * 64
    event_times = [r['cuda_ms'] for r in events['records']['dense']]
    assert len(event_times) == events['repeats'] == 24
    event = dict(source=event_path, self_calls=len(event_times), self_median_ms=median(event_times),
                 note=events['note'])
    sparse_file = OUT / 'synthetic_64_s2.json'
    sparse = json.loads(sparse_file.read_text())
    assert sparse['device'] == 'NVIDIA H200 NVL' and sparse['status'] == 'complete_synthetic_only'
    gemm_path = 'artifacts/four_gaps_20261031/cost.json'
    gemm = json.loads((REPO / gemm_path).read_text())['calibration']['bf16_tensor']['tflops']
    shapes = policy_shapes()
    rows = []
    for sample in sparse['rows']:
        p, count, n = sample['pages'], sample['count'], sample['query_tokens']
        if not sample['speed_valid'] or n != 4608 or p != 432:
            continue
        assert sample['splits'] == 2 and sample['exact_block'] == 64
        ms = sample['candidate_ms']
        rate = page_lut_throughput(p, count, primary['self_median_ms'], ms)
        rows.append(dict(pages=p, count=count, prefix_calls=shapes[p,count]['calls'], candidate_ms=ms,
                         legacy_ms=sample['baseline_ms'], at_dense_rate=rate,
                         gemm_realization=rate['sparse_tflops'] / gemm))
    assert len({r['count'] for r in rows}) == len(rows)
    weighted = weighted_page_lut_throughput(rows)
    dense_ms = primary['self_median_ms']
    for reference in (primary, repeat, event):
        ms = reference['self_median_ms']
        reference.update(dense_tflops=rows[0]['at_dense_rate']['dense_flops'] / (ms * 1e9),
                         weighted_realization=weighted['realization'] * ms / dense_ms)
    result = dict(
        scope='First revision, ordinary loads, two splits. Separate historical H200 dense runs. Attention only.',
        shape=dict(batch=1, queries=4608, heads=12, head_dim=128, window_pages=432, page_tokens=64),
        flops='FMA=2. Emitted main matrix work including two-term BF16 AV and physical padding. '
              'Softmax, indexing, rank projection and split merge are timed but omitted from FLOPs.',
        policy='reproduction/vbench_current/policies.npz:10_window_step_layer_head, first seven sparse windows',
        all_policy_calls=sum(s['calls'] for s in shapes.values()),
        all_full_window_calls=sum(s['calls'] for (p,_),s in shapes.items() if p == 432),
        sparse_source=str(sparse_file.relative_to(REPO)), source_sha256=sparse['source_sha256'],
        primary=primary, repeat=repeat, event=event, rows=rows, weighted=weighted,
        legacy_over_sm90=sum(r['prefix_calls'] * r['legacy_ms'] for r in rows) / weighted['sparse_ms'],
        gemm=dict(source=gemm_path, bf16_tflops=gemm, weighted_realization=weighted['sparse_tflops'] / gemm))
    path = OUT / 'throughput.json'
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(result, indent=2) + '\n')
    temp.replace(path)
    print(json.dumps(weighted, indent=2))


if __name__ == '__main__':
    main()
