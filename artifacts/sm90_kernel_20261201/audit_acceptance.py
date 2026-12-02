"""Reconcile completed SM90 measurements, videos and the Markdown report on CPU."""
import hashlib
import json
import math
import statistics
import sys
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import imageio_ffmpeg

OUT = Path(__file__).resolve().parent
REPO = OUT.parents[1]
SCENE = OUT/'horse_field_s101_9chunks'
POLICY = REPO/'reproduction/vbench_current'
sys.path.insert(0, str(POLICY))
from quota_counts import counts


def read(path):
    return json.loads(path.read_text())


def check_close(actual, expected):
    if not math.isclose(actual, expected, rel_tol=1e-7, abs_tol=1e-10):
        raise ValueError(f'Inconsistent values {actual} and {expected}')


def queue_usage():
    events = []
    for path in (OUT/'queue').glob('*.jsonl'):
        for line in path.read_text().splitlines():
            if line.endswith('}'):
                row = json.loads(line)
                events.append((row['time'], path.stem, row))
    active = {}
    peak = starts = releases = interrupted = 0
    for _, job, row in sorted(events, key=lambda event:event[0]):
        action = row['action']
        if action == 'started':
            assert job not in active and row['uuid'] not in active.values()
            active[job] = row['uuid']
            starts += 1
            peak = max(peak, len(active))
        elif action in ('yielded', 'finished', 'queued', 'telemetry_retry'):
            previous = active.pop(job, None)
            releases += action == 'yielded'
            interrupted += action == 'queued' and previous is not None
    assert peak <= 4
    return dict(max_concurrent_h200=peak, limit=4, starts=starts, contention_releases=releases,
                starts_without_terminal_event_before_restart=interrupted)


def frequencies():
    frequency = Counter()
    with np.load(POLICY/'policies.npz') as data:
        for i, window in enumerate(data['10_window_step_layer_head'][:7]):
            p = min(432, 72*(i+3))
            selected = 24 + np.asarray(counts(p))[window].sum(-1)
            assert np.all(selected == selected[..., :1])
            frequency.update((p,int(n)) for n in selected[...,0].ravel())
    assert len(frequency) == 24 and sum(frequency.values()) == 812
    return frequency


def bench(filename, splits, freq, *, tma, quick=False):
    data = read(OUT/filename)
    rows = [r for r in data['rows'] if r['speed_valid']]
    assert data['status'] == 'complete_synthetic_only' and data['device'] == 'NVIDIA H200 NVL'
    assert data['gpu_watch'] and all(not s.get('peers') and not s.get('error') for s in data['gpu_watch'])
    shapes = {(432,64,4608)} if quick else {(p,n,4608) for p,n in freq} | {(73,1,128),(72,72,128)}
    expected = {(*shape,s) for shape in shapes for s in splits}
    assert len(rows) == len(expected) and expected == {
        (r['pages'],r['count'],r['query_tokens'],r['splits']) for r in rows}
    backup = OUT/'compact_fixture_resume'/filename
    reused = 0
    if backup.exists():
        previous = read(backup)
        assert previous['source_sha256'] == data['source_sha256']
        assert dict(previous['identity'], suite=data['identity']['suite']) == data['identity']
        originals = {(r['pages'], r['count']): r for r in previous['rows']}
        for r in rows:
            if r['padded_summary']:
                original = originals.pop((r['pages'], r['count']))
                assert r == dict(original, measured_suite_sha256=previous['identity']['suite'])
                reused += 1
        assert not originals and reused == 25
    sparse = legacy = dense = predicted = flops = 0.
    for r in rows:
        p, n, q = r['pages'], r['count'], r['query_tokens']
        assert r['device_uuid'].startswith('GPU-') and r['tma'] == tma and r['wgmma_instructions'] > 0
        assert not tma or r['tma_load_instructions'] > 0
        assert r['vs_math']['nmse'] < 2e-5 and r['vs_legacy']['nmse'] < 2e-5
        assert r['exact_block'] == 64 and min(*r['dense_bracket_ms'], r['baseline_ms'], r['candidate_ms']) > 0
        full = 4 * 12 * q * 64 * p * 128
        work = 6 * 12 * q * 64 * n * 128 + 2 * 12 * q * (16*math.ceil(p/16)) * (4*128+2*128+6*16)
        dense_ms = statistics.mean(r['dense_bracket_ms'])
        ideal_ms = dense_ms * work / full
        check_close(r['at_dense_rate']['at_dense_rate_ms'], ideal_ms)
        check_close(r['at_dense_rate']['realization'], ideal_ms/r['candidate_ms'])
        check_close(r['speedup'], r['baseline_ms']/r['candidate_ms'])
        f = freq[p,n] if q == 4608 else 0
        assert r['prefix_calls'] == f
        sparse += f*r['candidate_ms']
        legacy += f*r['baseline_ms']
        dense += f*dense_ms
        predicted += f*ideal_ms
        flops += f*work
    if quick:
        return dict(rows=len(rows), splits=max(rows,key=lambda r:r['speedup'])['splits'])
    return dict(rows=len(rows), reused_rows=reused, policy_calls=sum(freq.values()), dense_over_sm90=dense/sparse,
                legacy_over_sm90=legacy/sparse, ideal_dense_speedup=dense/predicted,
                realization=predicted/sparse, sparse_tflops=flops/(sparse*1e9), gap_ms=sparse-predicted,
                weighted_ms=dict(dense=dense, legacy=legacy, sm90=sparse, at_dense_rate=predicted))


def video(path, width, height):
    reader = imageio_ffmpeg.read_frames(str(path))
    try:
        stream = next(reader)
    finally:
        reader.close()
    assert stream['source_size'] == (width,height) and stream['fps'] == 16
    assert imageio_ffmpeg.count_frames_and_secs(str(path))[0] == 105


def quality(folder):
    identities = []
    for path in (SCENE/'dense',SCENE/'legacy',folder):
        assert {f.name for f in path.glob('chunk[0-9][0-9].pt')} == {f'chunk{i:02d}.pt' for i in range(9)}
        identities.append(read(path/'identity.json'))
        video(path/'video.mp4',768,512)
    for k in ('case','seed','chunks','embedding','git','torch','triton','hw'):
        assert len({i[k] for i in identities}) == 1
    assert (identities[0]['case'],identities[0]['seed'],identities[0]['chunks']) == ('horse_field',101,9)
    video(folder/'early_comparison.mp4',2304,544)
    probes = [read(p) for p in (folder/'real_attention').glob('*.json')]
    assert {(r['chunk'],r['step'],r['layer']) for r in probes} == {
        (2,0,1),(3,0,5),(4,0,14),(5,2,17),(6,0,27),(8,3,29)}
    assert all(r['exclusive_samples'] and r['vs_math']['nmse']<2e-5 and r['vs_legacy']['nmse']<2e-5 for r in probes)
    result = {}
    metrics = read(folder/'quality.json')
    assert set(metrics) == {'legacy_vs_dense','sm90_vs_dense','sm90_vs_legacy'}
    for name, q in metrics.items():
        frames = q['per_frame']
        assert q['window'] == [21,101] and all(len(frames[k]) == 80 for k in ('mse','ssim','lpips'))
        for key in ('lpips','ssim'):
            check_close(q[key], statistics.mean(frames[key]))
        mse = statistics.mean(frames['mse'])
        check_close(q['psnr'], -10*math.log10(mse) if mse else 100.)
        result[name] = {k:q[k] for k in ('lpips','ssim','psnr')}
    return result


@lru_cache(maxsize=None)
def trajectory_digest(folder):
    import torch
    sha = hashlib.sha256()
    for c in range(9):
        latent = torch.load(folder/f'chunk{c:02d}.pt', map_location='cpu', weights_only=True)
        assert latent.shape == (1,3,16,64,96) and latent.dtype == torch.bfloat16
        sha.update(latent.contiguous().view(torch.uint8).numpy())
    return sha.hexdigest()


def timings(folder, name, base):
    results = []
    paths = sorted((folder/name).glob('*/result.json'))
    assert paths, f'Missing {name} for {folder.name}'
    for path in paths:
        record = read(path)
        gpu = path.parent.name
        pairs = record['pairs']
        hashes = {base:trajectory_digest(SCENE/base), 'sm90':trajectory_digest(folder)}
        matches = {k:[] for k in hashes}
        assert [p['order'] for p in pairs] == [[base,'sm90'],['sm90',base]]
        for i,p in enumerate(pairs):
            assert p == read(path.parent/f'pair{i}.json')
            values = p['measurements']
            if base == 'dense':
                assert all(v['gpu'] == gpu and v['exclusive_samples'] > 0 for v in values.values())
            else:
                assert p['gpu'] == gpu and p['exclusive_samples'] > 0
            for method,v in values.items():
                assert 0 < v['generation_s'] <= v['generation_vae_s']
                check_close(v['decode_s'],v['generation_vae_s']-v['generation_s'])
                if 'latent_sha256' in v:
                    matches[method].append(v['latent_sha256'] == hashes[method])
            for k in ('generation_s','generation_vae_s'):
                check_close(p['speedup'][k],values[base][k]/values['sm90'][k])
        for k,v in record['median_paired_speedup'].items():
            check_close(v, statistics.median(p['speedup'][k] for p in pairs))
        savings = {k: [1000*(p['measurements'][base][k] - p['measurements']['sm90'][k])
                       for p in pairs] for k in ('generation_s','generation_vae_s','decode_s')}
        results.append(dict(gpu=gpu, paired_speedup=record['median_paired_speedup'],
                            round_savings_ms=savings, round_speedup=[p['speedup'] for p in pairs],
                            timed_matches_video_chunks={k:all(v) if len(v)==len(pairs) else None for k,v in matches.items()},
                            bitwise_repeat=all(v['bitwise_repeat'] for p in pairs for v in p['measurements'].values())))
    return results


def main():
    freq = frequencies()
    native = bench('native_final.json',[2],freq,tma=False)
    screen = bench('tma_quick.json',[1,2,4],freq,tma=True,quick=True)
    follow = read(OUT/'tma_followup.json')
    assert follow['splits'] == screen['splits']
    tma = bench('tma_full.json',[screen['splits']],freq,tma=True)
    check_close(follow['native_speedup'], native['legacy_over_sm90'])
    check_close(follow['tma_speedup'], tma['legacy_over_sm90'])
    folder = SCENE/'sm90_s2_w4_st2'
    quota_check = read(OUT/'quota_sort_check.json')
    with np.load(POLICY/'policies.npz') as data:
        head_quotas = set()
        for i, window in enumerate(data['10_window_step_layer_head'][:7]):
            pages = min(432, 72*(i+3))
            head_quotas.update((pages,*counts(pages)[idx]) for idx in np.unique(window))
    assert quota_check['head_quotas_exact'] == len(head_quotas) and quota_check['kernel_shapes'] == len(freq)
    assert quota_check['source_sha256'] == hashlib.sha256((POLICY/'quota_mask.py').read_bytes()).hexdigest()
    result = dict(native=native,tma_screen=screen,tma=tma,quota_check=quota_check,queue=queue_usage(),quality=quality(folder),
                  legacy_pairs=timings(folder,'timing','legacy'),dense_pairs=timings(folder,'dense_timing','dense'))
    if tma['legacy_over_sm90'] > native['legacy_over_sm90']:
        assert follow['status'] == 'video_complete'
        folder = SCENE/f"sm90_s{screen['splits']}_w4_st2_tma"
        result.update(tma_quality=quality(folder),tma_legacy_pairs=timings(folder,'timing','legacy'))
        if (OUT/'queue/tma_dense_e2e.jsonl').exists():
            result['tma_dense_pairs'] = timings(folder,'dense_timing','dense')
        result['native_tma_latents'] = {
            'native_sha256': trajectory_digest(SCENE/'sm90_s2_w4_st2'),
            'tma_sha256': trajectory_digest(folder),
            'bitwise_equal': trajectory_digest(SCENE/'sm90_s2_w4_st2') == trajectory_digest(folder),
        }
    else:
        assert follow['status'] == 'screened'
    if result.get('tma_dense_pairs'):
        assert all(p['bitwise_repeat'] and all(v is True for v in p['timed_matches_video_chunks'].values())
                   for name in ('legacy_pairs','dense_pairs','tma_legacy_pairs','tma_dense_pairs')
                   for p in result[name]), 'Investigate a continuous run that differs from its video checkpoints'
    report = (OUT/'REPORT.zh.md').read_text()
    for b in (native,tma):
        assert f"{b['dense_over_sm90']:.3f}×" in report and f"{b['realization']:.1%}" in report
    for metrics in (result['quality'], result.get('tma_quality', {})):
        for name, q in metrics.items():
            assert f"| {name} | {q['lpips']:.5f} | {q['ssim']:.5f} | {q['psnr']:.3f} |" in report
    for t in result['legacy_pairs']+result['dense_pairs']+result.get('tma_legacy_pairs', [])+result.get('tma_dense_pairs', []):
        assert all(f'{v:.3f}×' in report for v in t['paired_speedup'].values())
    path = OUT/'acceptance_audit.json'
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
