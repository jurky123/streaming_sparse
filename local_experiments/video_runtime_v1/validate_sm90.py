"""Paired H200 validation using the VBench intersection worker's actual policy."""
import argparse
import faulthandler
import hashlib
import json
import os
import socket
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import lru_cache
from pathlib import Path
from unittest.mock import patch

import torch
import triton
from filelock import FileLock

from ..broad_common import Engine
from ..learned_cache.io import atomic, digest, disk_guard
from ..rollout_suite import generate_chunk
from ..stream_eval_common import REPO, Watch, decode, native_vae, save_video
from . import legacy_components, sm90_attention
from .accepted_tiers import config
from .attention import Workspace
from .bench_sm90 import error, exclusive_worker, reference, validate_samples
from .deployment import configure, load_weights, make_runtime
from .quality_resume import resume_denoising
from .theoretical_cost import page_lut_throughput

POLICY = REPO / 'reproduction/vbench_current'
TEACHER = REPO / 'checkpoints/self_forcing_dmd.pt'
CHECKS = {(2, 0, 1), (3, 0, 5), (4, 0, 14), (5, 2, 17), (6, 0, 27), (8, 3, 29)}


def stored(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def read_json(path):
    return json.loads(path.read_text())


def backend_dir(a, backend):
    if backend == 'sm90':
        backend = f'sm90_s{a.splits}_w{a.warps}_st{a.stages}' + ('_tma' if a.tma else '')
    return a.output / f'{a.case}_s{a.seed}_{a.chunks}chunks' / backend


def chunk_path(folder, c):
    return folder / f'chunk{c:02}.pt'


def trajectory(folder, chunks):
    return torch.cat([stored(chunk_path(folder, c)) for c in range(chunks)], 1)


def checked_clean(clean):
    cpu = clean.detach().cpu()
    if cpu.shape != (1,3,16,64,96) or cpu.dtype != torch.bfloat16 or not torch.isfinite(cpu).all():
        raise ValueError('Invalid clean video latent')
    return cpu


def shared_identity(a, emb_path):
    return dict(case=a.case, seed=a.seed, chunks=a.chunks, embedding=digest(emb_path),
                git=subprocess.check_output(['git','rev-parse','HEAD'], cwd=REPO, text=True).strip(),
                torch=str(torch.__version__), triton=triton.__version__, hw=torch.cuda.get_device_name())


def file_version(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns


def read_teacher():
    version = file_version(TEACHER)
    sha = digest(TEACHER)
    state = torch.load(TEACHER, map_location='cpu', weights_only=False, mmap=True)
    if version != file_version(TEACHER):
        raise RuntimeError('Teacher checkpoint changed while preparing CPU weights')
    return version, sha, state


@torch.no_grad()
def prepare_host_teacher():
    from streaming_sparse.v08 import backbone
    version, sha, state = read_teacher()
    original_sha, original_load = backbone.sha, torch.load
    def file_sha(path):
        return sha if path == TEACHER else original_sha(path)

    def load(f, *args, **kwargs):
        if f == TEACHER and not args and kwargs == {'map_location': 'cpu', 'weights_only': False}:
            return state
        return original_load(f, *args, **kwargs)

    # Run the original strict load and BF16 conversion before the GPU lease.
    with patch.object(backbone, 'sha', file_sha), patch.object(torch, 'load', load):
        teacher = backbone.load_teacher(device='cpu')
    if version != file_version(TEACHER):
        raise RuntimeError('Teacher checkpoint changed during host initialization')
    return version, teacher


def engine_from_teacher(prepared):
    from streaming_sparse.v08 import backbone
    version, teacher = prepared
    if version != file_version(TEACHER):
        return Engine()
    def transfer(device='cuda'):
        return teacher.to(device=device, dtype=torch.bfloat16, non_blocking=True)
    with patch.object(backbone, 'load_teacher', transfer):
        engine = Engine()
    if version != file_version(TEACHER):
        raise RuntimeError('Teacher checkpoint changed during device initialization')
    return engine


def setup(a, dense, prepared=None):
    start = time.monotonic()
    cfg = config('base' if dense else 'intersection', local_assets=REPO,
                 attention_backend='legacy' if dense else 'sm90', sm90_splits=a.splits,
                 sm90_warps=a.warps, sm90_stages=a.stages, sm90_tma=a.tma)
    if dense:
        cfg.mode = 'dense_native'
    configure(cfg)
    engine = Engine() if prepared is None else engine_from_teacher(prepared)
    print(f'backbone ready in {time.monotonic()-start:.2f}s', flush=True)
    engine.wrapper.requires_grad_(False)
    emb_path = REPO / 'artifacts/broad_coverage_20261030/embeddings' / (a.case + '.pt')
    emb = stored(emb_path).cuda()
    shared = shared_identity(a, emb_path)
    if dense:
        from .backbone_ops import install
        install(engine, cfg)
        def generate(fn=generate_chunk):
            return torch.cat([fn(engine, emb, a.seed, c) for c in range(a.chunks)], 1)
        return engine, engine, generate, shared

    model, reader, phi, basis, weights = load_weights(cfg)
    print(f'sparse weights ready at {time.monotonic()-start:.2f}s', flush=True)
    rt = make_runtime(engine, model, reader, phi, basis, cfg)
    # queue_policy imports the adjacent quota, graph and anchor modules just as
    # it does when the VBench worker is launched as a script.
    sys.path.insert(0, str(POLICY))
    from queue_policy import attach
    generate = attach(rt, engine, 10)
    print(f'policy and runtime ready at {time.monotonic()-start:.2f}s', flush=True)
    shared.update(weights={k:v for k,v in weights.items() if k.endswith('_sha')},
                  policy_sha=digest(POLICY/'policies.npz'), policy_index=10,
                  reader_scope=digest(cfg.pset_policy), clean='dense')
    return engine, rt, lambda fn=generate_chunk: generate(emb, a.seed, a.chunks, chunk_fn=fn), shared


def real_checks(engine, folder):
    original = legacy_components.attention
    old_ws = Workspace()
    old_ws.fused_exact_tail = old_ws.tail_merge = old_ws.strided_tail = True
    def checked(q, k, v, summary, basis, ids, workspace, **kwargs):
        args = (q, k, v, summary, basis, ids)
        candidate = lambda: original(*args, workspace, **kwargs)
        current = candidate()
        c, step, layer = (engine.current[x] for x in ('chunk','step','layer'))
        row_path = folder / 'real_attention' / f'c{c}_s{step}_l{layer}.json'
        if (c, step, layer) not in CHECKS or row_path.exists():
            return current
        baseline = lambda: original(*args, old_ws, **kwargs)
        target = baseline()
        full = error(current, target)
        head, tile = layer % q.size(2), (11*layer) % (q.size(1)//64)
        rows, answer = reference(args, head=head, tile=tile)
        mathematical = error(current[0,rows,head], answer)
        old_math = error(target[0,rows,head], answer)
        if not (full['nmse'] < 2e-5 and mathematical['nmse'] < 2e-5):
            raise RuntimeError(f'Attention mismatch at {(c,step,layer)}: {full}, {mathematical}')
        dense = lambda: engine.dense(q,k,v)
        with Watch() as watch:
            dense_first = triton.testing.do_bench_cudagraph(dense, rep=30)
            first = triton.testing.do_bench_cudagraph(baseline, rep=30)
            new = triton.testing.do_bench_cudagraph(candidate, rep=30)
            last = triton.testing.do_bench_cudagraph(baseline, rep=30)
            dense_last = triton.testing.do_bench_cudagraph(dense, rep=30)
        validate_samples(watch)
        row = dict(chunk=c, step=step, layer=layer, head=head, tile=tile,
                   pages=k.size(1)//64, selected=ids.size(-1), gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                   baseline_ms=(first+last)/2, candidate_ms=new,
                   dense_bracket_ms=[dense_first,dense_last], exclusive_samples=len(watch.rows),
                   at_dense_rate=page_lut_throughput(k.size(1)//64, ids.size(-1), (dense_first+dense_last)/2,
                                                     new, query_tokens=q.size(1),heads=q.size(2)),
                   vs_legacy=full, vs_math=mathematical, legacy_vs_math=old_math)
        atomic(row_path, row)
        print('real_attention', row, flush=True)
        return current
    return patch.object(legacy_components, 'attention', checked)


def finish_video(a, folder, z, vae, replayed):
    frames = decode(vae, z, a.frames)
    if not (folder/'video.mp4').exists():
        save_video(folder/'video.mp4', frames)
    atomic(folder/'video.json', dict(frames=sum(map(len,frames)), height=512, width=768,
                                     replayed=replayed, gpu=os.environ['CUDA_VISIBLE_DEVICES']))


def video(a, backend, engine, rt, generate, shared, get_vae):
    folder = backend_dir(a, backend)
    folder.mkdir(parents=True, exist_ok=True)
    meta = dict(shared, backend=backend)
    if backend == 'sm90':
        meta.update(kernel=digest(sm90_attention.__file__), splits=a.splits,
                    warps=a.warps, stages=a.stages, tma=a.tma)
    manifest = folder/'identity.json'
    if manifest.exists() and read_json(manifest) != meta:
        raise RuntimeError(f'Existing checkpoints belong to another configuration: {folder}')
    atomic(manifest, meta)
    if backend != 'dense':
        rt.workspace.attention_backend = backend
    if ((folder/'video.json').is_file() and (folder/'video.mp4').is_file()
        and all(chunk_path(folder, c).is_file() for c in range(a.chunks))
        and (backend != 'sm90' or all((folder/'real_attention'/f'c{c}_s{s}_l{l}.json').is_file()
                                       for c,s,l in CHECKS))):
        return True
    rt.reset()
    resumed = False
    progress_identity = (digest(manifest), digest(POLICY/'quota_mask.py'))
    def chunk(e, emb, seed, c):
        nonlocal resumed
        path = chunk_path(folder, c)
        pending = path.with_suffix('.pending.pt')
        progress = path.with_suffix('.denoise.pt')
        if path.exists():
            clean = stored(path).cuda()
            e.forward(clean, emb, c, 4)
            resumed = True
            pending.unlink(missing_ok=True)
            progress.unlink(missing_ok=True)
            return clean
        if pending.exists():
            clean = checked_clean(stored(pending)).cuda()
            # A cold commit can outlast an entire short lease. Capture its
            # Python stack only while replaying a provisional quality chunk.
            with (folder/'pending_commit.log').open('a') as trace:
                print(f'chunk {c} on {os.environ["CUDA_VISIBLE_DEVICES"]}', file=trace, flush=True)
                faulthandler.dump_traceback_later(4, repeat=True, file=trace)
                try:
                    e.forward(clean, emb, c, 4)
                finally:
                    faulthandler.cancel_dump_traceback_later()
            resumed = True
        else:
            forward = e.forward
            def save_before_commit(x, condition, index, step):
                if step == 4:
                    # The denoised latent is ready before the KV commit. A fresh
                    # worker can reconstruct this commit from earlier clean chunks.
                    atomic(pending, checked_clean(x), tensor=True)
                    print('denoised', backend, c, flush=True)
                return forward(x, condition, index, step)
            with ExitStack() as scope:
                scope.enter_context(patch.object(e, 'forward', save_before_commit))
                if backend != 'dense' and c >= 2:
                    resumed |= progress.is_file()
                    scope.enter_context(resume_denoising(e, c, progress, progress_identity, checked_clean))
                clean = generate_chunk(e, emb, seed, c)
        atomic(path, checked_clean(clean), tensor=True)
        pending.unlink(missing_ok=True)
        progress.unlink(missing_ok=True)
        print('saved', backend, c, flush=True)
        return clean
    if backend == 'sm90':
        with real_checks(engine, folder):
            z = generate(chunk)
        if len(list((folder/'real_attention').glob('*.json'))) != len(CHECKS):
            raise RuntimeError('Incomplete real attention sample set')
    else:
        z = generate(chunk)
    finish_video(a, folder, z, get_vae(), resumed)
    return resumed


def score(a, vae):
    folders = {name:backend_dir(a, name) for name in ('dense','legacy','sm90')}
    for folder in folders.values():
        if not (folder/'video.json').exists():
            return False
    out = folders['sm90']/'quality.json'
    with FileLock(str(out)+'.lock'):
        if not out.exists():
            compare_videos(a, vae, folders, out)
    return True


def compare_videos(a, vae, folders, out):
    import lpips
    import numpy as np
    from PIL import Image, ImageDraw, ImageFont
    from ..high_sparse_experiment import prefix_quality
    identities = [read_json(path/'identity.json') for path in folders.values()]
    for key in ('embedding', 'case', 'seed', 'chunks', 'git', 'torch', 'triton', 'hw'):
        if len({i[key] for i in identities}) != 1:
            raise ValueError(f'Unpaired inputs or runtimes: {key}')
    os.environ['TORCH_HOME'] = str(REPO/'artifacts/rollout_acceptance_20261030/torch_cache')
    metric = lpips.LPIPS(net='alex').eval().requires_grad_(False)
    def pixels(name):
        return decode(vae, trajectory(folders[name], a.chunks).cuda()[:, :27], 105)
    # Compare uncompressed VAE output. Encoded MP4 is for visual inspection.
    frames = {name:pixels(name) for name in folders}
    comparisons = {}
    for x,y in (('legacy','dense'), ('sm90','dense'), ('sm90','legacy')):
        result = prefix_quality(frames[x], frames[y], metric)
        comparisons[x+'_vs_'+y] = result
        print(x, 'vs', y, {k:v for k,v in result.items() if k!='per_frame'}, flush=True)
    width = frames['dense'][0].shape[2]
    banner = Image.new('RGB', (3*width,32), color=(24,24,24))
    draw = ImageDraw.Draw(banner)
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 20)
    except OSError:
        font = ImageFont.load_default()
    for i, label in enumerate(('Dense', 'intersection / legacy', 'intersection / SM90')):
        draw.text((i*width+10,4), label, fill='white', font=font)
    header = np.asarray(banner)
    def comparison_frames():
        for chunks in zip(frames['dense'], frames['legacy'], frames['sm90']):
            for triplet in zip(*chunks):
                yield [np.concatenate((header,np.concatenate(triplet,axis=1)),axis=0)]
    save_video(folders['sm90']/'early_comparison.mp4', comparison_frames())
    atomic(out, comparisons)


def timed_video(rt, generate, vae, frames, reference):
    rt.reset()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    z = generate()
    torch.cuda.synchronize()
    generation_s = time.perf_counter() - start
    pixels = decode(vae, z, frames)
    torch.cuda.synchronize()
    total_s = time.perf_counter() - start
    if sum(map(len, pixels)) != frames:
        raise RuntimeError('Incomplete timed video')
    cpu = z.cpu()
    return dict(generation_s=generation_s, generation_vae_s=total_s, decode_s=total_s-generation_s,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                latent_sha256=hashlib.sha256(cpu.contiguous().view(torch.uint8).numpy()).hexdigest(),
                bitwise_repeat=torch.equal(cpu, reference), repeat_error=error(cpu, reference))


def time_one_backend(a, rt, generate, vae, shared):
    # The warm-up and timed run both start with an empty KV cache. Save only
    # timings and repeatability, keeping video checkpoints independent.
    rt.reset()
    warm = generate()
    decode(vae, warm, a.frames)
    reference = warm.cpu()
    del warm
    with Watch() as watch:
        measurement = timed_video(rt, generate, vae, a.frames, reference)
    validate_samples(watch)
    atomic(a.timing_output, dict(backend=a.phase, gpu=os.environ['CUDA_VISIBLE_DEVICES'],
           identity=shared, exclusive_samples=len(watch.rows), **measurement))


def timing_command(a, backend, dest):
    cmd = [sys.executable, '-u', '-m', 'local_experiments.video_runtime_v1.validate_sm90',
           backend, '--output', str(a.output), '--case', a.case, '--seed', str(a.seed),
           '--chunks', str(a.chunks), '--splits', str(a.splits), '--warps', str(a.warps),
           '--stages', str(a.stages), '--timing-output', str(dest)]
    if a.tma:
        cmd.append('--tma')
    return cmd


@contextmanager
def prepare_timing_pair(a):
    # Two independent processes, exactly as in the sequential comparison. Both
    # finish their CPU work before the lease and only the signalled one uses CUDA.
    with tempfile.TemporaryDirectory(prefix='sm90-timing-') as temp, ExitStack() as stack:
        workers = {}
        for name in ('dense','sm90'):
            parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
            stack.enter_context(parent)
            dest = Path(temp)/(name+'.json')
            with child:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES='', STREAM_H200_LEASE_FD=str(child.fileno()))
                proc = subprocess.Popen(timing_command(a, name, dest), cwd=REPO, env=env,
                                        pass_fds=(child.fileno(),))
            stack.callback(proc.wait)
            stack.callback(proc.terminate)
            workers[name] = proc, parent, dest
        for name,(proc, parent, _) in workers.items():
            if parent.recv(1) != b'R':
                raise RuntimeError(f'{name} CPU preparation failed with exit {proc.wait()}')
        yield workers


def paired_dense(a, prepared=None, lease_fds=()):
    # Each backend installs different model hooks. Separate sequential processes
    # on one leased GPU preserve the native Dense path and its sparse counterpart.
    gpu = os.environ['CUDA_VISIBLE_DEVICES']
    folder = backend_dir(a, 'sm90') / 'dense_timing' / gpu
    folder.mkdir(parents=True, exist_ok=True)
    identity = dict(case=a.case, seed=a.seed, chunks=a.chunks, gpu=gpu, splits=a.splits,
                    warps=a.warps, stages=a.stages, tma=a.tma, kernel=digest(sm90_attention.__file__),
                    script=digest(__file__), policy=digest(POLICY/'policies.npz'),
                    git=subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip())
    rounds = []
    for i in range(a.pairs):
        path = folder / f'pair{i}.json'
        if path.exists():
            previous = read_json(path)
            if previous['identity'] != identity:
                raise RuntimeError(f'Incompatible saved Dense timing pair at {path}')
            rounds.append(previous)
            continue
        order = ('dense','sm90') if i%2 == 0 else ('sm90','dense')
        samples = {}
        for backend in order:
            dest = folder / 'last_sample.json'
            if prepared and backend in prepared:
                proc, channel, sample_path = prepared.pop(backend)
                socket.send_fds(channel, [gpu.encode('ascii')], lease_fds)
                code = proc.wait()
                if code == 0:
                    atomic(dest, read_json(sample_path))
            else:
                code = subprocess.run(timing_command(a, backend, dest), cwd=REPO).returncode
            if code:
                raise SystemExit(code)
            row = read_json(dest)
            if row['gpu'] != gpu or row['backend'] != backend:
                raise RuntimeError('Dense timing child used an unexpected GPU or backend')
            samples[backend] = row
        for key in ('case','seed','chunks','embedding','git','torch','triton','hw'):
            if samples['sm90']['identity'][key] != samples['dense']['identity'][key]:
                raise RuntimeError(f'Dense and sparse timing inputs differ for {key}')
        ratios = {k:samples['dense'][k]/samples['sm90'][k] for k in ('generation_s','generation_vae_s')}
        result = dict(identity=identity, order=order, measurements=samples, speedup=ratios)
        atomic(path, result)
        rounds.append(result)
        print('dense / sm90', i, ratios, flush=True)
    atomic(folder/'result.json', dict(pairs=rounds, median_paired_speedup={
        k:statistics.median(r['speedup'][k] for r in rounds) for k in ('generation_s','generation_vae_s')}))


def paired(a, rt, generate, vae):
    folder = backend_dir(a, 'sm90') / 'timing' / os.environ['CUDA_VISIBLE_DEVICES']
    records = []
    refs = {name:trajectory(backend_dir(a,name), a.chunks) for name in ('legacy','sm90')}
    for rep in range(a.pairs):
        path = folder/f'pair{rep}.json'
        if path.exists():
            records.append(read_json(path))
            continue
        order = ('legacy','sm90') if rep%2 == 0 else ('sm90','legacy')
        measurements = {}
        with Watch() as watch:
            for name in order:
                rt.workspace.attention_backend = name
                measurements[name] = timed_video(rt, generate, vae, a.frames, refs[name])
        validate_samples(watch)
        row = dict(order=list(order), gpu=os.environ['CUDA_VISIBLE_DEVICES'],
                   exclusive_samples=len(watch.rows), measurements=measurements,
                   speedup={key:measurements['legacy'][key]/measurements['sm90'][key]
                            for key in ('generation_s', 'generation_vae_s')})
        atomic(path, row)
        records.append(row)
        print('pair', rep, row, flush=True)
    atomic(folder/'result.json', dict(pairs=records, median_paired_speedup={
        key:statistics.median(r['speedup'][key] for r in records) for key in records[0]['speedup']}))


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=['dense','legacy','sm90','paired','paired-dense','score'])
    parser.add_argument('--timing-output', type=Path, help='Measure a warmed Dense or SM90 worker for a same-card pair')
    parser.add_argument('--output', type=Path, default=REPO/'artifacts/sm90_kernel_20261201')
    parser.add_argument('--case', default='horse_field')
    parser.add_argument('--seed', type=int, default=101)
    parser.add_argument('--chunks', type=int, choices=range(9,42), default=9)
    parser.add_argument('--pairs', type=int, default=2)
    parser.add_argument('--splits', type=int, choices=[1,2,4,8], default=2)
    parser.add_argument('--warps', type=int, choices=[4,8], default=4)
    parser.add_argument('--stages', type=int, default=2)
    parser.add_argument('--tma', action='store_true')
    a = parser.parse_args()
    if a.pairs < 1:
        parser.error('--pairs must be positive')
    if a.timing_output and a.phase not in ('dense','sm90'):
        parser.error('--timing-output requires dense or sm90')
    a.frames = min(480, 12*a.chunks-3)
    a.output.mkdir(parents=True, exist_ok=True)
    disk_guard(a.output, min_free_gib=5, max_run_gib=3)
    lease_fd = os.environ.pop('STREAM_H200_LEASE_FD', None)
    if a.phase == 'paired-dense':
        if lease_fd is None:
            paired_dense(a)
        else:
            from local_setup.run_idle_h200 import receive_lease
            with prepare_timing_pair(a) as workers:
                lease_fds = receive_lease(int(lease_fd))
                paired_dense(a, workers, lease_fds)
        return
    torch.set_num_threads(3)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    staged = None
    if lease_fd is not None:
        if not (a.phase == 'paired' or a.timing_output) or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
            raise RuntimeError('Expected a host-only video worker before the GPU lease')
        staged = prepare_host_teacher()
        if torch.cuda.is_initialized():
            raise RuntimeError('Host preparation unexpectedly initialized CUDA')
        from local_setup.run_idle_h200 import receive_lease
        print('host teacher ready, waiting for an idle H200', flush=True)
        receive_lease(int(lease_fd))
    get_vae = lru_cache(maxsize=1)(native_vae)
    dense_folder = backend_dir(a, 'dense')
    decode_dense = (a.phase == 'dense' and not a.timing_output
                    and (dense_folder/'identity.json').is_file()
                    and all(chunk_path(dense_folder, c).is_file() for c in range(a.chunks)))
    with ThreadPoolExecutor(max_workers=1) as host:
        start = time.monotonic()
        pending = None if a.phase == 'score' or decode_dense or staged is not None else host.submit(prepare_host_teacher)
        exclusive_worker()
        if torch.cuda.get_device_capability() != (9,0) or 'H200' not in torch.cuda.get_device_name():
            raise RuntimeError('This validation requires an idle H200')
        print(f'exclusive device ready in {time.monotonic()-start:.2f}s', flush=True)
        if decode_dense:
            emb = REPO/'artifacts/broad_coverage_20261030/embeddings'/(a.case+'.pt')
            if read_json(dense_folder/'identity.json') != dict(shared_identity(a, emb), backend='dense'):
                raise RuntimeError(f'Incompatible saved Dense trajectory at {dense_folder}')
            if not ((dense_folder/'video.json').is_file() and (dense_folder/'video.mp4').is_file()):
                z = torch.cat([checked_clean(stored(chunk_path(dense_folder,c))) for c in range(a.chunks)], 1)
                finish_video(a, dense_folder, z.cuda(), get_vae(), True)
            if (backend_dir(a,'sm90')/'video.json').is_file():
                score(a, get_vae())
            return
        if a.phase == 'score':
            if not score(a, get_vae()):
                raise RuntimeError('All three video trajectories are required for scoring')
            return
        if a.timing_output:
            get_vae()
        print(f'loading {a.phase} at {time.monotonic()-start:.2f}s', flush=True)
        prepared = staged if staged is not None else pending.result()
        print(f'host teacher ready at {time.monotonic()-start:.2f}s', flush=True)
        engine, rt, generate, shared = setup(a, a.phase == 'dense', prepared)
        del prepared
        del staged
        del pending
    if a.timing_output:
        time_one_backend(a, rt, generate, get_vae(), shared)
        return
    # Save real-input kernel probes early, including on a short GPU lease.
    methods = ('sm90','legacy') if a.phase == 'paired' else (a.phase,)
    resumed = [video(a, method, engine, rt, generate, shared, get_vae) for method in methods]
    if a.phase == 'paired':
        if any(resumed):
            # Commit replay skips denoising graphs. Finish both trajectories and
            # score them before warming both backends in their original order.
            score(a, get_vae())
            for method in methods:
                rt.workspace.attention_backend = method
                rt.reset()
                decode(get_vae(), generate(), a.frames)
        paired(a, rt, generate, get_vae())
    if not (backend_dir(a,'sm90')/'quality.json').exists():
        score(a, get_vae())


if __name__ == '__main__':
    main()
