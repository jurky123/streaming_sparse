"""Finish Inductor's emitted SM90 router binaries on CPU across GPU leases."""
import argparse
import ast
import hashlib
import json
import os
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch._inductor.codecache import TritonCodeCache
from torch._inductor.runtime import triton_helpers
from torch._inductor.runtime.cache_dir_utils import cache_dir
from torch._inductor.runtime.compile_tasks import _set_triton_ptxas_path

OUT = Path(__file__).resolve().parent


def sources(path):
    text = path.read_text()
    if ('torch.ops.stream_sparse.quota_mask.default' not in text
            or 'torch.ops.streaming_sparse.scaled_route_qk.default' not in text):
        return
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == 'async_compile.triton':
            yield tuple(ast.literal_eval(v) for v in node.args[:2])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--watch', action='store_true')
    args = ap.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise RuntimeError('This compiler runs on CPU with CUDA hidden')
    root = Path(cache_dir())
    since = (OUT/'queue/paired_video.jsonl').read_text().splitlines()[0]
    since_ns = int(json.loads(since)['time']*1e9)
    known_files, kernels = set(), set()
    _set_triton_ptxas_path()
    # warm_cache_only uses the explicit architecture, warp size and compiler
    # options embedded in the generated code. No device binary is loaded.
    with patch.object(triton_helpers, 'set_driver_to_gpu', lambda: None):
        while True:
            scan_start = time.time_ns()
            for directory in root.iterdir():
                if len(directory.name) != 2 or not directory.is_dir() or directory.stat().st_mtime_ns < since_ns:
                    continue
                for path in directory.glob('*.py'):
                    if path in known_files:
                        continue
                    stat = path.stat()
                    if stat.st_uid != os.getuid() or stat.st_mtime_ns < since_ns or stat.st_size < 10000:
                        continue
                    begin = time.monotonic()
                    before = len(kernels)
                    for name, code in sources(path):
                        key = hashlib.sha256(code.encode()).digest()
                        if key in kernels:
                            continue
                        kernel = TritonCodeCache.load(name, code)
                        dev = kernel.device_props
                        if (dev.type, dev.cc, dev.warp_size) == ('cuda', 90, 32):
                            kernel.precompile(warm_cache_only=True)
                            kernels.add(key)
                    known_files.add(path)
                    if len(kernels) > before:
                        print(path.name, 'new kernels', len(kernels)-before, 'seconds',
                              round(time.monotonic()-begin, 2), flush=True)
            assert not torch.cuda.is_initialized()
            if not args.watch or (OUT/'acceptance_audit.json').exists():
                return
            since_ns = scan_start - 2_000_000_000
            time.sleep(3)


if __name__ == '__main__':
    main()
