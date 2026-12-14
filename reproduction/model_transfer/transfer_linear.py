"""Optional cuBLASLt BF16 projections for frozen A100 single-video inference."""

import ctypes as ct
import hashlib
import subprocess
import weakref
from functools import lru_cache
from pathlib import Path

import torch
from filelock import FileLock


@lru_cache(None)
def library():
    source = Path(__file__).parent / "csrc/linear_sm80.cc"
    nvidia = Path(torch.__file__).resolve().parents[1] / "nvidia"
    cublas = nvidia / "cublas"
    key = hashlib.sha256(source.read_bytes() + str(cublas).encode()).hexdigest()[:16]
    folder = Path("/tmp/streaming_sparse-0/transfer_hot") / key
    folder.mkdir(exist_ok=True, parents=True)
    binary = folder / "linear.so"
    with FileLock(str(folder / "build.lock")):
        if not binary.exists():
            tmp = binary.with_suffix(".tmp.so")
            subprocess.run(
                [
                    "g++",
                    "-shared",
                    "-fPIC",
                    "-O3",
                    "-std=c++17",
                    "-I" + str(cublas / "include"),
                    "-I" + str(nvidia / "cuda_runtime/include"),
                    "-I/usr/local/cuda/include",
                    str(source),
                    "-o",
                    str(tmp),
                    "-L" + str(cublas / "lib"),
                    "-Wl,-rpath," + str(cublas / "lib"),
                    "-l:libcublasLt.so.12",
                ],
                check=True,
            )
            tmp.replace(binary)
    lib = ct.CDLL(str(binary))
    ptr = ct.c_void_p
    lib.make_plan.argtypes = [ct.c_int] * 3 + [ptr] + [ct.c_int] * 5
    lib.make_plan.restype = ptr
    lib.linear.argtypes = [ptr] * 5
    lib.delete_plan.argtypes = [ptr]
    lib.delete_plan.restype = None
    return lib


def execute(lib, plan, weight, x, out):
    status = lib.linear(
        plan,
        weight.data_ptr(),
        x.data_ptr(),
        out.data_ptr(),
        torch.cuda.current_stream().cuda_stream,
    )
    if status:
        raise RuntimeError(f"cuBLASLt matmul returned {status}")
    return out


def install_linear(module, m, config, *, prefix=0):
    """Bind the frozen weight and bias after the model has moved to CUDA."""
    lib = library()
    k, n = module.in_features, module.out_features
    native = module.forward
    plan = None

    def run(x, out=None):
        nonlocal plan
        if (
            x.shape != (1, m, k)
            or not x.is_contiguous()
            or x.dtype != torch.bfloat16
            or torch.is_grad_enabled()
        ):
            y = native(x)
            return y if out is None else out.copy_(y)
        if plan is None:
            plan = lib.make_plan(m - prefix, n, k, module.bias.data_ptr(), *config)
            if not plan:
                raise RuntimeError(
                    f"Unavailable cuBLASLt plan {config} for {(m - prefix, n, k)}"
                )
            weakref.finalize(run, lib.delete_plan, plan)
        if out is None:
            out = x.new_empty(1, m, n)
        if prefix:
            torch.addmm(module.bias, x[0, :prefix], module.weight.t(), out=out[0, :prefix])
            execute(lib, plan, module.weight, x[:, prefix:], out[:, prefix:])
            return out
        return execute(lib, plan, module.weight, x, out)

    run.native = native
    module.forward = run
    module.transfer_linear = True


# (algorithm, tile, stages, CTA swizzle, custom option). No split-K or workspace.
TILE = (21, 20, 11, 0, 0)  # 128x128, 32x5
SQUARE_14B = (21, 24, 9, 0, 0)  # 256x128, 32x3


def install_panel5(block):
    # 6912 x 3072 fills six waves of 108 128x256 tiles. For the last
    # 128 rows use 96 smaller 64x64 tiles instead of another partial wave.
    a, c = block.self_attn, block.cross_attn
    for module in (a.q, a.k, a.v, a.o, c.q, c.o, block.ffn[2]):
        install_linear(module, 7040, (21, 15, 18, 0, 0), prefix=6912)


def install(block, five, *, square_only=False):
    a, c = block.self_attn, block.cross_attn
    tokens = 7040 if five else 4680
    for module in (a.q, a.k, a.v, a.o, c.q, c.o):
        install_linear(module, tokens, TILE if five else SQUARE_14B)
    if square_only:
        return
    for module in (block.ffn[0], block.ffn[2]):
        install_linear(module, tokens, TILE)
