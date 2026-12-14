"""Opt-in target backbone RMS and sparse representative-value reconstruction."""
import os

import torch
import triton
import triton.language as tl
from local_experiments.video_runtime_v1.rms_dataflow import fused


def install_rms(generator):
    row = os.getenv("TRANSFER_ROW_RMS") == "1"
    if row:
        from transfer_backbone import row_rms

    for module in generator.model.modules():
        if type(module).__name__ != "WanRMSNorm":
            continue
        original = module.forward
        def forward(x, m=module, native=original):
            if not torch.is_grad_enabled() and x.is_cuda and x.is_contiguous() and x.dtype == m.weight.dtype == torch.bfloat16:
                if row and x.size(-1) in (3072, 5120) and x.numel() >= 512 * x.size(-1):
                    return row_rms(x, m)
                return fused(x, m.weight, m.eps)
            return native(x)
        module.forward = forward


@triton.jit
def _values(MEAN, DETAIL, BASIS, OUT, P: tl.constexpr, MS: tl.constexpr,
            DS: tl.constexpr, BS0: tl.constexpr, BS1: tl.constexpr, BS2: tl.constexpr):
    page = tl.program_id(0)
    head = tl.program_id(1)
    d = tl.arange(0, 128)
    detail = DETAIL + head * DS + page * 24
    zero = tl.full((128,), 0., tl.float32)
    a, b, c = zero, zero, zero
    for j in tl.static_range(8):
        w = tl.load(BASIS + head * BS0 + d * BS1 + j * BS2).to(tl.bfloat16).to(tl.float32)
        a = tl.fma(tl.load(detail + j).to(tl.float32), w, a)
        b = tl.fma(tl.load(detail + 8 + j).to(tl.float32), w, b)
        c = tl.fma(tl.load(detail + 16 + j).to(tl.float32), w, c)
    mean = tl.load(MEAN + head * MS + page * 128 + d).to(tl.float32)
    dest = OUT + (head * P + page) * 512 + d
    tl.store(dest, mean + ((a + b) + c))
    tl.store(dest + 128, mean + ((a - b) - c))
    tl.store(dest + 256, mean + ((b - a) - c))
    tl.store(dest + 384, mean + ((-a - b) + c))


def values(s, basis):
    from local_experiments.video_runtime_v1.stream_attention import full_values
    h, p = s.mean.shape[:2]
    if (torch.is_autocast_enabled() or torch.backends.cuda.matmul.allow_tf32 or s.mean.stride()[1:] != (128,1)
            or s.detail.stride()[1:] != (24,8,1)):
        return full_values(s,basis)
    out = torch.empty((h,p,4,128),device=s.mean.device,dtype=torch.float32)
    _values[(p,h)](s.mean,s.detail,basis,out,p,s.mean.stride(0),s.detail.stride(0),
                    *basis.stride(),num_warps=4,enable_fp_fusion=False)
    return out


def native_rope14(reference):
    from local_experiments.video_runtime_v1.native_rope import _rope_single

    def apply(x, grid_sizes, freqs, start_frame=0):
        if (not x.is_cuda or torch.is_grad_enabled() or x.dtype != torch.bfloat16
                or not x.is_contiguous() or x.shape[0] != 1 or x.shape[2:] != (40,128)
                or freqs.dtype != torch.complex128 or not freqs.is_contiguous() or freqs.shape[1] != 64):
            return reference(x,grid_sizes,freqs,start_frame)
        f,h,w = grid_sizes[0].tolist()
        n = x.size(1)
        if f*h*w != n or start_frame < 0 or start_frame+f > freqs.size(0):
            return reference(x,grid_sizes,freqs,start_frame)
        out = torch.empty_like(x)
        _rope_single[(triton.cdiv(n*40*64,256),)](
            x,torch.view_as_real(freqs),out,n,40,h,w,start_frame,256,num_warps=4,enable_fp_fusion=False)
        return out
    return apply
