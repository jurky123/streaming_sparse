"""Bounded SM90 numerical contracts and paired device benchmarks; no video claim."""
import argparse
import json
import math
import hashlib
import os
import sys
from pathlib import Path

import torch
import triton

from .attention import Workspace
from .theoretical_cost import page_lut_throughput
from . import legacy_components, sm90_attention
from ..review_v1.ops import Summary
from ..stream_eval_common import GPUNotExclusive, Watch, identify_gpu_process


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2) + '\n')
    temp.replace(path)


def policy_shapes():
    """Count sparse layer calls and select one deployed quota vector for each LUT size."""
    import numpy as np
    path = Path(__file__).resolve().parents[2] / 'reproduction/vbench_current'
    sys.path.insert(0, str(path))
    from quota_counts import counts
    policy = np.load(path/'policies.npz')['10_window_step_layer_head'][:7]
    shapes = {}
    for index, window in enumerate(policy):
        pages = min(432, 72*(index+3))
        quotas = np.asarray(counts(pages))[window].reshape(-1,12,2)
        for quota in quotas:
            total = 24 + quota.sum(-1)
            assert (total == total[0]).all()
            entry = shapes.setdefault((pages,int(total[0])), dict(calls=0, current=quota[:,0].tolist()))
            entry['calls'] += 1
    return shapes


def inputs(p, count, n=4608, scale=1., padded=False, current_quota=None):
    torch.manual_seed(701 + p + count)
    def rand(*shape):
        return torch.randn(*shape, device='cuda', dtype=torch.bfloat16)
    q = rand(1, n, 12, 128) * scale
    k, v = rand(1, p * 64, 12, 128), rand(1, p * 64, 12, 128)
    kg = k[0].transpose(0, 1).reshape(12, p, 4, 16, 128)
    vg = v[0].transpose(0, 1).reshape_as(kg)
    basis = torch.linalg.qr(torch.randn(12, 128, 8, device='cuda')).Q.contiguous()
    haar = q.new_tensor([[1,1,-1,-1], [1,-1,1,-1], [1,-1,-1,1]], dtype=torch.float32)
    keys = kg.float().mean(3).bfloat16()
    mean = vg.float().mean((2,3)).bfloat16()
    code = torch.einsum('hprd,hdk->hprk', vg.float().mean(3), basis.bfloat16().float())
    detail = (torch.einsum('ar,hprk->hpak', haar, code)/4).bfloat16()
    stats = torch.zeros(12, p, 4, 12, device='cuda', dtype=torch.bfloat16)
    s = Summary(keys, mean, detail, stats)
    if padded:
        values = []
        for name in ('keys', 'mean', 'detail', 'stats'):
            x = getattr(s, name)
            buf = x.new_zeros((12, max(p,432), *x.shape[2:]))
            buf[:, :p].copy_(x)
            values.append(buf[:, :p])
        s = Summary(*values)
    else:
        # The compact fixture must match resident page order even when einsum
        # returns a strided view for the three Haar coefficients.
        s.detail = s.detail.contiguous()
    scores = torch.rand(12, n//64, p, device='cuda')
    own = (torch.arange(n//64, device='cuda') % min(p, 72) + max(0, p-72))[None].expand(12, -1)
    scores.scatter_(-1, own[..., None], 4.)
    if current_quota is not None:
        cur = torch.tensor(current_quota,device='cuda')[:,None,None]
        selected = torch.ones_like(scores,dtype=torch.bool)
        for page_range,quota in ((slice(24,p-72),count-24-cur),(slice(p-72,p),cur)):
            rank = scores[...,page_range].argsort(-1,descending=True).argsort(-1)
            selected[...,page_range] = rank < quota
        assert (selected.sum(-1)==count).all() and selected.gather(-1,own[...,None]).all()
        scores.masked_fill_(~selected,-torch.inf)
    elif count >= 25:
        scores[..., :24] += 2
    ids = scores.topk(count,dim=-1).indices.int()
    return q, k, v, s, basis, ids


@torch.no_grad()
def reference(args, head=0, tile=0):
    q,k,v,s,basis,ids=args
    rows=torch.tensor([0,13,31,63], device=q.device)+tile*64
    query=q[0, rows, head].float()
    selected=ids[head,tile].long()
    kk=k[0,:,head].reshape(-1,64,128)[selected].flatten(0,1).float()
    vv=v[0,:,head].reshape(-1,64,128)[selected].flatten(0,1).float()
    omitted=torch.ones(s.mean.shape[1],device=q.device,dtype=torch.bool)
    omitted[selected]=False
    pk=s.keys[head,omitted].float()
    haar=q.new_tensor([[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]],dtype=torch.float32)
    pv=s.mean[head,omitted].float()[:,None]+torch.einsum('ar,pak,dk->prd',haar,s.detail[head,omitted].float(),basis[head].bfloat16().float())
    z=torch.cat((query@kk.T/math.sqrt(128),query@pk.flatten(0,1).T/math.sqrt(128)+math.log(16)),1)
    values=torch.cat((vv,pv.flatten(0,1)),0)
    return rows,(z.softmax(-1)@values)


def error(out, target):
    d=out.float()-target.float()
    return dict(max_abs=float(d.abs().max()), nmse=float(d.square().sum()/target.float().square().sum().clamp_min(1.e-20)))


def exclusive_worker():
    try:
        return identify_gpu_process()
    except GPUNotExclusive as exc:
        print(exc, file=sys.stderr, flush=True)
        raise SystemExit(os.EX_TEMPFAIL) from exc


def validate_samples(watch):
    if any(row.get('peers') for row in watch.rows):
        print('Other GPU contexts sampled during timing',file=sys.stderr,flush=True)
        raise SystemExit(os.EX_TEMPFAIL)
    watch.validate()


@torch.no_grad()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--output',default='artifacts/sm90_kernel_20261201/synthetic.json')
    ap.add_argument('--quick',action='store_true')
    ap.add_argument('--splits',default='1,2,4')
    ap.add_argument('--warps',type=int,default=4)
    ap.add_argument('--exact-block',type=int,default=64)
    ap.add_argument('--tma',action='store_true')
    ap.add_argument('--stages',type=int,default=2)
    a=ap.parse_args()
    device_identity=exclusive_worker()
    watch=Watch()
    watch.__enter__()
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    shapes=policy_shapes()
    cases=[(432,64,4608,1.,True)] if a.quick else [
        (p,count,4608,1.,True) for p,count in sorted(shapes)]+[(73,1,128,16.,True),(72,72,128,1.,False)]
    choices=list(map(int,a.splits.split(',')))
    identity=dict(suite=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),quick=a.quick,
                  splits=choices,exact_block=a.exact_block,tma=a.tma,warps=a.warps,stages=a.stages)
    report=dict(device=torch.cuda.get_device_name(),torch=torch.__version__,triton=triton.__version__,
                source_sha256=hashlib.sha256(Path(sm90_attention.__file__).read_bytes()).hexdigest(),
                identity=identity,device_identity=device_identity,rows=[],status='running')
    if Path(a.output).exists():
        previous=json.loads(Path(a.output).read_text())
        if any(previous.get(k)!=report[k] for k in ('identity','source_sha256','device','torch','triton')):
            raise ValueError('Choose a new output path for the changed benchmark')
        report['rows']=[r for r in previous['rows'] if r['speed_valid']]
    write(a.output,report)
    for p,count,n,scale,padded in cases:
        remaining=[s for s in choices if not any((r['pages'],r['count'],r['splits'])==(p,count,s)
                                                  for r in report['rows'])]
        if not remaining:
            continue
        quota=shapes.get((p,count),{})
        args=inputs(p,count,n,scale,padded,quota.get('current'))
        qh,kh,vh=(tensor.transpose(1,2) for tensor in args[:3])
        dense=lambda:torch.nn.functional.scaled_dot_product_attention(qh,kh,vh)
        w=Workspace()
        w.fused_exact_tail=w.tail_merge=w.strided_tail=True
        w.anchor_scale=w.column_mass=False
        baseline=lambda:legacy_components.attention(*args,w)
        ref=baseline().clone()
        dense_rows,mathematical=reference(args)
        base_ms=triton.testing.do_bench_cudagraph(baseline,rep=60)
        for splits in remaining:
            ws=Workspace()
            run=lambda:sm90_attention.attention(*args,ws,splits=splits,warps=a.warps,exact_block=a.exact_block,stages=a.stages,tma=a.tma)
            out=run()
            torch.cuda.synchronize()
            err=error(out,ref)
            exact_err=error(out[0,dense_rows,0],mathematical)
            assert torch.isfinite(out).all() and err['nmse']<2.e-5 and exact_err['nmse']<2.e-5,(p,count,splits,err,exact_err)
            dense_first=triton.testing.do_bench_cudagraph(dense,rep=60)
            ms=triton.testing.do_bench_cudagraph(run,rep=60)
            base2=triton.testing.do_bench_cudagraph(baseline,rep=60)
            dense_last=triton.testing.do_bench_cudagraph(dense,rep=60)
            watch.sample()
            kernel=ws.sm90_kernel
            tma_loads=kernel.asm['ptx'].count('cp.async.bulk.tensor')
            assert not a.tma or tma_loads>0, 'TMA descriptor loads missing from compiled kernel'
            row=dict(pages=p,count=count,query_tokens=n,scale=scale,padded_summary=padded,splits=splits,
                     warps=a.warps,exact_block=a.exact_block,stages=a.stages,tma=a.tma,
                     tma_load_instructions=tma_loads,device_uuid=os.environ['CUDA_VISIBLE_DEVICES'],
                     summary_capacity=args[3].mean.stride(0)//128,basis_dtype=str(args[4].dtype),
                     prefix_calls=quota.get('calls',0),current_quota=quota.get('current'),
                     registers=kernel.n_regs,spills=kernel.n_spills,shared_bytes=kernel.metadata.shared,
                     wgmma_instructions=kernel.asm['ptx'].count('wgmma.mma_async'),
                     speed_valid=all(not x.get('peers') and not x.get('error') for x in watch.rows),
                     baseline_ms=(base_ms+base2)/2,candidate_ms=ms,speedup=(base_ms+base2)/(2*ms),
                     dense_bracket_ms=[dense_first,dense_last],
                     at_dense_rate=page_lut_throughput(p,count,(dense_first+dense_last)/2,ms,
                                                      query_tokens=n, exact_block=a.exact_block),
                     vs_legacy=err,vs_math=exact_err,workspace_bytes=ws.bytes())
            report['rows'].append(row)
            write(a.output,report)
            print(json.dumps(row),flush=True)
    watch.__exit__(None,None,None)
    validate_samples(watch)
    report['status']='complete_synthetic_only'
    report['gpu_watch']=watch.rows
    write(a.output,report)


if __name__=='__main__':
    main()
