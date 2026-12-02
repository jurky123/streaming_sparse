from pathlib import Path
import json,csv
import torch,numpy as np
import torch.nn.functional as F
from local_experiments.stream_eval_common import decode,native_vae
import lpips
L=list(range(1,30));H=list(range(12));S=list(range(4))
def spec(ls=L,hs=H,ss=S):
    return {f'{l}:{s}':hs for l in ls for s in ss}
def single():
    return {**{f'L{i}':spec(ls=[i]) for i in L},**{f'H{i}':spec(hs=[i]) for i in H},**{f'S{i}':spec(ss=[i]) for i in S}}
def select(folder):
    values={}
    for k in single():
        values[k]=np.mean([json.loads((folder/f'{p}_721_80_{k}.json').read_text())['lpips'] for p in ('city_walk','short_721')])
    axes=[[int(k[1:]) for k in sorted(values,key=values.get) if k[0]==axis][:size] for axis,size in [('L',7),('H',3),('S',1)]]
    ls,hs,ss=axes
    best=min(values,key=values.get)
    cases={best:single()[best],'intersection':spec(ls,hs,ss),'top_layers':spec(ls=ls),'top_heads':spec(hs=hs),'top_step':spec(ss=ss)}
    (folder/'selection.json').write_text(json.dumps(dict(top=axes,best=best)))
    return cases
def evaluate(rt,e,gen,emb,p,seed,out,reader=False):
    folder=out/'sensitivity'
    cases={'off':{},'full':spec(),**(single() if seed==721 else select(folder))}
    if reader:
        selection=json.loads((folder/'selection.json').read_text())
        cases={'reader_'+k:cases[k] for k in (selection['best'],'intersection','top_layers','top_heads','top_step')}
    vae=native_vae();metric=lpips.LPIPS(net='alex').cuda().eval()
    for n,ch in ([(80,7)] if seed==721 else [(80,7),(480,41)]):
        rt.set_pset_schedule({});rt.reset()
        cache=out/f'dense-{p}-{seed}-{n}.pt'
        if cache.exists():rz=torch.load(cache,weights_only=True).cuda()
        else:
            rt.sparse_output_probe=lambda l,s,q,k,v,y:e.dense(q,k,v)
            rz=gen(emb,seed,ch);rt.sparse_output_probe=None
        ref=np.concatenate(decode(vae,rz,n))
        for k,sc in cases.items():
            path=folder/f'{p}_{seed}_{n}_{k}.json'
            if path.exists():continue
            rt.set_pset_schedule(sc);rt.reset();z=gen(emb,seed,ch)
            pix=np.concatenate(decode(vae,z,n));scores=[];sse=0.
            for i in range(0,n,4):
                def im(a):
                    x=torch.tensor(a[i:i+4].copy(),device='cuda').permute(0,3,1,2).float()/255
                    return F.interpolate(x,(256,384),mode='bilinear',align_corners=False)*2-1
                scores.extend(metric(im(pix),im(ref)).flatten().tolist())
                sse+=np.square(pix[i:i+4].astype(np.float32)-ref[i:i+4]).sum(dtype=np.float64)
            path.write_text(json.dumps(dict(lpips=np.mean(scores),mse=float((z.float()-rz.float()).square().mean()),psnr=10*np.log10(255**2/(sse/pix.size)))))
            print(p,seed,n,k,flush=True)
    if seed==721:
        for name,sc in [('off',{}),('on',spec())]:
            path=folder/f'local-{p}-{name}.npy'
            if path.exists():continue
            sums=torch.zeros((30,4,12,2),device='cuda',dtype=torch.float64)
            def probe(l,s,q,k,v,y):
                target=e.dense(q,k,v)
                if s<4:
                    rows=slice((13*l+7*s+11*e.current['chunk'])%64,None,64)
                    ref=target[:,rows].float()
                    sums[l,s,:,0]+=(y[:,rows].float()-ref).square().sum((0,1,3))
                    sums[l,s,:,1]+=ref.square().sum((0,1,3))
                return target
            rt.set_pset_schedule(sc);rt.sparse_output_probe=probe;rt.reset()
            gen(emb,seed,7);np.save(path,sums.cpu().numpy())
        rt.sparse_output_probe=None
