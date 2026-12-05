"""Run paired target-native module and correction-scope tables on original frame counts."""
import json,math,os,sys,time,fcntl
from contextlib import nullcontext
from pathlib import Path
from collections import defaultdict
import torch
import torch.nn.functional as F

here=Path(__file__).resolve().parent
base=here.parents[1]
repo=base/'streaming_sparse'
sys.path.insert(0,str(repo/'reproduction/model_transfer'))
from builders import build_longlive,build_causvid
from teacher import TextEmbedding
from attention import TargetAttention,Swap
from capture import capture_dense
from variants import intervention
import lpips

name=sys.argv[1]
out=here/name
lock=(out/'worker.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
is5=name=='longlive'
src=base/'model_transfer_runs'
root=base/('LongLive/LongLive2.0' if is5 else 'CausVid-Plus')
os.chdir(root)
sys.path.insert(0,str(root))
module_cases=[(p,s) for p in ('city_walk','short_721') for s in (721,722)]
scope_cases=[('city_walk',722),('short_721',722),('bird_flight',919),('snow_ski',919)]
module_arms=['full','off','mean','mean_tail','no_tail','mass','whole_window']+(['uniform42'] if is5 else [])
scope_arms=['full','off','reader','all','reader_step1']
def embedding(p):
    f=repo/'profiling/clean_forward/embeddings'/f'{p}.pt'
    if not f.exists():
        f=(base/'.tools/streaming-sparse-vbench-smoke/embeddings' if p=='short_721' else repo/'profiling/conditional_scope/neighbors')/f'{p}.pt'
    return TextEmbedding(f)

def dump(p,r):
    t=p.with_suffix('.tmp')
    t.write_text(json.dumps(r,allow_nan=False))
    t.replace(p)

@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    weights=torch.load(base/('LongLive-2.0-5B/verified.pt' if is5 else 'CausVid-Plus-14B/causal_model.pt'),weights_only=True,map_location='cpu',mmap=True)
    build=build_longlive if is5 else build_causvid
    pipe,generate,(f,c,h,w)=build(root,weights,embedding('city_walk'))
    pipe.to(device='cuda',dtype=torch.bfloat16).eval()
    del weights
    if is5:
        from utils.wan_5b_wrapper import WanVAEWrapper
        vae=WanVAEWrapper()
    else:
        from causvid.models.wan.wan_wrapper import WanVAEWrapper
        vae=WanVAEWrapper('T2V-14B')
    vae=vae.cuda().bfloat16().eval()
    metric=lpips.LPIPS(net='alex').cuda().eval()
    rt=TargetAttention(src/name/'modules',h*w//4,30 if is5 else 40)
    file=src/'correction_joint85'/name/('validated_candidate.json' if is5 else 'policy.json')
    spec=json.loads(file.read_text())
    rt.special_heads=tuple(spec['special_heads'])
    rt.budget_fraction=spec['budget_fraction']
    scorer=Swap([[torch.tensor(x,device='cuda') for x in r] for r in spec['steps']])
    native=sys.modules[type(pipe.generator.model.blocks[0].self_attn).__module__].attention
    def run(scene,seed,n,arm,local=False):
        rt.reset()
        pipe.text_encoder=embedding(scene).cuda().bfloat16()
        if is5:
            pipe.kv_cache_pos=pipe.crossattn_cache_pos=None
        else:
            pipe.kv_cache1=pipe.crossattn_cache=None
        chunks=9 if n==101 else math.ceil((n+3)/(4*f))
        torch.manual_seed(seed)
        noise=torch.randn(1,chunks*f,c,h,w,device='cuda',dtype=torch.bfloat16)
        stats=torch.zeros((len(spec['steps'])+1,2),device='cuda',dtype=torch.float64)
        def adapter(q,k,v,l,ch,step):
            if local and arm.startswith('h11_') and (l!=17 or step=='clean' or (arm not in ('h11_off','h11_all') and arm[4:]!=step)):
                return native(q,k,v)
            y=rt(q,k,v,l,ch,step)
            if not local:return y
            ref=native(q,k,v)
            offset=(13*l+7*(int(step) if step!='clean' else len(spec['steps']))+11*ch)%64
            rows=slice(offset,None,64)
            if arm.startswith('h11_'):
                head=slice(11,12)
            else:
                head=slice(None)
            diff=y[:,rows,head].float()-ref[:,rows,head].float()
            i=len(spec['steps']) if step=='clean' else int(step)
            stats[i,0].add_(diff.square().sum(dtype=torch.float64))
            stats[i,1].add_(ref[:,rows,head].float().square().sum(dtype=torch.float64))
            return ref
        with intervention(rt,arm,spec,scorer), (capture_dense(pipe.generator,None,(),(),(),adapter) if arm!='dense' else nullcontext()):
            torch.cuda.synchronize()
            start=time.monotonic()
            z=generate(noise,chunks)
            torch.cuda.synchronize()
            elapsed=time.monotonic()-start
        return z.cpu(),elapsed,stats.tolist()
    def pixels(z,n):
        rgb=vae.decode_to_pixel(z.cuda())[0,:n]
        assert rgb.size(0)==n
        return ((rgb+1)*127.5).clamp(0,255).byte().cpu()
    def quality(pix,ref):
        ds=[];sse=0
        for a,b in zip(pix.split(4),ref.split(4)):
            a,b=a.cuda().float(),b.cuda().float()
            sse+=(a-b).square().sum(dtype=torch.float64).item()
            def image(x):
                return F.interpolate(x/255,(256,384),mode='bilinear',align_corners=False)*2-1
            ds.extend(metric(image(a),image(b)).flatten().tolist())
        return sum(ds)/len(ds),10*math.log10(255**2*pix.numel()/max(sse,1e-12))
    warm=set()
    suites=[(80,module_cases,module_arms,True),(80,scope_cases,scope_arms,False),(480,scope_cases,scope_arms,False)]
    if os.environ.get('TABLE_SUPPLEMENT')=='1':
        multi=[(p,s) for p in ('kitchen_cook','forest_run','portrait_turn','reef_fish','tennis_match') for s in range(703,707)]
        single=[(p,s) for p in ('bird_flight','snow_ski','kitchen_cook') for s in (917,919)]
        suites=[(101,multi,['full','off','no_tail'],False),(480,single,['h11_off','h11_all']+['h11_'+str(i) for i in range(len(spec['steps']))],True)]
    for n,cases,arms,local in suites:
        for scene,seed in cases:
            stem=f'{scene}_{seed}_{n}'
            if all((out/f'{stem}_{a}.json').exists() and (not local or (out/f'{stem}_{a}.local.json').exists()) for a in arms):continue
            cache=out/f'{stem}_dense.pt'
            if not cache.exists():
                z,_,_=run(scene,seed,n,'dense')
                tmp=cache.with_suffix('.tmp');torch.save(z,tmp);tmp.replace(cache)
            zref=torch.load(cache,weights_only=True,map_location='cpu')
            ref=pixels(zref,n)
            for arm in arms:
                dest=out/f'{stem}_{arm}.json';loc=out/f'{stem}_{arm}.local.json'
                print(stem,arm,flush=True)
                if local and not loc.exists():
                    _,_,steps=run(scene,seed,n,arm,True)
                    err,energy=map(sum,zip(*steps))
                    dump(loc,dict(sse=err,energy=energy,nmse=err/energy,steps=steps))
                    warm.add((n,arm))
                if dest.exists():continue
                if (n,arm) not in warm:
                    run(scene,seed,n,arm)
                    warm.add((n,arm))
                z,sec,_=run(scene,seed,n,arm)
                pix=pixels(z,n)
                lo=21 if n==101 else 0
                lp,ps=quality(pix[lo:],ref[lo:])
                extra={}
                if n==101:
                    ss=[]
                    for a,b in zip(pix[lo:].split(4),ref[lo:].split(4)):
                        x,y=[F.interpolate(t.cuda().float()/255,(256,384),mode='bilinear',align_corners=False) for t in (a,b)]
                        def pool(t):return F.avg_pool2d(t,11,1,5,count_include_pad=False)
                        mx,my=pool(x),pool(y)
                        vx=(pool(x*x)-mx*mx).clamp_min(0)
                        vy=(pool(y*y)-my*my).clamp_min(0)
                        scores=(2*mx*my+.01**2)*(2*(pool(x*y)-mx*my)+.03**2)/((mx*mx+my*my+.01**2)*(vx+vy+.03**2))
                        ss.extend(scores.mean((1,2,3)).tolist())
                    extra['ssim']=sum(ss)/len(ss)
                err=(z.float()-zref.float()).square()
                dump(dest,dict(lpips=lp,psnr=ps,latent_mse=err.mean().item(),latent_mse_from9=err[:,9:].mean().item(),seconds=sec,frames=n,rgb_start=lo,**extra,chunks=z.shape[1]//f))
                from report import report
                report(name)
                print('score',dest.name,lp,flush=True)
    print('main tables complete',flush=True)
main()
from report import report
report(name)
