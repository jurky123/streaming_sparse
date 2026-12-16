import argparse
from contextlib import nullcontext
import json, math, os, sys, time, subprocess
from pathlib import Path
from manifest import ASSETS, BASE, CODE, HIST, REPO, RUN, METHODS

import torch
sys.path[:0] = [str(CODE.parent),str(CODE.parent/"table_dec05")]
from teacher import TextEmbedding, causvid
from builders import build_longlive
from attention import TargetAttention, Swap
from capture import capture_dense

def write_video(path, pix):
    n,h,w,c = pix.shape
    tmp=path.with_suffix('.tmp.mp4')
    cmd=['ffmpeg','-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}',
         '-r','16','-i','-','-an','-c:v','libx264','-pix_fmt','yuv420p','-crf','18','-threads','4',str(tmp)]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for frame in pix:
            proc.stdin.write(frame.contiguous().numpy().tobytes())
        proc.stdin.close()
        if proc.wait(): raise RuntimeError('ffmpeg encoding failed')
    probe=subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=nb_frames','-of','csv=p=0',str(tmp)])
    assert int(probe)==n
    tmp.replace(path)

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=('longlive','causvid'))
    parser.add_argument('kind',choices=('short','long'))
    parser.add_argument('--methods',nargs='+',default=list(METHODS),choices=METHODS)
    parser.add_argument('--limit',type=int)
    parser.add_argument('--legacy', action='store_true', help='Replay the original VBench implementation')
    a=parser.parse_args()
    # Backbone kernels bind at construction. Run ours in its own process.
    if 'ours' in a.methods and len(a.methods)>1 and not a.legacy:
        common=[sys.executable,__file__,a.model,a.kind]
        if a.limit is not None:
            common.extend(['--limit',str(a.limit)])
        for methods in (['ours'],[m for m in a.methods if m!='ours']):
            subprocess.run([*common,'--methods',*methods],check=True)
        return
    five=a.model=='longlive'
    root=BASE/('LongLive/LongLive2.0' if five else 'CausVid-Plus')
    sys.path.insert(0,str(root))
    os.chdir(root)
    rows=[p for p in json.loads((RUN/'prompts.json').read_text()) if p['kind']==a.kind][:a.limit]
    def dest(p,method):
        return RUN/'videos'/a.model/method/a.kind/f"{p['i']}_701.mp4"
    def embedding(p):
        return TextEmbedding(HIST/'embeddings'/f"{a.kind}_{p['i']}.pt")
    if all(dest(p,m).is_file() for p in rows for m in a.methods): return
    if not a.legacy and 'ours' not in a.methods:
        for key in list(os.environ):
            if key.startswith('TRANSFER_'):
                del os.environ[key]
    preset='legacy'
    if a.methods==['ours'] and not a.legacy:
        from transfer_preset import install_default
        if install_default(five):
            preset='sxm_v2'
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    weights=torch.load(BASE/('LongLive-2.0-5B/verified.pt' if five else 'CausVid-Plus-14B/causal_model.pt'),
                       mmap=True,map_location='cpu',weights_only=True)
    pipe,generate,(frames,channels,h,w)=(build_longlive if five else causvid)(root,weights,embedding(rows[0]))
    pipe.to(device='cuda',dtype=torch.bfloat16).eval()
    del weights
    if five:
        from utils.wan_5b_wrapper import WanVAEWrapper
        vae=WanVAEWrapper()
    else:
        from causvid.models.wan.wan_wrapper import WanVAEWrapper
        vae=WanVAEWrapper('T2V-14B')
    vae=vae.bfloat16().eval()
    n=80 if a.kind=='short' else 480
    chunks=math.ceil((n+3)/(4*frames))
    if 'ours' in a.methods:
        assets=ASSETS
        rt=TargetAttention(assets/a.model/'modules',h*w//4,30 if five else 40)
        spec=json.loads((assets/'correction_joint85'/a.model/('validated_candidate.json' if five else 'policy.json')).read_text())
        rt.layers=set(spec['layers'])
        rt.special_heads=tuple(spec['special_heads'])
        rt.current_share=spec['current_share']
        rt.budget_fraction=spec['budget_fraction']
        rt.scorer=Swap([[torch.tensor(x,device='cuda') for x in s] for s in spec['steps']])
        rt.batch_reader_policy=True
        if not five: rt.packed_cache_last_layer=2
    for p in rows:
        pipe.text_encoder=embedding(p).cuda().bfloat16()
        for method in a.methods:
            path=dest(p,method)
            if path.exists(): continue
            path.parent.mkdir(parents=True,exist_ok=True)
            if five: pipe.kv_cache_pos=pipe.crossattn_cache_pos=pipe.crossattn_cache_neg=None
            else: pipe.kv_cache1=pipe.crossattn_cache=None
            if method=='dense': ctx=nullcontext()
            elif method=='ours':
                rt.reset()
                ctx=capture_dense(pipe.generator,None,(),(),(),rt)
            else:
                from baselines import baseline
                ctx=baseline(method,a.model,pipe,frames,h*w//4,chunks,a.kind)
            torch.manual_seed(701)
            noise=torch.randn(1,chunks*frames,channels,h,w,device='cuda',dtype=torch.bfloat16)
            print('START',a.model,a.kind,p['i'],method,flush=True)
            with ctx:
                start=time.monotonic()
                z=generate(noise,chunks)
                torch.cuda.synchronize()
                sec=time.monotonic()-start
            if five: pipe.kv_cache_pos=pipe.crossattn_cache_pos=pipe.crossattn_cache_neg=None
            else: pipe.kv_cache1=pipe.crossattn_cache=None
            if method=='ours': rt.reset()
            torch.cuda.empty_cache()
            pix=vae.cuda().decode_to_pixel(z)[0,:n]
            assert len(pix)==n and torch.isfinite(pix).all()
            pix=((pix+1)*127.5).clamp(0,255).byte().permute(0,2,3,1).cpu()
            vae.cpu()
            write_video(path,pix)
            path.with_suffix('.json').write_text(json.dumps(dict(model=a.model,method=method,backend=preset,prompt=p,seed=701,frames=n,chunks=chunks,
                                                        width=pix.shape[2],height=pix.shape[1],fps=16,generation_seconds=sec)))
            print('DONE',path,round(sec,2),flush=True)
if __name__=='__main__':
    main()
