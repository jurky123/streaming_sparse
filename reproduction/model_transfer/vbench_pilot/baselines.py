"""Target-native quality adapters based on the checked-out historical implementations."""
import importlib.util
import json, math, sys, types
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from capture import capture_dense
from manifest import REPO, RUN

def light_modules():
    # Avoid importing the Self-Forcing backbone into the target model's wan namespace.
    name='_pilot_light'
    if name not in sys.modules:
        folder=REPO/'external_baselines/LightForcing/wan/modules'
        pkg=types.ModuleType(name)
        pkg.__path__=[str(folder)]
        sys.modules[name]=pkg
    from _pilot_light import kernel, sparse_attention
    return kernel,sparse_attention

@triton.jit
def _frame_attention(Q,K,V,LUT,O, NQ:tl.constexpr, FRAME:tl.constexpr, BLOCKS:tl.constexpr,
                     H:tl.constexpr, D:tl.constexpr, TOP:tl.constexpr):
    tile=tl.program_id(0)
    head=tl.program_id(1)
    row=tile*64+tl.arange(0,64)
    col=tl.arange(0,64)
    d=tl.arange(0,D)
    qo=(row[:,None]*H+head)*D+d[None,:]
    q=tl.load(Q+qo,row[:,None]<NQ,0)
    m=tl.full((64,),-float('inf'),tl.float32)
    den=tl.full((64,),0.,tl.float32)
    out=tl.full((64,D),0.,tl.float32)
    for j in range(TOP):
        page=tl.load(LUT+(head*tl.cdiv(NQ,64)+tile)*TOP+j).to(tl.int32)
        inner=(page%BLOCKS)*64+col
        token=(page//BLOCKS)*FRAME+inner
        off=(token[:,None]*H+head)*D+d[None,:]
        k=tl.load(K+off,inner[:,None]<FRAME,0)
        v=tl.load(V+off,inner[:,None]<FRAME,0)
        logits=tl.dot(q,tl.trans(k))*(1.4426950408889634/11.313708498984761)
        logits=tl.where(inner[None,:]<FRAME,logits,-float('inf'))
        new_m=tl.maximum(m,tl.max(logits,1))
        alpha=tl.exp2(m-new_m)
        p=tl.exp2(logits-new_m[:,None])
        out=out*alpha[:,None]+tl.dot(p.to(v.dtype),v)
        den=den*alpha+tl.sum(p,1)
        m=new_m
    tl.store(O+qo,out/den[:,None],row[:,None]<NQ)

class Light:
    def __init__(self,frames,frame_tokens,chunks,kind,dense):
        self.frames,self.width,self.dense=frames,frame_tokens,dense
        self.kernel,up=light_modules()
        self.window=21 if kind=='short' else 12
        self.keep,self.near=(6,2) if kind=='short' else (3,1)
        target,base=(.88,.98) if kind=='short' else (.85,.95)
        self.ratios=up.calculate_chunk_sparsities(chunks*frames,frames,self.window,
                                                  dict(sparsity=target,sparsity_base=base))

    def __call__(self,q,k,v,layer,chunk,step):
        if chunk==0:return self.dense(q,k,v)
        f=self.width
        if k.size(1)>self.window*f:
            k,v=(torch.cat([x[:,:f],x[:,-(self.window-1)*f:]],1) for x in (k,v))
        q,k,v=q.contiguous(),k.contiguous(),v.contiguous()
        _,n,heads,d=q.shape
        nf=k.shape[1]//f
        assert k.shape[1]==nf*f and d==128
        # Pool each real frame separately so the SM80 top-k block map respects frame boundaries.
        b=triton.cdiv(f,64)
        qp=self.kernel.mean_pool_blhd(q,64)
        kp=self.kernel.mean_pool_blhd(k.view(nf,f,heads,d),64).view(1,nf*b,heads,d)
        past=nf-self.frames
        if past>self.keep:
            ids=self.kernel._select_2stage_middle_frames(qp,kp,b,past,self.keep,1,self.near)
            scores=self.kernel.score_full_selected_blocks_from_frames(qp,kp,ids,b,past,1,1,self.near)
        else:
            scores=qp.transpose(1,2)@kp.permute(0,2,3,1)
        top=max(1,int((1-self.ratios[chunk])*scores.size(-1)))
        lut=scores.topk(top,dim=-1,sorted=False).indices.contiguous()
        out=torch.empty_like(q)
        _frame_attention[(triton.cdiv(n,64),heads)](q,k,v,lut,out,n,f,b,heads,d,top,num_warps=4,num_stages=3)
        return out

class ForcingKV:
    def __init__(self,name,frames,frame_tokens,dense):
        self.frame=frame_tokens
        self.frames=frames
        self.dense=dense
        self.patches=6 if frame_tokens%6==0 else 5
        assert frame_tokens%self.patches==0
        spec=json.loads((RUN/f'{name}_heads.json').read_text())
        self.groups={r['layer_idx']:(r['static_head'],r['dynamic_head']) for r in spec['layers']}
        self.extra={}

    def __call__(self,q,k,v,layer,chunk,step):
        f=self.frame
        if chunk==0:return self.dense(q,k,v)
        n=q.size(1)
        recent=-(n+f)
        # Before allocation and on layer zero the upstream cache retains sink + one recent frame.
        def gather(x,extra):
            parts=[x[:,:f]]
            if extra is not None:
                # At read time this range starts at the preceding chunk's old temporal frame.
                start=x.size(1)-2*n-f
                assert start>=f
                parts.append(x.index_select(1,extra+start))
            parts.append(x[:,recent:])
            return torch.cat(parts,1)
        if chunk<2 or layer==0:
            return self.dense(q,gather(k,None),gather(v,None))
        static,dynamic=self.groups[layer]
        chosen=self.extra.get(chunk)
        if step=='clean' and layer==1:
            # On the clean commit compare old temporal + current frames against their successors.
            score_heads=dynamic
            if not score_heads:
                raise ValueError('reference layer 1 needs temporal heads for dynamic patch selection')
            seq=k[:,recent:,score_heads,:].reshape(self.frames+1,f,-1)
            sim=F.cosine_similarity(seq[:-1],seq[1:],dim=-1)
            width=f//self.patches
            ids=sim.reshape(-1,width).mean(-1).topk(self.patches,largest=False).indices.sort().values
            self.extra[chunk+1]=(ids[:,None]*width+torch.arange(width,device=q.device)).flatten()
        out=torch.empty_like(q)
        for heads,extra in ((static,None),(dynamic,chosen)):
            if heads:
                out[:,:,heads,:]=self.dense(q[:,:,heads,:].contiguous(),gather(k,extra)[:,:,heads,:].contiguous(),
                                             gather(v,extra)[:,:,heads,:].contiguous())
        return out

def baseline(method,model,pipe,frames,frame_tokens,chunks,kind):
    block=pipe.generator.model.blocks[0]
    native=sys.modules[type(block.self_attn).__module__].attention
    adapter=(Light(frames,frame_tokens,chunks,kind,native) if method=='lightforcing'
             else ForcingKV(model,frames,frame_tokens,native))
    return capture_dense(pipe.generator,None,(),(),(),adapter,first_sparse_layer=0,first_sparse_chunk=0)
