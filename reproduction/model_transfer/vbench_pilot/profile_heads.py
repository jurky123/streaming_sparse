"""Target head maps using held-out-from-VBench teacher Q64 and upstream recent-mass classifier."""
import importlib.util, json
import torch
from manifest import ASSETS, REPO, RUN

script=REPO/'external_baselines/Forcing-KV/configs_head/head_profile.py'
spec=importlib.util.spec_from_file_location('forcing_head_profile',script)
upstream=importlib.util.module_from_spec(spec)
spec.loader.exec_module(upstream)

@torch.inference_mode()
def main():
    torch.set_num_threads(4)
    for name,frame,heads,depth,chunk in [('longlive',880,24,30,4),('causvid',1560,40,40,7)]:
        dest=RUN/f'{name}_heads.json'
        if dest.exists():continue
        scores={}
        # Layer 0 never uses head groups in upstream inference.
        for layer in range(1,depth):
            sums=None
            for scene in ('forest_run_113','kitchen_cook_557'):
                path=ASSETS/name/scene/f'chunk{chunk}_step0_layer{layer}.pt'
                record=torch.load(path,mmap=True,map_location='cpu',weights_only=True)
                q,k=(record[x][0].transpose(0,1) for x in ('q','k'))
                head_mass=[]
                for qh,kh in zip(q.split(2),k.split(2)):
                    logits=(qh.float()@kh.float().transpose(-1,-2))*qh.size(-1)**-.5
                    mass=logits.softmax(-1).unflatten(-1,(-1,frame)).sum(-1)
                    head_mass.append(mass.sum(1,keepdim=True))
                masses=torch.cat(head_mass)
                sums=masses if sums is None else sums+masses
            for head in range(heads):
                scores[layer,head]=upstream.compute_attn_score(sums[head],upstream.LAST_K,upstream.SKIP_FIRST_K)
        result=upstream.build_head_config(scores)
        result['num_layers']=depth
        result['unused_dense_layer']=0
        result['calibration']=dict(prompts=['forest_run_113','kitchen_cook_557'],step=0,chunk=chunk,query_rows_per_prompt=64,threshold=.8,skip_first=1,last_frames=4)
        tmp=dest.with_suffix('.tmp')
        tmp.write_text(json.dumps(result,indent=2))
        tmp.replace(dest)
        print(name,'classified',len(scores),flush=True)
if __name__=='__main__': main()
