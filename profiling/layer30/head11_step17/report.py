import csv,json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
previous=root.parent/'head11_holdout'
def load(folder,case,scope):
    return json.loads((folder/f'{case}_{scope}.json').read_text())
def save(name,rows):
    with (root/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)

pairs=[]
summary=[]
for scope in ['off',*[f'step_{i}' for i in range(4)],'all']:
    rows=[]
    local=[]
    for scene in ['bird_flight','snow_ski','kitchen_cook']:
        for seed in [917,919]:
            case=f'{scene}_{seed}'
            data=load(previous,case,'layer_17') if scope=='all' else load(root,case,scope)
            off=load(previous if scope=='all' else root,case,'off')
            sums=np.stack([np.load(root/f'{case}_{mode}.npy') for mode in ('off','all')])
            sums=sums[:,int(scope[-1])] if scope.startswith('step') else sums.sum(axis=1)
            if scope=='off':sums[1]=sums[0]
            local.append(sums)
            rows.append(dict(scene=scene,seed=seed,scope=scope,**data,delta_lpips=data['lpips']-off['lpips'],delta_seconds=data['seconds']-off['seconds'],off_seconds=off['seconds'],local_off=sums[0,0]/sums[0,1],local_on=sums[1,0]/sums[1,1]))
    total=sum(local)
    avg=lambda k:np.mean([r[k] for r in rows])
    summary.append(dict(scope=scope,lpips=avg('lpips'),delta_lpips=avg('delta_lpips'),wins=sum(r['delta_lpips']<0 for r in rows),latent_mse=avg('latent_mse'),seconds=avg('seconds'),delta_seconds=avg('delta_seconds'),overhead_pct=100*avg('delta_seconds')/avg('off_seconds'),local_off=total[0,0]/total[0,1],local_on=total[1,0]/total[1,1]))
    pairs.extend(rows)
save('pairs.csv',pairs)
save('summary.csv',summary)
