import csv,json
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parent
def metrics(p,s,n,k):return json.loads((folder/f'{p}_{s}_{n}_{k}.json').read_text())
train=[('city_walk',721),('short_721',721)]
test=[('city_walk',722),('short_721',722),('bird_flight',919),('snow_ski',919)]
def rows(cases,keys,n):
    result=[]
    for k in keys:
        scores=[metrics(*case,n,k) for case in cases]
        gains=[r['lpips']-metrics(*case,n,'off')['lpips'] for case,r in zip(cases,scores)]
        result.append(dict(name=k,frames=n,**{m:np.mean([r[m] for r in scores]) for m in scores[0]},delta=np.mean(gains),wins=sum(g<0 for g in gains),**{f'{p}_{s}_delta':g for (p,s),g in zip(cases,gains)}))
    return result
def save(name,r):
    with (folder/name).open('w') as f:
        w=csv.DictWriter(f,r[0]);w.writeheader();w.writerows(r)
axes=[(a,range(i,n)) for a,i,n in [('L',1,30),('H',0,12),('S',0,4)]]
rank=rows(train,[f'{a}{i}' for a,ii in axes for i in ii],80)
off,on=[sum(np.load(folder/f'local-{p}-{k}.npy') for p,_ in train) for k in ('off','on')]
for r in rank:
    axis=r['name'][0];idx=int(r['name'][1:]);mask=np.indices(off.shape[:3])[{'L':0,'H':2,'S':1}[axis]]==idx
    for k,v in [('off',off),('on',on)]:
        err,energy=v[mask].sum(0);r['local_'+k]=err/energy
save('rankings.csv',sorted(rank,key=lambda x:(x['name'][0],x['delta'])))
selection=json.loads((folder/'selection.json').read_text())
keys=['off','full',selection['best'],'intersection','top_layers','top_heads','top_step','reader_'+selection['best'],'reader_intersection','reader_top_layers','reader_top_heads','reader_top_step']
res=[r for n in [80,480] for r in rows(test,keys,n)]
save('validation.csv',res)
for r in res: print(r['frames'],r['name'],*[round(r[m],5) for m in ('lpips','delta','psnr','mse')],r['wins'])
