import json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent

def read(n):
    with np.load(out/f'{n}.npz') as f:
        return f['sse'][2:,...,:54].astype(float),f['dense_energy'][2:].astype(float)

s,e=map(sum,zip(*(read(f'{p}_{seed}') for p in ['forest_run','kitchen_cook'] for seed in [113,557])))
grid=json.loads((out/'forest_run_113.json').read_text())['counts']
for mode in ['total','split','both']:
    table=np.zeros(e.shape,dtype=np.uint8)
    for a,b in [(0,1),(1,2),(2,3),(3,5)]:
        cost=np.sum(grid[str(min(432,(3+a)*72))][:54],1)[::9]
        for st in [slice(0,4),slice(4,5)]:
            err=s[a:b,st].sum(0)/e[a:b,st].sum(0)[...,None]
            x=err.reshape(*err.shape[:-1],6,9)
            share=np.full(x.shape[:-1],3) if mode=='total' else x.argmin(-1)
            v=np.take_along_axis(x,share[...,None],axis=-1)[...,0].mean(2,keepdims=True)
            lo,hi=0.,max(1.,v.max())
            for _ in range(55):
                mid=(hi+lo)/2
                level=(v+mid*cost).argmin(-1)
                if cost[level].mean()>cost[2]:lo=mid
                else:hi=mid
            level=np.full(share.shape[:-1],2) if mode=='split' else np.broadcast_to((v+hi*cost).argmin(-1),share.shape[:-1])
            table[a:b,st]=level*9+np.take_along_axis(share,level[...,None],axis=-1)[...,0]
    np.save(out/f'{mode}.npy',table)
    for hold in ['snow_ski_917','bird_flight_919']:
        ss,ee=read(hold)
        print(mode,hold,np.take_along_axis(ss,table[...,None],axis=-1).sum()/ee.sum())
