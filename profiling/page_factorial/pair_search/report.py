import itertools,json
from pathlib import Path
import numpy as np
folder=Path(__file__).resolve().parent
parts=[{0,*c} for c in itertools.combinations(range(1,8),3)]
single=[i for i,p in enumerate(parts) if len(p&set(range(4)))!=2]
data={}
for path in sorted(folder.glob('*_72[12].json')):
    rows=np.array(json.loads(path.read_text()),dtype=float)
    for l,h in itertools.product((3,8),(3,8)):
        block=rows[(rows[:,0]==l)&(rows[:,1]==h)]
        block=block[np.lexsort(tuple(block[:,i] for i in (5,4,3,2)))]
        data[path.stem,l,h]=block.reshape(-1,35,block.shape[-1])
def evaluate(ids,col):
    sums=np.zeros(4);wins=0;replay=0;count=0
    for block in data.values():
        train=block[block[:,0,2]==2][:,ids,col]
        test=block[block[:,0,2]>2]
        choice=train.sum(0).argmin()
        e=test[:,ids,col]
        vals=[e[:,0].sum(),e[:,choice].sum(),e.min(1).sum(),test[:,0,8].sum()]
        sums+=vals; wins+=vals[1]<vals[0];count+=len(e)
        replay+=test[:,0,9].sum()
    print(len(ids),col,'groups',len(data),'wins',wins,'events',count,'natural/fixed/event',sums[:3]/sums[3],'replay',replay/sums[3])
for ids in (list(range(35)),single):
    for col in (6,7):evaluate(ids,col)
for name in ('response','residual'):
    sums=np.zeros(3);wins=0
    for (stem,l,h),block in data.items():
        prompt,seed=stem.rsplit('_',1)
        idx=json.loads((folder/f'signatures-{prompt}-{seed}.json').read_text())[f'{l}_{h}_{name}']
        b=block[block[:,0,2]>2]
        old,new=b[:,0,6].sum(),b[:,idx,6].sum()
        sums+=[old,new,b[:,0,8].sum()]
        wins+=new<old
    print(name,sums[:2]/sums[2],wins)
for state in range(3):
    sums=np.zeros(4);events=0;changed=0
    for (stem,l,h),block in data.items():
        prompt,seed=stem.rsplit('_',1)
        IDs=json.loads((folder/f'signatures-{prompt}-{seed}.json').read_text())
        b=block[(block[:,0,2]>2)&(block[:,0,10]==state)]
        rid=IDs[f'{l}_{h}_residual'];qid=IDs[f'{l}_{h}_response']
        sums+=[b[:,0,6].sum(),b[:,rid,6].sum(),b[:,qid,6].sum(),b[:,0,8].sum()]
        events+=len(b);changed+=(b[:,rid,10]!=state).sum()
    print('selected',state,'events',events,'changed count',changed,'natural,residual,response',sums[:3]/sums[-1] if events else None)
