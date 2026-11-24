import csv,json
from pathlib import Path
import numpy as np

root=Path(__file__).resolve().parent
folder=root/'head11_layers'
off,full=[np.load(root/'axis30'/f'local_{mode}.npy') for mode in ('off','full')]
rows=[]
for layer in range(1,30):
    path=folder/f'layer_{layer}.json'
    if not path.exists():continue
    local=[]
    for arr in (off,full):
        err,energy=arr[layer,:,11,:].sum(axis=0)
        local.append(err/energy)
    rows.append(dict(layer=layer,**json.loads(path.read_text()),local_off=local[0],local_on=local[1]))
rows.sort(key=lambda r:r['lpips'])
if rows:
    with (folder/'ranking.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(len(rows),rows[:5])
