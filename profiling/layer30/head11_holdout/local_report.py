from pathlib import Path
import csv
import numpy as np
root=Path(__file__).resolve().parent
files=sorted(root.glob('*_off.npy'))
assert len(files)==6
local={}
for mode in ('off','all'):
    a=sum(np.load(f.with_name(f.name.replace('_off.npy',f'_{mode}.npy'))) for f in files)
    local[mode]=a
with (root/'summary.csv').open() as f:
    rows=list(csv.DictReader(f))
for r in rows:
    ix=int(r['scope'].split('_')[1]) if r['scope'].startswith('layer') else slice(1,30)
    for key in ('off','all'):
        a=local['off' if r['scope']=='off' else key][ix].reshape(-1,2).sum(0)
        r['local_nmse_'+key]=a[0]/a[1]
with (root/'quality_time_local.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
