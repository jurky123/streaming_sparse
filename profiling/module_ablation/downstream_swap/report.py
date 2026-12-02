from pathlib import Path
import json,csv
import numpy as np
d=Path(__file__).resolve().parent
records=[(p.stem,e) for p in sorted(d.glob('*_72[12].json')) for e in json.loads(p.read_text())]
stats=[]
for name in ('reader','local','projected','same_step','step','chunk'):
    actions=0;gains=[];cases=[]
    for case,e in records:
        rs=e['rows'];base=rs[0]
        b=next(r for r in rs if r['action']==e['reader']) if name=='reader' else min(rs,key=lambda r:r[name])
        actions+=int(b['action'] is not None)
        gains.append([base[k]-b[k] for k in ('local','projected','step','chunk')])
        cases.append(case)
    gains=np.array(gains)
    baselines=np.array([[e['rows'][0][k] for k in ('local','projected','step','chunk')] for _,e in records])
    frac=gains.sum(0)/baselines.sum(0)*100
    print(name,actions,'gain %',frac.round(5),'wins',(gains>0).sum(0),'losses',(gains<0).sum(0))
    stats.append([name,len(records),actions,*frac,*((gains>0).sum(0)),*((gains<0).sum(0))])
with (d/'ranking.csv').open('w') as f:
    w=csv.writer(f);w.writerow(['method','events','executed']+[p+'_'+s for p in ('gain_percent','wins','losses') for s in ('local','projected','step','chunk')]);w.writerows(stats)
print('pairs',sum(len(e['rows'])-1 for _,e in records))
