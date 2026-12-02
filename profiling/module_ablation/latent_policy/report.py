import csv,json
from pathlib import Path
from statistics import mean

folder=Path(__file__).resolve().parent
cases=[(p,s) for p in ('city_walk','short_721') for s in (721,722)]
def collect(directory):
    rows=[]
    for p,s in cases:
        d={}
        for phase in ('eval','pairtest'):
            path=directory/f'{phase}-{p}-{s}.json'
            for r in json.loads(path.read_text()):
                key=(r['frames'],r['method'])
                assert key not in d
                d[key]=r
        assert len(d)==8
        for (frames,method),r in d.items():
            base=d[frames,'off'];reader=d[frames,'reader']
            rows.append(dict(prompt=p,seed=s,**r,d_lpips=r['lpips']-base['lpips'],d_mse=r['mse']-base['mse'],d_reader=r['lpips']-reader['lpips']))
    return rows
allrows=[]
for scope,d in [('layer7',folder),('all_layers',folder/'all_layers')]:
    rows=collect(d)
    for r in rows:allrows.append(dict(scope=scope,**r))
    for n in (80,480):
        for m in ('off','reader','latent','pair'):
            rr=[r for r in rows if r['frames']==n and r['method']==m]
            print(scope,n,m,*[round(mean(r[k] for r in rr),6) for k in ('lpips','mse','seconds','d_lpips','d_reader')],sum(r['d_lpips']<0 for r in rr))
with (folder/'paired.csv').open('w') as f:
    w=csv.DictWriter(f,list(dict.fromkeys(k for r in allrows for k in r)));w.writeheader();w.writerows(allrows)
