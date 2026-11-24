import csv,json
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
rows=[]
for path in sorted(root.glob('*.json')):
    prompt,last=path.stem.split('_9',1)
    seed,name=('9'+last).split('_',1)
    data=json.loads(path.read_text())
    base=json.loads((root/f'{prompt}_{seed}_off.json').read_text())
    rows.append(dict(prompt=prompt,seed=seed,scope=name,**data,delta_lpips=data['lpips']-base['lpips'],delta_seconds=data['seconds']-base['seconds'],off_seconds=base['seconds']))
def save(name,items):
    with (root/name).open('w') as file:
        writer=csv.DictWriter(file,fieldnames=items[0])
        writer.writeheader()
        writer.writerows(items)
if rows:
    save('paired.csv',rows)
    summary=[]
    for scope in set(r['scope'] for r in rows):
        group=[r for r in rows if r['scope']==scope]
        avg=lambda k:mean(r[k] for r in group)
        summary.append(dict(scope=scope,n=len(group),lpips=avg('lpips'),delta_lpips=avg('delta_lpips'),wins=sum(r['delta_lpips']<0 for r in group),latent_mse=avg('latent_mse'),seconds=avg('seconds'),delta_seconds=avg('delta_seconds'),overhead_pct=100*avg('delta_seconds')/avg('off_seconds')))
    save('summary.csv',sorted(summary,key=lambda r:r['lpips']))
