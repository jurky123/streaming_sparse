from pathlib import Path
import json
from statistics import mean
from openpyxl import Workbook
out=Path(__file__).resolve().parent
selection=json.loads((out/'scope_selection.json').read_text())
budget=selection['budget']
w=Workbook();s=w.active;s.title='预算与纠偏实测'
s.append(['预算','纠偏范围','seed','时长','平均LPIPS','平均latent MSE','city_walk LPIPS','short_721 LPIPS','bird_flight LPIPS','snow_ski LPIPS','kitchen_cook LPIPS'])
for f in sorted(out.glob('*.json')):
    if not f.stem.endswith(('_5','_30')):continue
    b,rest=f.stem.split('_',1);name,seed,seconds=rest.rsplit('_',2)
    rows=json.loads(f.read_text());s.append([b,name,int(seed),int(seconds),mean(x['lpips'] for x in rows),mean(x['latent_mse'] for x in rows),*[{x['prompt']:x['lpips'] for x in rows}.get(prompt) for prompt in ['city_walk','short_721','bird_flight','snow_ski','kitchen_cook']]])
s.freeze_panes='C2';s.auto_filter.ref=s.dimensions
for c in 'ABCDEFGHIJK':s.column_dimensions[c].width=24
w.save(out/'自然分页预算与纠偏.xlsx')
