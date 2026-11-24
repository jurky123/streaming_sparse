import csv
import json
from pathlib import Path

import numpy as np

folder = Path(__file__).resolve().parent
baseline = json.loads((folder.parent/'combined_1_5_26/metrics.json').read_text())['off']
selected = json.loads((folder/'selected.json').read_text())
off, full = [np.load(folder/f'local_{name}.npy') for name in ('off', 'full')]

def local_error(data, mask):
    error, energy = data[mask].sum(axis=0)
    return float(error / energy)

layer, step, head = np.indices(off.shape[:3])
eligible = layer > 0
rows = []
for axis, indices in [('layer', layer), ('head', head), ('step', step)]:
    for result in folder.glob(f'{axis}_*.json'):
        value = int(result.stem.split('_')[1])
        mask = eligible & (indices == value)
        measures = json.loads(result.read_text())
        rows.append(dict(axis=axis, index=value, **measures,
                         lpips_gain=baseline['lpips'] - measures['lpips'],
                         local_off=local_error(off, mask), local_on=local_error(full, mask),
                         selected=value in selected[axis]))
rows.sort(key=lambda r: (r['axis'], -r['lpips_gain']))
with (folder/'ranking.csv').open('w') as f:
    writer = csv.DictWriter(f, fieldnames=rows[0])
    writer.writeheader()
    writer.writerows(rows)
mask = np.isin(layer, selected['layer']) & np.isin(step, selected['step']) & np.isin(head, selected['head'])
print(selected, baseline, json.loads((folder/'intersection.json').read_text()), local_error(off,mask),local_error(full,mask))
