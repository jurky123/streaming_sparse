"""Print paired video effects using only completed trajectories for each arm."""
import csv
import json
from pathlib import Path
from statistics import mean

root = Path(__file__).resolve().parent
path = root / 'longlive'
local = json.loads((path / 'local_holdout.json').read_text())
print('5B local step-end relative MSE reduction (%), n =', len(local))
for field in ('old_refit_gain', 'paired_rank_at_old_gate', 'gain', 'oracle'):
    print(field, f'{100 * mean(x[field] for x in local):.5f}')
for split, scenes, seeds in (
    ('screen', ('bird_flight', 'snow_ski'), (821, 822)),
    ('held_out', ('coastal_train', 'glasshouse'), (1201, 1202))
):
    print(split, 'arm n mean_dLPIPS improved mean_dLatentMSE mean_dLPIPS_after_roll')
    for kind in ('old', 'paired'):
        for scope in ('7','8','7+8','seven'):
            arm = f'{kind}_{scope}'
            deltas = []
            for scene in scenes:
                for seed in seeds:
                    stem = f'video_{scene}_{seed}_'
                    off, on = [path / (stem + tag + '.json') for tag in ('off', arm)]
                    if off.exists() and on.exists():
                        a, b = [json.loads(p.read_text()) for p in (off, on)]
                        deltas.append(tuple(b[k]-a[k] for k in ('lpips','latent_mse','after_roll_lpips')))
            if deltas:
                lp, latent, roll = zip(*deltas)
                print(arm, len(lp), f'{mean(lp):+.6f}', sum(v < 0 for v in lp),
                      f'{mean(latent):+.6f}', f'{mean(roll):+.6f}')
p = root / 'causvid/scope_results.csv'
if p.exists():
    with p.open() as handle:
        rows = [r for r in csv.DictReader(handle) if int(r['chunks']) == 8]
    off = {(r['scene'],r['seed']):r for r in rows if r['scope']=='off'}
    ds = [float(r['lpips'])-float(off[r['scene'],r['seed']]['lpips']) for r in rows if r['scope']=='selected']
    print('14B held_out paired dLPIPS:', ds, 'mean', mean(ds))
else:
    print('14B closed-loop scores', len(list((root/'causvid/layer_selection').glob('*.json'))))
