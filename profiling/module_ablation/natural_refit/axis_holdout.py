"""Validate the best unrestricted single-axis policy on the same held-out videos."""
import json,sys
from pathlib import Path
from statistics import mean
out=Path(__file__).resolve().parent
budget=json.loads((out/'scope_selection.json').read_text())['budget']
files=[f for axis in ['layer','head','step'] for f in out.glob(f'{budget}_{axis}[0-9]*_721_5.json')]
best=min(files,key=lambda f:mean(x['lpips'] for x in json.loads(f.read_text())))
name=best.stem.split('_')[1]
axis=name.rstrip('0123456789');i=int(name[len(axis):])
sch={f'{l}:{s}':([i] if axis=='head' else list(range(12))) for l in ([i] if axis=='layer' else range(1,30)) for s in ([i] if axis=='step' else range(4))}
selection={'budget':budget,'candidate':name,'schedule':sch}
if sys.argv[1]=='short':
    src=(out/'evaluate.py').read_text().split("    if phase=='budget':")[0]+"""    for long in [False,True]:evaluate(name,sch,722,long)
run(budget,'holdout')
"""
    exec(compile(src,str(out/'evaluate.py'),'exec'),dict(__file__=str(out/'evaluate.py'),name=name,sch=sch,budget=budget))
else:
    src=(out/'extra_validation.py').read_text().replace("selection=json.loads((here/'scope_selection.json').read_text())","")
    src=src.replace("pool={'off':{},'old':presets['old'],selection['candidate']:selection['schedule']}","pool={selection['candidate']:selection['schedule']}")
    exec(compile(src,str(out/'extra_validation.py'),'exec'),dict(__file__=str(out/'extra_validation.py'),selection=selection))
