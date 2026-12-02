import json
from pathlib import Path
import numpy as np
out=Path(__file__).resolve().parent
rows=[v for p in sorted((out/'all_layers').glob('pairfit-*.json')) for v in json.loads(p.read_text())]
assert len(list((out/'all_layers').glob('pairfit-*.json')))==4
params={}
for s in range(4):
    sample=[r for r in rows if r['step']==s]
    x=np.array([r['x'] for r in sample]);y=np.array([r['gain'] for r in sample])
    mu=x.mean(0);sd=x.std(0);sd[sd<1.e-5]=1.
    xx=(x-mu)/sd
    # Regularized linear estimator. Fixed penalty; no held-out video used in fitting.
    w=np.linalg.solve(xx.T@xx+.2*len(y)*np.eye(x.shape[1]),xx.T@(y-y.mean()))
    params[s]=[mu.tolist(),sd.tolist(),[*w,y.mean()]]
    print(s,len(y),float(y.mean()))
(out/'weights.json').write_text(json.dumps(params))
