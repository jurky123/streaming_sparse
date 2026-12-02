from pathlib import Path
from collections import defaultdict
import sys,json
import numpy as np
d=Path(__file__).resolve().parent
if len(sys.argv)>1:d=d/sys.argv[1]
files=sorted(d.glob('fit-*.json'))
assert len(files)==4
result=[]
for step in range(4):
    score=defaultdict(list)
    for f in files:
        rows=[v['errors'] for v in json.loads(f.read_text()) if v['step']==step]
        assert len(rows)==7
        for rule in rows[0]:
            score[rule].append(sum(v[rule] for v in rows)/sum(v['off'] for v in rows))
    means={k:np.mean(v) for k,v in score.items()}
    chosen=min(means,key=means.get)
    result.append(chosen)
    print(step,chosen,means,flush=True)
(d/'selected.json').write_text(json.dumps(result))
