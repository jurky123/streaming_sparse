"""Replay historical VBench evaluators with isolated split caches and report per-video means."""
import argparse, csv, json, os, subprocess
from collections import defaultdict
from statistics import mean
from pathlib import Path
from manifest import REPO, RUN, HIST, METHODS, MODELS

LONG='imaging_quality dynamic_degree motion_smoothness subject_consistency background_consistency aesthetic_quality overall_consistency chunk_discontinuity'.split()

def score(model,kind,methods,limit):
    root=RUN/'scores'/model
    root.mkdir(parents=True,exist_ok=True)
    for name in ['info.json','VBench-master']:
        if not (root/name).exists(): (root/name).symlink_to(HIST/name)
    (root/'segments').mkdir(exist_ok=True)
    prompts=[p for p in json.loads((RUN/'prompts.json').read_text()) if p['kind']==kind][:limit]
    env=dict(os.environ,VBENCH_RUN=str(root),PYTHONPATH=f"{HIST}/eval_deps:{HIST}/VBench-master",
             VBENCH_CACHE_DIR=str(HIST/'cache'),TORCH_HOME=str(HIST/'torch_cache'),OMP_NUM_THREADS='3',
             OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='3')
    records=[]
    failed=[]
    tag='' if limit is None else f'_smoke{limit}'
    table=root/f"{kind}_{'-'.join(methods)}{tag}.csv"
    for method in methods:
        for d in (LONG if kind=='long' else sorted({v for p in prompts for v in p['dimensions']})):
            rows=[dict(i=p['i'],method=method,seed=701,prompt=p['prompt'],path=str(RUN/'videos'/model/method/kind/f"{p['i']}_701.mp4"))
                  for p in prompts if kind=='long' or d in p['dimensions']]
            assert all(Path(r['path']).is_file() for r in rows)
            # Historical long metrics split each movie into fifteen 2s clips.
            b=root/(kind if limit is None else f'{kind}_smoke{limit}')/method/d
            b.mkdir(parents=True,exist_ok=True)
            (b/'jobs.json').write_text(json.dumps(dict(kind=kind,dimension=d,videos=rows)))
            if not (b/'result.json').exists():
                with (b/'score.log').open('a') as log:
                    process=subprocess.run([HIST/'eval_env_local/bin/python','-u',REPO/'reproduction/vbench_current/score_batch.py',b],
                                           env=env,cwd=HIST/'VBench-master',stdout=log,stderr=subprocess.STDOUT)
                if process.returncode:
                    failed.append((method,d))
                    print('FAILED',method,d,b/'score.log',flush=True)
                    continue
            result=json.loads((b/'result.json').read_text())
            if d=='chunk_discontinuity':
                value=result['total_metrics']; valid=len(rows)
            else:
                by_video=defaultdict(list)
                for item in result[1]:
                    path=Path(item['video_path'])
                    key=path.parent.name if path.parent.parent.name=='split_clip' else path.name
                    by_video[key].append(item['video_results'])
                valid=len(by_video)
                value=mean(mean(x) for x in by_video.values())*(1 if d=='imaging_quality' else 100) if valid else None
            records.append((model,kind,method,d,len(rows),valid,value))
            print(records[-1],flush=True)
            tmp=table.with_suffix('.tmp')
            with tmp.open('w') as f:
                w=csv.writer(f);w.writerow(['model','duration','method','dimension','expected','valid','score']);w.writerows(records)
            tmp.replace(table)
    if failed:
        raise RuntimeError(f'Incomplete dimensions: {failed}')

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('model',choices=MODELS)
    parser.add_argument('kind',choices=['short','long'])
    parser.add_argument('--methods',nargs='+',default=list(METHODS),choices=METHODS)
    parser.add_argument('--limit',type=int)
    a=parser.parse_args()
    score(a.model,a.kind,a.methods,a.limit)
