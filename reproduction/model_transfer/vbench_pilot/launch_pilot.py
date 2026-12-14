"""Process-isolated, resumable generation and scoring on one selected GPU."""
import fcntl, os, subprocess, sys, time
from manifest import CODE, RUN, METHODS, MODELS
gpu=sys.argv[1]
env=dict(os.environ,CUDA_VISIBLE_DEVICES=gpu)
lock=(RUN/'queue.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
def execute(label,cmd):
    # Wait for the preceding smoke test or any other owner of the selected card.
    while True:
        free=int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
        if free>75000: break
        time.sleep(20)
    print('START',label,flush=True)
    with (RUN/(label+'.log')).open('a') as log:
        result=subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT)
    print('END',label,result.returncode,flush=True)
    return result.returncode==0

def gen(model,kind,methods,limit=None):
    return execute('_'.join((model,kind,*methods))+(f'_smoke{limit}' if limit else ''),
                   ['bash',CODE/'run.sh',model,kind,'--methods',*methods]+(['--limit',str(limit)] if limit else []))

def score(model,kind,methods,limit=None):
    return execute('score_'+model+'_'+kind+'_'+'-'.join(methods)+(f'_smoke{limit}' if limit else ''),
                   [sys.executable,CODE/'score.py',model,kind,'--methods',*methods]+(['--limit',str(limit)] if limit else []))

if __name__=='__main__':
    ok={}
    for model in MODELS:
        for m in METHODS:
            ok[model,m]=gen(model,'short',[m],1)
    for model in MODELS:
        enabled=[m for m in METHODS if ok[model,m]]
        if enabled: score(model,'short',enabled,1)
    for kind in ('short','long'):
        for model in MODELS:
            enabled=[m for m in METHODS if ok[model,m]]
            if not enabled: continue
            if gen(model,kind,enabled):
                score(model,kind,enabled)
            else:
                for method in enabled:
                    if gen(model,kind,[method]):score(model,kind,[method])
