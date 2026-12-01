"""Single-host shared seed-A pool. Re-run the same command to resume."""
import argparse
import csv
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

CODE = Path(__file__).resolve().parent
ROOT = CODE.parents[1]


def acquire(path):
    handle = path.open('a+')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def tasks():
    with (CODE/'jobs.tsv').open() as f:
        return [(kind, int(i)) for _,kind,i,seed,method,_ in csv.reader(f, delimiter='\t')
                if method == 'dense' and seed == '701']


def resident(folder,kind):
    # Enforce the rest deadline even if the supervising worker dies.
    elapsed=(time.time()-(folder/'cycle-start').stat().st_mtime)%(18*3600)
    if elapsed>=10*3600:
        return
    signal.setitimer(signal.ITIMER_REAL,10*3600-elapsed)
    from profiling.unified.official_kv import load_pipeline,run
    from local_experiments.stream_eval_common import native_vae
    chunks=7 if kind=='short' else 41
    pipe=vae=None
    for k,i in tasks():
        if k!=kind: continue
        path=folder/'videos'/'forcingkv'/kind/f'{i}_701.mp4'
        embedding=folder/'embeddings'/f'{kind}_{i}.pt'
        if path.exists() or not embedding.exists(): continue
        lock=acquire(folder/'locks'/f'{kind}_{i}')
        if not lock: continue
        with lock:
            if path.exists(): continue
            if pipe is None:
                pipe=load_pipeline('forcingkv',chunks)
                vae=native_vae()
                print('resident ready',os.getpid(),kind,flush=True)
            run('forcingkv',chunks,True,embedding=embedding,video=path,pipe=pipe,vae=vae)
            print('done',os.environ['CUDA_VISIBLE_DEVICES'],kind,i,'pid',os.getpid(),flush=True)


def embed(folder):
    import torch
    from utils.wan_wrapper import WanTextEncoder
    records = json.loads((CODE/'prompts.json').read_text())
    with torch.inference_mode():
        encoder = WanTextEncoder().to(device='cuda',dtype=torch.bfloat16)
        missing = [r for r in records if not (folder/'embeddings'/f"{r['kind']}_{r['i']}.pt").exists()]
        for start in range(0,len(missing),4):
            batch = missing[start:start+4]
            vectors = encoder([r['prompt'] for r in batch])['prompt_embeds'].cpu()
            for j,r in enumerate(batch):
                path = folder/'embeddings'/f"{r['kind']}_{r['i']}.pt"
                torch.save(vectors[j:j+1].clone(),path.with_suffix('.tmp'))
                path.with_suffix('.tmp').replace(path)


def worker(folder,gpu,min_free):
    epoch = (folder/'cycle-start').stat().st_mtime
    def phase():
        return (time.time()-epoch) % (18*3600)
    pool = tasks()
    env = dict(os.environ,CUDA_VISIBLE_DEVICES=gpu,VBENCH_RUN=str(folder),TORCH_CUDA_ARCH_LIST='8.0')
    def launch(args,locks):
        seconds_left = 10*3600 - phase()
        if seconds_left <= 0:
            return 1
        try:
            return subprocess.run(['bash','local_setup/run.sh',str(Path(__file__).resolve()),*args],
                              env=env,cwd=ROOT,timeout=seconds_left,pass_fds=[h.fileno() for h in locks]).returncode
        except subprocess.TimeoutExpired:
            print("rest boundary reached",gpu,flush=True)
            return 1
    print('worker ready',gpu,'minimum free MiB',min_free,flush=True)
    while True:
        remaining = [(k,i) for k,i in pool if not (folder/'videos'/'forcingkv'/k/f'{i}_701.mp4').exists()]
        if not remaining:
            return
        elapsed = phase()
        if elapsed >= 10*3600:
            delay = 18*3600-elapsed
            print('GPU rest until',time.ctime(time.time()+delay),flush=True)
            time.sleep(delay)
            continue
        device = acquire(folder/f'gpu-{gpu}.lock')
        if not device:
            time.sleep(10)
            continue
        with device:
            free = int(subprocess.check_output(['nvidia-smi','-i',gpu,'--query-gpu=memory.free','--format=csv,noheader,nounits']))
            if free < min_free:
                time.sleep(15)
                continue
            for kind,i in remaining:
                path = folder/'videos'/'forcingkv'/kind/f'{i}_701.mp4'
                if not (folder/'embeddings'/f'{kind}_{i}.pt').exists():
                    lock = acquire(folder/'embed.lock')
                    if lock:
                        with lock:
                            if launch(['embed'],[device,lock]): return 1
                    break
                if launch(['resident',kind],[device]): return 1
                break
            else:
                time.sleep(3)


if __name__=='__main__':
    if sys.argv[1:2]==['resident']:
        resident(Path(os.environ['VBENCH_RUN']),sys.argv[2])
    elif sys.argv[1:2]==['embed']:
        embed(Path(os.environ['VBENCH_RUN']))
    else:
        parser=argparse.ArgumentParser()
        parser.add_argument('--gpus',required=True)
        parser.add_argument('--run',required=True,type=Path)
        parser.add_argument('--min-free-mib',type=int,default=75000)
        args=parser.parse_args()
        folder=args.run.resolve()
        for sub in ['locks','embeddings','videos/forcingkv/short','videos/forcingkv/long']:
            (folder/sub).mkdir(parents=True,exist_ok=True)
        with (folder/'cycle-start').open('a'):
            pass
        gpus=list(dict.fromkeys(args.gpus.split(',')))
        if os.environ.get('SEED_A_WORKER')=='1':
            sys.exit(worker(folder,gpus[0],args.min_free_mib))
        def spawn(gpu):
            return subprocess.Popen([sys.executable,__file__,'--run',str(folder),'--gpus',gpu,
                                     '--min-free-mib',str(args.min_free_mib)],
                                    env=dict(os.environ,SEED_A_WORKER='1'))
        children={gpu:spawn(gpu) for gpu in gpus}
        while children:
            time.sleep(10)
            for gpu,p in list(children.items()):
                code=p.poll()
                if code==0: del children[gpu]
                elif code is not None:
                    print('restarting worker',gpu,code,flush=True)
                    children[gpu]=spawn(gpu)
