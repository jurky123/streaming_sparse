"""Finish the TMA sweep after screening, using the same four idle-GPU locks."""
import json
import subprocess
import sys
import time
from pathlib import Path

out = Path(__file__).resolve().parent
repo = out.parents[1]
scene = out/'horse_field_s101_9chunks'
state = out/'tma_followup.json'


def read(path):
    return json.loads(path.read_text()) if path.exists() else {}


def mark(status, **info):
    tmp = state.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(status=status,**info),indent=2)+'\n')
    tmp.replace(state)


def finished(job):
    path = out/'queue'/(job+'.jsonl')
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.endswith('}')] if path.exists() else []
    if rows and rows[-1]['action']=='finished' and rows[-1].get('exit',0)!=0:
        raise RuntimeError(f'{job} exited {rows[-1]["exit"]}')


def wait_bench(job, filename):
    while True:
        report = read(out/filename)
        if report.get('status')=='complete_synthetic_only':
            return report
        finished(job)
        time.sleep(20)


def run(job, module, *args):
    prepare = ['--prepare-video'] if module == 'validate_sm90' else []
    subprocess.run([sys.executable,'local_setup/run_idle_h200.py',*prepare,job,'bash','local_setup/run.sh',
                    '-u','-m','local_experiments.video_runtime_v1.'+module,*args],cwd=repo,check=True)


def weighted(report):
    rows = [r for r in report['rows'] if r['prefix_calls'] and r['speed_valid']]
    assert len(rows)==24 and sum(r['prefix_calls'] for r in rows)==812
    return sum(r['prefix_calls']*r['baseline_ms'] for r in rows)/sum(r['prefix_calls']*r['candidate_ms'] for r in rows)


def main():
    mark('waiting_for_quick')
    quick = wait_bench('tma64','tma_quick.json')
    valid = [r for r in quick['rows'] if r['speed_valid']]
    assert {r['splits'] for r in valid}=={1,2,4}
    splits = max(valid,key=lambda r:r['speedup'])['splits']
    full = out/'tma_full.json'
    mark('full_policy_queued',splits=splits)
    if read(full).get('status')!='complete_synthetic_only':
        run('tma_full','bench_sm90','--tma','--splits',str(splits),'--output',str(full))
    trial = wait_bench('tma_full',full.name)
    assert all(r['tma'] and r['splits']==splits for r in trial['rows'])
    native = wait_bench('native_final','native_final.json')
    assert trial['source_sha256']==native['source_sha256'] and trial['identity']['suite']==native['identity']['suite']
    detail = dict(splits=splits, native_speedup=weighted(native), tma_speedup=weighted(trial))
    if detail['tma_speedup']<=detail['native_speedup']:
        mark('screened',**detail)
        return
    mark('waiting_for_native_videos',**detail)
    # The two paired evaluations share the Dense and legacy trajectories.
    # The native pair must finish before the TMA run replays these checkpoints.
    source = scene/'sm90_s2_w4_st2'
    while not ((source/'quality.json').exists() and list((source/'timing').glob('*/result.json'))):
        finished('paired_video')
        finished('dense_video')
        time.sleep(20)
    mark('tma_video_queued',**detail)
    run('tma_paired_video','validate_sm90','paired','--tma','--splits',str(splits))
    candidate = scene/f'sm90_s{splits}_w4_st2_tma'
    assert (candidate/'quality.json').exists() and list((candidate/'timing').glob('*/result.json'))
    mark('video_complete',**detail)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        mark('failed', error=repr(exc))
        raise
