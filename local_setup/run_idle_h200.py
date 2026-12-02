"""Run one resumable job on an idle H200. All jobs share four local slots."""
import argparse
import fcntl
import json
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager
from pathlib import Path
from xml.etree import ElementTree

STATE = Path(__file__).resolve().parents[1] / 'artifacts/sm90_kernel_20261201/queue'
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from local_experiments.gap_gpu_processes import nvml_snapshot


def inventory(uuid=None):
    snapshot = nvml_snapshot(uuid)
    if snapshot is not None:
        return {u:([p['pid'] for p in r['processes']], r['used_mib'], r['util'], r['minor'])
                for u,r in snapshot.items() if 'H200' in r['name']}
    args = ['nvidia-smi'] + (['-i', uuid] if uuid else []) + ['-q','-x']
    root = ElementTree.fromstring(subprocess.check_output(args, timeout=30))
    cards = {}
    for gpu in root.findall('gpu'):
        if 'H200' not in gpu.findtext('product_name',''):
            continue
        processes = gpu.find('processes')
        if processes is None or (processes.text or '').strip() == 'N/A':
            continue
        ids = [int(p.findtext('pid')) for p in processes.findall('process_info')]
        try:
            used = int(gpu.findtext('fb_memory_usage/used').split()[0])
            util = int(gpu.findtext('utilization/gpu_util').split()[0])
        except (AttributeError, ValueError, IndexError):
            continue
        cards[gpu.findtext('uuid')] = (ids, used, util, gpu.findtext('minor_number'))
    return cards


def idle(card):
    return card is not None and not card[0] and card[1] <= 32 and card[2] == 0


def lock(name):
    handle = (STATE/(name+'.lock')).open('a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def first_lock(names):
    for name in names:
        handle = lock(name)
        if handle:
            return name, handle
    return None, None


@contextmanager
def reservation(free):
    # Waiting for an idle device must not occupy a GPU execution slot.
    with ExitStack() as locks:
        uuid, device = first_lock(free)
        if device is not None:
            locks.enter_context(device)
            _, slot = first_lock(f'slot{i}' for i in range(4))
            if slot is not None:
                locks.enter_context(slot)
                if idle(inventory(uuid).get(uuid)):
                    yield uuid, device, slot
                    return
    yield None


def offer_single_card_to_video(job, free):
    # A warm Dense row is often all that fits into one short lease. The paired
    # video worker also builds the compiler caches its SM90 timing arm will use.
    if job != 'dense_sm90_e2e' or len(free) != 1:
        return
    video = STATE.parent/'horse_field_s101_9chunks/sm90_s2_w4_st2'
    if (video/'quality.json').is_file():
        return
    try:
        events = (STATE/'paired_video.jsonl').read_text().splitlines()
        last = json.loads(next(row for row in reversed(events) if row.endswith('}')))
    except (FileNotFoundError, StopIteration, ValueError):
        return
    if last['action'] in ('waiting', 'yielded', 'telemetry_retry'):
        time.sleep(6)


def peer(pid, group):
    try:
        return os.getpgid(pid) != group
    except ProcessLookupError:
        return False


def stop_child(proc):
    if proc.poll() is None:
        try:
            os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait()
        except ProcessLookupError:
            proc.wait()


def launch(args, env, fds):
    with (STATE/(args.job+'.log')).open('a',buffering=1) as stream:
        return subprocess.Popen(args.command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                start_new_session=True, pass_fds=fds)


@contextmanager
def prepared_worker(args, job, env):
    if not (getattr(args, 'prepare_video', False)):
        yield None
        return
    # The waiting process sees no accelerator and holds only its job lock. The
    # socket transfers the existing GPU and slot locks only after the second
    # idle check, including their lifetime if the scheduler is interrupted.
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    with parent, child:
        cpu_env = dict(env, CUDA_VISIBLE_DEVICES='', STREAM_H200_LEASE_FD=str(child.fileno()))
        proc = launch(args, cpu_env, (job.fileno(), child.fileno()))
        child.close()
        try:
            if parent.recv(1) != b'R':
                raise RuntimeError(f'Host preparation exited before requesting a GPU (exit {proc.wait()})')
            yield proc, parent
        finally:
            stop_child(proc)


def receive_lease(fd):
    with socket.socket(fileno=fd) as channel:
        channel.sendall(b'R')
        data, fds, flags, _ = socket.recv_fds(channel, 128, 2, socket.MSG_CMSG_CLOEXEC)
    if len(fds) != 2 or flags & socket.MSG_CTRUNC or not data.startswith(b'GPU-'):
        for handle in fds:
            os.close(handle)
        raise SystemExit(os.EX_TEMPFAIL)
    os.environ['CUDA_VISIBLE_DEVICES'] = data.decode('ascii')
    # These are raw file descriptors owned by the worker until process exit.
    # Keep them out of compiler and FFmpeg subprocesses.
    for handle in fds:
        os.set_inheritable(handle, False)
    return fds


def run(args):
    STATE.mkdir(exist_ok=True, parents=True)
    job = lock('job-'+args.job)
    if job is None:
        print(f'{args.job} is already queued or running',flush=True)
        return 0
    with job:
        return monitor(args,job)


def monitor(args, job):
    def event(action, **fields):
        row = dict(time=time.time(), action=action, **fields)
        with (STATE/(args.job+'.jsonl')).open('a') as stream:
            print(json.dumps(row), file=stream)
        print(action, fields, flush=True)
    event('queued')
    last_used = {}
    event('waiting')
    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', STREAM_H200_NVML='1')
    env.setdefault('TORCHINDUCTOR_COMPILE_THREADS', '2')
    while True:
        try:
            with prepared_worker(args, job, env) as staged:
                while True:
                    cards = inventory()
                    free = sorted((u for u, c in cards.items() if idle(c)), key=lambda u:last_used.get(u,0))
                    offer_single_card_to_video(args.job, free)
                    with reservation(free) as lease:
                        if lease is None:
                            time.sleep(2)
                            continue
                        uuid, handle, slot = lease
                        if staged is None:
                            proc = launch(args, dict(env,CUDA_VISIBLE_DEVICES=uuid),
                                          (job.fileno(),slot.fileno(),handle.fileno()))
                        else:
                            proc, channel = staged
                            socket.send_fds(channel,[uuid.encode('ascii')],[handle.fileno(),slot.fileno()])
                        samples = 0
                        try:
                            event('started', gpu=cards[uuid][3], uuid=uuid, child=proc.pid)
                            while True:
                                row = inventory(uuid).get(uuid)
                                if row is None:
                                    raise ValueError('GPU inventory unavailable')
                                peers = [pid for pid in row[0] if peer(pid,proc.pid)]
                                samples += 1
                                if peers:
                                    event('yielded', gpu=cards[uuid][3], peers=peers, samples=samples)
                                    break
                                if proc.poll() is not None:
                                    if proc.returncode == os.EX_TEMPFAIL:
                                        event('yielded', gpu=cards[uuid][3], reason='worker saw contention', samples=samples)
                                        break
                                    event('finished', gpu=cards[uuid][3], samples=samples, exit=proc.returncode)
                                    return proc.returncode
                                time.sleep(1)
                        finally:
                            stop_child(proc)
                            last_used[uuid] = time.monotonic()
                    break
            time.sleep(2)
        except (subprocess.SubprocessError, ElementTree.ParseError, ValueError) as exc:
            event('telemetry_retry', reason=str(exc))
            time.sleep(5)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-video', action='store_true',
                        help='Prepare validate_sm90 video weights on CPU while waiting for an idle GPU')
    parser.add_argument('job')
    parser.add_argument('command', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.command or Path(args.job).name != args.job:
        parser.error('Expected a job name followed by an executable and its arguments')
    def interrupt(signum, frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, interrupt)
    raise SystemExit(run(args))
