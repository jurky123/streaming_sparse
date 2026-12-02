"""Read-only NVIDIA process inventory, including graphics contexts."""
import os
import subprocess
import xml.etree.ElementTree as ET
from functools import lru_cache


@lru_cache(maxsize=1)
def _binding():
    try:
        import pynvml
    except ImportError:
        return None
    try:
        pynvml.nvmlInit()
    except pynvml.NVMLError:
        return None
    return pynvml


def nvml_snapshot(device=None):
    """Return a read-only device snapshot, or None to use the XML inventory."""
    nv = _binding()
    if nv is None:
        return None
    try:
        if device is None:
            devices = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
        elif str(device).isdigit():
            devices = [nv.nvmlDeviceGetHandleByIndex(int(device))]
        else:
            devices = [nv.nvmlDeviceGetHandleByUUID(str(device))]
        cards = {}
        for handle in devices:
            contexts = {}
            for kind, processes in [('C', nv.nvmlDeviceGetComputeRunningProcesses(handle)),
                                    ('G', nv.nvmlDeviceGetGraphicsRunningProcesses(handle))]:
                for process in processes:
                    contexts.setdefault(process.pid, []).append(kind)
            memory = nv.nvmlDeviceGetMemoryInfo(handle, nv.nvmlMemory_v2)
            cards[nv.nvmlDeviceGetUUID(handle)] = dict(
                name=nv.nvmlDeviceGetName(handle), minor=str(nv.nvmlDeviceGetMinorNumber(handle)),
                processes=[dict(pid=p, type='+'.join(types)) for p,types in contexts.items()],
                used_mib=(memory.used + 1048575) // 1048576, util=nv.nvmlDeviceGetUtilizationRates(handle).gpu)
        return cards or None
    except (nv.NVMLError, AttributeError, TypeError):
        return None

def parse_inventory(xml):
    root = ET.fromstring(xml)
    rows = {}
    for gpu in root.findall('gpu'):
        uuid = gpu.findtext('uuid')
        if not uuid:
            raise ValueError('GPU UUID missing in nvidia-smi XML')
        processes = []
        for info in gpu.findall('./processes/process_info'):
            pid = info.findtext('pid')
            if pid is None or not pid.strip().isdigit():
                raise ValueError('GPU process PID unavailable')
            processes.append(dict(pid=int(pid), type=info.findtext('type', 'unknown')))
        if gpu.find('processes') is None:
            raise ValueError('GPU process inventory unavailable')
        rows[uuid] = processes
    if not rows:
        raise ValueError('No GPU inventory returned')
    return rows

def inventory(device=None):
    if os.environ.get('STREAM_H200_NVML') == '1':
        cards = nvml_snapshot(device)
        if cards is not None:
            return {uuid:row['processes'] for uuid,row in cards.items()}
    args = ['nvidia-smi']
    if device is not None:
        args += ['-i', str(device)]
    return parse_inventory(subprocess.check_output(args + ['-q', '-x'], text=True, timeout=20))
