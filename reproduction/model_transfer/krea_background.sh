#!/usr/bin/env bash
# Keep the existing worker in charge while it is alive. Resume if its terminal exits.
set -eu
code=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$code/../.." && pwd)
base=$(dirname "$repo")
root="$repo/artifacts/model_transfer/krea"
cd "$root/history18"
exec >> background.log 2>&1
exec 8>background.lock
flock -n 8
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
export PYTHONPATH="$repo:$base/.tools/longlive_deps"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TRANSFER_FLEX_QUOTA=0
python_bin=/home/iflab/miniconda3/envs/causal_forcing/bin/python
echo "$(date -Iseconds) supervisor ready"
while pgrep -u "$(id -u)" -f "^$python_bin -Bu $code/krea_reuse.py$" >/dev/null; do sleep 5; done
if ! test -s matched_replay.json; then
    echo "$(date -Iseconds) resuming calibration"
    until test "$(nvidia-smi -i 1 --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 75000; do sleep 20; done
    "$python_bin" -Bu "$code/krea_reuse.py" >> "$root/reuse.log" 2>&1
fi
echo "$(date -Iseconds) calibration verified, waiting for any active queue to exit"
flock vbench.lock true
if ! test -s vbench/short_quality.csv || ! test -s vbench/long_quality.csv; then
    echo "$(date -Iseconds) continuing pending videos and scores"
    bash "$code/krea_queue.sh" 1 >> queue.log 2>&1
fi
echo "$(date -Iseconds) complete"
