#!/usr/bin/env bash
# One GPU, one frozen candidate. Completed videos and per-dimension results resume.
set -euo pipefail
code=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$code/../.." && pwd)
root="$repo/artifacts/model_transfer/krea/history18/refine_v3"
cd "$root"
exec 9>quality.lock
flock -n 9 || exit 1
exec >>quality.log 2>&1
echo "$$" > quality.pid
echo "$(date -Iseconds) queue started"
gpu=${1:-0}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$repo:$(dirname "$repo")/.tools/longlive_deps"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TRANSFER_FLEX_QUOTA=0
py=/home/iflab/miniconda3/envs/causal_forcing/bin/python
for attempt in $(seq 1 180); do
    if test -s frozen.json; then break; fi
    sleep 10
done
test -s frozen.json
function run_krea_quality() {
    local task="$1" stage="$2"
    echo "$(date -Iseconds) waiting $stage $task"
    for attempt in $(seq 1 90); do
        if test "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 75000; then
            echo "$(date -Iseconds) starting $stage $task"
            "$py" -Bu "$code/krea_quality.py" "$task" "$stage" >> "${stage}_${task}.log" 2>&1
            return
        fi
        sleep 20
    done
    echo "$(date -Iseconds) GPU busy for 30 min"
    exit 2
}
for stage in focus short long; do
    if ! test -s "vbench/${stage}_done.json"; then
        run_krea_quality generate "$stage"
        run_krea_quality score "$stage"
    fi
    /home/iflab/miniconda3/envs/wan-env/bin/python -B "$code/krea_rank.py"
    echo "$(date -Iseconds) completed $stage"
done
echo "$(date -Iseconds) completed all"
