#!/usr/bin/env bash
# Single-card Krea pilot. The generation and scoring stages both resume per output.
set -eu
code=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$code/../.." && pwd)
base=$(dirname "$repo")
out="$repo/artifacts/model_transfer/krea/history18"
gpu=${1:-1}
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu"
export PYTHONPATH="$repo:$base/.tools/longlive_deps"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1 TRANSFER_FLEX_QUOTA=0
python_bin=/home/iflab/miniconda3/envs/causal_forcing/bin/python
cd "$out"
exec 9>vbench.lock
flock -n 9
function run_krea_stage() {
    local stage="$1"
    shift
    echo "$(date -Iseconds) waiting $stage"
    until test "$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge 75000; do
        sleep 20
    done
    echo "$(date -Iseconds) start $stage"
    "$python_bin" -Bu "$code/krea_vbench.py" "$@" >> "$stage.log" 2>&1
    echo "$(date -Iseconds) finished $stage"
}

for attempt in $(seq 1 120); do
    if test -s matched_replay.json; then break; fi
    sleep 15
done
test -s matched_replay.json
test -s policy.json
test -s krea_heads.json
"$python_bin" -Bu "$code/krea_vbench.py" plan
if ! test -s vbench/first/short_quality.csv; then
    run_krea_stage first_generation generate --kind short --first
    run_krea_stage first_scores score --kind short --first
fi
for kind in short long; do
    if ! test -s "vbench/${kind}_quality.csv"; then
        run_krea_stage "generate_$kind" generate --kind "$kind"
        run_krea_stage "scores_$kind" score --kind "$kind"
    fi
done
echo "$(date -Iseconds) completed"
