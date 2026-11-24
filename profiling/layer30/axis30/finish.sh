set -eu
folder=profiling/layer30/axis30
while [ "$(find "$folder" -maxdepth 1 \( -name 'layer_*.json' -o -name 'head_*.json' -o -name 'step_*.json' \) | wc -l)" -lt 45 ]; do
    if grep -q Traceback "$folder"/gpu*.log; then exit 1; fi
    sleep 30
done
CUDA_VISIBLE_DEVICES=1 TORCH_CUDA_ARCH_LIST=8.0 bash local_setup/run.sh profiling/layer30/axis30_scan.py local > "$folder/local.log" 2>&1 &
local_pid=$!
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.0 bash local_setup/run.sh profiling/layer30/axis30_scan.py select > "$folder/select.log" 2>&1
wait "$local_pid"
