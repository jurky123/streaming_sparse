set -eu
d=profiling/module_ablation/latent_policy
export CUDA_VISIBLE_DEVICES="$1" TORCH_CUDA_ARCH_LIST=8.0
while [ ! -e "$d/sensitivity/${3}_919_480_top_step.json" ]; do sleep 5; done
while pgrep -u "$(id -u)" -f "^.*/python profiling/module_ablation/latent_policy/run.py scope_reader ($2|$3) " >/dev/null; do sleep 5; done
for pair in "$2 722" "$3 919"; do
    read -r p seed <<< "$pair"
    bash local_setup/run.sh "$d/run.py" scope_reader "$p" "$seed" all_layers
done
