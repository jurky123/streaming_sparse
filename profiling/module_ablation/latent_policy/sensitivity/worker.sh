set -eu
d=profiling/module_ablation/latent_policy
export CUDA_VISIBLE_DEVICES="$1" TORCH_CUDA_ARCH_LIST=8.0
run(){ bash local_setup/run.sh "$d/run.py" sensitivity "$1" "$2" all_layers; }
run "$2" 721
while [ "$(find "$d/sensitivity" -name '*_721_80_*.json' | wc -l)" -lt 94 ]; do sleep 5; done
run "$2" 722
run "$3" 919
