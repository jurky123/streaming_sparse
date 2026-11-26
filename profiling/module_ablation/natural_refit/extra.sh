set -eu
d=profiling/module_ablation/natural_refit
while ! test -s "$d/scope_selection.json"; do sleep 10; done
CUDA_VISIBLE_DEVICES=1 TORCH_CUDA_ARCH_LIST=8.0 bash local_setup/run.sh "$d/extra_validation.py"
