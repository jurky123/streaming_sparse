set -eu
d=profiling/module_ablation/natural_refit
for arg in 'forest_run 113' 'forest_run 557' 'kitchen_cook 113' 'kitchen_cook 557' 'snow_ski 917' 'bird_flight 919'; do
 CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.0 bash local_setup/run.sh "$d/grid.py" natural $arg
done
