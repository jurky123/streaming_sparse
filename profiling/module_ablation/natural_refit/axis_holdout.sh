set -eu
d=profiling/module_ablation/natural_refit
while ! test -f "$d/自然分页预算与纠偏.xlsx"; do sleep 10; done
for phase in short long; do
 CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.0 bash local_setup/run.sh "$d/axis_holdout.py" "$phase"
done
python "$d/report.py"
