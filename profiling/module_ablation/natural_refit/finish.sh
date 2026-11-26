set -eu
d=profiling/module_ablation/natural_refit
while ! test -s "$d/bird_flight_919.json"; do sleep 10; done
python "$d/fit.py" > "$d/fit.log"
for b in uniform full total split both; do
 CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.0 bash local_setup/run.sh "$d/evaluate.py" "$b" budget
done
b=$(python "$d/select_budget.py")
CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.0 bash local_setup/run.sh "$d/evaluate.py" "$b" scope
python "$d/report.py"
