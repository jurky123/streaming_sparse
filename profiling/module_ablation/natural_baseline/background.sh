set -eu
folder=profiling/module_ablation/natural_baseline
while kill -0 101433 2>/dev/null; do sleep 10; done
for variant in full learned_pages base mean mean_tail no_tail mass set_off uniform whole_window; do
    if python -c 'import json,sys;assert len(json.load(open(sys.argv[1])))==4' "$folder/sparse_$variant.json" 2>/dev/null && test -s "$folder/sparse_${variant}_local.npy"; then continue; fi
    CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.0 bash local_setup/run.sh "$folder/scan.py" sparse "$variant" > "$folder/$variant.log" 2>&1
done
python "$folder/report.py"
