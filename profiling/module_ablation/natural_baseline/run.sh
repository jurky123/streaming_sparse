set -eu
folder=profiling/module_ablation/natural_baseline
for variant in full learned_pages base mean mean_tail no_tail mass set_off uniform whole_window; do
    CUDA_VISIBLE_DEVICES=0 TORCH_CUDA_ARCH_LIST=8.0 bash local_setup/run.sh "$folder/scan.py" sparse "$variant" > "$folder/$variant.log" 2>&1
done
