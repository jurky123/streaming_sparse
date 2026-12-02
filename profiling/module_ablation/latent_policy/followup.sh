set -eu
gpu=$1
train=$2
test=$3
d=profiling/module_ablation/latent_policy
export CUDA_VISIBLE_DEVICES="$gpu" TORCH_CUDA_ARCH_LIST=8.0
while ! python -c 'import json,sys; assert len(json.load(open(sys.argv[1])))==6' "$d/eval-$test-722.json" 2>/dev/null; do sleep 10; done
for seed in 113 557; do
    bash local_setup/run.sh "$d/run.py" pairfit "$train" "$seed" all_layers > "$d/all_layers/pairfit-$train-$seed.log" 2>&1
done
for seed in 721 722; do
    bash local_setup/run.sh "$d/run.py" eval "$test" "$seed" all_layers > "$d/all_layers/eval-$test-$seed.log" 2>&1
done
if [ "$gpu" = 0 ]; then
    while [ "$(find "$d/all_layers" -name 'pairfit-*.json' | wc -l)" -lt 4 ]; do sleep 5; done
    python "$d/fit_pairs.py" > "$d/fit_pairs.log"
fi
while [ ! -s "$d/weights.json" ]; do sleep 5; done
for scope in layer7 all_layers; do
    for seed in 721 722; do
        bash local_setup/run.sh "$d/run.py" pairtest "$test" "$seed" "$scope" > "$d/pairtest-$scope-$test-$seed.log" 2>&1
    done
done
