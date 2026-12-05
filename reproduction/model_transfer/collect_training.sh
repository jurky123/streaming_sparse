#!/usr/bin/env bash
# One GPU per target. Outputs are separate for each trajectory and training stage.
set -eu
model=$1
source_root=$2
checkpoint=$3
out=$4
code=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$code/../.." && pwd)
mkdir -p "$out"
if [[ $model == longlive ]]; then
    layers=29
    last_step=3
    last_chunk=4
else
    layers=39
    last_step=8
    last_chunk=7
fi
while [[ ! -f "$checkpoint" ]]; do sleep 30; done
for scene in forest_run kitchen_cook; do
    for seed in 113 557; do
        target="$out/${scene}_$seed"
        if [[ -s "$target/latent.pt" ]]; then continue; fi
        work=$(mktemp -d "$out/work.XXXXXXXX")
        python "$code/teacher.py" "$model" --root "$source_root" --checkpoint "$checkpoint" \
            --embedding "$repo/profiling/clean_forward/embeddings/$scene.pt" --seed "$seed" \
            --chunks "$((last_chunk+1))" --record-chunks 2 "$last_chunk" \
            --layers $(seq 1 "$layers") --steps $(seq 0 "$last_step") clean --output "$work/trajectory"
        mv "$work/trajectory" "$target"
        rmdir "$work"
    done
done
python "$code/fit_bases.py" "$out"/{forest_run,kitchen_cook}_{113,557} --output "$out/bases"
python "$code/fit_modules.py" "$model" "$out"
if [[ $model == longlive ]]; then
    while [[ ! -f "$source_root/wan_models/Wan2.2-TI2V-5B/Wan2.2_VAE.pth" ]]; do sleep 30; done
fi
python "$code/select_layers.py" "$model" --select-quota --root "$source_root" --checkpoint "$checkpoint" --run "$out"
for scene in forest_run kitchen_cook; do
    for seed in 113 557; do
        target="$out/swaps_${scene}_$seed"
        if [[ -s "$target/swaps.json" ]]; then continue; fi
        work=$(mktemp -d "$out/work.XXXXXXXX")
        python "$code/teacher.py" "$model" --root "$source_root" --checkpoint "$checkpoint" \
            --embedding "$repo/profiling/clean_forward/embeddings/$scene.pt" --seed "$seed" \
            --chunks "$((last_chunk+1))" --layers 0 --record-chunks -1 \
            --modules "$out/modules" --fit-swaps "$out/${scene}_$seed" --output "$work/trajectory"
        mv "$work/trajectory" "$target"
        rmdir "$work"
    done
done
python "$code/step_fit.py" "$out"/swaps_*/swaps.json --steps "$((last_step+1))" --output "$out/step_weights.json"
python "$code/select_layers.py" "$model" --root "$source_root" --checkpoint "$checkpoint" --run "$out"
