#!/usr/bin/env bash
set -eu
cd /home/iflab/models/streaming_sparse/artifacts/model_transfer/table_dec05
model=$1
# The primary process holds this lock until its last result is written.
flock "$model/worker.lock" true
if ! grep -Fxq 'main tables complete' "$model/run.log"; then
  bash "$model.sh"
fi
export TABLE_SUPPLEMENT=1
bash "$model.sh"
