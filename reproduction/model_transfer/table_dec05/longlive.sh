#!/usr/bin/env bash
set -eu
cd /home/iflab/models
group=$PWD/streaming_sparse/artifacts/model_transfer/table_dec05
export CUDA_VISIBLE_DEVICES=GPU-da1193ff-b914-8634-a66f-436638b0a318
export PYTHONPATH=/home/iflab/models/.tools/longlive_deps OMP_NUM_THREADS=4
export TRANSFER_CACHE_PACKED=1 TRANSFER_OWN_SCALE=0 TRANSFER_MULTIHEAD=1 TRANSFER_FUSED_RISK=1
export TRANSFER_BATCHED_CORRECTION=1 TRANSFER_PACKED_SM80=1 TRANSFER_MIXED_KERNEL=1 TRANSFER_COMPACT_READER=1 TRANSFER_SHARED_READER=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
python "$group/report.py" longlive
exec /home/iflab/miniconda3/envs/causal_forcing/bin/python -u "$group/run.py" longlive >> "$group/longlive/run.log" 2>&1
