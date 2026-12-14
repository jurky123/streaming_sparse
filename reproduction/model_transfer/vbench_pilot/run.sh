#!/bin/bash
set -eu
base=/home/iflab/models
code=$base/streaming_sparse/reproduction/model_transfer/vbench_pilot
export PYTHONPATH=$base/streaming_sparse:$base/.tools/longlive_deps
export OMP_NUM_THREADS=4 TRANSFER_MULTIHEAD=1 TRANSFER_CACHE_PACKED=1 TRANSFER_FUSED_RISK=1
export TRANSFER_BATCH_READER_POLICY=1 TRANSFER_GRAPH_READER=1 TRANSFER_GRAPH_TAIL=1 TRANSFER_COMPACT_STATES=1
export TRANSFER_INLINE_MASS=1 TRANSFER_PAIRED_FALLBACK=1 TRANSFER_REUSE_HISTORY=1 TRANSFER_PAGE_TOPK=1
export TRANSFER_MERGE_SHARDS=1 TRANSFER_READER_COEFF=1 TRANSFER_COMPACT_POLICY=1 TRANSFER_POLICY_FEATURES=1 TRANSFER_RISK_PROBES=1
if [ "${1:-}" = "--benchmark-long" ] || [ "${1:-}" = "--benchmark-hot" ] || [ "${1:-}" = "--benchmark-backbone" ]; then
    entry=long_benchmark.py
    if [ "$1" = "--benchmark-hot" ]; then entry=bench_hot.py; fi
    if [ "$1" = "--benchmark-backbone" ]; then entry=bench_backbone.py; fi
    shift
    export TRANSFER_BACKBONE_RMS=1 TRANSFER_BACKBONE_ROPE=1 TRANSFER_READER_VALUES=1
    exec /home/iflab/miniconda3/envs/causal_forcing/bin/python -u "$code/$entry" "$@"
fi
exec /home/iflab/miniconda3/envs/causal_forcing/bin/python -u "$code/generate.py" "$@"
