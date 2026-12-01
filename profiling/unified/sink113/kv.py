import sys
from pathlib import Path
repo=Path('/home/iflab/models/streaming_sparse')
out=Path('/home/iflab/models/vbench_seed_a_20261129/sink113')
emb_file=Path('/home/iflab/models/vbench_seed_a_20261129/embeddings/long_113.pt')
sys.path[:0]=[str(repo/'reproduction/vbench_current'),str(repo/'profiling/unified')]
from local_experiments.stream_eval_common import decode,native_vae,save_video
from official_kv import run
run('forcingkv',41,True,embedding=emb_file,video=out/'forcingkv.mp4')
