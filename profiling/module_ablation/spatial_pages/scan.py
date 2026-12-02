"""Historical Page64 layouts under the uniform budget and Risk-only selection."""
import sys
from pathlib import Path
import torch

folder = Path(__file__).resolve().parent
sys.path.insert(0, str(folder.parent))
import run as experiment
import interventions
import policy

def install(rt, case):
    if case == 'original':
        return
    if case == 'natural':
        interventions_original(rt, 'ungrouped')
        return
    assert case in ('tile_rows', 'tile_squares')
    grid = torch.arange(4608, device=rt.offsets.device).reshape(3,4,8,6,8)
    tiles = grid.permute(0,1,3,2,4).reshape(72,8,8)
    if case == 'tile_squares':
        tiles = tiles.reshape(72,2,4,2,4).transpose(2,3)
    ids = tiles.reshape(-1)
    assert torch.equal(ids.sort().values, torch.arange(4608, device=ids.device))
    order = ids.expand(12,-1)
    def pack(inputs):
        def take(t):
            return t[0].index_select(0, ids).transpose(0,1).contiguous().view(12,72,64,128)
        return [(take(k), take(v), order) for model,k,v in inputs]
    rt.batched_group = pack

interventions_original = interventions.install
interventions.install = install
experiment.outdir = folder
experiment.attach = lambda rt,e,index,case: policy.attach(rt,e,index,'uniform')
experiment.apply_selected = lambda rt,folder: rt.set_pset_schedule({})
experiment.run('spatial', sys.argv[1])
