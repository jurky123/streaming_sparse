"""Cross-prompt validation of the frozen correction candidate."""
from pathlib import Path
import json

here=Path(__file__).resolve().parent
selection=json.loads((here/'scope_selection.json').read_text())
src=(here/'evaluate.py').read_text()
a=src.index("        for p in ['city_walk'")
b=src.index("            rt.reset();z=gen",a)
src=src[:a]+"""        for p in ['bird_flight','snow_ski','kitchen_cook']:
            emb=torch.load(clean/'embeddings'/f'{p}.pt',weights_only=True).cuda()
            rz=torch.load(repo/'profiling/layer30/head11_holdout'/f'{p}_{seed}.pt',weights_only=True).cuda()
            ref=np.concatenate(decode(vae,rz,480))
"""+src[b:]
src=src[:src.index("    if phase=='budget':")]+"""    pool={'off':{},'old':presets['old'],selection['candidate']:selection['schedule']}
    for n,sch in pool.items():evaluate(n,sch,919,True)
run(selection['budget'],'holdout')
"""
exec(compile(src,str(here/'evaluate.py'),'exec'),dict(__file__=str(here/'evaluate.py'),selection=selection))
