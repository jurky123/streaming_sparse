import sys
from pathlib import Path
p=Path(__file__).resolve().parents[2]/'page_factorial/grid.py'
s=p.read_text().replace('from cells import install as configure_pages','from profiling.module_ablation.interventions import install as configure_pages').replace('configure_pages(rt,cell)',"configure_pages(rt,'ungrouped')").replace("here/'calibration'/cell","Path(sys.argv[0]).resolve().parent")
exec(compile(s,str(p),'exec'),dict(__file__=str(p),__name__='__main__'))
