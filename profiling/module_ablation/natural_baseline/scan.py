"""Repeat the short-video module ablation with natural historical pages."""
import runpy
import sys
from pathlib import Path

folder = Path(__file__).resolve().parent
parent = folder.parent
sys.path.insert(0, str(parent))
import interventions

original = interventions.install
def install(runtime, case):
    if case != "learned_pages":
        original(runtime, "ungrouped")
    original(runtime, case)

interventions.install = install
# Redirect experiment outputs without changing the existing ablation runner.
source = (parent / "run.py").read_text().replace(
    "outdir=Path(__file__).resolve().parent",
    "outdir=Path(__file__).resolve().parent/'natural_baseline'",
)
exec(compile(source, str(parent / "run.py"), "exec"),
     {"__file__": str(parent / "run.py"), "__name__": "__main__"})
