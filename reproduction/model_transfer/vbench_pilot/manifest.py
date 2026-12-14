import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

CODE = Path(__file__).resolve().parent
REPO = CODE.parents[2]
BASE = REPO.parent
HIST = BASE / "vbench_seed_a_20261129"
ASSETS = REPO / "artifacts/model_transfer"
RUN = ASSETS / "vbench_seed701_tenth"
MODELS = ("longlive", "causvid")
METHODS = ("dense", "ours", "lightforcing", "forcingkv")

def sample():
    rows = json.loads((HIST / "prompts.json").read_text())
    buckets = defaultdict(list)
    for p in rows:
        key = (p["kind"], tuple(sorted(p["dimensions"])) if p["kind"] == "short" else ())
        buckets[key].append(p)
    rank = lambda p: hashlib.sha256(f"701/{p['kind']}/{p['i']}".encode()).digest()
    selected = []
    for kind, total in (("short",38),("long",13)):
        sizes = {key: len(vals) for key, vals in buckets.items() if key[0] == kind}
        # Largest remainder allocation within exact historical dimension signatures.
        quotas = {key: total*n/sum(sizes.values()) for key,n in sizes.items()}
        take = {k:int(v) for k,v in quotas.items()}
        for key in sorted(take,key=lambda k:(take[k]-quotas[k],k))[:total-sum(take.values())]:
            take[key] += 1
        for key, n in take.items():
            selected.extend(sorted(buckets[key],key=rank)[:n])
    return sorted(selected,key=lambda p:(p["kind"]!="short",rank(p)))

if __name__ == "__main__":
    RUN.mkdir(parents=True,exist_ok=True)
    rows = sample()
    assert len(rows)==51 and len(set(d for p in rows if p['kind']=='short' for d in p['dimensions']))==16
    for p in rows:
        assert (HIST/"embeddings"/f"{p['kind']}_{p['i']}.pt").exists()
    (RUN/"prompts.json").write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    print(Counter(p['kind'] for p in rows))
