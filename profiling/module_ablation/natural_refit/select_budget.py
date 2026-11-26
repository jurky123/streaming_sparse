from pathlib import Path
import json
from statistics import mean
out=Path(__file__).resolve().parent
def score(b):
    return mean(r['lpips'] for r in json.loads((out/f'{b}_off_721_5.json').read_text()))
print(min(['uniform','full','total','split','both'],key=score))
