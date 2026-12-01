import json,subprocess
from collections import defaultdict
from pathlib import Path
scores=defaultdict(list)
for row in json.load(open('evaluation/result.json'))[1]:
    name=Path(row['video_path']).parent.name.split('-')[0].removeprefix('sink113')
    scores[name].append(row['video_results'])
args=['ffmpeg','-v','error','-y','-filter_complex_threads','3']
filters=[]
for i,name in enumerate(['dense','base','intersection','step','lightforcing','forcingkv']):
    assert len(scores[name])==15
    value=sum(scores[name])
    print(name,value,flush=True)
    args+=['-threads','2','-i',name+'.mp4']
    filters.append(f"[{i}:v]scale=512:342,setsar=1,drawtext=text='{name}  {100*value/15:.1f}':x=8:y=8:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.75[v{i}]")
subprocess.run(args+['-filter_complex',';'.join(filters)+';'+''.join(f'[v{i}]' for i in range(6))+'xstack=inputs=6:layout=0_0|w0_0|w0+w1_0|0_h0|w0_h0|w0+w1_h0','-threads','6','-c:v','libx264','-preset','veryfast','-crf','19','-movflags','faststart','comparison.mp4'],check=True)
