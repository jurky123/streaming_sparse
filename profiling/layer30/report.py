import csv,json
from pathlib import Path
import numpy as np
d=Path(__file__).resolve().parent
cases=[d/f'{p}_{s}' for p in ('city_walk','short_721') for s in (721,722)]
def load(c,l):return json.loads((c/f'{l}.json').read_text())
rows=[]
for l in range(1,30):
    off,on=[sum(np.load(c/f'local_{k}.npy')[l] for c in cases) for k in (0,1)]
    def values(k):return np.array([load(c,l)[k] for c in cases])
    gains=np.array([load(c,0)['lpips'] for c in cases])-values('lpips')
    rows.append(dict(layer=l,local_off=off[0]/off[1],local_on=on[0]/on[1],local_gain_percent=100*(1-on[0]/on[1]/(off[0]/off[1])),lpips=values('lpips').mean(),gain=gains.mean(),wins=int((gains>0).sum()),latent_mse=values('latent_mse').mean(),**dict(zip([c.name for c in cases],gains))))
rows.sort(key=lambda r:-r['gain'])
with (d/'ranking.csv').open('w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
print('off',*[np.mean([load(c,0)[k] for c in cases]) for k in ('lpips','latent_mse')])
for r in rows:print(r['layer'],round(r['local_gain_percent'],3),round(r['gain'],6),r['wins'])
base_lp,base_mse=[np.mean([load(c,0)[k] for c in cases]) for k in ('lpips','latent_mse')]
lines=['# 30 秒单层集合修正扫描','','原 GG 分页、intersection_fast 原条件配额、sparse clean。仅开放指定层的 step 0、头 3/4/9；clean 关闭换页。层号从 0 开始，层 0 固定 dense。基准是同一配置关闭全部集合修正。city_walk、short_721 各取 seed 721、722，每条独立生成 41 个 chunk，LPIPS-Alex 在 480 帧逐帧计算，latent MSE 使用全部生成 latent。','',
'局部诊断用相同 Q/K/V 的 dense 输出作目标，每个 64-token 查询块轮转取一行，仅计该层 step 0 的三个头。测后回填 dense 输出，允许一次教师轨迹并行评估各层的独立算子效果。闭环评估逐次只开启一层。','',
f'关闭基准平均全片 LPIPS {base_lp:.6f}，latent MSE {base_mse:.6f}。收益为关闭减开启，正值表示改善。','',
'| 层 | 局部关闭 NMSE | 局部开启 NMSE | 局部下降 % | 全片 LPIPS | LPIPS 收益 | LPIPS 改善条数 | latent MSE |','|---:|---:|---:|---:|---:|---:|---:|---:|']
for r in rows:
    lines.append('| {layer} | {local_off:.6f} | {local_on:.6f} | {local_gain_percent:+.3f} | {lpips:.6f} | {gain:+.6f} | {wins}/4 | {latent_mse:.6f} |'.format(**r))
(d/'RESULTS.zh.md').write_text('\n'.join(lines)+'\n')
