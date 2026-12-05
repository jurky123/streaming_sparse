"""Rebuild the paired ablation tables for one model from completed JSON files."""
import json, sys
from pathlib import Path
from statistics import mean

root=Path(__file__).resolve().parent
def report(name):
    p=root/name
    lines=[f'# {name} 消融实验', '','每行只对同场景、同 seed、同帧数且两侧均已落盘的样本求等权均值。ΔLPIPS 为该行减参照行。局部 NMSE 为误差平方和与 dense 输出能量总和之比。','']
    def section(title,n,cases,arms,ref,local=False):
        lines.extend(['## '+title,'','| 配置 | 配对数 | LPIPS | ΔLPIPS | 改善 | PSNR dB | latent MSE | 生成秒 | Δ秒 | 局部 NMSE | SSIM |','|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for label,actual in arms:
            rows=[]
            for scene,seed in cases:
                stem=f'{scene}_{seed}_{n}_'
                files=[p/(stem+arm+'.json') for arm in (actual,ref)]
                if not all(f.exists() for f in files):continue
                vals=[json.loads(f.read_text()) for f in files]
                file=p/(stem+actual+'.local.json')
                rows.append((*vals,json.loads(file.read_text()) if file.exists() else None))
            if not rows:
                lines.append(f'| {label} | 0/{len(cases)} | — | — | — | — | — | — | — | — | — |');continue
            x,b,ll=zip(*rows)
            def avg(k):return mean(i[k] for i in x)
            dl=[i['lpips']-j['lpips'] for i,j in zip(x,b)]
            mse='latent_mse_from9' if title.startswith('5 秒主模块') else 'latent_mse'
            nmse='—' if not local or not all(ll) else f"{sum(l['sse'] for l in ll)/sum(l['energy'] for l in ll):.6f}"
            ssim=f"{avg('ssim'):.5f}" if 'ssim' in x[0] else '—'
            lines.append(f"| {label} | {len(x)}/{len(cases)} | {avg('lpips'):.6f} | {mean(dl):+.6f} | {sum(d<0 for d in dl)} | {avg('psnr'):.3f} | {avg(mse):.6f} | {avg('seconds'):.2f} | {avg('seconds')-mean(j['seconds'] for j in b):+.2f} | {nmse} | {ssim} |")
        lines.append('')
    m=[(p,s) for p in ('city_walk','short_721') for s in (721,722)]
    sc=[('city_walk',722),('short_721',722),('bird_flight',919),('snow_ski',919)]
    module=[('完整迁移模型','full'),('关闭集合纠偏','off'),('均值 K/V 摘要','mean'),('仅补偿读出换均值','mean_tail'),('关闭补偿','no_tail'),('估计概率质量选页','mass'),('全窗重排、分组和重算','whole_window'),('自然分页（基线同配置）','full'),('统一 10%、当前 42%'+('（基线同配置）' if name=='causvid' else ''),'full' if name=='causvid' else 'uniform42')]
    section('5 秒主模块，相对完整迁移模型',80,m,module,'full',True)
    scopes=[('选层步末评分器','full'),('关闭纠偏','off'),('同层 Reader','reader'),('全层步末评分器','all'),('全层 step 1 Reader','reader_step1')]
    for n in [80,480]:section(f'{n//16} 秒纠偏范围，相对选层步末评分器',n,sc,scopes,'full')
    section('20 条独立轨迹，RGB [21,101)',101,[(p,s) for p in ('kitchen_cook','forest_run','portrait_turn','reef_fish','tennis_match') for s in range(703,707)],[('完整模型／自然分页','full'),('关纠偏','off'),('关补偿','no_tail')],'full')
    section('30 秒层 17 头 11，原 Reader',480,[(p,s) for p in ('bird_flight','snow_ski','kitchen_cook') for s in (917,919)],[(a,a) for a in ['h11_off','h11_all']+[f'h11_{i}' for i in range(4 if name=='longlive' else 9)]],'h11_off',True)
    lines+=['历史独立 Base 权重配置、学习分页部署基线和条件预算表在这两个自然分页迁移模型中均无一一对应的资产。']
    tmp=p/'RESULTS.tmp';tmp.write_text('\n'.join(lines)+'\n');tmp.replace(p/'RESULTS.md')
if __name__=='__main__':
    for name in sys.argv[1:] or ['longlive','causvid']:report(name)
