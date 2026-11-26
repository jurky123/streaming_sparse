from pathlib import Path
import json
import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter

out=Path(__file__).resolve().parent
cases={'full':'完整配置（自然分页）','learned_pages':'改回原学习分页','base':'Base（独立配置）','mean':'均值 K/V 摘要','mean_tail':'仅补偿读出换均值','no_tail':'关闭未精算页补偿','mass':'估计概率质量选页','set_off':'关闭集合纠偏','uniform':'统一预算和分配','whole_window':'每次全窗重排、分组并重算摘要'}
w=Workbook()
s=w.active;s.title='自然分页主消融'
s.append(['配置','局部 NMSE ↓','NMSE 相对变化','latent MSE ↓','Δ latent MSE','全片 LPIPS ↓','Δ LPIPS','LPIPS 改善条数 / 4','生成秒数 ↓','耗时相对变化'])
pairs=w.create_sheet('逐视频配对')
pairs.append(['配置','场景','seed','latent MSE','Δ latent MSE','LPIPS','Δ LPIPS','生成秒数','Δ 秒数'])
for case,label in cases.items():
    records=json.loads((out/f'sparse_{case}.json').read_text())
    ids=[(r['prompt'],r['seed']) for r in records]
    assert len(set(ids))==len(records)==4
    metrics=np.array([[r[k] for k in ('mse','lpips','seconds')] for r in records])
    energy=np.load(out/f'sparse_{case}_local.npy').reshape(-1,2).sum(0)
    nm=energy[0]/energy[1]
    if case=='full': reference=metrics.copy(); ref_nm=nm; ref_ids=ids
    assert ids==ref_ids and np.isfinite(metrics).all()
    delta=metrics-reference
    m,l,t=metrics.mean(0);dm,dl,dt=delta.mean(0)
    s.append([label,nm,nm/ref_nm-1,m,dm,l,dl,int((delta[:,1]<0).sum()),t,dt/reference[:,2].mean()])
    for idx in range(4):
        pairs.append([label,*ids[idx],metrics[idx,0],delta[idx,0],metrics[idx,1],delta[idx,1],metrics[idx,2],delta[idx,2]])
    print(case,*[round(x,6) for x in (nm,m,l,dl,t)],int((delta[:,1]<0).sum()))
for sheet in [s,pairs]:
    sheet.freeze_panes='B2';sheet.auto_filter.ref=sheet.dimensions
    for cell in sheet[1]:
        cell.font=Font(color='FFFFFF',bold=True);cell.fill=PatternFill('solid',fgColor='34526B')
    for j in range(1,sheet.max_column+1):
        sheet.column_dimensions[get_column_letter(j)].width=36 if j==1 else 21
for row in list(s.rows)[1:]:
    for j in [3,5,7,10]:
        c=row[j-1];c.number_format='0.00%;-0.00%;0.00%' if j in (3,10) else '+0.00000;-0.00000;0.00000'
        c.font=Font(color='008000' if c.value<0 else 'B22222' if c.value>0 else '555555')
for j,name,source in [(11,'局部 NMSE 方向',3),(12,'latent MSE 方向',5),(13,'LPIPS 方向',7),(14,'耗时方向',10)]:
    s.cell(1,j,name);s.column_dimensions[get_column_letter(j)].width=20
    for r in range(2,12):
        v=s.cell(r,source).value
        s.cell(r,j,'参照' if r==2 else ('改善' if v<0 else '退化' if v>0 else '持平'))
s.auto_filter.ref=s.dimensions
notes=w.create_sheet('测量说明')
for line in ['5 秒，80 帧；city_walk、short_721 各 seed 721、722；A100 SXM4。','完整配置采用原主表自然顺序分页，原条件配额表及旧集合纠偏范围。','Δ 为该行减自然分页完整配置。每条视频均与同输入 Dense 比较。','局部 NMSE 按全部抽样行的 SSE / Dense 能量计算。','latent MSE 统计第 4–7 个 chunk；LPIPS 统计全部 80 帧。','时间含 clean 和 KV 更新，排除解码与评分。均值读出含诊断实现开销。','全窗重排变体沿用自然分页持久历史，在每次稀疏调用时临时对全窗重新学习分组。','误差方向按实测均值标记，没有显著性筛选。']:
    notes.append([line])
notes.column_dimensions['A'].width=110
path=out/'自然分页基准_消融实验.xlsx';w.save(path)
assert load_workbook(path).worksheets[1].max_row==41
