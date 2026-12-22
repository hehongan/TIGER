"""Render the A/R1 comparison using original log metrics."""
from compare import DOMAINS, KEYS, OUT, load
from six_plot import plt, INK, GREEN, MUTED, GRID, table
import numpy as np
import pandas as pd

df=pd.DataFrame([load(d,m)[1] for d in DOMAINS for m in ('A','R1')])
rows=[]
for d in DOMAINS:
    pair=df[df.domain==d].set_index('model')
    for m in ('A','R1'):
        s=pair.loc[m]
        rows.append([d+'    /    '+m, f'{s.best:.0f} / {s.stop:.0f}',f'{s.valid_N10:.6f}']+[f'{s[k]:.6f}' for k in KEYS])
f=plt.figure(figsize=(13.4,8))
f.text(.05,.934,'TIGER     /     AMAZON  5-CORE                              A   基线模型         R1   四层前缀修正 + 首层频次、最近距离残差',size=11,color=GREEN,weight='bold')
f.text(.05,.853,'R1 在 Beauty 和 Toys 上提升明显，在 Sports 上与 A 接近',weight='bold',size=21)
f.text(.05,.797,'各组按验证集 NDCG@10 选择最佳权重。下图为测试指标相对 A 的提升，三个数据集使用相同刻度。',size=11.7,color=MUTED)
table(f,[.05,.448,.90,.304],['数据集 / 模型','最佳 / 早停','验证 NDCG@10']+['测试 '+k for k in KEYS],rows,[17,13,15,13,14,13,15])
for j,d in enumerate(DOMAINS):
    a=f.add_axes([.116+.306*j,.133,.194,.228])
    pair=df[df.domain==d].set_index('model')
    uplift=(pair.loc['R1',KEYS]/pair.loc['A',KEYS]-1)*100
    print(d,uplift.round(2).tolist())
    a.set_title(d,loc='left',size=13,weight='bold',pad=10)
    a.set(xlim=(0,29),ylim=(3.5,-.5),yticks=np.arange(4),yticklabels=KEYS,xticks=[0,10,20],xticklabels=['0','10%','20%'])
    a.grid(axis='x',color=GRID)
    a.barh(range(4),uplift,height=.54,color=['#4885AF','#4885AF',GREEN,GREEN])
    for i,v in enumerate(uplift):
        a.text(v+.5,i,f'+{v:.2f}%',va='center',size=10,weight='bold')
f.text(.05,.038,'种子 2025，束宽 30。Beauty 的 R1 从第 130 轮开始验证，其余组从第 100 轮开始。所有组均每 5 轮验证，连续 4 次未提升时早停。',color=MUTED,size=10.4)
for ext in ('png','pdf'):
    f.savefig(OUT/('overview.'+ext),dpi=155)
