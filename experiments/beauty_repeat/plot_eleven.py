"""Plot the eleven Beauty runs from compare_eleven.py outputs."""
from pathlib import Path
import pandas as pd
from six_plot import plt, INK, GREEN, MUTED, GRID, Rectangle

out = Path(__file__).resolve().parent/'eleven'
d = pd.read_csv(out/'metrics.csv').set_index('model')
f = plt.figure(figsize=(14.6,8.1))
f.text(.047,.931,'BEAUTY    /    TIGER     •     11 组实验',color=GREEN,weight='bold',size=12)
f.text(.047,.852,'R1 的 Recall@10 最高，R2 的 NDCG@5 最高',size=22,weight='bold')
f.text(.047,.799,'按验证集 NDCG@10 选取权重。绿色标出每列最高值，圆点表示该指标在 11 组最低值与最高值之间的位置。',color=MUTED,size=12)
a=f.add_axes([.045,.134,.91,.619])
a.set(xlim=(0,1),ylim=(12.15,0))
a.axis('off')
cols=['valid_N10','Recall@5','Recall@10','NDCG@5','NDCG@10']
a.add_patch(Rectangle((0,0),1,1,fc=INK))
for x,t in zip([.013,.134]+[.255+.165*i for i in range(5)],['模型','最佳轮次','验证 NDCG@10']+['测试 '+k for k in cols[1:]]):
    a.text(x,.5,t,va='center',ha='left' if x==.013 else 'center',size=11,color='white',weight='bold')
for i,(m,r) in enumerate(d.iterrows()):
    y=i+1.5+.15*(i>=6)
    a.add_patch(Rectangle((0,y-.5),1,1,fc='#E6F5F1' if m=='R1' else '#F1F5F8' if i%2==0 else 'white'))
    a.text(.013,y,'F_residual' if m=='R' else m,weight='bold',va='center',size=12,color=GREEN if m=='R1' else INK)
    a.text(.134,y,str(int(r.best)),ha='center',va='center',color=MUTED,size=11)
    for j,k in enumerate(cols):
        best=r[k]==d[k].max()
        x=.185+.165*j
        if best:a.add_patch(Rectangle((x-.009,y-.46),.158,.92,fc='#C9EEE3'))
        a.plot([x,x+.059],[y,y],lw=2,color='#CBD8E0')
        p=(r[k]-d[k].min())/(d[k].max()-d[k].min())
        a.scatter(x+.059*p,y,s=52 if best else 32,color=GREEN if best else '#527998',zorder=4)
        a.text(x+.143,y,f'{r[k]:.6f}',ha='right',va='center',size=11.3,color=GREEN if best else INK,weight='bold' if best else 'normal')
a.axhline(7.075,lw=1.2,color='#9AB0BC')
f.text(.047,.063,'分隔线上方为此前六组，从第 100 轮开始验证。下方为新增五组，从第 130 轮开始验证。均使用种子 2025、每 5 轮验证一次、连续 4 次无提升早停。',size=10.6,color=MUTED)
for ext in ['png','pdf']:
    f.savefig(out/('overview.'+ext),dpi=155)
