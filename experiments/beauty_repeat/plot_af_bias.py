from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Rectangle
from frequency_distance import OUT as BASE,freq,dist
OUT=BASE/'af'
mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'pdf.fonttype':42})
ink='#122D48'
def label(v):
    return '<0.01' if 0<v<.005 else f'{v:.2f}'
def draw(pdf,s,m,fixed):
    v=data[(data.split==s)&(data['mode']==m)]
    fig=plt.figure(figsize=(14.5,10))
    fig.text(.045,.948,'BEAUTY    /    '+s.upper()+'     •     '+('固定另一变量' if fixed else '全部历史候选'),color='#057669',size=13,weight='bold')
    fig.text(.045,.897,('完整前缀' if m=='prefix' else '同层 Token')+'重复概率   /   A 与 F 的预测偏差',size=22,color=ink)
    fig.text(.045,.858,'真实值与预测值均为百分比。偏差 = 预测 − 真实，单位为百分点。橙色表示高估，蓝色表示低估。',size=12,color=ink)
    for j,(measure,ticks,title) in enumerate([
            ('frequency_at_d0' if fixed else 'frequency',freq,'出现次数'+('   ·   距离固定为 0' if fixed else '')),
            ('distance_at_f1' if fixed else 'distance',dist,'历史距离'+('   ·   频次固定为 1' if fixed else ''))]):
        x=.045+j*.465
        fig.text(x,.807,title,color=ink,weight='bold',size=15)
        for l in range(1,5):
            g=v[(v.level==l)&(v.measure==measure)].set_index('bin')
            ax=fig.add_axes([x,.636-(l-1)*.181,.444,.158])
            ax.set(xlim=(0,1),ylim=(7,0))
            ax.axis('off')
            col=[.056,.198,.348,.484,.622,.765,.921]
            def put(i,y,t,c=ink,bold=False):
                ax.text(col[i],y,t,va='center',ha='center',fontsize=10.6,color=c,weight='bold' if bold else 'normal')
            ax.add_patch(Rectangle((0,0),1,1,color=ink))
            for i,t in enumerate([f'L{l}','候选数','真实','A 预测','F 预测','A 偏差','F 偏差']):put(i,.5,t,'white',True)
            for r,t in enumerate(ticks):
                if not r%2:ax.add_patch(Rectangle((0,r+1),1,1,fc='#f1f5f8'))
                y=r+1.5
                put(0,y,t,bold=True)
                if r not in g.index:
                    put(1,y,'0')
                    for i in range(2,7):put(i,y,'—','#98a2ac')
                    continue
                a=g.loc[r]
                put(1,y,format(int(a.candidates),',')+('*' if a.candidates<100 else ''))
                for i,k in enumerate(['observed','A','F']): put(i+2,y,label(100*a[k]),bold=i==0)
                for i,k in enumerate(['A','F']):
                    val=a[k+'_bias_pp']
                    bg=plt.cm.Oranges if val>0 else plt.cm.Blues
                    w=.12+.75*min(1,np.log1p(abs(val))/np.log(11))
                    ax.add_patch(Rectangle((col[5+i]-.073,y-.48),.146,.96,fc=bg(w)))
                    put(5+i,y,f'{val:+.2f}' if abs(val)>=.005 else '≈0','white' if w>.57 else ink,True)
    fig.text(.045,.048,('只统计与目标前 k−1 码相同的历史商品。' if m=='prefix' else '统计全部历史商品的同层 Token。')+'同一输入内按 Token 去重，距离 0 表示上一件商品。* 表示候选少于 100，— 表示无样本。',size=11,color=ink)
    fig.text(.045,.021,'A 为 TIGER 第 150 轮，F 为完整前缀修正模型第 145 轮。给定真实父前缀，以全词表计算概率。色深在 ±10 个百分点处饱和。',size=10,color='#49627b')
    fig.savefig(OUT/f"{s}_{m}{'_fixed' if fixed else ''}.png",dpi=135)
    pdf.savefig(fig)
    plt.close(fig)
data=pd.read_csv(OUT/'bias.csv')
with PdfPages(OUT/'Beauty_AF.pdf') as pdf:
    for s in ['test','valid','train']:
        if s in data.split.values:
            for m in ['prefix','layer']:
                for fixed in [False,True]:draw(pdf,s,m,fixed)

fig,axes=plt.subplots(2,2,figsize=(12.5,7.7))
fig.subplots_adjust(left=.08,right=.97,bottom=.145,top=.78,hspace=.48,wspace=.22)
fig.text(.06,.924,'完整前缀匹配   /   高频候选普遍高估，最近一件的偏差方向发生变化',size=19,color=ink)
fig.text(.06,.866,'纵轴为预测减真实（百分点）。正值表示高估，负值表示低估。',size=11,color=ink)
for l in [1,2]:
    for j,(key,ticks,caption) in enumerate([('frequency',freq,'出现次数'),('distance',dist,'历史距离')]):
        ax=axes[l-1,j]
        for s,style,name in [('valid','--','验证'),('test','-','测试')]:
            part=data[(data['mode']=='prefix')&(data.level==l)&(data.measure==key)&(data.split==s)]
            for m,c,marker in [('A','#c05123','o'),('F','#007c78','s')]:
                ax.plot(part.bin,part[m+'_bias_pp'],ls=style,marker=marker,ms=6,lw=1.9,color=c,
                    markerfacecolor='white' if s=='valid' else c,label=m+' '+name)
        ax.set_xticks(range(len(ticks)),ticks)
        ax.grid(axis='y',color='#e4e9ed')
        ax.axhline(0,color=ink,lw=1)
        ax.set_title('L'+str(l)+'    '+caption,loc='left',color=ink,weight='bold')
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=ink,pad=6)
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='center right',bbox_to_anchor=(.975,.871),ncol=4,frameon=False,columnspacing=1.2)
fig.text(.06,.04,'距离 0 对应上一件商品，1 对应倒数第二件。L2 出现 5 次及以上的候选较少（测试集 104 个），请结合样本量解读。',color=ink,size=11)
fig.savefig(OUT/'validation_test.png',dpi=150)
plt.close(fig)
