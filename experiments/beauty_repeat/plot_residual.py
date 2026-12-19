"""Regenerate the A/F/R figures from the aggregate CSVs."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
from frequency_distance import freq,dist
OUT=Path(__file__).resolve().parent/'residual'
def read(name):return pd.read_csv(OUT/(name+'.csv'))
B=read('bias')
M=read('metrics')
C=read('curves')
P=read('paired')
D=read('replay')
ink='#132f47'
muted='#456077'
colors=['#576989','#C06324','#00796A']
names=['A   TIGER','F   完整前缀','R   F_residual']
markers='o^s'
keys=['Recall@5','Recall@10','NDCG@5','NDCG@10']
mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'pdf.fonttype':42,'text.color':ink,
    'axes.titlecolor':ink,'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False,
    'axes.edgecolor':'#d3dce6','axes.axisbelow':True,'xtick.color':muted,'ytick.color':muted,
    'xtick.major.size':0,'ytick.major.size':0,'xtick.major.pad':7,'ytick.major.pad':6})
def page(title,sub,tag,legend=False):
    f=plt.figure(figsize=(13.6,8.7))
    f.text(.052,.939,'BEAUTY     /     TIGER      •      '+tag,color=colors[-1],size=12,weight='bold')
    f.text(.052,.874,title,size=21,weight='bold')
    f.text(.052,.822,sub,size=11.7,color=muted)
    if legend:
        f.legend(handles=[Line2D([],[],marker=markers[j],color=colors[j],label=names[j]) for j in range(3)],
            loc='center right',bbox_to_anchor=(.96,.946),ncol=3,fontsize=11,frameon=False)
    return f

def save(f,name,note):
    f.add_artist(Line2D([.052,.95],[.076,.076],color='#dce4e8',transform=f.transFigure))
    f.text(.052,.033,note,size=10.2,color=muted)
    f.savefig(OUT/(name+'.png'),dpi=145)
    pdf.savefig(f)
    plt.close(f)

def axis(ax,title):
    ax.grid(axis='y',color='#dee6eb')
    ax.set_title(title,loc='left',pad=9,weight='bold',size=12)
    ax.yaxis.set_major_locator(MaxNLocator(5))
def table(f,box,headers,rows,widths,hi=-1):
    ax=f.add_axes(box)
    ax.set(xlim=(0,1),ylim=(len(rows)+1,0))
    ax.axis('off')
    x=np.cumsum([0]+widths)
    for i,row in enumerate([headers]+rows):
        fc=ink if not i else '#d8f3eb' if hi==i else '#f0f5f8' if i%2 else 'white'
        ax.add_patch(Rectangle((0,i),1,1,fc=fc))
        for j,label in enumerate(row):
            ax.text(.012 if j==0 else (x[j]+x[j+1])/2,i+.5,label,ha='left' if j==0 else 'center',
                va='center',size=11 if i else 10.5,weight='bold' if not i or i==hi or not j else 'normal',
                color='white' if not i else colors[-1] if i==hi else ink)

def summary():
    f=page('R 的四项测试指标均略高于 F，Top10 净增 6 人','每组按验证集 NDCG@10 选出权重。下图横线为按用户配对的 95% 近似置信区间，竖虚线为无变化。','推荐结果')
    rows=[]
    for name,m in zip(names,'AFR'):
        d=M[M.model==m].set_index('split')
        r=d.loc['test']
        rows.append([name,f'{r.best_epoch} / {r.stop_epoch}',f'{d.at["valid","NDCG@10"]:.6f}',
                    *[f'{r[k]:.6f}' for k in keys],format(int(D[(D.model==m) & (D.split=='test')].hits10.iloc[0]),',')])
    table(f,[.052,.562,.90,.213],['模型','最优 / 早停','验证 N@10','测试 R@5','测试 R@10','测试 N@5','测试 N@10','命中@10'],
        rows,[.155,.12,.125,.115,.125,.115,.125,.12],3)
    for j,ref in enumerate('AF'):
        ax=f.add_axes([.143+.45*j,.184,.333,.277])
        sub=P[(P.model=='R')&(P.reference==ref)&(P.split=='test')].set_index('metric')
        ax.set_title('R 相对 '+ref+' 的变化（百分点）',loc='left',pad=13,weight='bold',size=13)
        ax.axvline(0,color=ink,ls='--',lw=1)
        ax.grid(axis='x',color='#e1e8ee')
        for i,k in enumerate(keys):
            a=sub.loc[k]
            ax.errorbar(100*a.delta,i,xerr=100*(a.high95-a.delta),fmt='o',capsize=5,color=colors[j+1],lw=2.2)
        ax.set(yticks=range(4),yticklabels=keys,ylim=(3.5,-.5),xlim=(-.32,.84))
    save(f,'overview','表中 R@k 代表 Recall@k，N@k 代表 NDCG@k。单种子 2025，22,363 人。区间不含训练随机性，未校正多重比较。')

def curves():
    f=page('R 在第 215 轮达到最佳验证得分，比 F 晚 70 轮','空心标记为各模型按 NDCG@10 选择的轮次。第 100 轮起每 5 轮验证，连续 4 次无提升早停。','训练与验证',True)
    axes=f.subplots(2,2)
    f.subplots_adjust(left=.097,right=.95,top=.737,bottom=.148,hspace=.45,wspace=.24)
    for ax,k in zip(axes.flat,['loss','Recall@10','NDCG@5','NDCG@10']):
        axis(ax,'训练交叉熵（第 100 轮起）' if k=='loss' else '验证 '+k)
        for j,m in enumerate('AFR'):
            d=C[(C.model==m)&(C.epoch>=100)].dropna(subset=[k])
            ax.plot(d.epoch,d[k],color=colors[j],marker=markers[j] if k!='loss' else None,ms=3.6,lw=1.7)
            r=d[d.selected].iloc[0]
            ax.plot(r.epoch,r[k],color=colors[j],marker=markers[j],mfc='white',ms=8,mew=2)
        ax.set_xticks([100,125,145,165,190,215,235])
    save(f,'curves','横轴为训练轮次。三组均从头训练，早停后不补点。各自最优轮次的差异也会影响测试表现。')

def trend():
    f=page('L1 高频高估减轻，L2 高频高估加重','完整前缀匹配，纵轴为预测减真实（百分点）。正数表示高估，负数表示低估。距离 0 指上一件商品。','测试集   /   L1 与 L2',True)
    a=f.subplots(2,2)
    f.subplots_adjust(left=.084,right=.95,top=.736,bottom=.155,hspace=.45,wspace=.20)
    for i in range(2):
        for j,(key,ticks) in enumerate([('frequency',freq),('distance',dist)]):
            ax=a[i,j]
            axis(ax,f'L{i+1}   /   '+['出现次数','历史距离'][j])
            g=B[(B.split=='test')&(B['mode']=='prefix')&(B.level==i+1)&(B.measure==key)]
            ax.axhline(0,ls='--',lw=1,color=ink)
            for z,m in enumerate('AFR'):
                ax.plot(g.bin,g[m+'_bias_pp'],color=colors[z],marker=markers[z],lw=2,ms=6)
            ax.set_xticks(range(len(ticks)),[f'{t}\n{n:,}' for t,n in zip(ticks,g.candidates)])
    save(f,'bias_trends','横轴第二行是每档候选数。L2 频次 ≥5 的 104 个候选中有 46 个命中，真实概率 44.23%。各面板纵轴范围不同。')

def detail(s,mode,fixed):
    title={'test':'测试集','valid':'验证集','train':'训练集'}[s]+'   /   '+('同层匹配' if mode=='layer' else '完整前缀匹配')
    f=page(title+('    ·    固定另一变量' if fixed else '    ·    频次与距离'),
           '真实列为命中比例（%）。A、F、R 列为预测减真实（百分点）。橙色高估，蓝色低估。R 为 F_residual。','分组偏差   /   L1 – L4')
    for j,(key,ticks,label) in enumerate([('frequency_at_d0' if fixed else 'frequency',freq,'频次'+('（距离 = 0）' if fixed else '')),
                                          ('distance_at_f1' if fixed else 'distance',dist,'距离'+('（频次 = 1）' if fixed else ''))]):
        ax=f.add_axes([.052+j*.46,.106,.436,.678])
        ax.set(xlim=(0,1),ylim=(1+4*(len(ticks)+.44),0))
        ax.axis('off')
        pos=[.06,.178,.331,.493,.635,.777,.921]
        def put(k,y,t,color=ink,b=False):
            ax.text(pos[k],y,t,ha='center',va='center',size=10.1,color=color,weight='bold' if b else 'normal')
        ax.add_patch(Rectangle((0,0),1,1,color=ink))
        ax.text(.018,.5,label,color='white',va='center',size=10)
        for k,t in enumerate(['候选数','真实','A','F','R'],2):put(k,.5,t,'white',True)
        for l in range(1,5):
            g=B[(B.split==s)&(B['mode']==mode)&(B.level==l)&(B.measure==key)].set_index('bin')
            y0=1.18+(l-1)*(len(ticks)+.44)
            ax.add_patch(Rectangle((0,y0),.115,len(ticks),fc='#e4edf3'))
            put(0,y0+len(ticks)/2,'L'+str(l),ink,True)
            for i,t in enumerate(ticks):
                y=y0+i+.5
                if not i%2:ax.add_patch(Rectangle((.115,y-.5),.885,1,fc='#f3f6f9'))
                put(1,y,t)
                if i not in g.index:
                    put(2,y,'0')
                    for k in range(3,7):put(k,y,'—',muted)
                    continue
                r=g.loc[i]
                put(2,y,f'{int(r.candidates):,}'+('*' if r.candidates<100 else ''))
                put(3,y,f'{100*r.observed:.2f}',b=True)
                for k,m in enumerate('AFR',4):
                    v=r[m+'_bias_pp']
                    w=.06+.78*min(1,np.log1p(abs(v))/np.log(11))
                    col=(plt.cm.Oranges if v>0 else plt.cm.Blues)(w)
                    ax.add_patch(Rectangle((pos[k]-.068,y-.477),.136,.954,fc=col))
                    put(k,y,f'{v:+.2f}' if abs(v)>=.005 else '≈0','white' if w>.56 else ink,True)
    save(f,s+'_'+mode+('_fixed' if fixed else ''),'给定真实父前缀，按全词表计算概率。每条样本内按 Token 去重。* 表示少于 100 个候选，— 表示无样本。颜色在 ±10 个百分点饱和。')

def mechanism():
    f=page('L2 残差在两组数据上都改善排序，L1 的效果方向不同',
        '固定 R 第 215 轮权重，保留 F 的共享修正。只改变 L1、L2 的额外残差，重新执行完整的 beam search。','推理消融')
    df=pd.concat([read('ablation'),read('levels')]).drop_duplicates(['setting','split']).set_index(['setting','split'])
    rows=[]
    names2=['两层均关闭','只开 L1','只开 L2','保留总概率，取消组内重排','R  两层均开启']
    variants=['off','L1_only','L2_only','pooled','R']
    for name,v in zip(names2,variants):
        rows.append([name,*[f'{df.at[(v,s),k]:.6f}' for s in ['valid','test'] for k in keys[1::2]],
                     format(int(df.at[(v,'test'),'hits10']),',')])
    table(f,[.052,.501,.90,.272],['残差设置','验证 R@10','验证 N@10','测试 R@10','测试 N@10','测试命中人数'],rows,[.273,.145,.145,.145,.145,.147],5)
    ax=f.add_axes([.275,.167,.637,.24])
    ax.set_title('开启相应功能后，NDCG@10 变化（百分点）',loc='left',pad=10,size=12)
    ax.axvline(0,color=ink,ls='--',lw=1)
    ax.grid(axis='x',color='#dce4ed')
    p=pd.concat([read('levels_paired'),read('ablation_paired')])
    for i,v in enumerate(['L2_only','L1_only','pooled']):
        for j,s in enumerate(['valid','test']):
            r=p[(p.split==s)&(p.metric=='NDCG@10')&(p.model=='R')&(p.reference==v)].iloc[0]
            ax.errorbar(r.delta*100,i+j*.31,xerr=(r.high95-r.delta)*100,fmt='os'[j],color=colors[j+1],capsize=4,
                        lw=1.8,label=(['验证集','测试集'][j] if i==0 else None))
    ax.set(yticks=np.arange(3)+.155,yticklabels=['已有 L2，再开 L1','已有 L1，再开 L2','允许重复候选内部重排'],ylim=(2.65,-.35))
    ax.legend(loc='lower right',ncol=2,frameon=False)
    save(f,'ablation','横线为按用户配对的 95% 近似区间。组内重排对照保持每个解码状态下重复候选的合计概率。推理消融不能代替从头训练。')

def weighted():
    parts=[]
    for (s,m,l,k),g in B[B.measure!='all'].groupby(['split','mode','level','measure']):
        parts.append(dict(split=s,mode=m,level=l,measure=k,**{x:np.average(g[x+'_bias_pp'].abs(),weights=g.candidates) for x in ['A','F','R','off']}))
    w=pd.DataFrame(parts)
    w.to_csv(OUT/'weighted_absolute_bias_pp.csv',index=False)
    f=page('按距离分组时，测试集偏差下降，验证集偏差上升',
           '完整前缀匹配。先取每档偏差的绝对值，再按该档候选数加权，单位为百分点。数值越低越好。','概率校准   /   加权绝对偏差',True)
    axes=f.subplots(2,2)
    f.subplots_adjust(left=.085,right=.95,top=.73,bottom=.16,hspace=.48,wspace=.23)
    for i in range(2):
        for j,key in enumerate(['frequency','distance']):
            ax=axes[i,j]
            axis(ax,f'L{i+1}   /   按'+['出现次数','历史距离'][j]+'分组')
            z=w[(w['mode']=='prefix')&(w.level==i+1)&(w.measure==key)].set_index('split').loc[['train','valid','test']]
            for a,m in enumerate('AFR'):
                bars=ax.bar(np.arange(3)+(a-1)*.25,z[m],width=.228,color=colors[a])
                ax.bar_label(bars,fmt='%.2f',padding=3,fontsize=9.3)
            ax.set_xticks(range(3),['训练','验证','测试'])
            ax.set_ylim(0,z[list('AFR')].values.max()*1.25)
    save(f,'weighted','这是按频次或距离分组的校准误差，分组边界会影响结果。训练集只用于诊断，不能作为泛化能力的证据。')

with PdfPages(OUT/'Beauty_A_F_residual.pdf',metadata={'Title':'Beauty | A、F 与 F_residual'}) as pdf:
    summary()
    trend()
    mechanism()
    curves()
    weighted()
    for s in ['test','valid','train']:
        for mode in ['prefix','layer']:
            for fixed in [False,True]:
                detail(s,mode,fixed)
