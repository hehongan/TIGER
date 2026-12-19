"""Render the Beauty six-model comparison from aggregate CSVs, without loading weights."""
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from frequency_distance import freq, dist

OUT = Path(__file__).resolve().parent / 'six'
MODELS = ['A','F','R','R2','N12','N2']
COLORS = dict(zip(MODELS,['#617790','#2E5CAC','#BC641F','#00796C','#7850A3','#BA3F68']))
NAMES = ['A   TIGER','F   前缀修正','R   F_residual','R2   普通 L2','N12   归一化 L1+2','N2   归一化 L2']
METRICS = ['Recall@5','Recall@10','NDCG@5','NDCG@10']
SPLITS = {'train':'训练集','valid':'验证集','test':'测试集'}
INK, MUTED, GRID, GREEN = '#152F46','#486377','#DFE8EB','#00796C'
mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'pdf.fonttype':42,
    'text.color':INK,'axes.titlecolor':INK,'axes.spines.top':False,'axes.spines.left':False,
    'axes.spines.right':False,'axes.edgecolor':GRID,'axes.axisbelow':True,
    'xtick.color':MUTED,'ytick.color':MUTED,'xtick.major.size':0,'ytick.major.size':0,
    'xtick.major.pad':6,'ytick.major.pad':6,'axes.unicode_minus':True})


def read(name):
    return pd.read_csv(OUT / (name+'.csv'))


def page(tag,title,sub,legend=False,tall=False):
    f=plt.figure(figsize=(14.6,10.9 if tall else 8.6))
    f.text(.045,.946,'BEAUTY    /    TIGER       •       '+tag,color=GREEN,weight='bold',size=11.7)
    f.text(.045,.885,title,size=21,weight='bold')
    f.text(.045,.835,sub,size=11.6,color=MUTED)
    if legend:
        f.legend(handles=[Line2D([],[],marker='o',color=COLORS[m],label=m) for m in MODELS],
                 loc='center right',bbox_to_anchor=(.964,.951),ncol=6,frameon=False,fontsize=11)
    return f


def save(pdf,f,name,note):
    f.add_artist(Line2D([.045,.955],[.073,.073],color=GRID,transform=f.transFigure))
    f.text(.045,.032,note,size=10.4,color=MUTED)
    f.savefig(OUT/(name+'.png'),dpi=155)
    pdf.savefig(f)
    plt.close(f)


def table(f,box,headers,rows,widths,best=None,fs=11):
    ax=f.add_axes(box)
    ax.set(xlim=(0,1),ylim=(len(rows)+1,0))
    ax.axis('off')
    edges=np.cumsum([0]+widths)/sum(widths)
    for i,row in enumerate([headers]+rows):
        ax.add_patch(Rectangle((0,i),1,1,fc=INK if not i else '#F1F5F8' if i%2 else '#FFFFFF'))
        for j,label in enumerate(row):
            high=bool(i and best and j in best and i-1==best[j])
            if high:
                ax.add_patch(Rectangle((edges[j],i),edges[j+1]-edges[j],1,fc='#D0F0E7'))
            ax.text(.011 if j==0 else (edges[j]+edges[j+1])/2,i+.5,label,
                    ha='left' if j==0 else 'center',va='center',size=fs if i else fs-.4,
                    weight='bold' if high or not j or not i else 'normal',
                    color='white' if not i else GREEN if high else INK)


def overview(pdf):
    d=read('metrics').set_index(['split','model'])
    r=read('replay').query("split=='test'").set_index('model')
    f=page('01    /    排序结果','R2 的头部命中最多，N2 在 Top 10 多命中 3 人',
           '每组按验证集 NDCG@10 选权重。各列最高值以绿色标出。测试集共 22,363 人，所有模型以相同的 30 路束搜索复评。')
    rows=[]
    for m,name in zip(MODELS,NAMES):
        t=d.loc['test',m]
        rows.append([name,f'{t.best_epoch:.0f} / {t.stop_epoch:.0f}',f"{d.at[('valid',m),'NDCG@10']:.6f}",
                     *[f'{t[k]:.6f}' for k in METRICS],*[f'{int(r.at[m,k]):,}' for k in ['hits1','hits5','hits10']]])
    best={j:np.argmax([float(row[j].replace(',','')) for row in rows]) for j in range(2,10)}
    table(f,[.045,.487,.91,.305],['模型','最佳 / 早停','验证 N@10','测试 R@5','测试 R@10','测试 N@5',
          '测试 N@10','命中@1','命中@5','命中@10'],rows,[16,10,11,10,10,10,10,7,7,8],best)
    pairs=read('paired').query("split=='test' and reference=='R'")
    for j,k in enumerate(['NDCG@10','Recall@10']):
        ax=f.add_axes([.098+.467*j,.153,.336,.241])
        ax.set_title(f'相对 F_residual 的 {k} 变化（百分点）',loc='left',pad=12,weight='bold',size=12)
        ax.axvline(0,color=INK,ls='--',lw=1.1)
        ax.grid(axis='x',color=GRID)
        for i,m in enumerate(MODELS[3:]):
            p=pairs[(pairs.model==m)&(pairs.metric==k)].iloc[0]
            ax.errorbar(100*p.delta,i,xerr=100*(p.high95-p.delta),color=COLORS[m],fmt='o',ms=8,capsize=4,lw=2.5)
            ax.text(1.035,i,f'{100*p.delta:+.3f}',transform=ax.get_yaxis_transform(),va='center',weight='bold',color=COLORS[m])
        ax.set(yticks=range(3),yticklabels=MODELS[3:],ylim=(2.45,-.45),xlim=(-.27,.33))
    save(pdf,f,'overview','R 表示 F_residual。横线为按用户配对的 95% 近似置信区间，虚线为零差异。结果来自单个训练种子，区间未校正多重比较。')


def curves(pdf):
    df=read('curves')
    f=page('02    /    训练与验证','F_residual 在第 215 轮取得最高验证 NDCG@10',
           '从第 100 轮起每 5 轮验证一次，连续 4 次无提升时早停。圆点标记验证 NDCG@10 选中的轮次。',True)
    grid=f.add_gridspec(2,3,left=.083,right=.959,bottom=.155,top=.751,hspace=.52,wspace=.29)
    for i,k in enumerate(['loss','loss',*METRICS]):
        ax=f.add_subplot(grid[i//3,i%3])
        ax.set_title(['训练损失','第 100 轮之后的训练损失'][i] if i<2 else '验证 '+k,loc='left',size=12,weight='bold',pad=9)
        for m in MODELS:
            s=df[(df.model==m)&df[k].notna() & (df.epoch>=(1 if i==0 else 100))]
            ax.plot(s.epoch,s[k],color=COLORS[m],lw=1.65)
            p=s[s.selected]
            ax.scatter(p.epoch,p[k],s=52,zorder=5,color=COLORS[m],edgecolors='white',lw=.75)
        ax.grid(axis='y',color=GRID)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.set_xticks([1,50,100,150,200] if not i else [100,130,160,190,220])
        if i>=3: ax.set_xlabel('训练轮次',color=MUTED)
    save(pdf,f,'curves','R 为 F_residual。不同模型的最优轮次不同，曲线在各自早停时结束。所有测试指标均来自验证集选出的同一份权重。')


def heat(pdf,b,split,mode,fixed=False):
    scope='完整前缀匹配' if mode=='prefix' else '同层匹配，不限制历史父前缀'
    suffix='  ·  固定另一个条件' if fixed else ''
    f=page('分桶偏差    /    '+scope,SPLITS[split]+'    |    各层历史 Token 的预测偏差'+suffix,
           '每格为平均预测概率减去真实命中率，单位为百分点。蓝色表示低估，橙色表示高估。距离 0 表示上一个商品。',tall=True)
    data=b[(b.split==split)&(b['mode']==mode)]
    for j,(column,labels) in enumerate([('frequency',freq),('distance',dist)]):
        key=column+(['_at_d0','_at_f1'][j] if fixed else '')
        title=['按出现次数分组','按最近出现距离分组'][j]+(['，仅距离为 0','，仅出现 1 次'][j] if fixed else '')
        x0=.045+.467*j
        f.text(x0,.782,title,weight='bold',size=13.2)
        ax=f.add_axes([x0,.1,.444,.665])
        ax.set(xlim=(0,1),ylim=(26.05,0)); ax.axis('off')
        edges=np.cumsum([0,.061,.088,.115,.119]+[.617/6]*6)
        def cell(i,col,label,bg,fg=INK,bold=False):
            x=edges[col]; w=edges[col+1]-x
            ax.add_patch(Rectangle((x,i),w,.975,fc=bg,ec='white',lw=.55))
            ax.text(x+w*.5,i+.48,label,va='center',ha='center',color=fg,weight='bold' if bold else 'normal',size=9.5)
        for k,h in enumerate(['层',['次数','距离'][j],'候选数','真实率']+MODELS):
            cell(0,k,h,INK,'white',True)
        for level in range(1,5):
            section=data[(data.measure==key)&(data.level==level)].set_index('bin')
            for idx,label in enumerate(labels):
                y=1.17+(level-1)*6.26+idx
                bg='#F0F5F6' if idx%2==0 else '#F7F9FB'
                cell(y,0,'L'+str(level) if idx==0 else '',bg,GREEN,True)
                cell(y,1,label,bg)
                if idx not in section.index:
                    for k in range(2,10): cell(y,k,'–',bg,'#A0B4C2')
                    continue
                row=section.loc[idx]
                n=row.candidates
                cell(y,2,f'{n:,.0f}'+('*' if n<100 else ''),bg,MUTED)
                cell(y,3,f'{row.observed*100:.2f}%',bg,INK,True)
                for col,m in enumerate(MODELS,4):
                    v=row[m+'_bias_pp']
                    target=mpl.colors.to_rgb('#B84B12' if v>=0 else '#1B6095')
                    intensity=np.log1p(min(abs(v),12))/np.log(13)
                    shade=1-intensity*(1-np.array(target))
                    cell(y,col,f'{v:+.2f}' if abs(v)>=.005 else '0.00',shade,
                         'white' if intensity>.68 else INK)
    note='R 为 F_residual。每个样本的每个匹配 Token 只计一次。* 少于 100 个候选，短横线表示无样本。底色按偏差绝对值的对数着色，12 个百分点以上同色。'
    save(pdf,f,f'{split}_{mode}'+('_fixed' if fixed else ''),note)


def weighted(pdf):
    data=read('weighted').query("mode=='prefix'").set_index(['split','measure','level'])
    f=page('03    /    概率校准','L2 频次偏差没有改善，距离偏差随数据划分变化',
           '按不同维度分桶，先取每桶平均预测概率与真实率之差的绝对值，再按桶内候选数加权。单位为百分点，越低越好。')
    for j,split in enumerate(['valid','test']):
        f.text(.045+.468*j,.756,SPLITS[split],size=14,weight='bold')
        for i,key in enumerate(['frequency','distance']):
            rows=[]
            for level in range(1,5):
                g=data.loc[(split,key,level)]
                vals=[g[m] for m in MODELS]
                rows.append([f'L{level}']+[f'{v:.3f}' for v in vals])
            x=.045+.468*j; y=.455-.333*i
            ax=f.add_axes([x,y,.442,.242]); ax.set(xlim=(0,7),ylim=(5,0)); ax.axis('off')
            for a,row in enumerate([[['频次','距离'][i]]+MODELS]+rows):
                for c,val in enumerate(row):
                    best=a and c and c-1==np.argmin(data.loc[(split,key,a),MODELS].to_numpy())
                    bg=INK if not a else '#D0F0E7' if best else '#F0F5F7' if a%2 else '#FAFBFC'
                    ax.add_patch(Rectangle((c,a),1,1,fc=bg,ec='white'))
                    ax.text(c+.5,a+.5,val,va='center',ha='center',size=10.6,weight='bold' if not c or best or not a else 'normal',
                            color='white' if not a else GREEN if best else INK)
    save(pdf,f,'weighted','R 为 F_residual。每行绿色标出最小值。按真实父前缀统计，测试集 L1 至 L4 分别有 99,986、25,246、2,369、123 个候选。')


def groups(pdf):
    g=read('groups').query("dimension=='L2_choice'").set_index(['split','model','group'])
    f=page('04    /    用户分组','N2 与 R2 净差 3 人，各组的变化方向不同',
           '按真实 L1 在历史中对应的不同 L2 Token 数量分组。组内统计完整商品的自由生成结果，推理时未提供真实前缀。')
    for j,split in enumerate(['test','valid']):
        rows=[]
        for name,k in zip(['无匹配候选','仅一个候选','多个候选，目标在集合内','多个候选，目标在集合外'],
                          ['empty','single','multi_repeat','multi_new']):
            v=[g.loc[split,m,k] for m in MODELS]
            rows.append([name,f'{v[0].users:,}']+[f'{t.hits10:,}' for t in v]+[f'{v[-1].hits10-v[3].hits10:+d}'])
        y=.462-.347*j
        f.text(.045,y+.277,SPLITS[split]+'    /    Top 10 命中人数',size=13,weight='bold')
        table(f,[.045,y,.91,.244],['L2 重复候选','用户数']+MODELS+['N2 − R2'],rows,[25,10,8,8,8,8,8,8,11])
    save(pdf,f,'groups','R 为 F_residual。四组互斥，覆盖全部用户。分组依赖真实目标，只用于事后分析。跨模型的差异也包括重新训练和最优轮次的影响。')


def trends(pdf,b):
    data=b[(b.split=='test')&(b['mode']=='prefix')]
    f=page('05    /    频次与历史距离','L2 高频候选普遍被高估，最近一次出现的候选则略被低估',
           '纵轴为预测概率减去真实命中率（百分点），零线表示校准准确。横轴下方为候选数。各面板使用独立纵轴。',True)
    grid=f.add_gridspec(2,2,left=.08,right=.957,bottom=.161,top=.752,hspace=.58,wspace=.18)
    for i in range(2):
        for j,(key,labels) in enumerate([('frequency',freq),('distance',dist)]):
            a=f.add_subplot(grid[i,j])
            s=data[(data.level==i+1)&(data.measure==key)].sort_values('bin')
            a.set_title(f'L{i+1}    /    '+['出现次数','最近出现距离'][j],loc='left',weight='bold',size=12.4,pad=10)
            a.axhline(0,color=INK,lw=1,ls='--')
            a.grid(axis='y',color=GRID)
            for m,mark in zip(MODELS,'o^sDvP'):
                a.plot(s.bin,s[m+'_bias_pp'],marker=mark,color=COLORS[m],lw=1.85,ms=6.25,
                       markeredgewidth=.55,markeredgecolor='white',alpha=.95)
            a.set_xticks(s.bin,[f'{label}\n{n:,}' for label,n in zip(labels,s.candidates)])
            a.yaxis.set_major_locator(MaxNLocator(5))
            a.margins(y=.13)
    save(pdf,f,'bias_trends','仅统计与真实父前缀匹配的历史候选。R 为 F_residual。距离 0 指上一个商品。L2 出现 5 次及以上的候选仅 104 个，请结合样本量解读。')


def mechanism(pdf,b):
    w=read('within').query("mode=='prefix' and level==2").set_index(['split','model'])
    f=page('06    /    L2 候选集合','L2 只有 4.33% 的训练样本能直接监督归一化残差',
           '取与真实 L1 匹配的历史 L2 Token 并去重。归一化残差只在集合中有多个候选、且目标属于它们时获得直接的交叉熵信号。')
    rows=[]
    for split in ['train','valid','test']:
        t=w.loc[split,'R2']
        rows.append([SPLITS[split],f'{t.samples:,}']+[f'{t[key]:,}    ({t[key]/t.samples:.2%})' for key in ['nonempty','multiple','multiple_target']])
    table(f,[.045,.585,.91,.2],['划分','预测样本数','至少一个候选','至少两个不同候选','至少两个且目标在其中'],rows,[13,15,24,24,24])
    ax=f.add_axes([.081,.174,.359,.316])
    ax.set_title('同样出现两次，真实命中率仍然不同',loc='left',size=12.3,pad=12,weight='bold')
    ax.set(ylim=(0,38),xticks=range(3),xticklabels=['训练集','验证集','测试集'],yticks=[0,10,20,30],yticklabels=['0','10%','20%','30%'])
    ax.grid(axis='y',color=GRID)
    for j,key in enumerate(['frequency_single','frequency_multi']):
        s=b[(b['mode']=='prefix')&(b.level==2)&(b.measure==key)&(b.bin==1)].set_index('split').loc[['train','valid','test']]
        bars=ax.bar(np.arange(3)+.18*(2*j-1),100*s.observed,width=.34,color=[GREEN,'#8EAAC8'][j],label=['单个候选','多个候选'][j])
        ax.bar_label(bars,fmt='%.1f',padding=3,fontsize=10)
    ax.legend(frameon=False,ncol=2,loc='upper right',bbox_to_anchor=(1.03,1.045))
    ax=f.add_axes([.552,.174,.388,.316])
    ax.set_title('关闭与开启残差时，L2 的组内预测损失',loc='left',size=12.3,pad=12,weight='bold')
    ax.set(yticks=np.arange(4),yticklabels=['训练 R2','训练 N2','验证 R2','验证 N2'],ylim=(3.55,-.95),xlim=(.38,.87))
    ax.grid(axis='x',color=GRID)
    for i,(sp,m) in enumerate([('train','R2'),('train','N2'),('valid','R2'),('valid','N2')]):
        v=[w.at[(sp,m+s),'within_nll'] for s in ['_off','']]
        ax.plot(v,[i,i],color='#A9BEC9',lw=2)
        for j,x in enumerate(v):
            c=['#8299B0',GREEN][j]
            ax.scatter(x,i,s=63,color=c,zorder=3,label=['关闭','开启'][j] if i==0 else None)
            d=1 if x>v[1-j] else -1
            ax.text(x+d*.011,i,f'{x:.3f}',ha='left' if d==1 else 'right',color=c,weight='bold',va='center')
    ax.legend(loc='upper center',ncol=2,frameon=False)
    ax.set_xlabel('组内负对数似然，越低越好',color=MUTED)
    save(pdf,f,'mechanism','左图逐候选计算，单个或多个指同一父前缀下的不同历史 Token 数。右图仅含目标在多候选集合内的样本，固定权重并在集合内重新归一化。')


def ablation(pdf):
    scores=read('ablation').set_index(['split','model','setting']).sort_index()
    conf=read('ablation_paired').query("metric=='NDCG@10'").set_index(['split','model','setting','reference'])
    f=page('07    /    同权重消融','R2 的主要增益来自调整重复候选的总概率',
           '固定主干和 F 的前缀修正，重新解码。仅调总量保留完整模型的重复概率总和，同时恢复关闭残差时各候选在集合内的概率比例。')
    rows=[]
    for split in ['valid','test']:
        for m in ['R','R2','N12','N2']:
            d=scores.loc[(split,m)]
            values=[f"{d.at[a,'NDCG@10']:.6f}" if a in d.index else '–' for a in ['off','pooled','on']]
            ref='pooled' if 'pooled' in d.index else 'off'
            s=conf.loc[split,m,'on',ref]
            rows.append([SPLITS[split]+'    '+m,*values,f'{s.delta:+.6f}',f'[{s.low95:+.6f},  {s.high95:+.6f}]',
                         f"{d.at['on','hits10']-d.at[ref,'hits10']:+d}"])
    table(f,[.045,.444,.91,.35],['划分 / 模型','关闭残差','仅调总量','完整模型','组内分配增益','配对 95% 区间','命中@10 变化'],
          rows,[14,12,12,12,14,23,13],fs=10.6)
    for j,split in enumerate(['valid','test']):
        ax=f.add_axes([.06+.466*j,.168,.413,.183])
        v=scores.loc[(split,'R2')].loc[['off','pooled','on'],'NDCG@10'].to_numpy()
        delta=100*np.diff(v)
        ax.set_title(f'R2    /    {SPLITS[split]} NDCG@10 增益（百分点）',loc='left',pad=9,size=12.2,weight='bold')
        ax.barh(0,delta[0],color=GREEN,height=.6)
        ax.barh(0,delta[1],left=delta[0],color='#E69D57',height=.6)
        ax.text(delta[0]/2,0,f'总量   {delta[0]/delta.sum():.1%}',weight='bold',color='white',ha='center',va='center')
        ax.text(delta.sum()+.004,0,f'组内 {delta[1]/delta.sum():.1%}',color='#A74F0C',ha='left',va='center',weight='bold')
        ax.set(yticks=[],ylim=(-.59,.59),xlim=(0,.282),xticks=[0,.05,.1,.15,.2,.25])
        ax.grid(axis='x',color=GRID)
    save(pdf,f,'ablation','表中为 NDCG@10。R 和 R2 组内增益按完整减仅调总量计算。N12 和 N2 的残差只能改组内分配，直接与关闭时比较。比例取决于消融顺序。')


def filtering(pdf):
    s=read('replay').set_index(['split','model'])
    f=page('08    /    历史商品过滤','统一去除历史商品后，R2 对 A 的测试优势缩小',
           '对原始 30 个候选逐个删除已出现的完整商品，维持剩余顺序并取前 10。全部用户均有足够候选，所有真实目标均未出现在可见历史。')
    rows=[]
    for m,n in zip(MODELS,NAMES):
        t=s.loc['test',m]
        v=s.loc['valid',m]
        rows.append([n,f'{t.seen_share10:.2%}',f"{t['Recall@10']:.6f}",f"{t['filtered_Recall@10']:.6f}",
                     f"{t['NDCG@10']:.6f}",f"{t['filtered_NDCG@10']:.6f}",f"{v['filtered_NDCG@10']:.6f}"])
    table(f,[.045,.509,.91,.277],['模型','测试旧商品占比','原 R@10','过滤后 R@10','原 N@10','过滤后 N@10','验证过滤后 N@10'],
          rows,[17,15,12,14,12,14,16],fs=10.5)
    for j,split in enumerate(['valid','test']):
        ax=f.add_axes([.105+.46*j,.159,.364,.267])
        for i,m in enumerate(MODELS):
            t=s.loc[split,m]
            x=[t['NDCG@10'],t['filtered_NDCG@10']]
            ax.plot(x,[i,i],color=COLORS[m],lw=2.5)
            for k,score in enumerate(x):
                ax.scatter(score,i,facecolor='white' if k==0 else COLORS[m],edgecolor=COLORS[m],s=55,lw=1.8,zorder=3)
        ax.set(yticks=range(6),yticklabels=MODELS,ylim=(5.5,-.5))
        ax.xaxis.set_major_locator(MaxNLocator(5))
        ax.set_title(SPLITS[split]+'    /    NDCG@10',loc='left',pad=10,weight='bold')
        ax.grid(axis='x',color=GRID)
    save(pdf,f,'filtering','空心点为原结果，实心点为过滤后结果。旧商品占比按原 Top 10 的推荐位置计算。此项为事后对照，未改变束搜索分支。')


def main():
    b=read('bias')
    with PdfPages(OUT/'Beauty_six.pdf',metadata={'Title':'Beauty | TIGER 六组推荐结果与重复概率分析'}) as pdf:
        overview(pdf)
        curves(pdf)
        weighted(pdf)
        groups(pdf)
        trends(pdf,b)
        mechanism(pdf,b)
        ablation(pdf)
        filtering(pdf)
        for split in ['test','valid','train']:
            for mode in ['prefix','layer']:
                for fixed in [False,True]:
                    heat(pdf,b,split,mode,fixed)


if __name__=='__main__':
    main()
