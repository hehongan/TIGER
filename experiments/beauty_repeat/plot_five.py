"""Render the aligned Beauty comparisons as standalone figures and a multi-page PDF."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import PercentFormatter, MaxNLocator

OUT = Path(__file__).resolve().parent / 'five'
INK, MUTED, LINE = '#122c45', '#536880', '#dfe7ee'
TEAL, ORANGE = '#00796f', '#bc521e'
COLORS = dict(A='#40546c', B='#8772b6', C='#3575bf', D=ORANGE, F=TEAL)
MARKERS = dict(zip(COLORS, ['o', 'v', '^', 'D', 's']))
NAMES = dict(A='TIGER', B='同层统一修正', C='拆分 L2', D='拆分 L2、L3', F='仅完整前缀')
METRICS = ['Recall@5', 'Recall@10', 'NDCG@5', 'NDCG@10']
mpl.rcParams.update({'font.family':['DejaVu Sans', 'Droid Sans Fallback'], 'font.size':11,
    'axes.spines.top':False, 'axes.spines.right':False, 'axes.spines.left':False,
    'axes.edgecolor':LINE, 'axes.titleweight':'bold', 'axes.titlecolor':INK,
    'axes.labelcolor':MUTED, 'text.color':INK, 'xtick.color':MUTED, 'ytick.color':MUTED,
    'xtick.major.size':0, 'ytick.major.size':0, 'axes.axisbelow':True, 'pdf.fonttype':42,
    'axes.unicode_minus':True, 'lines.solid_capstyle':'round'})


def load(name):
    return pd.read_csv(OUT / (name+'.csv'))


def page(n, title, subtitle):
    fig = plt.figure(figsize=(13, 8.1), facecolor='white')
    fig.text(.055,.938,'BEAUTY    /    TIGER     •     5 组对照',color=TEAL,size=11,weight='bold')
    fig.text(.95,.938,f'{n:02d}    /    06',ha='right',color=MUTED,weight='bold')
    fig.text(.055,.87,title,size=21,weight='bold')
    fig.text(.055,.818,subtitle,color=MUTED,size=12)
    return fig


def legend(fig):
    keys = [Line2D([],[],color=COLORS[m],lw=2,marker=MARKERS[m],ms=6,
                   label=f'{m}  {NAMES[m]}') for m in COLORS]
    fig.legend(handles=keys,ncol=5,loc='center',bbox_to_anchor=(.5,.763),
               frameon=False,fontsize=11,columnspacing=2.2)


def save(pdf, fig, name, note):
    fig.add_artist(Line2D([.055,.95],[.074,.074],transform=fig.transFigure,lw=1,color=LINE))
    fig.text(.055,.031,note,color=MUTED,size=10)
    fig.savefig(OUT/(name+'.png'),dpi=155)
    pdf.savefig(fig)
    plt.close(fig)


def heading(ax,title,axis='y'):
    ax.set_title(title,loc='left',pad=10,size=13)
    ax.grid(axis=axis,color=LINE,lw=.8)
    ax.tick_params(pad=6,labelsize=10)


def table(fig, rect, columns, rows, widths, highlights=()):
    ax = fig.add_axes(rect)
    ax.set(xlim=(0,1),ylim=(0,len(rows)+1))
    ax.axis('off')
    edges = np.cumsum([0]+widths)
    for i,row in enumerate([columns]+rows):
        y=len(rows)-i
        ax.add_patch(Rectangle((0,y),1,1,fc=INK if not i else ('#f2f6f9' if i%2 else '#fff')))
        for j,item in enumerate(row):
            bright = (i-1,j) in highlights
            if bright:
                ax.add_patch(Rectangle((edges[j],y), widths[j],1, fc='#d9f2ea'))
            x = edges[j]+.014 if j==0 else (edges[j]+edges[j+1])/2
            color = 'white' if not i else COLORS[row[0][0]] if j==0 else TEAL if bright else INK
            ax.text(x,y+.5,item,va='center',ha='left' if j==0 else 'center',color=color,
                    weight='bold' if not i or j==0 or bright else 'normal',size=11 if i else 10.5)
    ax.axhline(0,color=LINE)


def overview(pdf, summary, paired):
    fig=page(1,'F 的召回率最高，D 的排序得分最高',
             '按验证集 NDCG@10 选择每组权重。下表为测试集结果，绿色底纹标出每列最高值。')
    d=summary.query("split=='test'").set_index('model')
    rows=[[m+'   '+NAMES[m], f'{int(r.best_epoch)} / {int(r.stop_epoch)}',
           *[f'{r[k]:.6f}' for k in METRICS],
           *[f'{100*(r[k]/d.at["A", k]-1):+.2f}%' if m!='A' else '基准' for k in METRICS[1::2]]]
          for m,r in d.iterrows()]
    best=[(int(d[k].values.argmax()),j+2) for j,k in enumerate(METRICS)]
    table(fig,[.055,.49,.895,.29],['模型','最优 / 停止轮','R@5','R@10','N@5','N@10',
          'R@10 相对 A','N@10 相对 A'],rows,[.178,.125,.112,.112,.112,.112,.125,.124],best)
    for i,k in enumerate(METRICS[1::2]):
        ax=fig.add_axes([.085+i*.463,.154,.383,.238])
        heading(ax, k+' 相对 A 的绝对变化（百分点）','x')
        ax.axvline(0,color=INK,ls='--',lw=1)
        series=paired[(paired.split=='test') & (paired.reference=='A') & (paired.metric==k)]
        for j,r in enumerate(series.itertuples()):
            ax.errorbar(r.delta*100,j,xerr=(r.high95-r.delta)*100,fmt=MARKERS[r.model],
                        capsize=4,ms=7,color=COLORS[r.model],lw=2)
        ax.set(yticks=range(4),yticklabels=list('BCDF'),ylim=(3.55,-.55))
        ax.xaxis.set_major_locator(MaxNLocator(6))
    save(pdf,fig,'overview','R = Recall，N = NDCG。误差线为固定权重下按用户配对的 95% 近似置信区间。单种子 2025，22,363 位用户，未校正多重比较。')


def filtering(pdf, replay):
    fig=page(2,'去掉历史商品后，D 和 F 对 A 的召回优势都缩至 8 人',
        '对每位用户保留原始 30 个候选的顺序，剔除最近 20 件历史中的商品，再取前 10。五组使用相同规则。')
    d=replay.query("split=='test'").set_index('model')
    rows=[]
    for m,r in d.iterrows():
        count=round(r['filtered_Recall@10']*r.users)
        rows.append([m+'   '+NAMES[m], f'{r.seen_share10:.2%}', f'{int(r.hits10):,}',
                     f'{count:,}', f'+{count-int(r.hits10)}', f'{r["NDCG@10"]:.6f}',
                     f'{r["filtered_NDCG@10"]:.6f}'])
    table(fig,[.055,.157,.895,.272],['测试集','原 Top10 旧商品占比','原命中人数','排重后命中','新增人数','原 N@10','排重后 N@10'],
          rows,[.174,.183,.12,.12,.115,.144,.144])
    for i,k in enumerate(METRICS[1::2]):
        ax=fig.add_axes([.103+i*.464,.52,.374,.191])
        heading(ax,k+' 相对同一规则下 A 的变化（百分点）','x')
        ax.axvline(0,lw=1,ls='--',color=INK)
        for j,m in enumerate('BCDF'):
            delta=[100*(d.at[m,s+k]-d.at['A',s+k]) for s in ('','filtered_')]
            ax.plot(delta,[j]*2,color=COLORS[m],lw=2)
            for x,fc in zip(delta,['white',COLORS[m]]):
                ax.plot(x,j,marker='o',ls='none',mec=COLORS[m],mew=1.8,mfc=fc,ms=7)
        ax.set(yticks=range(4),yticklabels=list('BCDF'),ylim=(3.55,-.55))
        ax.margins(x=.12)
    fig.legend(handles=[Line2D([],[],marker='o',mec=INK,mfc=c,ls='none',mew=1.6,label=l)
                        for c,l in [('white','原始结果'),(INK,'统一排重后')]],
               ncol=2,frameon=False,bbox_to_anchor=(.95,.798),loc='upper right')
    save(pdf,fig,'filtering','这里的排重仅用于诊断，未重新训练或选择权重。五组每名用户排重后均有至少 10 个候选，搜索中被剪枝的商品无法恢复。')


def validation(pdf, curves):
    fig=page(3,'共同验证的 14 个轮次里，F 的两项 Top10 指标均领先',
        '大号空心标记表示各组按 NDCG@10 选出的轮次。曲线在早停处结束，未对不同长度的训练补点。')
    legend(fig)
    axes=fig.subplots(2,2,sharex=True)
    fig.subplots_adjust(left=.095,right=.95,bottom=.145,top=.683,wspace=.20,hspace=.35)
    for ax,k in zip(axes.flat,METRICS):
        heading(ax,k)
        for m,sub in curves.groupby('model'):
            v=sub.dropna(subset=[k])
            point=v[v.selected].iloc[0]
            ax.plot(v.epoch,v[k],color=COLORS[m],lw=1.7,marker=MARKERS[m],ms=3.2)
            ax.plot(point.epoch,point[k],marker=MARKERS[m],mec=COLORS[m],mew=2,ms=8,mfc='white')
        ax.set_xticks(np.arange(100,206,15))
        ax.yaxis.set_major_locator(MaxNLocator(5))
    save(pdf,fig,'validation_metrics','横轴为训练轮次。从第 100 轮起每 5 轮验证，连续 4 次 NDCG@10 未提高则早停。相邻验证点来自同一次训练，不能视为独立重复。')


def loss(pdf, curves):
    fig=page(4,'训练损失接近，验证表现仍有差别',
             '第 150 轮五组训练交叉熵的极差仅为 0.0036。右图放大与 A 的差值，负值代表训练损失更低。')
    legend(fig)
    a,b=fig.subplots(1,2)
    fig.subplots_adjust(left=.09,right=.95,bottom=.21,top=.655,wspace=.24)
    d=curves.pivot(index='epoch',columns='model',values='loss')
    heading(a,'训练交叉熵  /  全部轮次')
    heading(b,'相对 A 的损失差  /  5 轮移动平均')
    b.axhline(0,ls='--',lw=1,color=INK)
    for m in COLORS:
        a.plot(d.index,d[m],lw=1.8,color=COLORS[m],alpha=.85)
        if m!='A':
            v=(d[m]-d.A).loc[10:].rolling(5).mean()
            b.plot(v.index,v,lw=1.9,color=COLORS[m])
    for ax in (a,b):
        ax.set_xlabel('Epoch',labelpad=8)
        ax.xaxis.set_major_locator(MaxNLocator(7))
    save(pdf,fig,'training_loss','右图从第 10 轮数据开始计算，只比较两组都在训练的区间。早停轮次不同，不能直接用最后一轮的训练损失比较模型。')


def mechanism(pdf, groups, gates):
    fig=page(5,'增量最集中在前两码相同、第三码不同的用户',
        '按目标与任意历史商品的最长公共前缀分组。恰好两码相同的用户占 6.57%，D 和 F 在该组分别净增 65 和 67 次命中。')
    d=groups.query("split=='test' and dimension=='longest_prefix'")
    count=d.pivot(index='model',columns='group',values='hits10')
    sizes=d.groupby('group').users.first()
    a=fig.add_axes([.088,.225,.405,.425])
    a.set_title('各组 Top10 命中人数相对 A 的变化',loc='left',pad=19,fontsize=13)
    a.set(xlim=(-.5,3.5),ylim=(3.5,-.5))
    a.spines['bottom'].set_visible(False)
    a.set_xticks(range(4),[f'{k} 码\n{sizes[k]:,} 人' for k in count.columns])
    a.set_yticks(range(4),list('BCDF'))
    a.tick_params(pad=10)
    for j,m in enumerate('BCDF'):
        for i,k in enumerate(count.columns):
            v=count.loc[m,k]-count.loc['A',k]
            color=plt.cm.BuGn(.07+.76*abs(v)/67) if v>=0 else '#fae3d9'
            a.add_patch(Rectangle((i-.49,j-.49),.98,.98,color=color))
            a.text(i,j,f'{v:+d}' if v else '0',color='white' if v>=50 else INK if v>=0 else ORANGE,
                   fontsize=15,weight='bold',ha='center',va='center')
    b=fig.add_axes([.59,.225,.36,.425])
    heading(b,'预测前三码完整重访的平均概率')
    z=gates.query("split=='test' and level==3 and group=='same_prefix'")
    bars=b.bar(z.model,z.predicted,color=[COLORS[m] for m in z.model],width=.63)
    b.bar_label(bars,labels=[f'{v:.2%}' for v in z.predicted],padding=5,size=10)
    b.set_ylim(0,.021)
    b.yaxis.set_major_formatter(PercentFormatter(1,decimals=1))
    b.yaxis.set_major_locator(MaxNLocator(5))
    ref=z.observed.iloc[0]
    b.axhline(ref,color=INK,ls='--',lw=1.4)
    b.text(.025,ref-.00065,f'实际 {ref:.2%}',va='top',color=INK,transform=b.get_yaxis_transform(),
           bbox=dict(boxstyle='round,pad=.23',fc='white',ec='none',alpha=.94))
    edges, exhausted = int(z.marked_l3_edges.iloc[0]), int(z.exhausted_l3_edges.iloc[0])
    fig.text(.055,.112,f'在目标前两码下，按用户统计的 {edges:,} 个历史三级前缀中，'
             f'有 {exhausted:,} 个（{exhausted/edges:.1%}）对应的商品已全部出现在该用户历史中。',size=11,color=INK)
    save(pdf,fig,'prefix_groups','左图为测试集互斥分组，数字表示净增减人数。右图给定真实前两码，累加全词表中能构成历史三位前缀的候选概率，仅用于诊断。')


def ablation(pdf, data):
    fig=page(6,'关闭 D 的第 3 层同前缀修正，验证得分降幅最大',
             '固定 D 和 F 各自的最佳权重，逐项关闭输出修正并重新解码。每个变体只与自身完整模型比较。')
    labels={'off_same_L2':'关 L2 同前缀','off_same_L3':'关 L3 同前缀','off_L4':'关 L4 修正',
            'off_cross_L2_L3':'关 L2、L3 跨前缀'}
    d=data[data.setting!='full'].reset_index(drop=True)
    base=data[data.setting=='full'].set_index('model')
    a=fig.add_axes([.23,.17,.352,.515])
    b=fig.add_axes([.66,.17,.285,.515])
    heading(a,'NDCG@10 变化（百分点）','x')
    heading(b,'Top10 中历史商品占比','x')
    a.axvline(0,ls='--',lw=1,color=INK)
    for i,r in d.iterrows():
        c=COLORS[r.model]
        a.errorbar(r.delta_ndcg10*100,i,xerr=(r.high95-r.delta_ndcg10)*100,color=c,
                   fmt=MARKERS[r.model],capsize=4,ms=7,lw=2)
        old=base.loc[r.model,'seen_share10']
        b.plot([old,r.seen_share10],[i,i],lw=2,c=c)
        for x,fill in [(old,'white'),(r.seen_share10,c)]:
            b.plot(x,i,marker='o',ms=7,mfc=fill,mec=c,mew=1.5)
        b.text(r.seen_share10+.0035,i,f'{r.seen_share10:.2%}',va='center',size=10,color=c)
    a.set(yticks=range(len(d)),yticklabels=[r.model+'   '+labels[r.setting] for r in d.itertuples()])
    b.set(yticks=[],xlim=(0,.096))
    for ax in (a,b):
        ax.set_ylim(len(d)-.45,-.55)
        ax.axhline(3.5,lw=1,color=LINE)
    b.xaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    fig.legend(handles=[Line2D([],[],marker='o',mec=INK,mfc=c,ls='none',mew=1.6,label=l)
                        for c,l in [('white','完整模型'),(INK,'关闭后')]],
               ncol=2,frameon=False,bbox_to_anchor=(.95,.796),loc='upper right')
    save(pdf,fig,'ablation','左图为按用户配对的 95% 近似置信区间。结果只解释现有权重对各项修正的依赖，重新训练后的变化可能不同。')


if __name__ == '__main__':
    curves=load('curves')
    with PdfPages(OUT/'Beauty_ABCDF.pdf',metadata={'Title':'Beauty · TIGER 五组实验对比'}) as pdf:
        overview(pdf,load('metrics'),load('paired'))
        filtering(pdf,load('replay'))
        validation(pdf,curves)
        loss(pdf,curves)
        mechanism(pdf,load('groups'),load('gate_stats'))
        ablation(pdf,load('valid_ablation'))
