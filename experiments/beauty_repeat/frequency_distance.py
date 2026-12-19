"""Empirical next-token rates per distinct history candidate, Beauty aligned."""
from pathlib import Path
import numpy as np
import pandas as pd

HERE=Path(__file__).resolve().parent
DATA=HERE.parents[1]/'data/Beauty'
OUT=HERE/'frequency_distance'
OUT.mkdir(exist_ok=True)
freq=['1','2','3','4','5+']
dist=['0','1','2','3–4','5–9','10–19']

def estimate():
    codes=np.load(DATA/'Beauty_t5_rqvae_aligned.npy').astype(int)
    rows=[]
    for split in ['train','valid','test']:
        df=pd.read_parquet(DATA/f'{split}.parquet')
        pairs=[]
        for h,t in zip(df.history,df.target):
            s=list(h)+[t]
            for i in (range(1,len(s)) if split=='train' else [len(h)]):
                pairs.append(([0]*max(0,20-i)+s[max(0,i-20):i],s[i]))
        # Most recent item at column zero.
        hist=np.array([h[::-1] for h,t in pairs])
        target=codes[np.array([t for h,t in pairs])-1]
        assert len(pairs)==(131410 if split=='train' else 22363)
        assert hist.min()>=0 and hist.max()<=len(codes)
        x=codes[hist-1]
        parent=hist>0
        for k in range(4):
            c=x[:,:,k]
            hit=c==target[:,k,None]
            for mode,eligible in [('layer',hist>0),('prefix',parent)]:
                total=0
                for d in range(20):
                    idx=np.flatnonzero(eligible[:,d])
                    same=(c[idx]==c[idx,d,None]) & eligible[idx]
                    # Count each value only at its nearest occurrence.
                    keep=~same[:,:d].any(1)
                    n=same[keep].sum(1)
                    y=hit[idx[keep],d]
                    total+=y.sum()
                    for f,(a,b) in enumerate(zip(np.bincount(n),np.bincount(n[y],minlength=21))):
                        if a: rows.append((split,mode,k+1,f,d,a,b))
                assert total==(eligible & hit).any(1).sum()
            parent=parent & hit
        assert not parent.any()
    df=pd.DataFrame(rows,columns=['split','mode','level','frequency','distance','candidates','hits'])
    df['rate']=df.hits/df.candidates
    df.to_csv(OUT/'exact.csv',index=False)
    return df

def aggregate(df):
    df['f']=np.minimum(df.frequency,5)-1
    df['d']=np.digitize(df.distance,[1,2,3,5,10])
    cols=['split','mode','level']
    tables=[]
    for name,axis,part in [('frequency','f',df),('distance','d',df),('frequency_at_d0','f',df[df.distance==0]),('distance_at_f1','d',df[df.frequency==1])]:
        a=part.groupby(cols+[axis])[['candidates','hits']].sum().reset_index().rename(columns={axis:'bin'})
        a['label']=a.bin.map(dict(enumerate(freq if axis=='f' else dist)))
        a['measure']=name
        a['rate']=a.hits/a.candidates
        tables.append(a)
    out=pd.concat(tables,ignore_index=True)
    out.to_csv(OUT/'rates.csv',index=False)
    return out

def plot(data):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.patches import Rectangle
    mpl.rcParams.update({'font.family':['DejaVu Sans','Droid Sans Fallback'],'pdf.fonttype':42})
    ink='#132e48'
    with PdfPages(OUT/'Beauty_frequency_distance.pdf') as pdf:
        for split in ['test','valid','train']:
            for mode in ['prefix','layer']:
                for fixed in [False, True]:
                    sub=data[(data.split==split)&(data['mode']==mode)]
                    fig=plt.figure(figsize=(12,8),facecolor='white')
                    title='完整前缀匹配' if mode=='prefix' else '同层 Token 匹配'
                    scope='仅统计与目标前 k−1 码相同的历史商品，在第 k 层按 Token 去重。' if mode=='prefix' else '忽略父前缀，在第 k 层按历史 Token 去重。'
                    fig.text(.065,.939,'BEAUTY     /     '+split.upper()+'      •      '+('分层对照' if fixed else '全部历史候选'),color='#007367',weight='bold',size=12)
                    fig.text(.065,.87,title+'下的下一次命中概率',color=ink,size=23)
                    fig.text(.065,.822,scope+'每格下方为命中数 / 候选数，历史最多取最近 20 件。',size=12,color='#425e73')
                    for j,(key,ticks,caption) in enumerate([
                        ('frequency_at_d0' if fixed else 'frequency',freq,'历史出现次数'+('（仅看上一件商品中的 Token）' if fixed else '')),
                        ('distance_at_f1' if fixed else 'distance',dist,'距最近一次出现间隔的商品数'+('（仅看出现 1 次的 Token）' if fixed else ''))]):
                        ax=fig.add_axes([.1,.49-.375*j,.855,.256])
                        ax.set(xlim=(0,len(ticks)),ylim=(4,0))
                        ax.set_xticks(np.arange(len(ticks))+.5,ticks)
                        ax.set_yticks(np.arange(4)+.5,['L1','L2','L3','L4'])
                        ax.tick_params(length=0,pad=7,labelsize=11,colors=ink)
                        for spine in ax.spines.values(): spine.set_visible(False)
                        ax.set_title(('A    ' if not j else 'B    ')+caption,loc='left',pad=10,color=ink,size=14,weight='bold')
                        for l in range(4):
                            r=sub[(sub.measure==key)&(sub.level==l+1)].set_index('bin')
                            for i in range(len(ticks)):
                                present=i in r.index
                                val=r.at[i,'rate'] if present else 0
                                ratio=val/max(r.rate.max(),1e-12) if present else 0
                                color=plt.cm.BuGn(.055+.78*ratio) if present else '#eff1f4'
                                fg='white' if ratio>.72 else ink
                                ax.add_patch(Rectangle((i+.009,l+.022),.982,.956,fc=color))
                                if present:
                                    a,b=int(r.at[i,'hits']),int(r.at[i,'candidates'])
                                    ax.text(i+.5,l+.346,f'{val:.2%}'+(' *' if b<100 else ''),color=fg,ha='center',va='center',size=12,weight='bold')
                                    ax.text(i+.5,l+.735,f'{a:,} / {b:,}',color=fg,ha='center',va='center',size=9)
                                else:
                                    ax.text(i+.5,l+.5,'—',color='#728291',ha='center',va='center')
                    fig.text(.065,.03,'各行独立着色，颜色越深表示该行内概率越高。* 表示候选少于 100 个，— 表示无样本。距离 0 表示上一件商品。',size=10.5,color='#425e73')
                    fig.savefig(OUT/f"{split}_{mode}{'_fixed' if fixed else ''}.png",dpi=145)
                    pdf.savefig(fig)
                    plt.close(fig)

if __name__=='__main__':
    import sys
    plot(aggregate(pd.read_csv(OUT/'exact.csv') if '--plot-only' in sys.argv else estimate()))
