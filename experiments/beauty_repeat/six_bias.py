"""Aggregate candidate-level probabilities by recurrence, plus within-prefix diagnostics."""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from frequency_distance import freq,dist

HERE=Path(__file__).resolve().parent
OUT=HERE/'six'
MODELS=['A','F','R','R2','N12','N2']
OFF=[m+'_off' for m in MODELS[2:]]


def candidates(c,ok):
    """Most recent position of each distinct eligible token, counting all its matches."""
    chunks=[]
    for d in range(c.shape[1]):
        u=np.flatnonzero(ok[:,d])
        same=(c[u]==c[u,d,None]) & ok[u]
        keep=~same[:,:d].any(1)
        chunks.append((u[keep],np.full(keep.sum(),d),same[keep].sum(1)))
    return [np.concatenate(x) for x in zip(*chunks)]


def diagnostics(base,n,u,hit,probs):
    count=np.bincount(u,minlength=n)
    repeated=np.bincount(u,hit,minlength=n).astype(bool)
    choice=(count>=2)&repeated
    rows=[]
    for m,p in probs.items():
        mass=np.bincount(u,p,minlength=n)
        top=np.zeros(n)
        np.maximum.at(top,u,p)
        actual=np.bincount(u,p*hit,minlength=n)
        correct=(actual==top)&choice
        conditional=actual[choice]/mass[choice]
        row=dict(**base,model=m,samples=n,nonempty=(count>0).sum(),multiple=(count>=2).sum(),
                 multiple_target=choice.sum(),within_hits=correct.sum(),within_top1=correct.sum()/choice.sum(),
                 within_nll=-np.log(conditional.clip(1e-30)).mean(),repeat_rate=repeated.mean(),
                 predicted_mass=mass.mean(),mass_brier=np.mean((mass-repeated)**2))
        if m+'_off' in probs:
            q=probs[m+'_off']
            delta=mass-np.bincount(u,q,minlength=n)
            row.update(max_abs_mass_change=abs(delta).max(),mean_abs_mass_change=abs(delta).mean())
            if m in ('N12','N2'):
                assert abs(delta).max() < 5e-6
        rows.append(row)
    return rows


def analyze(cache,split):
    def load(name):return np.load(cache/f'{split}_{name}.npy',mmap_mode='r')
    h=load('history')
    y=load('target')
    n=len(y)
    matrix={m:load(m) for m in MODELS+OFF}
    parent=h[:,0]!=0
    bins,exact,within=[],[],[]
    for k in range(4):
        c=h[:,k]
        for mode,ok in [('prefix',parent),('layer',c!=0)]:
            base=dict(split=split,mode=mode,level=k+1)
            u,d,f=candidates(c,ok)
            hit=(c[u,d]==y[u,k])
            assert hit.sum()==((c==y[:,k,None])&ok).any(1).sum()
            probs={m:arr[u,k,d].astype('float64') for m,arr in matrix.items() if k<arr.shape[1]}
            if k<2 and mode=='prefix':
                # At a fixed true path, pooled preserves the on-model repeat mass
                # but gives repeat tokens the off-model conditional probabilities.
                for m in ['R','R2']:
                    off=probs[m+'_off']
                    total=np.bincount(u,probs[m],minlength=n)
                    old=np.bincount(u,off,minlength=n)
                    assert (old[u]>0).all()
                    probs[m+'_pooled']=off*(total[u]/old[u])
                within.extend(diagnostics(base,n,u,hit,probs))
            # Count candidates with identical frequency but different numbers of siblings.
            multi=np.bincount(u,minlength=n)[u]>=2
            fi=np.minimum(f,5)-1
            di=np.digitize(d,[1,2,3,5,10])
            for key,idx,legend in [('frequency',fi,freq),('distance',di,dist),
                    ('frequency_at_d0',np.where(d==0,fi,-1),freq),
                    ('distance_at_f1',np.where(f==1,di,-1),dist),
                    ('frequency_single',np.where(~multi,fi,-1),freq),
                    ('frequency_multi',np.where(multi,fi,-1),freq),
                    ('all',np.zeros(len(u),int),['all'])]:
                for j,label in enumerate(legend):
                    keep=np.flatnonzero(idx==j)
                    if not len(keep):continue
                    a=hit[keep]
                    row=dict(**base,measure=key,bin=j,label=label,candidates=len(a),hits=a.sum(),observed=a.mean())
                    for m,p in probs.items():
                        b=p[keep]
                        bias=100*(b.mean()-a.mean())
                        row[m]=b.mean()
                        row[m+'_bias_pp']=bias
                        row[m+'_brier']=np.square(b-a).mean()
                        if split!='train':
                            err=b-a
                            clustered=np.bincount(u[keep],err-err.mean())
                            half=196*np.linalg.norm(clustered)/len(a)*np.sqrt(n/(n-1))
                            row[m+'_low']=bias-half
                            row[m+'_high']=bias+half
                    bins.append(row)
            groups=pd.DataFrame(dict(frequency=f,distance=d,hits=hit,candidates=1,**probs))
            g=groups.groupby(['frequency','distance']).agg({'hits':'sum','candidates':'sum',**{m:'mean' for m in probs}})
            g['observed']=g.hits/g.candidates
            exact.append(g.reset_index().assign(**base))
        parent=parent & (c==y[:,k,None])
    assert not parent.any()
    return pd.DataFrame(bins),pd.concat(exact,ignore_index=True),pd.DataFrame(within)


def write(results):
    b,e,w=[pd.concat(chunk,ignore_index=True) for chunk in zip(*results)]
    keys=['split','mode','level']
    # Check the old checkpoints against the independently collected A/F/R outputs.
    for df,name,idx in [(b,'bias',['measure','bin']),(e,'exact',['frequency','distance'])]:
        ref=HERE/'residual'/f'{name}.csv'
        if ref.exists():
            old=pd.read_csv(ref)
            old=old[old.split.isin(df.split)].set_index(keys+idx)
            new=df.set_index(keys+idx).loc[old.index]
            for col in ['hits','candidates','observed','A','F','R']:
                np.testing.assert_allclose(new[col],old[col],atol=1e-6,rtol=1e-6)
        df.to_csv(OUT/f'{name}.csv',index=False)
    w.to_csv(OUT/'within.csv',index=False)
    by=keys+['measure']
    vals=b[by].copy()
    vals['n']=b.candidates
    for m in MODELS:
        vals[m]=abs(b[m+'_bias_pp'])*b.candidates
    total=vals.groupby(by).sum()
    total[MODELS]=total[MODELS].div(total.n,axis=0)
    total.to_csv(OUT/'weighted.csv')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('--splits',nargs='+',default=['test','valid','train'])
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    results=[]
    for split in args.splits:
        results.append(analyze(args.cache,split))
        write(results)
        print('Verified',split,flush=True)
    rows=[]
    for split in args.splits:
        for m in ['N2','N12']:
            total,outside=np.loadtxt(args.cache/f'{split}_{m}_check.txt')
            rows.append(dict(split=split,model=m,max_mass_error=total,max_outside_error=outside))
    pd.DataFrame(rows).to_csv(OUT/'conservation.csv',index=False)
