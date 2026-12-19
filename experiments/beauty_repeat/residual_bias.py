"""Frozen weights, true parent prefixes. R = F_residual, off = same R without residual logits."""
import numpy as np
import pandas as pd
import torch
from compare_five import HERE, RUNS, read_run, get_model, MODEL, GenRecDataset, GenRecDataLoader
from frequency_distance import OUT as BASE, freq, dist
OUT=HERE/'residual'
OUT.mkdir(exist_ok=True)
device='cuda' if torch.cuda.is_available() else 'cpu'

@torch.inference_mode()
def collect(split, cfg, models):
    ds=GenRecDataset(MODEL/cfg['dataset_path']/f'{split}.parquet',MODEL/cfg['code_path'],
                     'train' if split=='train' else 'evaluation',20)
    chunks=[]
    shifts=[]
    hook=models['R'].residual.register_forward_hook(lambda mod,args,out: shifts.append(out))
    try:
        for b in GenRecDataLoader(ds,batch_size=80,shuffle=False,num_workers=0):
            x,mask,y=[b[key].to(device) for key in ('history','attention_mask','target')]
            h=x.view(-1,20,4).transpose(1,2).flip(2)
            parts=[h,y[:,:,None]]
            shifts.clear()
            for m,net in models.items():
                if split=='train' and m!='R':
                    continue
                z=net(input_ids=x,attention_mask=mask,decoder_input_ids=net._shift_right(y),use_cache=False).logits
                parts.append(z.softmax(-1).gather(2,h))
            assert len(shifts)==2
            delta=torch.zeros_like(z)
            delta[:,:2]=torch.stack(shifts,1)
            parts.extend([(z-delta).softmax(-1).gather(2,h),delta.gather(2,h)])
            chunks.append(torch.cat(parts,2).cpu().numpy())
    finally:
        hook.remove()
    return np.concatenate(chunks)

def within(split,level,v,names):
    # Restrict to rows where the true token is one of at least two distinct repeats.
    u=v.groupby('u').hit.agg(['sum','size'])
    t=v[v.u.isin(u.index[(u['sum']==1)&(u['size']>=2)])]
    if t.empty:return
    scores={}
    for m in names:
        g=t.groupby('u')[m]
        good=t.hit.eq(1)
        p=(t[m]/g.transform('sum'))[good]
        first=(t[m]==g.transform('max'))[good]
        scores[m]=first.to_numpy().astype(float)
        internal.append(dict(split=split,level=level,model=m,users=len(p),correct=first.sum(),
                             accuracy=first.mean(),nll=-np.log(p.clip(lower=1e-30)).mean()))
    for m in names:
        e=scores['R']-scores[m]
        internal[-len(names)+names.index(m)].update(gains_R=(e>0).sum(),losses_R=(e<0).sum())

def analyze(s,a):
    h=a[:,:,:20].astype(int)
    parent=h[:,0]!=0
    names=['R','off'] if s=='train' else ['A','F','R','off']
    for k in range(4):
        c=h[:,k]
        hit=c==a[:,k,20,None]
        for mode,ok in [('prefix',parent),('layer',c!=0)]:
            chunks=[]
            for d in range(20):
                idx=np.flatnonzero(ok[:,d])
                same=(c[idx]==c[idx,d,None]) & ok[idx]
                keep=~same[:,:d].any(1)
                i=idx[keep]
                chunks.append(pd.DataFrame(dict(u=i,frequency=same[keep].sum(1),distance=d,
                    hit=hit[i,d].astype(int),**{m:a[i,k,21+20*j+d].astype(float)
                                              for j,m in enumerate(names+['shift'])})))
            v=pd.concat(chunks,ignore_index=True)
            v['f']=np.minimum(v.frequency,5)-1
            v['d']=np.digitize(v.distance,[1,2,3,5,10])
            assert v.hit.sum()==(hit&ok).any(1).sum()
            if mode=='prefix' and k<2:within(s,k+1,v,names)
            if k>=2:assert (v.R==v.off).all()
            base=dict(split=s,mode=mode,level=k+1)
            for key,part,axis in [('frequency',v,'f'),('distance',v,'d'),('frequency_at_d0',v[v.distance==0],'f'),
                                  ('distance_at_f1',v[v.frequency==1],'d'),('all',v,None)]:
                for j,g in (part.groupby(axis) if axis else [(0,v)]):
                    row=dict(**base,measure=key,bin=j,label=(freq if axis=='f' else dist)[j] if axis else 'all',
                             candidates=len(g),hits=g.hit.sum(),observed=g.hit.mean(),shift=g['shift'].mean())
                    for m in names:
                        row[m]=g[m].mean()
                        e=g[m]-g.hit
                        row[m+'_bias_pp']=e.mean()*100
                        row[m+'_brier']=(e**2).mean()
                        if s!='train':
                            residual=(e-e.mean()).groupby(g.u).sum()
                            half=196*np.linalg.norm(residual.to_numpy())/len(g)*np.sqrt(len(a)/(len(a)-1))
                            row[m+'_low']=e.mean()*100-half
                            row[m+'_high']=e.mean()*100+half
                    rows.append(row)
            for (f,d),g in v.groupby(['frequency','distance']):
                exact.append(dict(**base,frequency=f,distance=d,candidates=len(g),hits=g.hit.sum(),
                                  observed=g.hit.mean(),**g[names+['shift']].mean().to_dict()))
        parent=parent&hit

def save(records,file,keys):
    old=pd.read_csv(BASE/'af'/file)
    new=pd.DataFrame(records)
    ref=old[old.split.isin(new.split)].set_index(keys).sort_index()
    df=new.set_index(keys).sort_index()
    assert df.index.equals(ref.index)
    for col in ref:
        if col=='label':continue
        np.testing.assert_allclose(df[col].fillna(ref[col]),ref[col],atol=1e-5,equal_nan=True)
        df[col]=df[col].fillna(ref[col])
    df.reset_index().to_csv(OUT/file,index=False)

if __name__=='__main__':
    torch.set_num_threads(2)
    models={}
    for m,name in [('A',RUNS['A']),('F',RUNS['F']),('R','f_residual')]:
        cfg,best,_=read_run(name)
        models[m]=get_model(cfg,device)
        print(m,best,flush=True)
    rows,exact,internal=[],[],[]
    for s in ['test','valid','train']:
        analyze(s,collect(s,cfg,models))
        idx=['split','mode','level']
        save(rows,'bias.csv',idx+['measure','bin'])
        save(exact,'exact.csv',idx+['frequency','distance'])
        pd.DataFrame(internal).to_csv(OUT/'within.csv',index=False)
        print(s,'verified',flush=True)
