"""Teacher-forced candidate calibration, aligned Beauty; no optimizer or weight writes."""
import torch
import numpy as np
import pandas as pd
from compare_five import RUNS, get_model, read_run, MODEL, GenRecDataset, GenRecDataLoader
from frequency_distance import OUT as BASE, freq, dist
OUT=BASE/'af'
OUT.mkdir(exist_ok=True)
device='cuda' if torch.cuda.is_available() else 'cpu'

@torch.inference_mode()
def predict(split, cfg, models):
    data=GenRecDataset(MODEL/cfg['dataset_path']/f'{split}.parquet',MODEL/cfg['code_path'],
                       'train' if split=='train' else 'evaluation',20)
    chunks=[]
    for b in GenRecDataLoader(data,batch_size=80,shuffle=False,num_workers=0):
        x,mask,y=[b[key].to(device) for key in ('history','attention_mask','target')]
        h=x.view(-1,20,4).transpose(1,2).flip(2)
        parts=[h,y[:,:,None]]
        for net in models.values():
            out=net(input_ids=x,attention_mask=mask,decoder_input_ids=net._shift_right(y),use_cache=False)
            parts.append(out.logits.softmax(-1).gather(2,h))
        chunks.append(torch.cat(parts,2).cpu().numpy())
    return np.concatenate(chunks)

def calculate(split,arr):
    h=arr[:,:,:20].astype(int)
    parent=h[:,0]!=0
    for k in range(4):
        c=h[:,k]
        hit=c==arr[:,k,20,None]
        for mode,ok in [('layer',c!=0),('prefix',parent)]:
            chunks=[]
            for d in range(20):
                idx=np.flatnonzero(ok[:,d])
                same=(c[idx]==c[idx,d,None]) & ok[idx]
                keep=~same[:,:d].any(1)
                i=idx[keep]
                chunks.append(pd.DataFrame(dict(u=i,frequency=same[keep].sum(1),distance=d,
                    hit=hit[i,d].astype(int),A=arr[i,k,21+d].astype(float),F=arr[i,k,41+d].astype(float))))
            v=pd.concat(chunks,ignore_index=True)
            v['f']=np.minimum(v.frequency,5)-1
            v['d']=np.digitize(v.distance,[1,2,3,5,10])
            assert v.hit.sum()==(hit&ok).any(1).sum()
            for key,part,axis in [('frequency',v,'f'),('distance',v,'d'),('frequency_at_d0',v[v.distance==0],'f'),
                                  ('distance_at_f1',v[v.frequency==1],'d'),('all',v,None)]:
                for j,g in (part.groupby(axis) if axis else [(0,v)]):
                    row=dict(split=split,mode=mode,level=k+1,measure=key,bin=j,
                             label=(freq if axis=='f' else dist)[j] if axis else 'all',
                             candidates=len(g),hits=g.hit.sum(),observed=g.hit.mean())
                    for m in 'AF':
                        row[m]=g[m].mean()
                        e=g[m]-g.hit
                        bias=e.mean()*100
                        row[m+'_bias_pp']=bias
                        if split!='train':
                            residual=(e-e.mean()).groupby(g.u).sum()
                            half=1.96*100*np.linalg.norm(residual.to_numpy())/len(g)*np.sqrt(len(arr)/(len(arr)-1))
                            row[m+'_low']=bias-half
                            row[m+'_high']=bias+half
                    yield row
            for (f,d),g in v.groupby(['frequency','distance']):
                exact.append(dict(split=split,mode=mode,level=k+1,frequency=f,distance=d,candidates=len(g),
                    hits=g.hit.sum(),observed=g.hit.mean(),A=g.A.mean(),F=g.F.mean()))
        parent=parent&hit

if __name__=='__main__':
    torch.set_num_threads(3)
    models={}
    for m in 'AF':
        cfg,best,_=read_run(RUNS[m])
        print(m,best,flush=True)
        models[m]=get_model(cfg,device)
    rows,exact=[],[]
    ref=pd.read_csv(BASE/'exact.csv')
    gates=pd.read_csv(BASE.parent/'five/gate_stats.csv')
    for s in ['test','valid','train']:
        arr=predict(s,cfg,models)
        rows.extend(calculate(s,arr))
        a=pd.DataFrame(exact)
        cols=['split','mode','level','frequency','distance','candidates','hits']
        assert a.merge(ref[ref.split.isin(a.split)],on=cols,how='outer',indicator=True)._merge.eq('both').all()
        for r in rows:
            if r['measure']=='all' and r['split']==s and s!='train':
                for m in 'AF':
                    z=gates[(gates.model==m)&(gates.split==s)&(gates.level==r['level'])&
                            (gates.group==('seen' if r['mode']=='layer' else 'same_prefix'))]
                    assert abs(r[m]*r['candidates']/len(arr)-z.predicted.iloc[0])<1e-6
        pd.DataFrame(rows).to_csv(OUT/'bias.csv',index=False)
        a.to_csv(OUT/'exact.csv',index=False)
        print(s,len(arr),'verified',flush=True)
