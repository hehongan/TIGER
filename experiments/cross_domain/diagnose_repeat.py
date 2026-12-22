"""Check cross-domain prefix concentration and isolate Sports R1 at inference."""
from compare import ROOT, OUT, load, DOMAINS, inputs, get_model, per_user, paired
from catalog import catalog_search
import numpy as np
import pandas as pd
import torch


def prefix_stats():
    rows=[]
    for domain in DOMAINS:
        path=ROOT/'data'/domain
        codes=np.load(path/f'{domain}_t5_rqvae_aligned.npy')
        df=pd.read_parquet(path/'test.parquet')
        h=np.stack([np.pad(v[-20:],(max(0,20-len(v)),0)) for v in df.history])
        for k in (1,2,3):
            _,idx,cnt=np.unique(codes[:,:k],axis=0,return_inverse=True,return_counts=True)
            tokens=np.r_[-1,idx]
            y=tokens[df.target.to_numpy()]
            x=np.sort(tokens[h],axis=1)
            # Exact expectation when targets are uniformly permuted across users.
            pop=np.bincount(y,minlength=len(cnt))/len(y)
            distinct=np.where(np.diff(x,axis=1,prepend=-1)!=0,x,-1)
            chance=np.r_[pop,0][distinct].sum(1).mean()
            rate=(x==y[:,None]).any(1).mean()
            rows.append(dict(domain=domain,depth=k,prefixes=len(cnt),largest=cnt.max(),
                             items_per_prefix=cnt.mean(),top_share=pop.max(),rate=rate,
                             chance=chance,lift=rate/chance,excess=rate-chance))
    pd.DataFrame(rows).to_csv(OUT/'prefix_stats.csv',index=False)


@torch.inference_mode()
def sports():
    cfg,_=load('Sports','A')
    tables,batches=inputs(cfg,'test','cuda',80)
    segments,stats,metrics=[],[],{}
    for name in ['off','R1','A']:
        cfg,scores=load('Sports','A' if name=='A' else 'R1')
        net=get_model(cfg,'cuda')
        if name=='off':
            net.residual=None
        rows=[]
        for x,mask,y in batches:
            hist=x.reshape(len(x),-1,4)
            same=(hist==y[:,None,:]).cumprod(2).bool().any(1)
            seen=torch.zeros(len(x),cfg['vocab_size'],device='cuda',dtype=torch.bool)
            seen.scatter_(1,hist[:,:,0],True)
            seen[:,0]=False
            first=net(input_ids=x,attention_mask=mask,decoder_input_ids=torch.zeros_like(y[:,:1]),
                      use_cache=False).logits[:,0].softmax(-1)
            pred=catalog_search(net,x,mask,tables,30)
            match=(pred==y[:,None,:]).cumprod(2).bool()
            rank=torch.where(match[:,:,3].any(1),match[:,:,3].int().argmax(1)+1,0)
            rows.append(torch.stack([rank,same.sum(1),(first*seen).sum(-1),first.argmax(1)==y[:,0],
                         seen.gather(1,pred[:,:10,0]).float().mean(1),
                         *match[:,:10].any(1).unbind(1)],1).cpu().numpy())
        del net
        r,depth,mass,top,share,h1,h2,h3,h4=np.concatenate(rows).T
        metrics[name]=per_user(r.astype(int))
        if name!='off':
            for k,v in metrics[name].items():
                assert abs(v.mean()-scores[k])<1e-8
        stats.append(dict(model=name,predicted=mass.mean(),observed=(depth>0).mean(),
                    brier=np.square(mass-(depth>0)).mean(),first_acc=top.mean(),top10_repeat=share.mean(),
                    **{k:v.mean() for k,v in metrics[name].items()}))
        print(stats[-1],flush=True)
        for group,ix in [('all',depth>=0),('new',depth==0),('repeat',depth>0),
                         ('L1_only',depth==1),('L2_plus',depth>=2)]:
            segments.append(dict(model=name,group=group,n=ix.sum(),
                **{f'hit{k}':int(h[ix].sum()) for k,h in enumerate([h1,h2,h3,h4],1)}))
        pd.DataFrame(segments).to_csv(OUT/'sports_segments.csv',index=False)
        pd.DataFrame(stats).to_csv(OUT/'sports_mass.csv',index=False)
        pd.DataFrame(paired('test',metrics)).to_csv(OUT/'sports_pairs.csv',index=False)


if __name__=='__main__':
    prefix_stats()
    sports()
