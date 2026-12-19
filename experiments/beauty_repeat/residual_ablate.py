"""Decode the selected R with its per-token shift retained, pooled, or disabled."""
import argparse
import torch
import pandas as pd
import numpy as np
from compare_five import HERE, read_run, get_model, inputs, evaluate, per_user, paired
from repetition import prefix_presence

OUT=HERE/'residual'

@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--levels',action='store_true',help='Isolate individual heads')
    by_level=parser.parse_args().levels
    stem='levels' if by_level else 'ablation'
    device='cuda' if torch.cuda.is_available() else 'cpu'
    cfg,_,expected=read_run('f_residual')
    net=get_model(cfg,device)
    original=net.correct
    saved=[]
    def capture(module,args,result):
        saved.append(result)
    def pooled(logits,hidden,seen,start=0,history=None,path=None):
        # Catalog search calls this on a single depth. Preserve the full softmax
        # mass on repeated tokens, restoring their within-set order before R.
        saved.clear()
        result=original(logits,hidden,seen,start,history,path)
        if start>=2:return result
        assert len(saved)==1 and hidden.size(1)==1
        mask=prefix_presence(history,path,start+1,logits.size(-1))
        z=result[:,0]
        base=z-saved[0]
        def norm(v):
            return v.masked_fill(~mask,-torch.inf).logsumexp(-1,keepdim=True).masked_fill(~mask.any(-1,keepdim=True),0.)
        shared=norm(z)-norm(base)
        restored=torch.where(mask,base+shared,z)
        if not checked[start]:
            torch.testing.assert_close(restored.logsumexp(-1),z.logsumexp(-1),atol=5e-6,rtol=1e-6)
            checked[start]=True
        return restored[:,None]
    rows,comparisons=[],[]
    for split in ['test','valid']:
        checked=[False]*2
        tables,batches=inputs(cfg,split,device,80)
        results={}
        for key in (['L1_only','L2_only','R'] if by_level else ['off','pooled','R']):
            res=net.residual
            if key=='pooled':
                handle=res.register_forward_hook(capture)
                net.correct=pooled
            if key.endswith('_only'):
                idx=1 if key=='L1_only' else 0
                disable=res.heads[idx].register_forward_hook(lambda m,a,z: torch.zeros_like(z))
            if key=='off':net.residual=None
            ranks,clean,copies=evaluate(net,batches,tables,30)
            if key.endswith('_only'):disable.remove()
            net.residual=res
            if key=='pooled':
                handle.remove()
                del net.correct
            results[key]=per_user(ranks)
            metrics={k:v.mean() for k,v in results[key].items()}
            if key=='R':
                for k,v in metrics.items():assert abs(expected[split][k]-v)<1e-8
            row=dict(split=split,setting=key,hits10=((ranks<=10) & (ranks>0)).sum(),**metrics)
            print(row,flush=True)
            rows.append(row)
        comparisons.extend(paired(split,results))
        pd.DataFrame(rows).to_csv(OUT/f'{stem}.csv',index=False)
        pd.DataFrame(comparisons).to_csv(OUT/f'{stem}_paired.csv',index=False)
if __name__=='__main__':main()
