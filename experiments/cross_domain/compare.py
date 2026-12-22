"""Compare final A/R1 checkpoints with and without post-decoding history filtering."""
import ast
from pathlib import Path
import sys
import pandas as pd
import torch
import numpy as np
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0,str(HERE.parent/'beauty_repeat'))
from compare_five import inputs, get_model, evaluate, paired, per_user

OUT=HERE/'results'
OUT.mkdir(exist_ok=True)
KEYS=['Recall@5','Recall@10','NDCG@5','NDCG@10']
DOMAINS=['Beauty','Sports','Toys']


def load(domain, name):
    log = ('beauty_aligned_baseline' if name=='A' else 'beauty_R1') if domain=='Beauty' else domain+'_'+name
    lines=(ROOT/'model/logs'/f'{log}.log').read_text().split('Configuration: ')[-1].splitlines()
    cfg=ast.literal_eval(lines[0])
    scores={}
    for line in lines:
        if 'Epoch ' in line:
            epoch=int(line.split('Epoch ')[1].split('/')[0])
        if 'Best NDCG@10:' in line:
            best,valid=epoch,float(line.split()[-1])
        if 'Test Dataset:' in line:
            scores.update(ast.literal_eval(line.split('Test Dataset: ')[1]))
    assert len(scores)==4 and cfg['code_path']==f'../data/{domain}/{domain}_t5_rqvae_aligned.npy'
    assert cfg['catalog_beam'] and cfg['beam_size']==30 and cfg['seed']==2025
    if name=='R1':
        assert cfg['residual_levels']==[1] and cfg['residual_features']=='fr' and cfg['prefix_only']
    else:
        assert not cfg['repeat_levels']
    return cfg,dict(domain=domain,model=name,best=best,stop=epoch,valid_N10=valid,**scores)


def main():
    rows, comparisons=[],[]
    for domain in DOMAINS:
        results,cleaned={},{}
        for name in ('A','R1'):
            cfg,row=load(domain,name)
            if name=='A':
                tables,batches=inputs(cfg,'test','cuda',80)
                repeat=torch.cat([(x[:,::4]==y[:,:1]).any(1) for x,_,y in batches]).cpu().numpy()
            net=get_model(cfg,'cuda')
            ranks,clean,copies=evaluate(net,batches,tables,30)
            del net
            results[name]=per_user(ranks)
            cleaned[name]=per_user(clean)
            for key in KEYS:
                assert abs(row[key]-results[name][key].mean())<1e-8
                row['filtered_'+key]=cleaned[name][key].mean()
            hit=(ranks>0)&(ranks<=10)
            row.update(users=len(hit),hits=hit.sum(),repeat_rate=repeat.mean(),repeat_hits=hit[repeat].sum(),
                       new_hits=hit[~repeat].sum(),seen_share=copies[:,:10].mean())
            print(row,flush=True)
            rows.append(row)
        for tag,values in [('raw',results),('filtered',cleaned)]:
            comparisons.extend(dict(domain=domain,protocol=tag,**p) for p in paired('test',values))
        pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
        pd.DataFrame(comparisons).to_csv(OUT/'paired.csv',index=False)

if __name__=='__main__':
    main()
