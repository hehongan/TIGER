"""Summarize 11 Beauty logs and optionally replay selected checkpoints for paired tests."""
import argparse
import torch
import pandas as pd
from compare_five import HERE, read_run, inputs, evaluate, get_model, paired, per_user
from six_ranking import RUNS
from six_ablate import ablated

OUT = HERE/'eleven'
MODELS = {**RUNS, **{k:k for k in ('R2-FR','R2-P','R123','R1','R3')}}


def replay(runs):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    counts, pairs = [], []
    for split in ('test','valid'):
        tables, batches = inputs(runs['R1'][0], split, device, 80)
        repeat = torch.cat([(x[:,::4] == y[:,:1]).any(1) for x,_,y in batches]).cpu().numpy()
        results = {}
        for key in ('R2','R2-FR','R1_off','R1'):
            cfg, _, metrics = runs[key.split('_')[0]]
            net = get_model(cfg,device)
            with ablated(net, 'off' if key.endswith('_off') else 'on'):
                ranks, _, _ = evaluate(net,batches,tables,30)
            del net
            results[key] = per_user(ranks)
            if key != 'R1_off':
                assert all(abs(v.mean()-metrics[split][k])<1e-8 for k,v in results[key].items())
            for segment,mask in [('all',repeat|~repeat),('repeat',repeat),('new',~repeat)]:
                r=ranks[mask]
                counts.append(dict(split=split,model=key,segment=segment,n=len(r),
                              top1=(r==1).sum(),top5=((r>0)&(r<=5)).sum(),top10=((r>0)&(r<=10)).sum(),
                              **{k:v[mask].mean() for k,v in results[key].items()}))
            print(split,key,counts[-3]['top10'],flush=True)
        pairs.extend(paired(split,results))
        pd.DataFrame(counts).to_csv(OUT/'segments.csv',index=False)
        pd.DataFrame(pairs).to_csv(OUT/'paired.csv',index=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--replay',action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    runs = {key:read_run(name) for key,name in MODELS.items()}
    rows = [dict(model=m,first=cfg['first_validation_epoch'],best=epoch,
                 valid_N10=s['valid']['NDCG@10'],**s['test']) for m,(cfg,epoch,s) in runs.items()]
    pd.DataFrame(rows).to_csv(OUT/'metrics.csv',index=False)
    if args.replay:
        replay(runs)
