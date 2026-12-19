"""Collect held-out token probabilities and a same-weight, residual-off control."""
from pathlib import Path
import argparse
import numpy as np
import torch
from compare_five import HERE, MODEL, GenRecDataset, GenRecDataLoader, get_model, read_run
from repetition import prefix_presence, history_presence

RUNS=dict(A='aligned_baseline', F='cdf_F', R='f_residual', R2='R2', N12='N12', N2='N2')
OUT=HERE/'six'

@torch.inference_mode()
def collect(split, cache, cfg, models, device, batch):
    ds=GenRecDataset(MODEL/cfg['dataset_path']/f'{split}.parquet', MODEL/cfg['code_path'],
                     'train' if split=='train' else 'evaluation',cfg['max_len'])
    assert len(ds)==(131410 if split=='train' else 22363)
    keys=['history','target'] + list(models) + [m+'_off' for m in models if m not in ('A','F')]
    arrays={k:[] for k in keys}
    checks={m:torch.zeros(2,device=device) for m in ('N12','N2')}
    for step,b in enumerate(GenRecDataLoader(ds,batch_size=batch,shuffle=False,num_workers=0),1):
        x,mask,y=[b[key].to(device) for key in ('history','attention_mask','target')]
        h=x.view(-1,20,4).transpose(1,2).flip(2)
        path=models['A']._shift_right(y)
        present=torch.stack([prefix_presence(x,path,k,cfg['vocab_size']) for k in [1,2]],1)
        seen=history_presence(x,cfg['vocab_size'],mask)
        arrays['history'].append(h.short())
        arrays['target'].append(y.short())
        for m,net in models.items():
            out=net(input_ids=x,attention_mask=mask,decoder_input_ids=path,use_cache=False)
            p=out.logits.softmax(-1)
            arrays[m].append(p.gather(2,h))
            if m in ('A','F'):
                continue
            # Reuse the very same hidden state. Keep the shared prefix gates.
            hidden=out.decoder_hidden_states[-1]
            z=net.lm_head(hidden*(net.model_dim**-.5 if net.config.tie_word_embeddings else 1.))
            module=net.residual
            try:
                net.residual=None
                without=net.correct(z,hidden,seen,0,x,path).softmax(-1)
            finally:
                net.residual=module
            arrays[m+'_off'].append(without[:,:2].gather(2,h[:,:2]))
            if m in checks:
                diff=p[:,:2]-without[:,:2]
                worst=torch.stack([(diff*present).sum(-1).abs().max(),diff.masked_fill(present,0.).abs().max()])
                checks[m]=torch.maximum(checks[m],worst)
        if step % 100 == 0:
            for k in keys:
                arrays[k][-100:]=[torch.cat(arrays[k][-100:]).cpu()]
    for k in keys:
        np.save(cache/f'{split}_{k}.npy',np.concatenate([a.cpu().numpy() for a in arrays[k]]))
    for m,err in checks.items():
        assert err.max()<5e-6
        print(split,m,'max absolute errors (repeated mass, outside probability)',err.tolist(),flush=True)
        np.savetxt(cache/f'{split}_{m}_check.txt',err.cpu().numpy())
    print(split,len(ds),'complete',flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('cache',type=Path)
    parser.add_argument('--splits',nargs='+',choices=['test','valid','train'],default=['test','valid','train'])
    parser.add_argument('--batch',type=int,default=80)
    parser.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    args=parser.parse_args()
    args.cache.mkdir(mode=0o700,parents=True,exist_ok=True)
    torch.set_num_threads(2)
    models={}
    for m,run in RUNS.items():
        cfg,best,_=read_run(run)
        models[m]=get_model(cfg,args.device)
        print(m,best,flush=True)
    for split in args.splits:
        collect(split,args.cache,cfg,models,args.device,args.batch)
