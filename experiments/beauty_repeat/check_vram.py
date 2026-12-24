"""Short GPU memory check for TIGER runs. No checkpoint writes."""
import argparse
import ast
import gc
import os
from pathlib import Path
import subprocess
import sys
import torch

MODEL = Path(__file__).resolve().parents[2] / 'model'
sys.path.insert(0, str(MODEL))
from main import TIGER, GenRecDataset, GenRecDataLoader, set_seed
from catalog import catalog_search, catalog_tables

MIB = 1024**2

def report(stage):
    torch.cuda.synchronize()
    rows = subprocess.check_output(['nvidia-smi', '--query-compute-apps=pid,used_memory',
                                    '--format=csv,noheader,nounits'], text=True)
    pid_mb = next(m for p,m in (line.split(',') for line in rows.splitlines()) if int(p)==os.getpid())
    print(stage, 'MiB peak_allocated=%d peak_reserved=%d process_now=%s device_free=%d' %
          (torch.cuda.max_memory_allocated()/MIB, torch.cuda.max_memory_reserved()/MIB,
           pid_mb.strip(), torch.cuda.mem_get_info()[0]/MIB))

def probe(name, cfg, train, valid):
    set_seed(cfg['seed'])
    net = TIGER(cfg).cuda()
    opt = torch.optim.Adam(net.parameters(), lr=cfg['lr'])
    torch.cuda.reset_peak_memory_stats()
    for batch in train:
        x,m,y = [batch[k].cuda() for k in ('history','attention_mask','target')]
        opt.zero_grad()
        loss,_ = net(x,m,y)
        loss.backward()
        opt.step()
        assert torch.isfinite(loss)
    if cfg.get('token_residual'):
        residual = net.model.residual
        assert all(torch.isfinite(p).all() for p in net.parameters())
        assert all(head[-1].weight.abs().sum() > 0 for head in residual.heads)
        if residual.position is not None:
            assert residual.position.weight.grad.norm() > 0
        if residual.attention is not None:
            assert all(torch.isfinite(p.grad).all() and p.grad.norm() > 0
                       for p in residual.attention.parameters())
    report(name+' train')
    net.eval()
    torch.cuda.reset_peak_memory_stats()
    tables = catalog_tables(valid.dataset.item_to_code, cfg['vocab_size'], 'cuda')
    for i,batch in enumerate(valid):
        x,m = batch['history'].cuda(), batch['attention_mask'].cuda()
        preds = catalog_search(net.model,x,m,tables,cfg['beam_size'])
        assert preds.shape == (80,30,4)
        if i==3:
            break
    report(name+' infer')

if __name__=='__main__':
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--token_residual', action='store_true')
    mode.add_argument('--residual_suite', action='store_true')
    mode.add_argument('--feature_suite', action='store_true')
    mode.add_argument('--l1_suite', action='store_true')
    mode.add_argument('--gate_suite', action='store_true')
    mode.add_argument('--sports_attn', action='store_true')
    mode.add_argument('--attn_domain', choices=['Sports', 'Beauty', 'Toys'])
    parser.add_argument('--attn_features', choices=['attn', 'attn_concat'], default='attn')
    args = parser.parse_args()
    domain = 'Sports' if args.sports_attn else args.attn_domain
    run = 'beauty' if domain == 'Beauty' else domain
    source = 'F' if args.token_residual or args.residual_suite or args.feature_suite or args.l1_suite or args.gate_suite else 'C'
    log = f'{run}_R1.log' if domain else f'beauty_cdf_{source}.log'
    cfg = ast.literal_eval((MODEL/'logs'/log).read_text().splitlines()[0].split('Configuration: ')[1])
    assert (cfg['batch_size'],cfg['infer_size'],cfg['beam_size'])==(256,80,30)
    def loader(split, size):
        ds=GenRecDataset(MODEL/cfg['dataset_path']/f'{split}.parquet', MODEL/cfg['code_path'],
                         'train' if split=='train' else 'evaluation', cfg['max_len'])
        return GenRecDataLoader(ds,batch_size=size,shuffle=False,num_workers=0)
    train_iter=iter(loader('train',256))
    batches=[next(train_iter) for _ in range(5)]
    valid=loader('valid',80)
    print('5 Adam steps (256), 4 catalog beam batches (80 x 30) per model')
    variants = {'C': dict(split_levels=[2]), 'D': dict(split_levels=[2,3]),
                'F': dict(split_levels=None, prefix_only=True)}
    if source == 'F':
        assert cfg['prefix_only'] and cfg['split_levels'] is None
        cfg['token_residual'] = True
        variants = {'F_residual': {}}
    if args.residual_suite:
        variants = {'R2': dict(residual_l2_only=True),
                    'N12': dict(normalize_residual=True),
                    'N2': dict(residual_l2_only=True, normalize_residual=True)}
    if args.feature_suite:
        variants = {'R2-FR': dict(residual_levels=[2], residual_features='fr'),
                    'R2-P': dict(residual_levels=[2], residual_features='p'),
                    'R123': dict(residual_levels=[1, 2, 3], residual_features='fr'),
                    'R1': dict(residual_levels=[1], residual_features='fr'),
                    'R3': dict(residual_levels=[3], residual_features='fr')}
    if args.l1_suite:
        variants = {'R1-FRP': dict(residual_levels=[1], residual_features='frp'),
                    'R1-P': dict(residual_levels=[1], residual_features='p'),
                    'R12-FR': dict(residual_levels=[1, 2], residual_features='fr')}
    if args.gate_suite:
        variants = {name: dict(residual_levels=[1], residual_features='fr', shared_gates=gates)
                    for name, gates in [('R1-noG1', 'deep'), ('Pure-R1', 'none')]}
    if domain:
        assert cfg['token_residual'] and cfg['residual_levels'] == [1]
        variants = {f'{run}_R1_{args.attn_features}': dict(residual_features=args.attn_features)}
    for name,options in variants.items():
        gc.collect()
        torch.cuda.empty_cache()
        if torch.cuda.mem_get_info()[0] < 5*1024*MIB:
            raise RuntimeError('Insufficient free memory for separate probe')
        probe(name,dict(cfg,**options),batches,valid)
