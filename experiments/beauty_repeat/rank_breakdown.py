"""Post hoc descriptive groups for the two original aligned checkpoints only."""
import argparse
import numpy as np
import pandas as pd
import torch
from diagnose import (HERE, MODEL, GenRecDataset, GenRecDataLoader, TIGER,
                      catalog_ranks, per_user, read_run)


def groups(df, codes, counts, max_len):
    ids = np.zeros((len(df), max_len), dtype=np.int64)
    for i, hist in enumerate(df.history):
        ids[i, -len(hist):] = hist[-max_len:]
    target = df.target.to_numpy()
    match = (codes[ids - 1] == codes[target - 1, None]) & (ids[..., None] > 0)
    l1 = match[:, :, 0].any(1)
    l2 = match[:, :, 1].any(1)
    prefix = match[:, :, :2].all(2).any(1)
    freq = counts[target]
    return {'L2_type': {'same_prefix': prefix, 'cross_only': l2 & ~prefix,
                        'unseen_L2_seen_L1': ~l2 & l1, 'unseen_L2_new_L1': ~l2 & ~l1},
            'train_target_count': {'0-5': freq <= 5, '6-20': (freq > 5) & (freq <= 20),
                                   '21+': freq > 20}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    root = MODEL.parent / 'data/Beauty'
    codes = np.load(root / 'Beauty_t5_rqvae_aligned.npy')
    train = pd.read_parquet(root / 'train.parquet')
    counts = np.bincount(np.concatenate([np.concatenate([h[1:] for h in train.history]),
                                         train.target.to_numpy()]), minlength=len(codes)+1)
    rows = []
    for split in ['valid', 'test']:
        path = root / f'{split}.parquet'
        data = pd.read_parquet(path)
        scores = {}
        for name in ['baseline', 'repeat']:
            cfg, _, expected = read_run('aligned_' + name)
            model = TIGER(cfg)
            model.load_state_dict(torch.load(MODEL / cfg['save_path'], map_location='cpu'))
            model.to(args.device).eval()
            ds = GenRecDataset(path, MODEL / cfg['code_path'], 'evaluation', cfg['max_len'])
            loader = GenRecDataLoader(ds, batch_size=cfg['infer_size'], shuffle=False, num_workers=2)
            ranks = torch.cat(list(catalog_ranks(model, loader, cfg['beam_size'], args.device))).numpy()
            scores[name] = per_user(ranks)
            for key, value in scores[name].items():
                np.testing.assert_allclose(value.mean(), expected[split][key], atol=1e-8, rtol=0)
        for dimension, masks in groups(data, codes, counts, cfg['max_len']).items():
            assert (sum(masks.values()) == 1).all()
            for name, m in masks.items():
                base, repeat = (scores[k]['Recall@10'][m] for k in ['baseline', 'repeat'])
                gain = repeat - base
                half = 1.96 * gain.std(ddof=1) / np.sqrt(m.sum())
                rows.append(dict(split=split, dimension=dimension, group=name, users=m.sum(),
                                 base_hits=int(base.sum()), repeat_hits=int(repeat.sum()),
                                 net_hits=int(gain.sum()), delta_R10_pp=100*gain.mean(),
                                 low95_pp=100*(gain.mean()-half), high95_pp=100*(gain.mean()+half)))
        print(split, pd.DataFrame(rows).tail(7).to_string(index=False), flush=True)
    pd.DataFrame(rows).to_csv(HERE / 'aligned/rank_breakdown.csv', index=False, float_format='%.10g')


if __name__ == '__main__':
    main()
