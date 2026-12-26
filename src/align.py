"""Encode metadata rows, resolve L4 collisions and scatter to TIGER row ItemID-1."""
from collections import defaultdict
from pathlib import Path
import argparse
import sys

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1] / 'work'
sys.path.insert(0, str(Path(__file__).resolve().parent/'rqvae'))
from models.rqvae import RQVAE
from dataset import item2code


def groups(rows):
    buckets = defaultdict(list)
    for i, sid in enumerate(rows):
        buckets[tuple(sid)].append(i)
    return [g for g in buckets.values() if len(g) > 1]


@torch.no_grad()
def encode(checkpoint, embeddings):
    ckpt = torch.load(checkpoint, map_location='cpu')
    cfg = ckpt['args']
    assert cfg.num_emb_list == [256]*4 and cfg.sk_epsilons == [0,0,0,0.003]
    model = RQVAE(in_dim=embeddings.shape[1], num_emb_list=cfg.num_emb_list,
                  e_dim=cfg.e_dim, layers=cfg.layers, sk_epsilons=cfg.sk_epsilons,
                  sk_iters=cfg.sk_iters, beta=cfg.beta)
    model.load_state_dict(ckpt['state_dict'])
    model.cuda().eval()
    x = torch.as_tensor(embeddings, dtype=torch.float32, device='cuda')
    codes = torch.cat([model.get_indices(b) for b in x.split(64)]).cpu().numpy()
    prefix = codes[:, :3].copy()
    print('Selected RQ-VAE epoch', ckpt['epoch']+1, 'raw unique SIDs', len(np.unique(codes,axis=0)))
    for step in range(20):
        collisions = groups(codes)
        if not collisions:
            break
        print('Sinkhorn pass', step+1, 'collision groups', len(collisions))
        for group in collisions:
            # Reassignment must never modify the three semantic parent tokens.
            codes[group, 3] = model.get_indices(x[group], use_sk=True)[:, 3].cpu().numpy()
    # Identical metadata can give identical vectors even after Sinkhorn. Keep
    # the first assignment and select the nearest unused L4 code for each tie.
    occupied = defaultdict(set)
    for a,b,c,d in codes:
        occupied[a,b,c].add(d)
    repaired = 0
    for group in groups(codes):
        for i in group[1:]:
            used = occupied[tuple(prefix[i])]
            if len(used) == 256:
                raise RuntimeError('No free L4 token under this prefix')
            z = model.encoder(x[i:i+1])[0]
            for level, token in enumerate(prefix[i]):
                z = z - model.rq.vq_layers[level].embedding.weight[token]
            distances = (model.rq.vq_layers[3].embedding.weight-z).square().sum(-1)
            distances[list(used)] = torch.inf
            chosen = distances.argmin().item()
            codes[i, 3] = chosen
            used.add(chosen)
            repaired += 1
    print('L4 ties requiring nearest unused code:', repaired)
    assert np.array_equal(codes[:, :3], prefix) and not groups(codes)
    assert codes.shape == (len(x), 4) and codes.min() >= 0 and codes.max() < 256
    return codes


def align(folder, checkpoint, path):
    frame = pd.read_parquet(folder/'item_emb.parquet')
    mapping = np.load(folder/'item_mapping.npy', allow_pickle=True).item()
    ids = frame.ItemID.to_numpy()
    assert np.array_equal(np.sort(ids), np.arange(1, len(mapping)+1))
    assert np.array_equal(ids, [mapping[a] for a in frame.asin])
    raw = encode(checkpoint, np.stack(frame.embedding))
    aligned = np.empty_like(raw)
    aligned[ids-1] = raw
    np.save(path, aligned)
    forward, reverse = item2code(path)
    assert len(forward) == len(reverse) == len(mapping)
    for asin, sid in zip(frame.asin, raw):
        i = mapping[asin]
        tokens = tuple(sid + np.arange(4)*256 + 1)
        assert reverse[tokens] == i and tuple(forward[i]) == tokens
    sequences = None
    for split in ('train','valid','test'):
        df = pd.read_parquet(folder/f'{split}.parquet')
        assert df.user.tolist() == list(range(1, len(df)+1))
        if sequences is not None:
            assert len(df) == len(sequences)
            assert all(np.array_equal(h, s) for h,s in zip(df.history, sequences))
        sequences = [np.append(h, t) for h,t in zip(df.history,df.target)]
        seen = set(np.concatenate(sequences))
        assert seen <= forward.keys()
        print(split, 'users',len(df),'history and target IDs mapped:',len(seen))
    assert seen == set(forward)
    print('Verified ASIN -> ItemID -> SID -> ItemID for all',len(frame),'items. Total reviews:',sum(map(len,sequences)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=['Beauty','Sports','Toys'])
    parser.add_argument('checkpoint', type=Path)
    args = parser.parse_args()
    folder = ROOT/'data'/args.dataset
    align(folder,args.checkpoint,folder/f'{args.dataset}_t5_rqvae_aligned.npy')
