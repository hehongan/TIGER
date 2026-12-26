"""Prepare Amazon 2014 splits and aligned item embeddings."""
import argparse
import ast
import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / 'work'
CATEGORIES = dict(Beauty='Beauty', Sports='Sports_and_Outdoors', Toys='Toys_and_Games')
# User, item and interaction counts in the complete 2014 5-core review archives.
EXPECTED = {'Beauty': (22363, 12101, 198502), 'Sports': (35598, 18357, 296337), 'Toys': (19412, 11924, 167597)}
FIELDS = ('title', 'price', 'salesRank', 'brand', 'categories')


def interactions(raw, out, expected=None):
    users, items, histories = {}, {}, {}
    with gzip.open(raw, 'rt') as rows:
        for line in rows:
            r = json.loads(line)
            u = users.setdefault(r['reviewerID'], len(users)+1)
            i = items.setdefault(r['asin'], len(items)+1)
            histories.setdefault(u, []).append((r['unixReviewTime'], i))
    seq = {u: [i for _, i in sorted(events, key=lambda pair: pair[0])]
           for u, events in histories.items()}
    counts = np.bincount([i for ids in seq.values() for i in ids])
    if expected is not None and (len(users), len(items), counts.sum()) != expected:
        raise ValueError(f'Unexpected 5-core dataset dimensions for {raw}')
    assert min(map(len, seq.values())) >= 5 and counts[1:].min() >= 5
    print(f'{len(users)} users, {len(items)} items, {counts.sum()} reviews')
    np.save(out/'item_mapping.npy', items)
    sequences = [sorted(events, key=lambda pair: pair[0])[:-2] for events in histories.values()]
    np.savez_compressed(out/'train.npz', offsets=np.cumsum([0]+list(map(len,sequences)), dtype=np.int32),
                        items=np.array([item for seq in sequences for _,item in seq],dtype=np.int32),
                        timestamps=np.array([time for seq in sequences for time,_ in seq],dtype=np.int64))
    for split, end in [('train', -3), ('valid', -2), ('test', -1)]:
        df = pd.DataFrame([(u, ids[:end], ids[end]) for u, ids in seq.items()],
                          columns=['user', 'history', 'target'])
        df.to_parquet(out/f'{split}.parquet', index=False)
    return items


def metadata(raw, items):
    texts = {}
    with gzip.open(raw, 'rt') as rows:
        for line in rows:
            # Original Stanford metadata is a sequence of Python dictionary literals.
            if line.startswith("{'asin': '") and line.split("'", 4)[3] not in items:
                continue
            r = ast.literal_eval(line)
            if r['asin'] in items:
                texts[r['asin']] = "\n ".join(f"'{k}':{r.get(k) or None}" for k in FIELDS)
    missing = items.keys()-texts.keys()
    if missing:
        raise ValueError(f'{len(missing)} ASINs missing from metadata: {sorted(missing)[:5]}')
    return texts


def encode(items, texts, out):
    from sentence_transformers import SentenceTransformer
    import torch
    from safetensors import safe_open
    local = Path.home()/'.cache/torch/sentence_transformers/sentence-transformers_sentence-t5-base'
    if not (local/'modules.json').exists():
        from huggingface_hub import snapshot_download
        local = Path(snapshot_download('sentence-transformers/sentence-t5-base',
                                       ignore_patterns=['onnx/*','openvino/*','*.ot']))
    encoder = SentenceTransformer(str(local), device='cuda')
    if local.exists():
        # This T5 checkpoint stores tied weights under encoder.embed_tokens only.
        with safe_open(local/'model.safetensors', framework='pt') as weights:
            assert torch.equal(encoder[0].auto_model.shared.weight.cpu(), weights.get_tensor('encoder.embed_tokens.weight'))
    asins = list(texts)
    vectors = encoder.encode(list(texts.values()), batch_size=32, show_progress_bar=False)
    assert vectors.shape == (len(items), 768) and np.isfinite(vectors).all()
    frame = pd.DataFrame(dict(asin=asins, ItemID=[items[a] for a in asins], embedding=list(vectors)))
    frame.to_parquet(out/'item_emb.parquet', index=False)
    print('Encoded', len(frame), 'vectors. Rows differing from ItemID order:',
          (frame.ItemID.to_numpy()!=np.arange(1,len(items)+1)).sum())


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', choices=CATEGORIES)
    args = parser.parse_args()
    category = CATEGORIES[args.dataset]
    data = ROOT/'data'
    out = data/args.dataset
    out.mkdir(exist_ok=True)
    items = interactions(data/f'reviews_{category}_5.json.gz', out, EXPECTED[args.dataset])
    texts = metadata(data/f'meta_{category}.json.gz', items)
    print('Matched metadata for all', len(texts), 'items')
    encode(items, texts, out)
