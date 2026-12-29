"""Generate constrained TIGER candidates from the three frozen checkpoints."""
import argparse

import numpy as np
import torch
from transformers import T5Config, T5ForConditionalGeneration

from generator.catalog import catalog_search, catalog_tables
from inputs import DOMAINS, SOURCE, histories
import pandas as pd


def build_model():
    return T5ForConditionalGeneration(T5Config(
        num_layers=4, num_decoder_layers=4, d_model=128, d_ff=1024, num_heads=6,
        d_kv=64, dropout_rate=0.1, vocab_size=1025, pad_token_id=0, eos_token_id=0,
        decoder_start_token_id=0, feed_forward_proj='relu',
    ))

@torch.inference_mode()
def collect(domain, split, device, seed=None):
    if seed is not None and split != 'test':
        raise ValueError('Multi-seed evaluation uses a shared validation history and seeded test pools')
    checkpoint = 'tiger.pth' if seed is None else f'tiger_{seed}.pth'
    output = split if seed is None else f'{split}_{seed}'
    folder = SOURCE.parent / 'work' / 'data' / domain
    model = build_model()
    weights = torch.load(folder / checkpoint, map_location='cpu', weights_only=True)
    model.load_state_dict({key.removeprefix('model.'): value for key, value in weights.items()})
    model.eval().to(device)
    codes = np.load(folder / f'{domain}_t5_rqvae_aligned.npy').astype(np.int64)
    codes += 1 + 256 * np.arange(4)
    tables = catalog_tables(codes, model.config.vocab_size, device)
    factors = 1025 ** np.arange(4)
    packed = codes @ factors
    order = packed.argsort()
    if np.unique(packed).size != len(codes):
        raise ValueError('Non-unique SID')
    codebook = np.vstack([np.zeros((1, 4), dtype=np.int64), codes])
    history = histories(domain, split)[2][:, ::-1]
    beams = np.empty((len(history), 30), dtype=np.int32)
    for start in range(0, len(history), 64):
        batch = torch.as_tensor(codebook[history[start:start + 64]], device=device).flatten(1)
        paths = catalog_search(model, batch, batch.ne(0).long(), tables, 30)
        keys = paths.cpu().numpy() @ factors
        rows = order[np.searchsorted(packed[order], keys)]
        np.testing.assert_array_equal(packed[rows], keys)
        beams[start:start + len(batch)] = rows + 1
    targets = pd.read_parquet(folder / f'{split}.parquet').target.to_numpy(dtype=np.int32)
    np.savez_compressed(folder / f'{output}.npz', beams=beams, targets=targets)
    print(domain, output, device, beams.shape, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('domain', choices=DOMAINS)
    parser.add_argument('split', choices=['valid', 'test'])
    parser.add_argument('--seed', type=int, help='Generate the test pool for a seeded checkpoint')
    args = parser.parse_args()
    torch.set_num_threads(3)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        torch.cuda.set_per_process_memory_fraction(.12)
    collect(args.domain, args.split, device, args.seed)
