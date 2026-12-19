"""Check the original SID row order without changing any mappings or models."""
import argparse
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

from motivation import DATA, HERE

ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "rqvae"))
from models.rqvae import RQVAE


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=ROOT / (
        "rqvae/ckpt/Beauty_item_sinkhorn4/Nov-27-2026_07-14-50/best_collision_model.pth"))
    args = parser.parse_args()
    embeddings = pd.read_parquet(DATA / "item_emb.parquet")
    codes = np.load(DATA / "Beauty_t5_rqvae.npy")
    order = embeddings.ItemID.to_numpy() - 1
    assert np.array_equal(np.sort(order), np.arange(len(codes)))
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    cfg = checkpoint["args"]
    model = RQVAE(num_emb_list=cfg.num_emb_list, e_dim=cfg.e_dim, layers=cfg.layers,
                  sk_epsilons=cfg.sk_epsilons)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    xs = torch.from_numpy(np.stack(embeddings.embedding)).float()
    pred = model.get_indices(xs, use_sk=False).numpy()
    # Sinkhorn resolves collisions at level four, so audit the first three.
    print(f"Embedding rows out of ItemID order: {np.count_nonzero(order != np.arange(len(order)))}")
    for name, reference in (("row", codes), ("ItemID", codes[order])):
        matches = (pred[:, :3] == reference[:, :3]).all(1).sum()
        print(f"Three-token matches by {name}: {matches}/{len(codes)}")


if __name__ == "__main__":
    main()
