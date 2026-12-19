"""Exact leave-one-user-out mismatch controls on the Beauty test split."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data/Beauty"


def pair_counts(keys, history, target):
    """Self hits and off-diagonal row/column sums, indexed by user.

    keys[0] is unused. Each (history user, key) pair only counts once.
    No user-by-user matrix and no Monte Carlo approximation are needed.
    """
    n = len(target)
    t = keys[target]
    h = keys[history]
    valid = history != 0
    own = ((h == t[:, None]) & valid).any(1).astype(np.int64)
    stride = int(keys.max()) + 1
    packed = np.unique((h + stride * np.arange(n)[:, None])[valid])
    owner, key = np.divmod(packed, stride)
    by_target = np.bincount(key, minlength=stride)[t] - own
    by_history = np.zeros(n, dtype=np.int64)
    np.add.at(by_history, owner, np.bincount(t, minlength=stride)[key])
    by_history -= own
    assert by_target.sum() == by_history.sum()
    return np.stack([own, by_target, by_history])


def summarize(counts):
    """Jackknife uncertainty for self-minus-mismatched probability, in pp."""
    own, rows, cols = counts
    n = len(own)
    total = rows.sum()
    expected = total / (n - 1)
    delta = (own.sum() - expected) / n
    # Delete both a user's target and their history in each replicate.
    loo = (own.sum() - own - (total - rows - cols) / (n - 2)) / (n - 1)
    se = np.sqrt(n - 1) * loo.std()
    return dict(users=n, self_hits=own.sum(), other_pairs=total, expected_hits=expected,
                self_rate=own.mean(), other_rate=expected / n,
                lift=own.sum() / expected if expected else np.nan,
                delta_pp=100 * delta, low95_pp=100 * (delta - 1.96 * se),
                high95_pp=100 * (delta + 1.96 * se))


def overlap(codes, history, target):
    if len(np.unique(codes, axis=0)) != len(codes):
        raise ValueError("Complete SIDs must be unique")
    results = []
    for k in range(4):
        single = pair_counts(np.r_[0, codes[:, k]], history, target)
        _, prefix_id = np.unique(codes[:, :k + 1], axis=0, return_inverse=True)
        prefix = pair_counts(np.r_[0, prefix_id], history, target)
        if k == 1:
            off_last = (codes[history[:, -1] - 1, 0] != codes[target - 1, 0])
            print("prefix-2 repeats after another root:", int(off_last @ prefix[0]), "/", prefix[0].sum())
        for mode, counts in (("level", single), ("prefix", prefix),
                             ("cross_only", single - prefix)):
            if mode == "cross_only" and k == 0:
                continue
            assert np.all(counts >= 0)
            results.append(dict(match=mode, level=k + 1, **summarize(counts)))
    return pd.DataFrame(results)


def residual_kmeans(embeddings):
    """A supplementary local tokenizer, fitted to item metadata alone."""
    from sklearn.cluster import KMeans
    residual = np.stack(embeddings).astype(np.float32)
    codes = []
    for k in range(4):
        km = KMeans(n_clusters=256, random_state=2025 + k, n_init=1, max_iter=100)
        labels = km.fit_predict(residual)
        if k == 3:
            # Resolve collisions by choosing the nearest unused last code
            # within the same three-token prefix, in ascending item ID order.
            used = set()
            for i, parent in enumerate(zip(*codes)):
                if (*parent, labels[i]) in used:
                    dist = ((km.cluster_centers_ - residual[i]) ** 2).sum(1)
                    labels[i] = next(j for j in dist.argsort() if (*parent, j) not in used)
                used.add((*parent, labels[i]))
        codes.append(labels)
        residual -= km.cluster_centers_[labels]
    return np.stack(codes, axis=1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sensitivity", action="store_true",
                        help="Also analyze ItemID-aligned RQ-VAE and a local four-stage RQ-KMeans")
    args = parser.parse_args()
    data = pd.read_parquet(DATA / "test.parquet")
    codes = np.load(DATA / "Beauty_t5_rqvae.npy")
    assert data.user.is_unique
    target = data.target.to_numpy()
    history = np.zeros((len(data), 20), dtype=np.int64)
    for i, h in enumerate(data.history):
        assert len(h) and 1 <= min(h) <= max(h) <= len(codes)
        history[i, -len(h):] = h[-20:]
    assert 1 <= target.min() <= target.max() <= len(codes)
    print("users, catalog, interactions, repeated items:", len(data), len(codes),
          len(data) + data.history.map(len).sum(), (history == target[:, None]).any(1).sum())
    variants = {"baseline": codes}
    if args.sensitivity:
        items = pd.read_parquet(DATA / "item_emb.parquet")
        ids = items.ItemID.to_numpy()
        assert np.array_equal(np.sort(ids), np.arange(1, len(codes) + 1))
        print("out-of-order ItemIDs:", (ids != np.arange(1, len(codes) + 1)).sum())
        order = np.argsort(ids)
        variants["aligned"] = codes[order]
        variants["rqkmeans"] = residual_kmeans(items.embedding.iloc[order])
    for name, variant in variants.items():
        print(name, "unique codes per level:", [len(np.unique(c)) for c in variant.T])
        result = overlap(variant, history, target)
        print(result.to_string(index=False, float_format=lambda x: f"{x:.5f}"))
        result.to_csv(HERE / f"overlap_{name}.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
