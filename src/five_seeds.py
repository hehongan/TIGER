"""Re-evaluate frozen Beam-30 pools, candidate AUC and six paired comparisons."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ttest_rel

from evaluate import OTHER_DECAY, main_ranks
from inputs import DOMAINS, WINDOW
from rerank import Pool, metrics

SEEDS = range(2023, 2028)
# PAS and PAIR fusion weights from the original seed-2025 validation sweep.
BASELINES = {'Beauty': (2, 2), 'Sports': (16, 4), 'Toys': (4, 4)}


def auc_by_gap(pool):
    """Macro AUC, keeping all ties (including users with no evidence at this gap)."""
    valid = np.isfinite(pool.filtered)
    positive = valid & (pool.beams == pool.targets[:, None])
    users, target = np.nonzero(positive)
    negatives = valid[users] & ~positive[users]
    n = negatives.sum(axis=1)
    if not len(users) or np.any(n == 0):
        raise ValueError('AUC requires a target and at least one other eligible candidate')
    # Only restrict query users after collecting votes from all other users.
    width = pool.beams.shape[1]
    index = np.full(len(valid), -1, dtype=np.int32)
    index[users] = np.arange(len(users))
    rows = index[pool.slots // width]
    keep = rows >= 0
    slots = rows[keep] * width + pool.slots[keep] % width
    for side, distances, count in [('a', pool.current, WINDOW), ('b', pool.training, WINDOW - 1)]:
        gaps = distances[keep]
        if np.any((gaps < 0) | (gaps >= count)):
            raise ValueError(f'Out-of-window evidence on side {side}')
        for gap in range(count):
            votes = np.bincount(slots[gaps == gap], minlength=negatives.size).reshape(negatives.shape)
            truth = votes[np.arange(len(users)), target, None]
            wins = ((truth > votes) & negatives).sum(axis=1)
            ties = ((truth == votes) & negatives).sum(axis=1)
            yield dict(side=side, gap=gap, total_users=len(valid), included_users=len(users),
                       auc=((wins + .5 * ties) / n).mean(), tie_rate=(ties / n).mean())


def paired_tests(scores):
    tests = []
    for domain in DOMAINS:
        for metric in ('R10', 'N10'):
            x = scores[scores.dataset == domain].pivot(index='seed', columns='method', values=metric)
            if list(x.index) != list(SEEDS) or x.isna().any().any():
                raise ValueError(f'Incomplete paired results for {domain}')
            model = x.pop('BiDecayRec')
            name = x.mean().idxmax()
            baseline = x[name]
            t, p = ttest_rel(model, baseline, alternative='two-sided')
            tests.append(dict(dataset=domain, metric=metric, baseline=name,
                              baseline_mean=baseline.mean(), BiDecayRec_mean=model.mean(),
                              gain_pct=100 * (model.mean() / baseline.mean() - 1),
                              vs_filtered_pct=100 * (model.mean() / x['Filtered TIGER'].mean() - 1),
                              wins=(model > baseline).sum(), t=t, p=p))
    # Holm step-down over all three datasets and both metrics, then restore row order.
    frame = pd.DataFrame(tests)
    ordered = frame.p.sort_values()
    frame['holm_p'] = (ordered * np.arange(len(ordered), 0, -1)).cummax().clip(upper=1)
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    parser.add_argument('library', type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    scores, aucs = [], []
    for domain in DOMAINS:
        for seed in SEEDS:
            pool = Pool(domain, 'test', args.library, seed=seed)
            ranks = main_ranks(pool, OTHER_DECAY[domain], *BASELINES[domain])
            for method, values in ranks.items():
                scores.append(dict(dataset=domain, seed=seed, method=method, **metrics(values)))
            aucs.extend(dict(dataset=domain, seed=seed, **row) for row in auc_by_gap(pool))
            print(domain, seed, 'window votes', len(pool.slots), 'AUC users', aucs[-1]['included_users'])
    scores, aucs = pd.DataFrame(scores), pd.DataFrame(aucs)
    summary = scores.groupby(['dataset', 'method'], sort=False).agg(
        R10_mean=('R10', 'mean'), R10_sd=('R10', 'std'), N10_mean=('N10', 'mean'), N10_sd=('N10', 'std'))
    curves = aucs.groupby(['dataset', 'side', 'gap']).agg(
        auc=('auc', 'mean'), auc_sd=('auc', 'std'), tie_rate=('tie_rate', 'mean'))
    tests = paired_tests(scores)
    scores.to_csv(args.output / 'main_seeds.csv', index=False)
    summary.to_csv(args.output / 'main_summary.csv')
    tests.to_csv(args.output / 'paired_t.csv', index=False)
    aucs.to_csv(args.output / 'auc_seeds.csv', index=False)
    curves.to_csv(args.output / 'auc_summary.csv')
    print(summary.round(6).to_string())
    print(tests.to_string(index=False))


if __name__ == '__main__':
    main()
