"""Replay the six Beauty models with common batch size and paired user diagnostics."""
from argparse import ArgumentParser
from itertools import combinations

import numpy as np
import pandas as pd
import torch

from compare_five import (HERE, MODEL, evaluate, get_model, inputs, paired, parse_log,
                          per_user, read_run, slices)

RUNS = dict(A='aligned_baseline', F='cdf_F', R='f_residual', R2='R2', N12='N12', N2='N2')
OUT = HERE / 'six'


def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / (name + '.csv'), index=False, float_format='%.12g')


def read_logs():
    configs, metrics, curves = {}, [], []
    for name, run in RUNS.items():
        cfg, best, scores = read_run(run)
        configs[name] = cfg
        series = parse_log(MODEL / cfg['log_path'])
        assert best == max(series['NDCG@10'], key=lambda x: x[1])[0]
        validation = {key: dict(seq) for key, seq in series.items() if key != 'loss'}
        for epoch, loss in series['loss']:
            curves.append(dict(model=name, epoch=epoch, loss=loss, selected=epoch == best,
                               **{k: d.get(epoch) for k, d in validation.items()}))
        for split in ('valid', 'test'):
            metrics.append(dict(model=name, split=split, best_epoch=best,
                                stop_epoch=series['loss'][-1][0], original_batch=cfg['infer_size'],
                                **scores[split]))
        assert cfg['beam_size'] == 30 and cfg['catalog_beam']
        assert bool(cfg.get('prefix_only')) == (name != 'A')
        assert bool(cfg.get('token_residual')) == (name in ('R', 'R2', 'N12', 'N2'))
        assert bool(cfg.get('residual_l2_only')) == (name in ('R2', 'N2'))
        assert bool(cfg.get('normalize_residual')) == (name in ('N12', 'N2'))
    skip = {'log_path', 'save_path', 'infer_size', 'repeat_levels', 'split_levels', 'prefix_only',
            'token_residual', 'normalize_residual', 'residual_l2_only'}
    common = [{k: v for k, v in cfg.items() if k not in skip} for cfg in configs.values()]
    assert all(c == common[0] for c in common)
    write('metrics', metrics)
    write('curves', curves)
    return configs, pd.DataFrame(metrics).set_index(['split', 'model'])


def segments(batches):
    groups = slices(batches)
    h = torch.cat([x for x, _, _ in batches]).view(-1, 20, 4).cpu().numpy()
    y = torch.cat([y for _, _, y in batches]).cpu().numpy()
    same = h[:, :, 0] != 0
    for k in range(2):
        tokens = np.where(same, h[:, :, k], 0)
        seen = np.sort(tokens, axis=1)
        count = (np.diff(seen, axis=1) > 0).sum(1) + (seen[:, 0] > 0)
        repeated = (tokens == y[:, k, None]).any(1)
        groups[f'L{k+1}_choice'] = {
            'empty': count == 0, 'single': count == 1,
            'multi_repeat': (count >= 2) & repeated, 'multi_new': (count >= 2) & ~repeated}
        groups[f'L{k+1}_choice'] = {a: b for a, b in groups[f'L{k+1}_choice'].items() if b.any()}
        same &= h[:, :, k] == y[:, k, None]
    return groups


def factorial(pairs, protocol):
    """Recover zero-sum contrasts on the same users from paired mean differences.

    For sum(c)=0, Var(sum(c_i X_i)) = -sum_{i<j} c_i c_j Var(X_i-X_j).
    The identity also holds for squared normal CI half-widths at a common level.
    """
    columns = ['R', 'R2', 'N12', 'N2']
    contrasts = {'normalize': [-.5, -.5, .5, .5], 'remove_L1': [-.5, .5, -.5, .5],
                 'interaction': [1., -1., -1., 1.]}
    rows = []
    for (split, metric), g in pd.DataFrame(pairs).groupby(['split', 'metric']):
        d = g.set_index(['reference', 'model'])
        for contrast, coeffs in contrasts.items():
            coeff = dict(zip(columns, coeffs))
            delta = sum(coeff[m]*d.at[('R', m), 'delta'] for m in columns[1:])
            half2 = -sum(coeff[i]*coeff[j]*((d.at[(i, j), 'high95']-d.at[(i, j), 'low95'])/2)**2
                         for i, j in combinations(columns, 2))
            assert half2 >= -1e-15
            half = np.sqrt(max(half2, 0.))
            rows.append(dict(protocol=protocol, split=split, metric=metric, contrast=contrast,
                             delta=delta, low95=delta-half, high95=delta+half))
    return rows


def run():
    parser = ArgumentParser()
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--logs-only', action='store_true')
    parser.add_argument('--valid-only', action='store_true', help='Reuse completed test replay and rerun validation')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    configs, expected = read_logs()
    if args.logs_only:
        return
    scores, pairs, filtered_pairs, groups = [], [], [], []
    if args.valid_only:
        def test_rows(name):
            return pd.read_csv(OUT/f'{name}.csv').query("split == 'test'").to_dict('records')
        scores, pairs = test_rows('replay'), test_rows('paired')
        filtered_pairs, groups = test_rows('filtered_paired'), test_rows('groups')
        assert len(scores) == len(RUNS) and len(pairs) == len(filtered_pairs) == 60
        for row in scores:
            for k in ('Recall@5', 'NDCG@5', 'Recall@10', 'NDCG@10'):
                assert abs(expected.at[('test', row['model']), k] - row[k]) < 1e-8
    for split in (['valid'] if args.valid_only else ['test', 'valid']):
        tables, batches = inputs(configs['A'], split, args.device, 80)
        partitions = segments(batches)
        results, clean_results = {}, {}
        for name, cfg in configs.items():
            net = get_model(cfg, args.device)
            ranks, clean, copies = evaluate(net, batches, tables, cfg['beam_size'])
            del net
            user = results[name] = per_user(ranks)
            clean_scores = clean_results[name] = per_user(clean)
            mean = {k: v.mean() for k, v in user.items()}
            difference = max(abs(expected.at[(split, name), k] - v) for k, v in mean.items())
            assert difference < 1e-8, (name, split, difference)
            row = dict(split=split, model=name, batch=80, users=len(ranks),
                       hits1=int((ranks == 1).sum()), hits5=int(user['Recall@5'].sum()),
                       hits10=int(user['Recall@10'].sum()), **mean,
                       max_abs_log_difference=difference, seen_at1=copies[:, 0].mean(),
                       seen_share10=copies[:, :10].mean(), users_with_seen10=copies[:, :10].any(1).sum(),
                       **{'filtered_' + k: v.mean() for k, v in clean_scores.items()})
            print(split, name, row['hits1'], row['hits5'], row['hits10'], difference, flush=True)
            scores.append(row)
            for dimension, masks in partitions.items():
                assert (sum(masks.values()) == 1).all()
                for group, mask in masks.items():
                    groups.append(dict(split=split, model=name, dimension=dimension, group=group,
                                       users=mask.sum(), hits1=(ranks[mask] == 1).sum(),
                                       hits10=int(user['Recall@10'][mask].sum()),
                                       **{k: v[mask].mean() for k, v in user.items()}))
        write('replay', scores)
        write('groups', groups)
        pairs.extend(paired(split, results))
        filtered_pairs.extend(paired(split, clean_results))
        write('paired', pairs)
        write('filtered_paired', filtered_pairs)
        write('factorial', factorial(pairs, 'raw') + factorial(filtered_pairs, 'filtered'))


if __name__ == '__main__':
    run()
