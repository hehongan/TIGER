"""Re-evaluate the five aligned Beauty checkpoints. No optimization or weight writes."""
import argparse
from itertools import combinations
import numpy as np
import pandas as pd
import torch

from diagnose import HERE, MODEL, TIGER, GenRecDataset, GenRecDataLoader, read_run, per_user
from catalog import catalog_search, catalog_tables
from plot_training_logs import parse_log

RUNS = dict(A='aligned_baseline', B='aligned_repeat', C='cdf_C', D='cdf_D', F='cdf_F')
OUT = HERE / 'five'


def write(name, rows):
    pd.DataFrame(rows).to_csv(OUT / f'{name}.csv', index=False, float_format='%.12g')


def logs():
    runs, results, curves = {}, [], []
    for label, name in RUNS.items():
        cfg, best, expected = read_run(name)
        runs[label] = cfg
        series = parse_log(MODEL / cfg['log_path'])
        assert best == max(series['NDCG@10'], key=lambda p: p[1])[0]
        vals = {k: dict(v) for k, v in series.items() if k != 'loss'}
        for epoch, loss in series['loss']:
            curves.append(dict(model=label, epoch=epoch, loss=loss, selected=epoch == best,
                               **{k: v.get(epoch) for k, v in vals.items()}))
        for split in ('valid', 'test'):
            results.append(dict(model=label, split=split, best_epoch=best,
                                stop_epoch=epoch, original_batch=cfg['infer_size'], **expected[split]))
    variable = {'infer_size', 'log_path', 'save_path', 'repeat_levels', 'prefix_only', 'split_levels', 'token_residual'}
    for cfg in runs.values():
        for k in set(runs['A']) | set(cfg):
            if k not in variable:
                assert cfg[k] == runs['A'][k], k
    write('metrics', results)
    write('curves', curves)
    return runs, pd.DataFrame(results).set_index(['split', 'model'])


def get_model(cfg, device):
    model = TIGER(cfg)
    model.load_state_dict(torch.load(MODEL / cfg['save_path'], map_location='cpu'))
    return model.to(device).eval().model


def inputs(cfg, split, device, batch_size):
    dataset = GenRecDataset(MODEL / cfg['dataset_path'] / f'{split}.parquet',
                            MODEL / cfg['code_path'], 'evaluation', cfg['max_len'])
    assert len(dataset.code_to_item) == len(dataset.item_to_code)
    tables = catalog_tables(dataset.item_to_code, cfg['vocab_size'], device)
    loader = GenRecDataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    batches = [tuple(batch[key].to(device) for key in ('history', 'attention_mask', 'target'))
               for batch in loader]
    return tables, batches


def slices(batches):
    hist = torch.cat([x for x, _, _ in batches]).view(-1, 20, 4)
    target = torch.cat([y for _, _, y in batches])
    match = (hist == target[:, None]).cpu().numpy()
    prefix = np.logical_and.accumulate(match, axis=2).any(axis=1)
    assert not prefix[:, -1].any()
    seen = match.any(axis=1)
    return {'longest_prefix': {str(i): prefix.sum(1) == i for i in range(4)},
            'L2': {'same_prefix': prefix[:, 1], 'cross_only': seen[:, 1] & ~prefix[:, 1],
                   'new': ~seen[:, 1]},
            'L3': {'same_prefix': prefix[:, 2], 'cross_only': seen[:, 2] & ~prefix[:, 2],
                   'new': ~seen[:, 2]}}


@torch.inference_mode()
def evaluate(net, batches, tables, beam):
    hits, copies = [], []
    for x, mask, y in batches:
        pred = catalog_search(net, x, mask, tables, beam)
        hits.append((pred == y[:, None]).all(-1))
        copies.append((pred[:, :, None, :] == x.view(len(x), 1, -1, 4)).all(-1).any(-1))
    hits = torch.cat(hits).cpu().numpy()
    copies = torch.cat(copies).cpu().numpy()
    assert not (hits & copies).any() and not (hits.sum(1) > 1).any()
    ranks = np.where(hits.any(1), hits.argmax(1) + 1, 0)
    # Diagnostic only: remove exact past items *after* decoding, preserving the order.
    assert (~copies).sum(1).min() >= 10
    filtered = (hits * (~copies).cumsum(1)).sum(1)
    return ranks, filtered, copies


def paired(split, results):
    rows = []
    for left, right in combinations(results, 2):
        for key, a in results[left].items():
            b = results[right][key]
            diff = b - a
            half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
            rows.append(dict(split=split, model=right, reference=left, metric=key,
                             delta=diff.mean(), rel_pct=100 * diff.mean() / a.mean(),
                             low95=diff.mean()-half, high95=diff.mean()+half,
                             improved=(diff > 0).sum(), worsened=(diff < 0).sum()))
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=80)
    parser.add_argument('--logs-only', action='store_true')
    global RUNS, OUT
    parser.add_argument('--residual', action='store_true', help='Compare A, F and F_residual separately')
    args = parser.parse_args()
    if args.residual:
        RUNS = dict(A=RUNS['A'], F=RUNS['F'], R='f_residual')
        OUT = HERE / 'residual'
    OUT.mkdir(exist_ok=True)
    runs, expected = logs()
    if args.logs_only:
        return
    scores, comparisons, filtered_pairs, groups = [], [], [], []
    for split in ['valid', 'test']:
        tables, batches = inputs(runs['A'], split, args.device, args.batch_size)
        segment = slices(batches)
        results, filtered_results = {}, {}
        for label, cfg in runs.items():
            net = get_model(cfg, args.device)
            ranks, filtered, copies = evaluate(net, batches, tables, cfg['beam_size'])
            user = results[label] = per_user(ranks)
            clean = filtered_results[label] = per_user(filtered)
            mean = {k: v.mean() for k, v in user.items()}
            differences = [abs(expected.at[(split, label), k] - v) for k, v in mean.items()]
            row = dict(split=split, model=label, batch=args.batch_size, users=len(ranks),
                       hits1=int((ranks == 1).sum()), hits5=int(user['Recall@5'].sum()),
                       hits10=int(user['Recall@10'].sum()), **mean,
                       max_abs_log_difference=max(differences), seen_at1=copies[:, 0].mean(),
                       seen_share10=copies[:, :10].mean(), users_with_seen10=copies[:, :10].any(1).sum(),
                       **{'filtered_' + k: v.mean() for k, v in clean.items()})
            print(row, flush=True)
            scores.append(row)
            for dimension, masks in segment.items():
                assert (sum(masks.values()) == 1).all()
                for group, mask in masks.items():
                    groups.append(dict(split=split, model=label, dimension=dimension, group=group,
                                       users=mask.sum(), hits1=(ranks[mask] == 1).sum(),
                                       hits10=int(user['Recall@10'][mask].sum()),
                                       **{k: v[mask].mean() for k, v in user.items()}))
        comparisons.extend(paired(split, results))
        filtered_pairs.extend(paired(split, filtered_results))
        write('replay', scores)
        write('paired', comparisons)
        write('filtered_paired', filtered_pairs)
        write('groups', groups)


if __name__ == '__main__':
    main()
