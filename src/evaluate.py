"""Select on validation before evaluating any test ranking."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from inputs import DOMAINS, read
from rerank import Pool, gains, metrics

FUSIONS = (0, .5, 1, 2, 4, 8, 16, 32)
DECAYS = (.25, .4, .5, .6, .7, .75, .8, .85, .9, .95, 1.)
CURRENT, FUSION = .5, 8


def validate(domain, pool):
    trials = []

    def sweep(method, bonus, decay=None):
        for fusion in FUSIONS:
            ranks = pool.evaluate(pool.filtered + fusion * bonus)
            trials.append(dict(dataset=domain, method=method, training_decay=decay,
                               fusion=fusion, **metrics(ranks)))

    sweep('PAS window', pool.pas())
    sweep('PAIR reranker', pool.pair())
    sweep('Plain directed counts', pool.bonus(1., 1.), 1.)
    sweep('Training-side exponential', pool.bonus(1., .5), .5)
    for decay in DECAYS:
        sweep('BiDecayRec', pool.bonus(CURRENT, decay), decay)
    frame = pd.DataFrame(trials)
    dual = frame[frame.method == 'BiDecayRec']
    fixed = dual[dual.fusion == FUSION]
    best = fixed.loc[fixed.N10.idxmax()]
    joint = dual.loc[dual.N10.idxmax()]
    controls = frame[frame.method != 'BiDecayRec']
    chosen = controls.loc[controls.groupby('method', sort=False).N10.idxmax()].copy()
    single = dual[dual.training_decay == 1.]
    current = single.loc[single.N10.idxmax()].copy()
    current['method'] = 'Current-side only'
    chosen = pd.concat([chosen, pd.DataFrame([current, best])], ignore_index=True)
    print(f'{domain}: fixed fusion {FUSION}, best decay {best.training_decay}, N10 {best.N10:.8f}. '
          f'Joint optimum: decay {joint.training_decay}, fusion {joint.fusion:g}.')
    return frame, chosen


def test(domain, pool, chosen):
    params = chosen.set_index('method')
    decay = params.at['BiDecayRec', 'training_decay']
    single_fusion = params.at['Current-side only', 'fusion']
    main, ablations = [], []
    per_user = {}

    def record(name, scores):
        ranks = pool.evaluate(scores)
        per_user[name] = ranks
        main.append(dict(dataset=domain, method=name, **metrics(ranks)))

    record('TIGER', pool.original)
    record('Filtered TIGER', pool.filtered)
    for name, bonus in [('PAS window', pool.pas()), ('PAIR reranker', pool.pair())]:
        record(name, pool.filtered + params.at[name, 'fusion'] * bonus)
    for name, current, training in [('None', 1., 1.), ('Current', CURRENT, 1.),
                                    ('Training', 1., decay), ('Both', CURRENT, decay)]:
        bonus = pool.bonus(current, training)
        ranks = pool.evaluate(pool.filtered + FUSION * bonus)
        ablations.append(dict(dataset=domain, method=name, current_decay=current,
                              training_decay=training, fusion=FUSION, N10=gains(ranks).mean()))
        if name == 'Both':
            per_user['BiDecayRec'] = ranks
            main.append(dict(dataset=domain, method='BiDecayRec', **metrics(ranks)))
        else:
            per_user[name] = ranks
        if name == 'Current':
            per_user['Current-side only'] = pool.evaluate(pool.filtered + single_fusion * bonus)
    final = gains(per_user['BiDecayRec'])
    single = gains(per_user['Current-side only'])
    differences = final - single
    delta = differences.mean()
    margin = 1.96 * differences.std(ddof=1) / np.sqrt(len(differences))
    paired = dict(dataset=domain, single_fusion=single_fusion, current_N10=single.mean(),
                  dual_N10=final.mean(), delta=delta, lo95=delta-margin, hi95=delta+margin,
                  gain_over_filtered_pct=100 * (final.mean()/gains(per_user['Filtered TIGER']).mean() - 1))
    with read(domain, 'train') as data:
        gaps = np.delete(np.diff(data['timestamps']), pool.offsets[1:-1] - 1)
    if gaps.min() < 0:
        raise ValueError('Training timestamps out of order')
    with read(domain, 'valid') as data:
        catalog = np.unique(np.concatenate([pool.items, data['targets'], pool.targets]))
    users = len(pool.targets)
    stats = dict(dataset=domain, users=users, items=len(catalog), train=len(pool.items),
                 total=len(pool.items) + 2*users, adjacent_pairs=len(gaps),
                 tied_pairs=(gaps == 0).sum(), tied_pct=100*(gaps == 0).mean())
    return main, ablations, paired, stats, per_user


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('split', choices=['valid', 'test'])
    parser.add_argument('output', type=Path)
    parser.add_argument('library', type=Path)
    args = parser.parse_args()
    output = args.output

    def save(name, frame):
        frame.to_csv(output / f'{name}.csv', index=False)
        if name != 'validation_grid':
            print(name, frame.round(8).to_string(index=False), sep='\n')

    if args.split == 'valid':
        grids, selected = [], []
        for domain in DOMAINS:
            grid, winners = validate(domain, Pool(domain, 'valid', args.library))
            grids.append(grid)
            selected.append(winners)
        save('validation_grid', pd.concat(grids))
        save('table4_selection', pd.concat(selected))
        return

    settings = pd.read_csv(output / 'table4_selection.csv')
    results, components, comparisons, statistics, raw = [], [], [], [], {}
    for domain in DOMAINS:
        pool = Pool(domain, 'test', args.library)
        rows, ablation, pair, stats, ranks = test(domain, pool, settings[settings.dataset == domain])
        results.extend(rows)
        components.extend(ablation)
        comparisons.append(pair)
        statistics.append(stats)
        for method, values in ranks.items():
            raw[domain + '_' + method.replace(' ', '_')] = values
    save('table1_main', pd.DataFrame(results))
    save('table2_data', pd.DataFrame(statistics))
    save('table3_ablation', pd.DataFrame(components))
    save('paired_ndcg', pd.DataFrame(comparisons))
    np.savez_compressed(output / 'test_ranks.npz', **raw)


if __name__ == '__main__':
    main()
