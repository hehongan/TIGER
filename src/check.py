"""Compare reruns with the two-window reference, leaving the paper archive intact."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

parser = argparse.ArgumentParser()
parser.add_argument('output', type=Path)
parser.add_argument('--five-seeds', action='store_true')
args = parser.parse_args()
reference = Path(__file__).resolve().parents[1] / 'results' / 'window20'
output = args.output
if args.five_seeds:
    reference, output = reference / 'five_seeds', output / 'five_seeds'
    names = ['main_seeds', 'main_summary', 'paired_t', 'auc_seeds', 'auc_summary']
else:
    names = ['table1_main', 'table2_data', 'table3_ablation', 'table4_selection',
             'paired_ndcg', 'validation_grid']
for name in names:
    observed = pd.read_csv(output / f'{name}.csv', keep_default_na=False)
    expected = pd.read_csv(reference / f'{name}.csv', keep_default_na=False)
    pd.testing.assert_frame_equal(observed, expected, rtol=0, atol=1e-12)
    print(f'PASS {name}: {len(expected)} rows')

if not args.five_seeds:
    with np.load(output / 'test_ranks.npz') as observed, np.load(reference / 'test_ranks.npz') as expected:
        if set(observed.files) != set(expected.files):
            raise ValueError('Missing or unexpected ranking methods')
        for key in expected.files:
            np.testing.assert_array_equal(observed[key], expected[key], err_msg=key)
        print(f'PASS test_ranks: {len(expected.files)} arrays')
