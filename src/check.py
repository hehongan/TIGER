"""Compare computed metrics and individual ranks with the archived run."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

reference = Path(__file__).resolve().parents[1] / 'results'
output = Path(sys.argv[1])
for name in ['table1_main', 'table2_data', 'table3_ablation', 'table4_selection',
             'paired_ndcg', 'validation_grid']:
    observed = pd.read_csv(output / f'{name}.csv', keep_default_na=False)
    expected = pd.read_csv(reference / f'{name}.csv', keep_default_na=False)
    pd.testing.assert_frame_equal(observed, expected, rtol=0, atol=1e-12)
    print(f'PASS {name}: {len(expected)} rows')

with np.load(output / 'test_ranks.npz') as observed, np.load(reference / 'test_ranks.npz') as expected:
    if set(observed.files) != set(expected.files):
        raise ValueError('Missing or unexpected ranking methods')
    for key in expected.files:
        np.testing.assert_array_equal(observed[key], expected[key], err_msg=key)
    print(f'PASS test_ranks: {len(expected.files)} arrays')
