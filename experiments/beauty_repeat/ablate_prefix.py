"""Inference-only ablations of selected D and F checkpoints, on validation only."""
import argparse
import numpy as np
import torch
from compare_five import RUNS, OUT, get_model, inputs, evaluate, read_run, per_user, write


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    device = p.parse_args().device
    OUT.mkdir(exist_ok=True)
    rows = []
    for label in ('D', 'F'):
        cfg, _, expected = read_run(RUNS[label])
        net = get_model(cfg, device)
        tables, batches = inputs(cfg, 'valid', device, 80)
        variants = {'full': [], 'off_same_L2': [('repeat', 1)], 'off_same_L3': [('repeat', 2)],
                    'off_L4': [('repeat', 3)]}
        if label == 'D':
            variants['off_cross_L2_L3'] = [('cross', 0), ('cross', 1)]
        for setting, disabled in variants.items():
            # Each change is isolated, never saved, and restored before the next pass.
            modified = []
            for family, index in disabled:
                for suffix in ['weight', 'bias']:
                    param = getattr(net, family + '_' + suffix)[index]
                    modified.append((param, param.clone()))
                    param.zero_()
            raw, clean, copies = evaluate(net, batches, tables, cfg['beam_size'])
            for param, original in modified:
                param.copy_(original)
            metrics = per_user(raw)
            if setting == 'full':
                ref = metrics
                for key, v in ref.items():
                    np.testing.assert_allclose(v.mean(), expected['valid'][key], atol=1e-8, rtol=0)
            diff = metrics['NDCG@10'] - ref['NDCG@10']
            half = 1.96 * diff.std(ddof=1) / np.sqrt(len(diff))
            row = dict(model=label, setting=setting, seen_share10=copies[:, :10].mean(),
                       recall10=metrics['Recall@10'].mean(), ndcg10=metrics['NDCG@10'].mean(),
                       delta_ndcg10=diff.mean(), low95=diff.mean()-half, high95=diff.mean()+half,
                       filtered_ndcg10=per_user(clean)['NDCG@10'].mean())
            rows.append(row)
            print(row, flush=True)
        write('valid_ablation', rows)


if __name__ == '__main__':
    main()
