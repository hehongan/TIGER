"""Validation-only diagnostics for aligned Beauty. No training or checkpoint writes."""
import argparse
import numpy as np
import pandas as pd
import torch

from diagnose import (HERE, MODEL, GenRecDataset, GenRecDataLoader, TIGER,
                      catalog_ranks, catalog_tables, history_presence, per_user, read_run)


@torch.no_grad()
def ablations(net, loader, device, beam, expected):
    """Hold the repeat backbone fixed and remove individual output shifts."""
    t5 = net.model
    weight, bias = t5.repeat_weight.clone(), t5.repeat_bias.clone()
    rows = []
    for name, off in [('full', []), ('off_all', [0, 1, 2, 3]),
                      ('off_L1', [0]), ('off_L2', [1]), ('off_L3', [2]), ('off_L4', [3])]:
        t5.repeat_weight.copy_(weight)
        t5.repeat_bias.copy_(bias)
        if off:
            t5.repeat_weight[off] = 0
            t5.repeat_bias[off] = 0
        ranks = torch.cat(list(catalog_ranks(net, loader, beam, device))).numpy()
        scores = per_user(ranks)
        if name == 'full':
            for k, v in scores.items():
                np.testing.assert_allclose(v.mean(), expected[k], atol=1e-8, rtol=0)
            reference = scores
        for metric, values in scores.items():
            diff = values - reference[metric]
            half = 1.96 * diff.std(ddof=1) / np.sqrt(len(values))
            rows.append(dict(setting=name, metric=metric, value=values.mean(),
                             delta_vs_full=diff.mean(), low95=diff.mean()-half, high95=diff.mean()+half,
                             better=(diff > 0).sum(), worse=(diff < 0).sum()))
        print(name, {k: round(v.mean(), 7) for k, v in scores.items()}, flush=True)
    t5.repeat_weight.copy_(weight)
    t5.repeat_bias.copy_(bias)
    return pd.DataFrame(rows)


@torch.no_grad()
def decompose(net, loader, device, name):
    """Compare within-prefix and exclusively cross-prefix token mass under true prefixes."""
    t5 = net.model
    vocab = t5.config.vocab_size
    tables = catalog_tables(loader.dataset.item_to_code, vocab, device)
    batches = []
    for batch in loader:
        x, mask, y = [batch[k].to(device) for k in ('history', 'attention_mask', 'target')]
        seen = history_presence(x, vocab, mask)
        hist = x.reshape(len(x), -1, 4)
        # At k, match only preceding levels, never the current or future label.
        match = (hist == y[:, None]).long().cumprod(-1).bool()
        parent = torch.cat([hist[:, :, :1].ne(0), match[:, :, :-1]], -1)
        same = history_presence(x, vocab, parent.flatten(1))
        node = y.new_zeros(len(y))
        allowed = []
        for k, table in enumerate(tables):
            allowed.append(table[node] >= 0)
            node = table[node, y[:, k]].long()
        legal = torch.stack(allowed, dim=1)
        out = t5(input_ids=x, attention_mask=mask, labels=y, output_hidden_states=True)
        variants = {name: out.logits}
        if name == 'repeat':
            h = out.decoder_hidden_states[-1]
            scale = t5.model_dim ** -0.5 if t5.config.tie_word_embeddings else 1.
            variants['off_all'] = t5.lm_head(h * scale)
        for variant, logits in variants.items():
            p = logits.softmax(-1)
            for kind, candidates in [('seen', seen), ('same_prefix', same),
                                     ('cross_only', seen & ~same)]:
                measured = candidates.gather(-1, y[..., None]).squeeze(-1)
                predicted = (p * candidates).sum(-1)
                mixed = (legal & candidates).any(-1) & (legal & ~candidates).any(-1)
                sums = torch.stack([measured.sum(0), predicted.double().sum(0), mixed.sum(0)])
                batches.append((variant, kind, len(x), sums.cpu().numpy()))
    rows = []
    for variant, kind in sorted({(r[0], r[1]) for r in batches}):
        parts = [(n, a) for v, g, n, a in batches if (v, g) == (variant, kind)]
        avg = sum(a for _, a in parts) / sum(n for n, _ in parts)
        for level, (actual, prob, mixed) in enumerate(avg.T, 1):
            rows.append(dict(model=variant, group=kind, level=level, observed=actual, predicted=prob,
                             bias_pp=100*(prob-actual), mixed_legal_share=mixed))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    output = HERE / 'aligned'
    output.mkdir(exist_ok=True)
    parts = []
    for name in ['baseline', 'repeat']:
        config, _, expected = read_run('aligned_' + name)
        net = TIGER(config)
        net.load_state_dict(torch.load(MODEL / config['save_path'], map_location='cpu'))
        net.to(args.device).eval()
        ds = GenRecDataset(MODEL / config['dataset_path'] / 'valid.parquet',
                           MODEL / config['code_path'], 'evaluation', config['max_len'])
        loader = GenRecDataLoader(ds, batch_size=config['infer_size'], shuffle=False, num_workers=0)
        parts.append(decompose(net, loader, args.device, name))
    summary = pd.concat(parts, ignore_index=True)
    summary.to_csv(output / 'valid_prefix_mass.csv', index=False, float_format='%.10g')
    print(summary.to_string(index=False), flush=True)
    table = ablations(net, loader, args.device, config['beam_size'], expected['valid'])
    table.to_csv(output / 'valid_gate_ablation.csv', index=False, float_format='%.10g')


if __name__ == '__main__':
    main()
