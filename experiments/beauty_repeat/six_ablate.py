"""Fixed-checkpoint ablations of residual mass and allocation in Beauty beam search."""
from contextlib import contextmanager

import torch

from compare_five import evaluate, get_model, inputs, paired, per_user, read_run
from repetition import prefix_presence
from six_ranking import OUT, RUNS, write


@contextmanager
def ablated(net, setting):
    """Leave the trained shared gates untouched, including in the off condition."""
    residual = net.residual
    if setting == 'on':
        yield
        return
    if setting == 'off':
        net.residual = None
        try:
            yield
        finally:
            net.residual = residual
        return

    assert setting == 'pooled' and not net.normalize_residual
    original = net.correct
    saved, checked = [], set()

    def capture(module, args, result):
        saved.append(result)

    def pooled(logits, hidden, seen, start=0, history=None, path=None):
        # Catalog decoding calls correct on one depth and generated path per beam.
        saved.clear()
        result = original(logits, hidden, seen, start, history, path)
        level = start + 1
        if not residual.first_level <= level <= 2:
            return result
        assert len(saved) == 1 and hidden.size(1) == 1
        present = prefix_presence(history, path, level, logits.size(-1))
        z = result[:, 0]
        base = z - saved[0]
        empty = ~present.any(-1, keepdim=True)

        def log_mass(x):
            return x.masked_fill(~present, -torch.inf).logsumexp(-1, keepdim=True).masked_fill(empty, 0.)

        # Restore pre-residual within-set ratios. For this same path preserve
        # both the repeated set's exp-logit sum and the full softmax denominator.
        shared = log_mass(z) - log_mass(base)
        restored = torch.where(present, base + shared, z)
        if level not in checked:
            torch.testing.assert_close(log_mass(restored), log_mass(z), atol=5e-6, rtol=1e-6)
            torch.testing.assert_close(restored.logsumexp(-1), z.logsumexp(-1), atol=5e-6, rtol=1e-6)
            checked.add(level)
        return restored[:, None]

    handle = residual.register_forward_hook(capture)
    net.correct = pooled
    try:
        yield
        assert checked == set(range(residual.first_level, 3))
    finally:
        handle.remove()
        del net.correct


@torch.inference_mode()
def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if device == 'cuda':
        # Bound PyTorch's allocator on a shared GPU, leaving room for its CUDA context.
        torch.cuda.set_per_process_memory_fraction(1024**3 / torch.cuda.get_device_properties(0).total_memory)
    OUT.mkdir(exist_ok=True)
    runs = {model: read_run(RUNS[model]) for model in ('R2', 'N12', 'N2', 'R')}
    scores, comparisons = [], []
    for split in ('test', 'valid'):
        tables, batches = inputs(runs['R2'][0], split, device, 80)
        for model, (cfg, _, expected) in runs.items():
            assert cfg['catalog_beam'] and cfg['beam_size'] == 30
            net = get_model(cfg, device)
            assert net.normalize_residual == model.startswith('N')
            assert net.residual.first_level == (2 if model in ('R2', 'N2') else 1)
            results = {}
            settings = ('off', 'on') if net.normalize_residual else ('off', 'pooled', 'on')
            for setting in settings:
                with ablated(net, setting):
                    ranks, _, _ = evaluate(net, batches, tables, 30)
                user = results[setting] = per_user(ranks)
                means = {k: v.mean() for k, v in user.items()}
                if setting == 'on':
                    assert max(abs(expected[split][k] - v) for k, v in means.items()) < 1e-8
                row = dict(split=split, model=model, setting=setting,
                           hits1=int((ranks == 1).sum()), hits5=int(user['Recall@5'].sum()),
                           hits10=int(user['Recall@10'].sum()), **means)
                print(row, flush=True)
                scores.append(row)
            del net
            for pair in paired(split, results):
                setting = pair.pop('model')
                comparisons.append(dict(split=split, model=model, setting=setting, **{
                    key: val for key, val in pair.items() if key != 'split'}))
            write('ablation', scores)
            write('ablation_paired', comparisons)
        del tables, batches
    if device == 'cuda':
        print('Peak CUDA reserved MiB', torch.cuda.max_memory_reserved() / 1024**2)


if __name__ == '__main__':
    main()
