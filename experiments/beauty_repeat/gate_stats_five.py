"""Teacher-forced, full-vocabulary repetition diagnostics for the five aligned runs.

The denominator of observed and predicted rates is the whole split. Gate summaries
condition on at least one marked token, before applying the catalog constraint.
A blank gate is intentional when no gate exists or a group has no single gate.
'ungated' removes the output shift alone, keeping the trained backbone fixed.
"""
import argparse

import numpy as np
import pandas as pd
import torch

from diagnose import HERE, MODEL, GenRecDataLoader, GenRecDataset, TIGER, read_run
from repetition import RepeatT5, history_presence, prefix_presence

RUNS = dict(A="aligned_baseline", B="aligned_repeat", C="cdf_C", D="cdf_D", F="cdf_F")


@torch.inference_mode()
def summarize(net, batches, device):
    t5 = net.model
    vocab = t5.config.vocab_size
    totals, gates = [], []
    kinds = ["same_prefix", "cross_only", "seen"]
    for batch in batches:
        x, mask, y = (batch[k].to(device) for k in ("history", "attention_mask", "target"))
        path = t5._shift_right(y)
        out = t5(input_ids=x, attention_mask=mask, decoder_input_ids=path,
                 output_hidden_states=True, use_cache=False)
        hidden = out.decoder_hidden_states[-1]
        scale = t5.model_dim ** -0.5 if t5.config.tie_word_embeddings else 1.
        raw = t5.lm_head(hidden * scale)
        seen = history_presence(x, vocab, mask)
        same = torch.stack([prefix_presence(x, path, k, vocab) for k in range(1, 5)], dim=1)
        marks = torch.stack([same, seen & ~same, seen], dim=1)
        probs, ungated = out.logits.softmax(-1), raw.softmax(-1)
        target = y[:, None, :, None].expand(-1, len(kinds), -1, -1)
        hit = marks.gather(-1, target).squeeze(-1)
        active = marks.any(-1)
        pred = (marks * probs[:, None]).sum(-1)
        before = (marks * ungated[:, None]).sum(-1)
        totals.append(torch.stack([hit, pred, before, active, (pred-hit.float()).square()], -1))
        gate = pred.new_full(pred.shape, torch.nan)
        if isinstance(t5, RepeatT5):
            assert t5.levels == (1, 2, 3, 4)
            base = (hidden * t5.repeat_weight).sum(-1) + t5.repeat_bias
            gate[:, 0] = base
            gate[:, 2, 0] = base[:, 0]
            if not t5.prefix_only:
                gate[:, 1:] = base[:, None]
                for i, k in enumerate(t5.split_levels):
                    gate[:, 1, k-1] = (hidden[:, k-1] * t5.cross_weight[i]).sum(-1) + t5.cross_bias[i]
                    gate[:, 2, k-1] = torch.nan
        # Check that the two disjoint masks reproduce the actual forward pass.
        shift = (marks[:, :2] * gate[:, :2].nan_to_num().unsqueeze(-1)).sum(1)
        torch.testing.assert_close(raw + shift, out.logits, rtol=1e-5, atol=1e-5)
        gates.append(gate.masked_fill(~active, torch.nan))
    values = torch.cat(totals).double().cpu()
    gates = torch.cat(gates).double().cpu()
    for g, name in enumerate(kinds):
        for k in range(4):
            obs, p, before, eligible, brier = values[:, g, k].mean(0).tolist()
            gate = gates[:, g, k]
            gate = gate[gate.isfinite()]
            yield dict(group=name, level=k+1, users=len(values), observed=obs, predicted=p,
                       bias_pp=100*(p-obs), ungated=before, shift_pp=100*(p-before), brier=brier,
                       eligible_users=round(eligible * len(values)), gate_users=gate.numel(),
                       gate_mean=gate.mean().item() if len(gate) else None,
                       gate_std=gate.std(unbiased=False).item() if len(gate) else None,
                       gate_positive=(gate > 0).double().mean().item() if len(gate) else None)


def count_exhausted_l3(cfg, split):
    """Count each marked (user, L3 prefix) once, at the true two-token parent."""
    codes = np.load(MODEL / cfg["code_path"])
    _, prefix_id, sizes = np.unique(codes[:, :3], axis=0, return_inverse=True, return_counts=True)
    frame = pd.read_parquet(MODEL / cfg["dataset_path"] / f"{split}.parquet")
    marked = exhausted = 0
    for history, target in zip(frame.history, frame.target):
        items = np.unique(history[-cfg["max_len"]:] - 1)
        items = items[(codes[items, :2] == codes[target - 1, :2]).all(1)]
        if items.size:
            edges, n = np.unique(prefix_id[items], return_counts=True)
            marked += len(edges)
            exhausted += int((sizes[edges] == n).sum())
    return dict(marked_l3_edges=marked, exhausted_l3_edges=exhausted)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    torch.set_num_threads(4)
    output = HERE / "five"
    output.mkdir(exist_ok=True)
    rows = []
    for split in ("test", "valid"):
        batches = None
        for label, name in RUNS.items():
            cfg, epoch, _ = read_run(name)
            if batches is None:
                data = GenRecDataset(MODEL / cfg["dataset_path"] / f"{split}.parquet",
                                     MODEL / cfg["code_path"], "evaluation", cfg["max_len"])
                batches = list(GenRecDataLoader(data, batch_size=80, shuffle=False, num_workers=0))
            net = TIGER(cfg)
            net.load_state_dict(torch.load(MODEL / cfg["save_path"], map_location="cpu"))
            net.to(args.device).eval()
            rows.extend(dict(model=label, split=split, epoch=epoch, **row)
                        for row in summarize(net, batches, args.device))
            print(split, label, epoch, flush=True)
    for split in ("valid", "test"):
        counts = count_exhausted_l3(cfg, split)
        for row in rows:
            if row["split"] == split and row["group"] == "same_prefix" and row["level"] == 3:
                row.update(counts)
    pd.DataFrame(rows).to_csv(output / "gate_stats.csv", index=False, float_format="%.10g")


if __name__ == "__main__":
    main()
