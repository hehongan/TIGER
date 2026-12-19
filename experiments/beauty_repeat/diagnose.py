"""Verify checkpoint ranks and measure same-level repetition calibration."""
import argparse
import ast
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
MODEL = HERE.parents[1] / "model"
sys.path.insert(0, str(MODEL))
from main import TIGER, GenRecDataset, GenRecDataLoader
from catalog import catalog_ranks, catalog_tables
from repetition import RepeatT5, history_presence


def read_run(name):
    lines = (MODEL / f"logs/beauty_{name}.log").read_text().splitlines()
    # Training appends to the log when a run is repeated. Only read its latest run.
    start = max(i for i, line in enumerate(lines) if "Configuration: " in line)
    lines = lines[start:]
    config = ast.literal_eval(lines[0].split("Configuration: ")[1])
    valid, test = {}, {}
    for line in lines:
        if "Epoch " in line:
            epoch = int(line.split("Epoch ")[1].split("/")[0])
        if "Validation Dataset: " in line:
            valid.update(ast.literal_eval(line.split("Validation Dataset: ")[1]))
        if "Best NDCG@10: " in line:
            best_epoch = epoch
            best = valid.copy()
        if "Test Dataset: " in line:
            test.update(ast.literal_eval(line.split("Test Dataset: ")[1]))
    if len(test) != 4:
        raise ValueError(f"{name} has no complete final test. Wait for model selection.")
    return config, best_epoch, {"valid": best, "test": test}


@torch.inference_mode()
def calibration(model, loader, device):
    """Teacher-forced true previous tokens. Only history determines presence."""
    t5 = model.model
    tables = catalog_tables(loader.dataset.item_to_code, t5.config.vocab_size, device)
    observed, predicted, conditional, gates = [], [], [], []
    for batch in loader:
        x, mask, y = (batch[key].to(device) for key in ("history", "attention_mask", "target"))
        seen = history_presence(x, t5.config.vocab_size, mask)
        out = t5(input_ids=x, attention_mask=mask, labels=y, output_hidden_states=True)
        observed.append(seen.gather(-1, y[..., None]).squeeze(-1).cpu())
        predicted.append((out.logits.softmax(-1) * seen).sum(-1).cpu())
        # Also report a conditional distribution renormalized within valid children.
        # This is diagnostic only. Beam search scores use full-vocabulary softmax.
        nodes = y.new_zeros(len(y))
        allowed = []
        for k, table in enumerate(tables):
            allowed.append(table[nodes] >= 0)
            nodes = table[nodes, y[:, k]].long()
        local = out.logits.masked_fill(~torch.stack(allowed, dim=1), -torch.inf)
        conditional.append((local.softmax(-1) * seen).sum(-1).cpu())
        if isinstance(t5, RepeatT5):
            hidden = out.decoder_hidden_states[-1]
            gates.append(((hidden * t5.repeat_weight).sum(-1) + t5.repeat_bias).cpu())

    observed = torch.cat(observed).numpy()
    gate = torch.cat(gates).numpy() if gates else None
    rows = []
    for distribution, probs in (("full", predicted), ("valid_children", conditional)):
        probs = torch.cat(probs).double().numpy()
        for k in range(observed.shape[1]):
            y, p = observed[:, k], probs[:, k]
            bins = np.minimum((10 * p).astype(int), 9)
            gap = p - y
            ece = np.abs(np.bincount(bins, weights=gap)).sum() / len(y)
            row = dict(distribution=distribution, level=k + 1, observed=y.mean(), predicted=p.mean(),
                       bias_pp=100 * gap.mean(), ece10=ece, brier=np.mean(gap ** 2))
            if gate is not None:
                row.update(gate_mean=gate[:, k].mean(), gate_std=gate[:, k].std(),
                           gate_positive=(gate[:, k] > 0).mean())
            rows.append(row)
    return rows, observed[:, 0]


def per_user(ranks):
    metrics = {}
    for k in (5, 10):
        hit = ((ranks > 0) & (ranks <= k)).astype(float)
        metrics[f"Recall@{k}"] = hit
        metrics[f"NDCG@{k}"] = hit / np.log2(1 + np.maximum(1, ranks))
    return metrics


def paired_comparison(base, repeat, revisits):
    rows = []
    for group, mask in (("all", np.ones_like(revisits)), ("seen_root", revisits), ("new_root", ~revisits)):
        for name, values in base.items():
            a, b = values[mask], repeat[name][mask]
            delta = b - a
            half = 1.96 * delta.std(ddof=1) / np.sqrt(len(delta))
            rows.append(dict(group=group, users=len(a), metric=name, baseline=a.mean(), repeat=b.mean(),
                             delta=delta.mean(), change_pct=100 * delta.mean() / a.mean(),
                             low95=delta.mean() - half, high95=delta.mean() + half,
                             improved=int((delta > 0).sum()), worsened=int((delta < 0).sum())))
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned", action="store_true")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    output = HERE / "aligned" if args.aligned else HERE
    output.mkdir(exist_ok=True)
    runs = ["baseline"] if args.baseline_only else ["baseline", "repeat"]
    reports, scores, metrics = [], [], {}
    for name in runs:
        config, epoch, expected = read_run("aligned_" + name if args.aligned else name)
        model = TIGER(config)
        model.load_state_dict(torch.load(MODEL / config["save_path"], map_location="cpu"))
        model.to(args.device).eval()
        for split in ("valid", "test"):
            ds = GenRecDataset(MODEL / config["dataset_path"] / f"{split}.parquet",
                               MODEL / config["code_path"], "evaluation", config["max_len"])
            loader = GenRecDataLoader(ds, batch_size=config["infer_size"], shuffle=False, num_workers=2)
            ranks = torch.cat(list(catalog_ranks(model, loader, config["beam_size"], args.device))).numpy()
            user = per_user(ranks)
            row = {k: v.mean() for k, v in user.items()}
            for key, value in row.items():
                np.testing.assert_allclose(value, expected[split][key], rtol=0, atol=1e-8)
            scores.append(dict(model=name, best_epoch=epoch, split=split, hits5=int(user["Recall@5"].sum()),
                               hits10=int(user["Recall@10"].sum()), **expected[split]))
            print(scores[-1], flush=True)
            rows, revisits = calibration(model, loader, args.device)
            reports.extend(dict(model=name, split=split, **r) for r in rows)
            if split == "test":
                metrics[name] = user
    for filename, table in (("ranking", pd.DataFrame(scores)), ("calibration", pd.DataFrame(reports))):
        if not args.baseline_only or not (output / "paired.csv").exists():
            table.to_csv(output / f"{filename}.csv", index=False, float_format="%.12g")
        print(table.to_string(index=False))
    if not args.baseline_only:
        table = paired_comparison(metrics["baseline"], metrics["repeat"], revisits)
        table.to_csv(output / "paired.csv", index=False, float_format="%.12g")
        print(table.to_string(index=False))


if __name__ == "__main__":
    main()
