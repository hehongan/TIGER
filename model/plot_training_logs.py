import argparse
import ast
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DEFAULT_LOGS = [
    "beauty_aligned_baseline.log",
    "beauty_aligned_repeat.log",
]

METRICS = {
    "Recall@5": "R@5",
    "Recall@10": "R@10",
    "NDCG@5": "N@5",
    "NDCG@10": "N@10",
}


def parse_log(path):
    result = {"loss": []}
    result.update({metric: [] for metric in METRICS})
    current_epoch = None

    with path.open(encoding="utf-8") as handle:
        for line in handle:
            epoch_match = re.search(r"Epoch (\d+)/\d+", line)
            if epoch_match:
                current_epoch = int(epoch_match.group(1))
                continue

            loss_match = re.search(r"Training loss:\s*([0-9.eE+-]+)", line)
            if loss_match and current_epoch is not None:
                result["loss"].append((current_epoch, float(loss_match.group(1))))
                continue

            marker = "Validation Dataset:"
            if marker in line and current_epoch is not None:
                values = ast.literal_eval(line.split(marker, 1)[1].strip())
                for metric in METRICS:
                    if metric in values:
                        result[metric].append((current_epoch, float(values[metric])))

    return result


def plot_curves(series, key, ylabel, output_path):
    plt.figure(figsize=(8, 5))
    for label, values in series.items():
        points = values[key]
        if not points:
            continue
        epochs, scores = zip(*points)
        plt.plot(epochs, scores, label=label, linewidth=1.8)

    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.title(ylabel)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_metric_grid(series, output_path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    for axis, (metric, short_name) in zip(axes.flat, METRICS.items()):
        for label, values in series.items():
            points = values[metric]
            if not points:
                continue
            epochs, scores = zip(*points)
            axis.plot(epochs, scores, label=label, linewidth=1.7)
        axis.set_title(short_name)
        axis.set_xlabel("Epoch")
        axis.set_ylabel(short_name)
        axis.grid(alpha=0.3)

    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def parse_args():
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Plot TIGER training logs")
    parser.add_argument(
        "logs",
        nargs="*",
        type=Path,
        default=[script_dir / "logs" / name for name in DEFAULT_LOGS],
    )
    parser.add_argument("--output_dir", type=Path, default=script_dir / "logs" / "figures")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    series = {}
    for log_path in args.logs:
        if not log_path.exists():
            raise FileNotFoundError(log_path)
        series[log_path.stem] = parse_log(log_path)

    plot_curves(series, "loss", "Training Loss", args.output_dir / "training_loss.png")
    for metric, short_name in METRICS.items():
        filename = short_name.lower().replace("@", "_at_") + ".png"
        plot_curves(series, metric, short_name, args.output_dir / filename)
    plot_metric_grid(series, args.output_dir / "validation_metrics.png")
    print(f"Figures saved to {args.output_dir}")
