"""Regenerate the paper figures from the experiment CSVs."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
INK, BLUE, TEAL, GRAY, GOLD = "#182e48", "#2458aa", "#057868", "#aab9cd", "#bb5717"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "axes.edgecolor": "#d3dbe6",
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.spines.left": False, "axes.axisbelow": True, "pdf.fonttype": 42})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(HERE / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def panel(ax, title):
    ax.set_title(title, loc="left", weight="bold", color=INK, pad=15, fontsize=12)
    ax.set_xticks(range(1, 5), ["L1", "L2", "L3", "L4"])
    ax.grid(axis="y", color="#e4eaf1", linewidth=.8)
    ax.tick_params(length=0, pad=6)


def motivation():
    stats = pd.read_csv(OVERLAP)
    level = stats.query("match == 'level'")
    cross = stats.query("match == 'cross_only'")
    x = level.level.to_numpy()
    fig, (a, b, c) = plt.subplots(1, 3, figsize=(12.6, 3.5), layout="constrained")
    panel(a, "A   Same-level repetition")
    for offset, col, label, color in ((-.19, "self_rate", "Own history", BLUE),
                                      (.19, "other_rate", "Other users", GRAY)):
        bars = a.bar(x + offset, level[col], .37, label=label, color=color)
        a.bar_label(bars, labels=[f"{v:.1%}" for v in level[col]], fontsize=8, padding=3)
    a.set_ylim(0, .56)
    a.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    a.legend(frameon=False, loc="upper right")
    panel(b, "B   Lift over mismatched users")
    b.axhline(1, color=INK, ls="--", lw=.9)
    for stat, lab, color, marker, sign in ((level, "Same level", BLUE, "o", 1),
                                           (cross, "Cross-prefix only", TEAL, "s", -1)):
        b.plot(stat.level, stat.lift, marker=marker, ms=6, lw=2, color=color, label=lab)
        for k, lift in zip(stat.level, stat.lift):
            b.annotate(f"{lift:.2f}", (k, lift), xytext=(0, 8 if sign > 0 else (-25 if k == 2 else -17)),
                       textcoords="offset points", ha="center", color=color, fontsize=9)
    b.set(xlim=(.7, 4.3), ylim=(.5, 3.25))
    b.legend(frameon=False, loc="upper right", fontsize=9)
    panel(c, "C   TIGER probability bias")
    cal = pd.read_csv(HERE / "calibration.csv")
    cal = cal.query("model == 'baseline' and distribution == 'full' and split == 'test'")
    bars = c.bar(x, cal.bias_pp, width=.55, color=GOLD)
    c.bar_label(bars, fmt="%+.2f", padding=4)
    c.margins(y=.25)
    c.set(ylabel="Predicted minus observed (pp)")
    save(fig, "motivation")


def comparison():
    data = pd.read_csv(HERE / "paired.csv")
    data = data.query("group == 'all'").iloc[::-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.7, 3.3), layout="constrained")
    a.set_title("A   Test metric changes", loc="left", weight="bold", pad=14)
    a.axvline(0, color=INK, ls="--", lw=1)
    a.errorbar(data.delta * 100, data.metric,
               xerr=[(data.delta - data.low95) * 100, (data.high95 - data.delta) * 100],
               fmt="o", color=BLUE, capsize=4, lw=1.8)
    a.set_xlabel("Change in percentage points, paired 95% CI")
    a.tick_params(axis="y", length=0)
    a.margins(y=.25)
    panel(b, "B   Repetition probability bias")
    cal = pd.read_csv(HERE / "calibration.csv").query("distribution == 'full' and split == 'test'")
    for model, offset, color, label in (("baseline", -.2, GRAY, "TIGER"),
                                        ("repeat", .2, TEAL, "TIGER + correction")):
        row = cal[cal.model == model]
        b.bar(row.level + offset, row.bias_pp, .38, color=color, label=label)
    b.axhline(0, color=INK, lw=.7)
    b.set_ylabel("Predicted minus observed (pp)")
    b.legend(frameon=False, loc="upper right", fontsize=9)
    save(fig, "comparison")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--aligned", action="store_true")
    args = parser.parse_args()
    OVERLAP = HERE / ("overlap_aligned.csv" if args.aligned else "overlap_baseline.csv")
    if args.aligned:
        HERE = HERE / "aligned"
    motivation()
    if (HERE / "paired.csv").exists():
        comparison()
