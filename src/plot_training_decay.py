"""Plot validation NDCG@10 as a function of training-side retention."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

output = Path(sys.argv[1])
scores = pd.read_csv(output / 'validation_grid.csv')
scores = scores[scores.method.eq('BiDecayRec')]
fig, axes = plt.subplots(1, 3, figsize=(6.9, 1.30), layout='constrained')
for ax, domain in zip(axes, ['Beauty', 'Sports', 'Toys']):
    points = scores[scores.dataset.eq(domain) & scores.fusion.eq(8)].sort_values('training_decay')
    best = points.loc[points.N10.idxmax()]
    ax.plot(points.training_decay, points.N10, color='#20567c', marker='o',
            linewidth=1.1, markersize=2.5)
    ax.scatter(best.training_decay, best.N10, color='#b6482a', s=24, zorder=3)
    ax.axvline(.5, linewidth=.7, color='.5', linestyle='--')
    ax.set_title(domain, fontsize=7.5, pad=3)
    ax.set_xticks([.25, .5, .75, 1])
    ax.grid(axis='y', alpha=.24)
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(labelsize=7.1, length=2.8)
fig.supxlabel(r'Training-side coefficient $\gamma_t$', fontsize=8.1)
fig.supylabel('Validation NDCG@10', fontsize=7.0)
fig.savefig(output / 'figure2.pdf', bbox_inches='tight')
