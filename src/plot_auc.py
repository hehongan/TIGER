"""Draw per-user AUC for the current and other users from five-seed results."""
import sys
from pathlib import Path

import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
import numpy as np
import pandas as pd

from inputs import DOMAINS, WINDOW

output = Path(sys.argv[1])
df = pd.read_csv(output / 'auc_summary.csv')
mpl.rcParams.update({'pdf.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#abbacb', 'font.size': 11, 'text.color': '#192e47',
                     'axes.labelcolor': '#192e47', 'xtick.color': '#3b5067', 'ytick.color': '#3b5067'})
lengths = [WINDOW, WINDOW - 1]
fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.65), sharey=True,
                         gridspec_kw={'width_ratios': lengths})
fig.subplots_adjust(left=.065, right=.99, bottom=.11, top=.80, wspace=.07)
titles = ['(a)  Current-user gap $a$', '(b)  Other-user gap $b$']
for ax, key, title, n in zip(axes, 'ab', titles, lengths):
    for domain, color, marker in zip(DOMAINS, ['#245DB3', '#CE541F', '#00846E'], 'os^'):
        t = df[(df.dataset == domain) & (df.side == key)].sort_values('gap')
        x, y, err = t[['gap', 'auc', 'auc_sd']].values.T
        np.testing.assert_array_equal(x, np.arange(n))
        ax.fill_between(x, y-err, y+err, alpha=.22, color=color, linewidth=0)
        ax.plot(x, y, marker=marker, color=color, lw=2, ms=5.7, mec='white', mew=.6, label=domain)
    ax.set_xticks(np.arange(n))
    ax.set_xlim(-.4, n-.6)
    ax.set_ylim(.489, .70)
    ax.set_yticks(np.arange(.5, .71, .04))
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))
    ax.axhline(.5, ls='--', color='#617387', lw=1.1, zorder=1.6)
    ax.tick_params(length=0, pad=6)
    ax.set_title(title, loc='left', weight='bold', fontsize=13, pad=10)
    ax.set_axisbelow(True)
    ax.grid(axis='y', color='#e1e8ee', lw=.9)
axes[0].set_ylabel('Mean per-user AUC', labelpad=10)
fig.legend(*axes[0].get_legend_handles_labels(), loc='upper center', ncol=3,
           frameon=False, bbox_to_anchor=(.5, 1.015))
fig.text(.52, .902, f'Last {WINDOW} items on both sides   ·   Mean ± 1 SD across five seeds'
         '   ·   Dashed line at chance level (0.50)', ha='center', color='#526474', fontsize=10)
for ext in ['png', 'pdf']:
    fig.savefig(output / f'auc_by_gap.{ext}', dpi=210, bbox_inches='tight')
