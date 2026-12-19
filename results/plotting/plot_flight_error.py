"""Plot the existing, verified flight-error results without re-estimating statistics.

The duration-normalized flight error is plotted on its recorded scale. Bootstrap bounds are read directly
from group_descriptives.csv; no bootstrap or significance tests run here.

Participant-level inputs are access controlled and must not be redistributed.
For a relocated reproduction, supply --source with the authorized analysis
output directory containing both required CSV files.
"""
from pathlib import Path
import argparse
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source', type=Path, required=True)
parser.add_argument('--out', type=Path, required=True)
parser.add_argument('--scientific-deps', type=Path, help='Optional path to an existing scientific dependency directory')
args = parser.parse_args()
if args.scientific_deps and args.scientific_deps.is_dir():
    sys.path.insert(0, str(args.scientific_deps))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MultipleLocator

args.out.mkdir(parents=True, exist_ok=True)
participants_path = args.source / 'participant_outcomes.csv'
descriptives_path = args.source / 'group_descriptives.csv'
pt = pd.read_csv(participants_path)
desc = pd.read_csv(descriptives_path)
assert len(pt) == 35 and pt.Subject.nunique() == 35
assert pt.groupby('experienced').size().to_dict() == {0: 24, 1: 11}
assert set(desc.outcome) >= {'overall', 'level_1', 'level_2', 'level_3', 'level_4'}
assert np.isfinite(pt.overall).all()
for group in (0, 1):
    source_mean = desc.loc[(desc.outcome == 'overall') & (desc.experienced == group), 'mean'].item()
    assert np.isclose(pt.loc[pt.experienced == group, 'overall'].mean(), source_mean, rtol=0, atol=1e-9)

colors = {0: '#A75C1E', 1: '#17677A'}
markers = {0: 'o', 1: 's'}
plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 9.5,
    'axes.labelsize': 9.5, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#60666A', 'axes.linewidth': 0.7,
    'text.color': '#202428', 'axes.labelcolor': '#202428',
    'xtick.color': '#202428', 'ytick.color': '#202428',
    'grid.color': '#E4E7E9', 'grid.linewidth': 0.6,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'svg.fonttype': 'none',
})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.3), sharey=True,
                         gridspec_kw={'width_ratios': [0.95, 1.15]})
fig.subplots_adjust(left=0.115, right=0.99, bottom=0.22, top=0.96, wspace=0.16)
jitter = np.random.default_rng(20261027)
for group in (0, 1):
    vals = pt.loc[pt.experienced == group, 'overall'].to_numpy()
    row = desc.loc[(desc.outcome == 'overall') & (desc.experienced == group)].iloc[0]
    axes[0].scatter(group + jitter.uniform(-0.15, 0.15, len(vals)), vals,
                    s=22, color=colors[group], marker=markers[group],
                    alpha=0.70, edgecolor='white', linewidth=0.4, zorder=3)
    axes[0].errorbar(group + 0.26, row['mean'],
                     yerr=[[row['mean'] - row.ci_low], [row.ci_high - row['mean']]],
                     fmt=markers[group], color=colors[group], mfc='white',
                     mec=colors[group], mew=1.4, ms=6.5, capsize=3,
                     elinewidth=1.4, zorder=4)
axes[0].set_xticks([0, 1], ['Less experienced\n<1,000 h; n = 24', 'Experienced\n≥1,000 h; n = 11'])
axes[0].set_xlim(-0.4, 1.55)
axes[0].set_ylabel('Duration-normalized flight error\n(recorded scale; lower is better)')

levels = [f'level_{i}' for i in range(1, 5)]
for group in (0, 1):
    rows = desc.loc[(desc.experienced == group) & desc.outcome.isin(levels)].set_index('outcome').loc[levels]
    xx = np.arange(1, 5) + (group - 0.5) * 0.07
    axes[1].errorbar(xx, rows['mean'],
                     yerr=[rows['mean'] - rows.ci_low, rows.ci_high - rows['mean']],
                     fmt=markers[group] + '-', color=colors[group],
                     mfc='white' if group == 0 else colors[group],
                     mew=1.3, ms=5.4, capsize=3, lw=1.2, elinewidth=1.2,
                     label='Less experienced' if group == 0 else 'Experienced', zorder=3)
axes[1].set_xticks([1, 2, 3, 4])
axes[1].set_xlim(0.65, 4.35)
axes[1].set_xlabel('Task level')
axes[1].legend(frameon=False, loc='upper left', bbox_to_anchor=(0.02, 0.91),
                fontsize=9, handlelength=2, borderaxespad=0)
for ax, panel in zip(axes, ['a', 'b']):
    ax.text(0.01, 0.97, panel, transform=ax.transAxes, fontsize=11,
            fontweight='bold', ha='left', va='top')
    ax.set_ylim(0, 9000)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f'{value:,.0f}'))
    ax.yaxis.set_major_locator(MultipleLocator(2000))
    ax.grid(axis='y')
    ax.set_axisbelow(True)
    ax.tick_params(length=3, width=0.7)
assert pt.overall.max() < 9000, 'An observation would be clipped'
assert desc.loc[desc.outcome.isin(levels), 'ci_high'].max() < 9000
for extension in ['png', 'pdf', 'svg']:
    fig.savefig(args.out / f'figure_flight_error.{extension}',
                dpi=600 if extension == 'png' else None,
                facecolor='white', bbox_inches='tight', pad_inches=0.06)
plt.close(fig)

caption = (
    'Fig. 2 Duration-normalized flight error by experience group. '
    'a Small markers show each participant’s mean across four task levels, '
    'with levels weighted equally; large open markers show group means. '
    'b Group means by task level. Bars are marginal 95% percentile intervals '
    'from 50,000 whole-participant bootstrap draws within group. All 24 '
    'less-experienced and 11 experienced participants contributed to every level. '
    'Lower values indicate better approach tracking. The workbook’s numerical '
    'scale is retained. Group intervals are not tests of between-group differences'
)
(args.out / 'figure_flight_error_caption.txt').write_text(caption + '\n', encoding='utf-8')
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
receipt = {
    'author_confirmation': 'Duration-normalized error, confirmed 2026-10-28',
    'lower_is_better': True,
    'scale': 'Original workbook numerical scale retained without conversion',
    'statistics_reestimated': False,
    'sources': {str(p.resolve()): sha(p) for p in [participants_path, descriptives_path]},
    'checks': ['35 unique participants', '24 and 11 participants in experience groups',
               'Plotted overall means agree with existing participant data',
               'All plotted observations and interval bounds fit the common y-axis'],
    'outputs': {p.name: sha(p) for p in args.out.glob('figure_flight_error.*')},
}
(args.out / 'figure_flight_error_receipt.json').write_text(json.dumps(receipt, indent=2), encoding='utf-8')
print(json.dumps({'status': 'passed', 'out': str(args.out.resolve()), 'statistics_reestimated': False}))
