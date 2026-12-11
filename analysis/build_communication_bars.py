#!/usr/bin/env python3
"""Regenerate the paper's communication figure from recorded simulation runs."""
import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


PROJECT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('statistics', type=Path, nargs='?', default=PROJECT / 'data/communication_runs.csv')
    parser.add_argument('--output', type=Path, default=PROJECT / 'results/analysis')
    args = parser.parse_args()
    with args.statistics.open(encoding='utf-8-sig', newline='') as stream:
        runs = list(csv.DictReader(stream))
    for run in runs:
        volume = int(run['logical_bytes'])
        duration = float(run['duration_sim_s'])
        run['logical_MB'] = volume / 1e6
        run['logical_kB_s'] = volume / duration / 1e3
    maps = ['trapmaze', 'office', 'unstructured']
    map_labels = ['TrapMaze', 'Office', 'Unstructured']
    colors = {'official_shared': '#DA9850', 'ours': '#208C83'}
    labels = {'official_shared': 'Explore-Merge', 'ours': 'Proposed'}
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 8,
                         'axes.labelsize': 8, 'axes.titlesize': 9,
                         'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'legend.fontsize': 7, 'pdf.fonttype': 42,
                         'ps.fonttype': 42, 'path.simplify': False,
                         'axes.spines.top': False, 'axes.spines.right': False})
    fig, axes = plt.subplots(1, 2, figsize=(7.25, 2.9))
    for ax, metric, title, ylabel in zip(axes, ['logical_MB', 'logical_kB_s'],
            ['(a) Communication volume per run', '(b) Mean communication rate per run'],
            ['Logical traffic (MB)', 'Logical traffic rate (kB/s)']):
        for mi, method in enumerate(['official_shared', 'ours']):
            for xi, map_name in enumerate(maps):
                values = [float(r[metric]) for r in runs if r['method'] == method and r['map'] == map_name]
                x = xi + (mi - .5) * .3
                mu, sigma = mean(values), stdev(values)
                ax.bar([x], [mu], width=.25, color=colors[method], alpha=.8, zorder=2)
                ax.errorbar([x], [mu], yerr=[sigma], fmt='none', color='#25303A', capsize=2, lw=.8, zorder=3)
                ax.text(x, max(values) * 1.17, 'n={}'.format(len(values)), ha='center', fontsize=6.5)
        ax.set_yscale('log')
        ax.set_ylim((10, 18000) if metric == 'logical_MB' else (100, 20000))
        ax.set_xticks(range(3))
        ax.set_xticklabels(map_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, fontsize=8)
        ax.grid(axis='y', which='major', lw=.5, color='#D7DCE0', zorder=0)
    handles = [Line2D([], [], lw=6, color=colors[m], label=labels[m]) for m in ['official_shared', 'ours']]
    fig.legend(handles=handles, loc='lower center', ncol=2, frameon=False, bbox_to_anchor=(.5, .025))
    fig.text(.5, .005, 'Explore-Ind.: no inter-robot environment sharing (zero recorded traffic).', ha='center', fontsize=6.5)
    fig.subplots_adjust(left=.09, right=.985, bottom=.23, top=.88, wspace=.35)
    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'png'):
        fig.savefig(args.output / ('communication_volume_and_rate_bars.' + extension),
                    dpi=400, bbox_inches='tight', pad_inches=.045)
    plt.close(fig)


if __name__ == '__main__':
    main()
