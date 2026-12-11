#!/usr/bin/env python3
"""Build navigation tables from recorded team runs."""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean, stdev


METHODS = ('official_independent', 'official_shared', 'ours')
MAPS = ('trapmaze', 'office', 'unstructured')
CONFIGS = ('outer', 'center', 'mixed')
NAMES = {'trapmaze': 'TrapMaze', 'office': 'Office', 'unstructured': 'Unstructured'}
HORIZONS = {'trapmaze': 1000.0, 'office': 500.0, 'unstructured': 1000.0}
PROJECT = Path(__file__).resolve().parents[1]


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def sd(values):
    return stdev(values) if len(values) > 1 else 0.0


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_runs(root):
    by_run = defaultdict(list)
    for mission in read_csv(root):
        key = (mission['map'], mission['configuration'], mission['method'], mission['run'])
        by_run[key].append(mission)

    runs = []
    for (scene, config, method, run_id), missions in sorted(by_run.items()):
        if len(missions) != 4 or len({row['robot'] for row in missions}) != 4:
            raise ValueError(f'Expected four distinct robot records for {scene}/{config}/{method}/{run_id}')
        horizon = HORIZONS[scene]
        times, spl_terms = [], []
        for row in missions:
            time = float(row['time_s']) if row['time_s'] else math.inf
            arrived = int(row['arrived']) == 1 and time <= horizon
            if arrived:
                times.append(time)
            optimal, path = float(row['optimal_m']), float(row['path_m'])
            spl_terms.append(optimal / max(path, optimal) if arrived else 0.0)
        team_success = len(times) == 4
        runs.append(dict(method=method, map=scene, configuration=config,
                         run=run_id, missions=4, arrived=len(times),
                         team_success=int(team_success), spl=mean(spl_terms),
                         horizon_s=horizon,
                         penalized_team_time_s=max(times) if team_success else horizon))
    return runs


def summarize(runs):
    groups = []
    for scene in MAPS:
        for config in CONFIGS:
            for method in METHODS:
                rows = [r for r in runs if (r['map'], r['configuration'], r['method']) ==
                        (scene, config, method)]
                if not rows:
                    raise ValueError('Empty comparison group')
                groups.append(dict(map=scene, configuration=config, method=method,
                                   n=len(rows), arrived=sum(r['arrived'] for r in rows),
                                   missions=sum(r['missions'] for r in rows),
                                   team_successes=sum(r['team_success'] for r in rows),
                                   spl_mean=mean(r['spl'] for r in rows),
                                   spl_sd=sd([r['spl'] for r in rows]),
                                   time_mean=mean(r['penalized_team_time_s'] for r in rows),
                                   time_sd=sd([r['penalized_team_time_s'] for r in rows])))
    return groups


def format_estimates(rows, metric, places, best):
    values = [f'{row[metric + "_mean"]:.{places}f}' for row in rows]
    best_value = best(map(float, values))
    for row, value in zip(rows, values):
        deviation = f'{row[metric + "_sd"]:.{places}f}'
        if float(value) == best_value and len(set(values)) > 1:
            value = r'\mathbf{' + value + '}'
            deviation = r'\mathbf{' + deviation + '}'
        yield fr'${value}\!\pm\!{deviation}$'


def write_table(path, groups):
    configs = ('Peripheral', 'Central', 'Mixed')
    methods = ('Explore-Ind.', 'Explore-Merge', 'Proposed')
    lines = [r'\begin{tabular}{@{}ll*{3}{ccc}@{}}', r'\toprule',
             r' & & \multicolumn{3}{c}{Success rate (\%)} & \multicolumn{3}{c}{SPL} & \multicolumn{3}{c}{$T_{\mathrm{pen}}$ (s)} \\',
             r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}\cmidrule(l){9-11}',
             'Map & Targets & ' + ' & '.join(methods * 3) + r' \\',
             r'\midrule']
    for scene in MAPS:
        for index, config in enumerate(CONFIGS):
            cells = [NAMES[scene] if index == 0 else '', configs[index]]
            rows = [next(g for g in groups if (g['map'], g['configuration'], g['method']) ==
                         (scene, config, method)) for method in METHODS]
            rates = [100.0 * row['arrived'] / row['missions'] for row in rows]
            cells.extend(fr'\textbf{{{rate:.1f}}}' if rate == max(rates) else f'{rate:.1f}'
                         for rate in rates)
            cells.extend(format_estimates(rows, 'spl', 3, max))
            cells.extend(format_estimates(rows, 'time', 1, min))
            lines.append(' & '.join(cells) + r' \\')
        if scene != MAPS[-1]:
            lines.append(r'\addlinespace[3pt]')
    lines.extend([r'\bottomrule', r'\end{tabular}', ''])
    path.write_text('\n'.join(lines), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('dataset', type=Path, nargs='?', default=PROJECT / 'data/navigation_missions.csv')
    parser.add_argument('--output', type=Path, default=PROJECT / 'results/analysis')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    runs = load_runs(args.dataset)
    groups = summarize(runs)
    write_csv(args.output / 'navigation_runs.csv', runs)
    write_csv(args.output / 'navigation_groups.csv', groups)
    write_table(args.output / 'table_navigation.tex', groups)
    print('Team runs:', len(runs))
    for method in METHODS:
        rows = [r for r in runs if r['method'] == method]
        print(method, 'n=', len(rows), 'arrivals=', sum(r['arrived'] for r in rows), '/', len(rows) * 4)


if __name__ == '__main__':
    main()
