#!/usr/bin/env python3
"""Plot the representative simulation paths in the paper."""
import argparse
import csv
from collections import defaultdict
from math import cos, sin
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon


PROJECT = Path(__file__).resolve().parents[1]
SCENARIOS = {
    ('trapmaze', 'outer', 'r03'): ('TrapMaze', 'Peripheral'),
    ('office', 'outer', 'r03'): ('Office', 'Peripheral'),
    ('unstructured', 'mixed', 'dy_r02'): ('Unstructured', 'Mixed'),
}
METHODS = {
    'official_independent': 'Explore-Ind.',
    'official_shared': 'Explore-Merge',
    'ours': 'Proposed',
}
COLORS = {'R1': '#E64B35', 'R2': '#319DC1', 'R3': '#00A087', 'R4': '#C785B5'}


def read_csv(path):
    with path.open(newline='') as stream:
        return list(csv.DictReader(stream))


def mission_key(row):
    return row['map'], row['configuration'], row['run'], row['method'], row['robot']


def box_corners(row):
    x, y, yaw, length, width = (float(row[column]) for column in
                                 ('x', 'y', 'yaw_rad', 'length_m', 'width_m'))
    dx, dy = length / 2, width / 2
    return [(x + u * cos(yaw) - v * sin(yaw), y + u * sin(yaw) + v * cos(yaw))
            for u, v in [(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=PROJECT / 'results/analysis')
    args = parser.parse_args()

    paths = defaultdict(list)
    for row in read_csv(PROJECT / 'data/trajectory_points.csv'):
        paths[mission_key(row)].append((float(row['x']), float(row['y'])))
    targets = {mission_key(row): row for row in read_csv(PROJECT / 'data/trajectory_targets.csv')}
    obstacles = defaultdict(list)
    for row in read_csv(PROJECT / 'data/trajectory_obstacles.csv'):
        obstacles[row['map']].append(box_corners(row))

    fig, axes = plt.subplots(len(SCENARIOS), len(METHODS), figsize=(9, 9))
    for row_axes, scenario in zip(axes, SCENARIOS):
        for ax, (method, title) in zip(row_axes, METHODS.items()):
            for box in obstacles[scenario[0]]:
                ax.add_patch(Polygon(box, facecolor='0.30', edgecolor='none'))
            arrivals = 0
            for robot, color in COLORS.items():
                key = (*scenario, method, robot)
                x, y = zip(*paths[key])
                target = targets[key]
                arrived = int(target['arrived'])
                arrivals += arrived
                ax.plot(x, y, color=color, linewidth=0.65)
                ax.scatter(x[0], y[0], s=10, color=color, marker='o', zorder=3)
                ax.scatter(float(target['target_x']), float(target['target_y']),
                           s=25, color=color, marker='*', zorder=3)
                ax.scatter(x[-1], y[-1], s=14, color=color, marker='s' if arrived else 'X',
                           edgecolors='0.15', linewidths=0.4, zorder=4)
            ax.set(title=f'{title}  |  {arrivals}/4 arrived', xlabel='x (m)', ylabel='y (m)')
            ax.set_aspect('equal', adjustable='box')
            ax.autoscale_view()
    handles = [Line2D([], [], color=color, label=robot) for robot, color in COLORS.items()]
    handles.extend(Line2D([], [], color='0.30', marker=marker, linestyle='None', label=label)
                   for marker, label in [('o', 'Start'), ('*', 'Target'), ('s', 'Arrived endpoint'),
                                         ('X', 'Unfinished endpoint')])
    fig.legend(handles=handles, loc='lower center', ncol=4, frameon=False)
    fig.tight_layout(rect=(0.075, 0.07, 1, 1))
    for row_axes, labels in zip(axes, SCENARIOS.values()):
        bounds = row_axes[0].get_position()
        fig.text(0.03, bounds.y0 + bounds.height / 2, ' · '.join(labels),
                 ha='center', va='center', rotation=90)
    args.output.mkdir(parents=True, exist_ok=True)
    for extension in ('pdf', 'png'):
        fig.savefig(args.output / f'simulation_trajectories.{extension}', dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    main()
