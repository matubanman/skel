# Recorded simulation data

`navigation_missions.csv` contains the four missions in each of the 99 team runs used in Table I. The columns identify the layout, target configuration, method, run and robot, and give the arrival flag, arrival time, traveled path length and offline A* reference length. Layout IDs use lowercase names from the paper. The target IDs `outer`, `center` and `mixed` correspond to peripheral, central and mixed targets. `official_independent`, `official_shared` and `ours` correspond to Explore-Ind., Explore-Merge and Proposed.

Table I uses a 500 s horizon for Office and a 1000 s horizon for TrapMaze and Unstructured. Each unsuccessful mission contributes zero to SPL. A team with an unsuccessful mission receives the full horizon as its completion time. The navigation analysis reports the sample standard deviation across team runs and records the sample size for each group in `navigation_groups.csv`.

The final navigation table used the 40 × 32 m Disordered Yard for Unstructured. It includes two runs per method and target configuration in that layout. TrapMaze Mixed uses three runs per method. The Proposed method uses four runs in TrapMaze Central, Office Peripheral and Office Central. The remaining layout, target and method combinations use five runs each.

`communication_runs.csv` contains the 135 run summaries used in the communication figure, with five runs per layout, target configuration and method. It records the observation duration in simulation seconds, publication count, logical delivered bytes and serialized bytes. The `unstructured` rows for this figure come from the earlier 30 × 24 m generated environment. The figure pools target configurations to give 15 runs per layout and method. Logical traffic is computed in decimal MB, and each run's logical traffic rate is computed from its own recording duration in decimal kB/s. Explore-Ind. records zero inter-robot environment-sharing traffic.

`trajectory_points.csv` and `trajectory_targets.csv` contain the sampled paths, targets and arrival flags shown in the simulation trajectory panels. TrapMaze Peripheral and Office Peripheral use `r03`. Unstructured Mixed uses Disordered Yard `dy_r02`. `trajectory_obstacles.csv` contains the 2D footprints of collision boxes projected from those Gazebo layouts. The regenerated panels show the recorded trajectories over those footprints.

Run the analysis from the repository root. The commands write to `results/analysis/` and can run without ROS or Gazebo. Both plots require Matplotlib.

```sh
python3 analysis/build_navigation_table.py
python3 analysis/build_communication_bars.py
python3 analysis/plot_simulation_trajectories.py
```
