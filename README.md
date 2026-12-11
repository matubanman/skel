# Goal-Driven Cooperative Multi-Robot Navigation via Port Sharing and Locally Feasible Subgoals

This repository contains the core simulation and result-reproduction materials for the paper. It includes the proposed persistent-port, joint-assignment, and guide–execute implementation, the Explore-Ind. and Explore-Merge baselines, and the Gazebo scenarios for four robots. [Anonymized paper (PDF)](paper.pdf)

## Rebuild the reported simulation results

From the repository root, use Python 3 with Matplotlib installed.

```bash
python3 analysis/build_navigation_table.py
python3 analysis/build_communication_bars.py
python3 analysis/plot_simulation_trajectories.py
```

The outputs go to `results/analysis/` by default. Table I is computed from 396 mission records across 99 team runs. The communication figure uses a separate set of 135 run records. The trajectory script plots the nine archived method–layout panels. [Data provenance](data/README.md)

## Build the simulation

Use ROS Noetic and Gazebo Classic on Ubuntu 20.04. With `rosdep` initialized, run the following commands in the repository root.

```bash
source /opt/ros/noetic/setup.bash
rosdep update --include-eol-distros
rosdep install --from-paths src --ignore-src --rosdistro noetic -y
catkin_make -DPYTHON_EXECUTABLE=/usr/bin/python3
```

The source tree includes the locally modified Explore Lite and multirobot map merge packages. Catkin builds these with the simulation packages so that the two baselines use the same target-directed frontier policy.

## Run a simulation

The following commands run Proposed on TrapMaze with peripheral targets. A short smoke test can use `--duration 5` and a separate `--output` directory.

```bash
source devel/setup.bash
python3 experiments/run_simulation.py --map trapmaze --configuration outer --method ours --repeat 1
```

The available maps are `trapmaze`, `office`, and `unstructured`. The `communication_unstructured` option selects the earlier 30 × 24 m layout used in the communication figure. Target configurations are `outer` (peripheral), `center`, and `mixed`. Method identifiers are `ours` (Proposed), `official_independent` (Explore-Ind.), and `official_shared` (Explore-Merge). Use `--help` to see the available run settings. The default simulation horizons are 1,000 s for TrapMaze and Unstructured and 500 s for Office. Outputs go to `results/simulation/` by default.

The runner uses archived scenario settings and the available ROS source. Historical runs used multiple source revisions. Use the archived data above to regenerate the exact reported navigation statistics.

## Physical trial

`data/physical_trial.csv` contains the four mission summaries from Table II and the reference path lengths used in the reported path ratios. It preserves the numerical results of the four Tianbot Mini robots in the 3.6 m × 2.4 m arena. Reproducing the physical trial requires equivalent robots, arena geometry, and local hardware configuration. The Gazebo commands cover the simulation experiments.

## Third-party code and models

- The baseline packages derive from `m-explore` at `712bdd41027b645c9c876a4c0071478f090825ea`, with the goal-directed frontier and map-merging modifications used in the experiments. [Upstream source](https://github.com/hrnr/m-explore/tree/712bdd41027b645c9c876a4c0071478f090825ea) · [License](src/m-explore/LICENSE)
- The Tianbot Mini meshes and texture match `tianbot_mini_description` at `2c4aa2507207fb6f81eec500db4efec71de01644`. The Xacros adapt the upstream robot description for four namespaces and the simulation sensor settings. [Upstream source](https://github.com/tianbot/tianbot_mini_description/tree/2c4aa2507207fb6f81eec500db4efec71de01644) · [GPLv3 text](src/coop_goal_nav/LICENSE.tianbot)
