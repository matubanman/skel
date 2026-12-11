#!/usr/bin/env python3
"""Run one four-robot Gazebo trial in a dedicated ROS master."""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time

EXPERIMENTS = Path(__file__).resolve().parent
NAVIGATION = EXPERIMENTS.parent / "src" / "coop_goal_nav"
SCENARIOS = json.loads((EXPERIMENTS / "scenarios.json").read_text())
METHODS = ("ours", "official_independent", "official_shared")
YAW_OFFSETS = (0.0, 0.087266, -0.087266, 0.174533, -0.174533)


def launch(package, filename, **arguments):
    return ["roslaunch", package, filename] + [
        f"{key}:={value}" for key, value in arguments.items()
    ]


def run_command(command, directory, env, log_name, timeout):
    with (directory / log_name).open("w") as output:
        subprocess.run(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                       check=True, timeout=timeout)


def start_process(command, directory, env, log_name):
    with (directory / log_name).open("w") as output:
        return subprocess.Popen(command, env=env, stdout=output,
                                stderr=subprocess.STDOUT, start_new_session=True)


def stop_process(process):
    for signum, timeout in ((signal.SIGINT, 15), (signal.SIGTERM, 5), (signal.SIGKILL, 5)):
        if process.poll() is not None:
            break
        try:
            os.killpg(process.pid, signum)
            process.wait(timeout=timeout)
        except ProcessLookupError:
            break
        except subprocess.TimeoutExpired:
            continue


def wait_ready(command, process, env, timeout, expected=""):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        try:
            result = subprocess.run(command, env=env, capture_output=True, text=True,
                                    timeout=5)
        except subprocess.TimeoutExpired:
            continue
        if result.returncode == 0 and expected in result.stdout:
            return
        time.sleep(1)
    raise RuntimeError(f"{' '.join(command)} did not become ready. See the launch logs.")


def communication_specs(method, robots):
    if method == "official_independent":
        return ""
    if method == "official_shared":
        return ";".join([f"/{r}/map|1|local_maps" for r in robots]
                        + ["/merged_map|4|merged_map"])
    topic_categories = (("skeleton_compact", 4, "local_skeleton"),
                        ("skeleton_compact/heartbeat", 1, "skeleton_heartbeat"),
                        ("ports", 3, "ports"), ("intent", 3, "intent"),
                        ("port_scores", 3, "port_scores"))
    return ";".join([
        f"/{robot}/{topic}|{recipients}|{category}"
        for robot in robots for topic, recipients, category in topic_categories
    ] + ["/global_skeleton/graph_compact|4|global_skeleton"])


def start_method(start, method, robots, bounds, directory):
    if method != "ours":
        map_topic = "/merged_map" if method == "official_shared" else "map"
        return start(launch(
            "coop_goal_nav", "official_explore_then_go.launch",
            explore_map_topic=map_topic, log_dir=directory, goal_greedy="true",
            persistent_exploration="true", blacklist_ttl_sec=60.0,
            min_frontier_size=0.20, goal_aware_explore="false", goal_bias_scale=0.0,
        ), "baseline.log")

    for robot in robots:
        start([sys.executable, str(NAVIGATION / "scripts" / "skeleton_extractor.py"),
               f"_robot_name:={robot}", "_compact_comm_enable:=true",
               "_compact_compression_level:=6", "_compact_heartbeat_hz:=1.0"],
              f"skeleton_{robot}.log")
    start([sys.executable, str(NAVIGATION / "scripts" / "skeleton_merger.py"),
           "_robot_ids:=[" + ", ".join(robots) + "]", "_world_frame:=world",
           "_cache_timeout_sec:=30.0", "_compact_comm_enable:=true",
           "_compact_compression_level:=6"], "skeleton_merger.log")
    xmin, xmax, ymin, ymax = bounds
    return start(launch(
        "coop_goal_nav_v2", "decision_v2.launch", use_actionlib="true",
        compact_comm_enable="true", select_mode="greedy",
        joint_port_assignment_enable="true", joint_reward_model="route_information",
        joint_epoch_sec=2.0, joint_max_age_sec=5.0, bellman_adaptive_enable="false",
        bellman_hysteresis=0.15, bellman_switch_ticks=3, expand_approach_reselect="true",
        goal_port_priority_enable="true", expand_commitment_timeout_sec=60.0,
        arena_x_min=xmin, arena_x_max=xmax, arena_y_min=ymin, arena_y_max=ymax,
        route_min_clearance_m=0.20, route_clearance_escape_min_m=0.25,
        route_clearance_escape_max_m=0.60, guide_execute_enable="true",
        mission_goal_tolerance_m=0.6, use_world_source_odom_for_arrival="true",
    ), "decision.log")


def wait_trial(status_file, processes, horizon, wall_timeout):
    start = time.monotonic()
    last_update = start
    last_elapsed = None
    while time.monotonic() - start < wall_timeout:
        if any(process.poll() is not None for process in processes):
            raise RuntimeError("A required trial process exited. See the trial logs.")
        try:
            with status_file.open(newline="") as stream:
                row = next(csv.DictReader(stream), {})
            elapsed = float(row["elapsed_sim_s"])
            inactive = row["active"] != "1"
            if not inactive and elapsed != last_elapsed:
                last_elapsed = elapsed
                last_update = time.monotonic()
            if row["complete"] == "1":
                return "all_arrived"
            if not inactive and elapsed >= horizon:
                return "sim_time_limit"
            if not inactive and float(row["no_progress_sim_s"]) >= 180:
                return "team_no_progress"
        except (FileNotFoundError, KeyError, TypeError, ValueError):
            pass
        if time.monotonic() - last_update > 120:
            raise RuntimeError("The metrics recorder or simulation clock stalled.")
        time.sleep(1)
    raise RuntimeError(f"The trial exceeded the {wall_timeout:g} s wall-clock limit.")


def run_trial(args):
    scene = SCENARIOS[args.map]
    configuration = scene["configurations"][args.configuration]
    world_relative = scene["world"]
    world = NAVIGATION / "worlds" / world_relative
    world_sha256 = hashlib.sha256(world.read_bytes()).hexdigest()
    trial_id = f"r{args.repeat:02d}"
    directory = args.output.resolve() / args.method / f"{args.map}_{args.configuration}" / trial_id
    robots = tuple(scene["starts"])
    horizon = args.duration if args.duration is not None else scene["deadline_s"]
    yaw = 0.0 if args.map == "unstructured" else YAW_OFFSETS[args.repeat - 1]
    if args.yaw_offset is not None:
        yaw = args.yaw_offset
    xmin, xmax, ymin, ymax = scene["grid_bounds"]
    map_topic = "/merged_map" if args.method == "official_shared" else "map"
    gazebo_args = dict(world_file=world, gui=str(args.gui).lower(), open_rviz="false",
                       show_reference_map="false", ideal_grid_profile="true",
                       ideal_grid_resolution=0.05, ideal_grid_map_rate=2.0,
                       ideal_grid_min_x=xmin, ideal_grid_max_x=xmax, ideal_grid_min_y=ymin,
                       ideal_grid_max_y=ymax, lidar_noise_stddev=0.0,
                       stable_execution_profile="true", configure_navfn_allow_unknown="true",
                       navfn_allow_unknown="false", move_base_planner_frequency=1.0,
                       nav_map_topic=map_topic)
    for robot, (x, y, heading) in scene["starts"].items():
        gazebo_args.update({f"{robot}_x": x, f"{robot}_y": y,
                            f"{robot}_yaw": f"{heading + yaw:.6f}"})
    gazebo = launch("coop_goal_nav", "trapmaze.launch", **gazebo_args)
    if args.dry_run:
        print(json.dumps({"gazebo": gazebo, "world_sha256": world_sha256,
                          "targets": configuration["targets"], "horizon_s": horizon,
                          "method": args.method}, indent=2))
        return

    for program in ("roscore", "roslaunch", "rostopic", "rosservice", "rosparam"):
        if shutil.which(program) is None:
            raise RuntimeError("Source the ROS Noetic and catkin workspace setup.bash first.")
    for port in (args.ros_port, args.gazebo_port):
        with socket.socket() as connection:
            if connection.connect_ex(("127.0.0.1", port)) == 0:
                raise RuntimeError(f"Port {port} is in use. Select another trial port.")
    directory.mkdir(parents=True, exist_ok=False)
    env = os.environ.copy()
    env.pop("ROS_HOSTNAME", None)
    env.update(ROS_IP="127.0.0.1", ROS_MASTER_URI=f"http://127.0.0.1:{args.ros_port}",
               GAZEBO_MASTER_URI=f"http://127.0.0.1:{args.gazebo_port}",
               ROS_LOG_DIR=str(directory / "ros"))
    env.update(ROBOTS=" ".join(robots), ROBOT_LABEL_MODE="paper", GOAL_TOL="0.6",
               FRAME_ID="world", ASSIGN_FAR_TARGETS="false",
               CONNECTION_TIMEOUT="20" if args.method == "ours" else "3",
               PUBLISH_HOLD_SEC="6", PROGRESS_NET_M="0.05", PROGRESS_GOAL_M="0.05",
               COMM_SPECS=communication_specs(args.method, robots))
    for variable, file in (("MISSION_FILE", "missions.csv"), ("OUT", "metrics.csv"),
                           ("STATUS_OUT", "run_status.csv"), ("TRAJECTORY_OUT", "trajectories.csv"),
                           ("COMM_OUT", "comm_topics.csv"), ("COMM_SUMMARY_OUT", "comm_summary.csv")):
        env[variable] = str(directory / file)
    for robot, (x, y) in configuration["targets"].items():
        env[f"{robot.upper()}_MISSION_X"] = str(x)
        env[f"{robot.upper()}_MISSION_Y"] = str(y)
    metadata = {"method": args.method, "map": args.map, "configuration": args.configuration,
                "run": trial_id, "world_sha256": world_sha256, "world": world_relative,
                "evaluation_horizon_s": horizon, "initial_yaw_offset_rad": yaw}
    metadata_path = directory / "run.json"
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Running {args.method} on {args.map}/{args.configuration}. Outputs in {directory}.",
          flush=True)

    processes = []

    def start(command, log_name):
        process = start_process(command, directory, env, log_name)
        processes.append(process)
        return process

    try:
        master = start(["roscore", "-p", str(args.ros_port)], "roscore.log")
        wait_ready(["rosparam", "list"], master, env, 30)
        simulation = start(gazebo, "gazebo.log")
        for robot in robots:
            wait_ready(["rostopic", "echo", "-n1", f"/{robot}/map/info/width"],
                       simulation, env, 75)
        if args.method == "official_shared":
            merger = start(launch("coop_goal_nav", "official_map_merge.launch"), "map_merge.log")
            wait_ready(["rostopic", "echo", "-n1", "/merged_map/info/width"], merger, env, 60)
        wait_ready(["rosservice", "list"], simulation, env, 90,
                   f"/{robots[-1]}/move_base/make_plan")
        method = start_method(start, args.method, robots, configuration["decision_bounds"], directory)
        time.sleep(6)
        recorders = [
            start([sys.executable, "-u", str(EXPERIMENTS / filename)], log)
            for filename, log in (("record_gazebo_metrics.py", "metrics_recorder.log"),
                                  ("record_comm_payload.py", "comm_recorder.log"))
        ]
        time.sleep(2)
        run_command([sys.executable, str(NAVIGATION / "scripts" / "send_missions.py")],
                    directory, env, "mission_send.log", 60)
        stop_reason = wait_trial(directory / "run_status.csv",
                                 [simulation, method] + recorders, horizon, args.wall_limit)
        for process in recorders:
            stop_process(process)
        run_command(["rosparam", "dump", str(directory / "resolved_params.yaml")],
                    directory, env, "resolved_params.log", 20)
    finally:
        for process in reversed(processes):
            stop_process(process)

    run_command([sys.executable, str(EXPERIMENTS / "add_optimal_path.py"), str(world),
                 str(directory / "metrics.csv")],
                directory, env, "optimal_path.log", 240)
    metadata["stop_reason"] = stop_reason
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Finished with {stop_reason}.", flush=True)


def interrupt_trial(_signum, _frame):
    raise KeyboardInterrupt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--map", required=True, choices=SCENARIOS)
    parser.add_argument("--configuration", required=True, choices=("outer", "center", "mixed"))
    parser.add_argument("--method", required=True, choices=METHODS)
    parser.add_argument("--repeat", type=int, choices=range(1, 6), default=1)
    parser.add_argument("--output", type=Path, default=EXPERIMENTS.parent / "results" / "simulation")
    parser.add_argument("--yaw-offset", type=float, help="Override the heading offset in radians.")
    parser.add_argument("--duration", type=float, help="Override simulated duration for a smoke run.")
    parser.add_argument("--wall-limit", type=float, default=3600)
    parser.add_argument("--ros-port", type=int, default=11621)
    parser.add_argument("--gazebo-port", type=int, default=11655)
    parser.add_argument("--gui", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Print the configuration and exit.")
    args = parser.parse_args()
    if not 1024 <= args.ros_port <= 65535 or not 1024 <= args.gazebo_port <= 65535:
        parser.error("Use ROS and Gazebo ports between 1024 and 65535.")
    if args.ros_port == args.gazebo_port:
        parser.error("Use different ROS and Gazebo ports.")
    durations = [args.wall_limit] + ([] if args.duration is None else [args.duration])
    if any(not math.isfinite(value) or value <= 0 for value in durations):
        parser.error("Duration and wall limit must be finite and positive.")
    if args.yaw_offset is not None and not math.isfinite(args.yaw_offset):
        parser.error("Heading offset must be finite.")
    signal.signal(signal.SIGTERM, interrupt_trial)
    try:
        run_trial(args)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        parser.exit(1, f"{error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "Trial interrupted.\n")


if __name__ == "__main__":
    main()
