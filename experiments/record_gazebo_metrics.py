#!/usr/bin/env python3
"""Record one four-robot Gazebo/grid run from mission publication onward.

Besides aggregate metrics, the recorder writes time-stamped raw trajectories so
every experimental run can be replotted without relying on RViz screenshots.
"""

import csv
import math
import os
import threading
import time

import rospy
from nav_msgs.msg import Odometry


ROBOTS = tuple(os.environ.get(
    "ROBOTS", "tb06 tb08 tb10 tb12").split())
ROBOT_LABEL_MODE = os.environ.get("ROBOT_LABEL_MODE", "internal").strip().lower()
PAPER_ROBOT_LABELS = {
    "tb06": "R1", "tb08": "R2", "tb10": "R3", "tb12": "R4",
}
OUT = os.environ.get("OUT", "/tmp/gazebo_metrics.csv")
STATUS_OUT = os.environ.get(
    "STATUS_OUT", os.path.splitext(OUT)[0] + "_status.csv")
MISSION_FILE = os.environ.get(
    "MISSION_FILE", "/tmp/mission_assignment.csv")
GOAL_TOL = float(os.environ.get("GOAL_TOL", "0.6"))
MAX_STEP_M = float(os.environ.get("MAX_ODOM_STEP_M", "0.75"))
TRAJECTORY_OUT = os.environ.get(
    "TRAJECTORY_OUT",
    os.path.join(os.path.dirname(OUT), "trajectories.csv"))
TRAJECTORY_SAMPLE_M = float(os.environ.get("TRAJECTORY_SAMPLE_M", "0.05"))
# A watchdog progress event must be larger than normal Gazebo odometry jitter.
# These thresholds affect only run termination; they do not filter the saved
# trajectory or the path-length metric.
PROGRESS_NET_M = float(os.environ.get("PROGRESS_NET_M", "0.05"))
PROGRESS_GOAL_M = float(os.environ.get("PROGRESS_GOAL_M", "0.05"))


def display_robot_name(name):
    """Keep ROS topic names internal while allowing paper-safe CSV labels."""
    if ROBOT_LABEL_MODE == "paper":
        return PAPER_ROBOT_LABELS.get(name, name)
    return name


class RobotRecord:
    def __init__(self, name):
        self.name = name
        self.goal = None
        self.latest_pose = None
        self.start = None
        self.last_path_pose = None
        self.path_m = 0.0
        self.min_dist = float("inf")
        self.arrived = False
        self.arrival_sim_s = None
        self.arrival_wall_s = None
        self.trajectory = []
        self.last_trajectory_pose = None
        self.current_dist = None
        self.progress_anchor_pose = None
        self.progress_goal_mark_dist = None


class GazeboMetricsRecorder:
    def __init__(self):
        self.records = {name: RobotRecord(name) for name in ROBOTS}
        self.active = False
        self.finalized = False
        self.t0_sim = None
        self.t0_wall = None
        self._final_elapsed = None
        # Timer dumps and rospy's shutdown callback run on different callback
        # threads.  Serialize file replacement so the shutdown snapshot
        # (active=0) cannot be overwritten by an already-running timer dump.
        self._dump_lock = threading.RLock()
        self.last_progress_sim_s = 0.0
        self.progress_events = 0
        for name in ROBOTS:
            rospy.Subscriber(
                "/{}/odom".format(name), Odometry,
                self._odom_cb, callback_args=name, queue_size=100)
        rospy.Timer(rospy.Duration(0.25), self._poll_missions)
        rospy.Timer(rospy.Duration(1.0), self._dump)
        rospy.on_shutdown(self._finalize)
        rospy.loginfo(
            "[gazebo-recorder] waiting for %s; out=%s",
            MISSION_FILE, OUT)

    def _odom_cb(self, msg, name):
        rec = self.records[name]
        pose = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y))
        rec.latest_pose = pose
        if not self.active:
            return
        if rec.start is None:
            rec.start = pose
            rec.last_path_pose = pose
        elif rec.last_path_pose is not None:
            step = math.hypot(
                pose[0] - rec.last_path_pose[0],
                pose[1] - rec.last_path_pose[1])
            # Ignore reset/teleport discontinuities, but retain normal Gazebo
            # odometry samples and in-place rotations (zero translation).
            # Freeze the reported path length at the first arrival.  The raw
            # trajectory below deliberately continues so post-arrival drift or
            # collisions remain available for execution-layer diagnosis.
            if step <= MAX_STEP_M and not rec.arrived:
                rec.path_m += step
            rec.last_path_pose = pose
        if rec.goal is None:
            return
        distance = math.hypot(
            pose[0] - rec.goal[0], pose[1] - rec.goal[1])
        rec.current_dist = distance
        rec.min_dist = min(rec.min_dist, distance)
        if not rec.arrived and distance <= GOAL_TOL:
            rec.arrived = True
            rec.arrival_sim_s = max(
                0.0, rospy.Time.now().to_sec() - self.t0_sim)
            rec.arrival_wall_s = max(
                0.0, time.monotonic() - self.t0_wall)
            rospy.loginfo(
                "[gazebo-recorder] %s ARRIVED sim=%.1fs wall=%.1fs path=%.2fm",
                name, rec.arrival_sim_s, rec.arrival_wall_s, rec.path_m)
            self._mark_progress(rec.arrival_sim_s)
        elif not rec.arrived:
            self._track_pending_progress(rec, pose)
        if (rec.last_trajectory_pose is None
                or math.hypot(
                    pose[0] - rec.last_trajectory_pose[0],
                    pose[1] - rec.last_trajectory_pose[1]) >= TRAJECTORY_SAMPLE_M
                or (rec.arrived and rec.trajectory
                    and not rec.trajectory[-1][4])):
            sim_s, wall_s = self._elapsed()
            rec.trajectory.append(
                (sim_s, wall_s, pose[0], pose[1], rec.arrived))
            rec.last_trajectory_pose = pose

    def _mark_progress(self, sim_s):
        """Record a substantive event from a robot that was still pending."""
        self.last_progress_sim_s = max(self.last_progress_sim_s, sim_s)
        self.progress_events += 1

    def _track_pending_progress(self, rec, pose):
        """Reject millimetre jitter while accepting real motion or goal gain.

        Net displacement is measured from a per-robot anchor rather than by
        summing odometry steps.  Goal progress is measured against the best
        distance at the previous goal-progress event, so moving away and back
        to the same point does not masquerade as renewed goal improvement.
        """
        if rec.progress_anchor_pose is None:
            rec.progress_anchor_pose = pose
        if rec.progress_goal_mark_dist is None:
            rec.progress_goal_mark_dist = rec.min_dist

        net_m = math.hypot(
            pose[0] - rec.progress_anchor_pose[0],
            pose[1] - rec.progress_anchor_pose[1])
        goal_gain_m = max(0.0, rec.progress_goal_mark_dist - rec.min_dist)
        moved = PROGRESS_NET_M > 0.0 and net_m >= PROGRESS_NET_M
        improved = PROGRESS_GOAL_M > 0.0 and goal_gain_m >= PROGRESS_GOAL_M
        if not (moved or improved):
            return

        sim_s, _wall_s = self._elapsed()
        self._mark_progress(sim_s)
        if moved:
            rec.progress_anchor_pose = pose
        if improved:
            rec.progress_goal_mark_dist = rec.min_dist

    def _poll_missions(self, _event):
        with self._dump_lock:
            if (self.active or self.finalized
                    or not os.path.isfile(MISSION_FILE)):
                return
            goals = {}
            try:
                with open(MISSION_FILE, newline="") as stream:
                    for row in csv.DictReader(stream):
                        name = row.get("robot", "").strip()
                        if name in self.records:
                            goals[name] = (
                                float(row["goal_x"]), float(row["goal_y"]))
            except (OSError, ValueError, KeyError):
                return
            if any(name not in goals for name in ROBOTS):
                return
            self.t0_sim = rospy.Time.now().to_sec()
            self.t0_wall = time.monotonic()
            for name, rec in self.records.items():
                rec.goal = goals[name]
                if rec.latest_pose is not None:
                    rec.start = rec.latest_pose
                    rec.last_path_pose = rec.latest_pose
                    rec.last_trajectory_pose = rec.latest_pose
                    rec.progress_anchor_pose = rec.latest_pose
                    rec.current_dist = math.hypot(
                        rec.latest_pose[0] - rec.goal[0],
                        rec.latest_pose[1] - rec.goal[1])
                    rec.min_dist = min(rec.min_dist, rec.current_dist)
                    rec.progress_goal_mark_dist = rec.min_dist
                    rec.trajectory.append(
                        (0.0, 0.0, rec.latest_pose[0], rec.latest_pose[1], False))
            self.active = True
            rospy.loginfo(
                "[gazebo-recorder] mission clock started sim=%.3f",
                self.t0_sim)

    def _elapsed(self):
        if not self.active:
            return self._final_elapsed or (0.0, 0.0)
        return (
            max(0.0, rospy.Time.now().to_sec() - self.t0_sim),
            max(0.0, time.monotonic() - self.t0_wall))

    def _finalize(self):
        """Write one terminal snapshot after preserving elapsed run time."""
        with self._dump_lock:
            if not self.finalized:
                self._final_elapsed = self._elapsed()
                self.finalized = True
                self.active = False
            self._dump()

    @staticmethod
    def _ensure_parent(path):
        parent = os.path.dirname(path)
        if parent:
            os.makedirs(parent, exist_ok=True)

    def _dump(self, _event=None):
        with self._dump_lock:
            self._ensure_parent(OUT)
            elapsed_sim, elapsed_wall = self._elapsed()
            with open(OUT, "w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([
                    "robot", "goal_x", "goal_y", "start_x", "start_y",
                    "arrived", "time_s", "path_m", "straight_m",
                    "path_ratio", "min_dist", "wall_time_s"])
                for name in ROBOTS:
                    rec = self.records[name]
                    goal = rec.goal
                    start = rec.start
                    straight = (
                        math.hypot(goal[0] - start[0], goal[1] - start[1])
                        if goal is not None and start is not None else None)
                    ratio = (
                        rec.path_m / straight
                        if rec.arrived and straight and straight > 1e-9 else None)
                    writer.writerow([
                        display_robot_name(name),
                        "{:.4f}".format(goal[0]) if goal else "",
                        "{:.4f}".format(goal[1]) if goal else "",
                        "{:.4f}".format(start[0]) if start else "",
                        "{:.4f}".format(start[1]) if start else "",
                        int(rec.arrived),
                        "{:.3f}".format(rec.arrival_sim_s)
                        if rec.arrival_sim_s is not None else "",
                        "{:.3f}".format(rec.path_m),
                        "{:.3f}".format(straight)
                        if straight is not None else "",
                        "{:.3f}".format(ratio)
                        if ratio is not None else "",
                        "{:.3f}".format(rec.min_dist)
                        if rec.min_dist != float("inf") else "",
                        "{:.3f}".format(rec.arrival_wall_s)
                        if rec.arrival_wall_s is not None else "",
                    ])
            self._ensure_parent(STATUS_OUT)
            with open(STATUS_OUT, "w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([
                    "active", "elapsed_sim_s", "elapsed_wall_s",
                    "arrived", "total", "complete", "pending",
                    "last_progress_sim_s", "no_progress_sim_s",
                    "pending_max_net_m", "pending_max_goal_improvement_m",
                    "progress_events"])
                arrived = sum(
                    1 for rec in self.records.values() if rec.arrived)
                pending_records = [
                    rec for rec in self.records.values() if not rec.arrived]
                pending_net_m = max([
                    math.hypot(
                        rec.latest_pose[0] - rec.progress_anchor_pose[0],
                        rec.latest_pose[1] - rec.progress_anchor_pose[1])
                    for rec in pending_records
                    if (rec.latest_pose is not None
                        and rec.progress_anchor_pose is not None)
                ] or [0.0])
                pending_goal_improvement_m = max([
                    max(0.0, rec.progress_goal_mark_dist - rec.min_dist)
                    for rec in pending_records
                    if (rec.progress_goal_mark_dist is not None
                        and rec.min_dist != float("inf"))
                ] or [0.0])
                no_progress_sim_s = max(
                    0.0, elapsed_sim - self.last_progress_sim_s)
                writer.writerow([
                    int(self.active), "{:.3f}".format(elapsed_sim),
                    "{:.3f}".format(elapsed_wall), arrived, len(ROBOTS),
                    int(arrived == len(ROBOTS)), len(pending_records),
                    "{:.3f}".format(self.last_progress_sim_s),
                    "{:.3f}".format(no_progress_sim_s),
                    "{:.3f}".format(pending_net_m),
                    "{:.3f}".format(pending_goal_improvement_m),
                    self.progress_events])

            self._ensure_parent(TRAJECTORY_OUT)
            with open(TRAJECTORY_OUT, "w", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow([
                    "robot", "sim_time_s", "wall_time_s", "x", "y",
                    "arrived_at_sample"])
                for name in ROBOTS:
                    for sim_s, wall_s, x, y, arrived_at_sample in self.records[name].trajectory:
                        writer.writerow([
                            display_robot_name(name), "{:.3f}".format(sim_s),
                            "{:.3f}".format(wall_s), "{:.4f}".format(x),
                            "{:.4f}".format(y), int(arrived_at_sample)])


def main():
    rospy.init_node("gazebo_metrics_recorder", anonymous=True)
    GazeboMetricsRecorder()
    rospy.spin()


if __name__ == "__main__":
    main()
