#!/usr/bin/env python3
"""Run target-directed frontier exploration, then hand over to the mission.

This node deliberately contains no frontier detector or frontier score.  It
starts ``explore_lite/explore`` after all four missions have arrived.  In the
fair target-greedy mode, Explore Lite ranks its reachable frontiers by distance
to the assigned mission, retries temporarily failed frontiers after a finite
blacklist interval, and never terminates permanently merely because all current
candidates failed.  Once the mission is connected to the robot by known free
space on the baseline map, it stops exploration and sends the mission through
the move_base action interface.  A failed direct action resumes exploration.
"""

import math
import os
import signal
import subprocess
from collections import deque

import actionlib
import rospy
from actionlib_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from move_base_msgs.msg import MoveBaseAction, MoveBaseGoal
from nav_msgs.msg import OccupancyGrid, Odometry
from std_msgs.msg import String


ROBOTS = ("tb06", "tb08", "tb10", "tb12")


class OfficialThenGoSupervisor:
    def __init__(self):
        self.robot = str(rospy.get_param("~robot", "tb06")).strip("/")
        self.map_topic = str(rospy.get_param(
            "~explore_map_topic", "map"))
        self.map_updates_topic = str(rospy.get_param(
            "~explore_map_updates_topic",
            "/merged_map_updates" if self.map_topic.startswith("/") else
            "map_updates"))
        self.log_dir = str(rospy.get_param("~log_dir", "/tmp"))
        self.check_period = float(rospy.get_param("~check_period_sec", 1.0))
        self.reached_tol = float(rospy.get_param("~reached_tol_m", 0.60))
        self.retry_sec = float(rospy.get_param("~direct_retry_sec", 5.0))
        self.plan_probe_sec = float(rospy.get_param("~plan_probe_sec", 6.0))
        self.direct_stall_sec = max(10.0, float(rospy.get_param(
            "~direct_stall_sec", 30.0)))
        self.direct_motion_m = max(0.10, float(rospy.get_param(
            "~direct_motion_m", 0.35)))

        self.planner_frequency = float(rospy.get_param(
            "~planner_frequency", 0.33))
        self.progress_timeout = float(rospy.get_param(
            "~progress_timeout", 30.0))
        self.potential_scale = float(rospy.get_param(
            "~potential_scale", 3.0))
        self.gain_scale = float(rospy.get_param("~gain_scale", 1.0))
        self.min_frontier_size = float(rospy.get_param(
            "~min_frontier_size", 0.5))
        self.goal_aware_explore = bool(rospy.get_param(
            "~goal_aware_explore", False))
        self.goal_bias_scale = max(0.0, float(rospy.get_param(
            "~goal_bias_scale", 0.25)))
        self.goal_greedy = bool(rospy.get_param("~goal_greedy", False))
        self.persistent_exploration = bool(rospy.get_param(
            "~persistent_exploration", False))
        self.blacklist_ttl = max(0.0, float(rospy.get_param(
            "~blacklist_ttl_sec", 60.0)))

        self.missions = {}
        self.pose = None
        self.map_msg = None
        self.explore_proc = None
        self.explore_log = None
        self.direct_active = False
        self.direct_cancel_pending = False
        self.direct_checkpoint_pose = None
        self.direct_best_goal_distance = float("inf")
        self.direct_last_progress = rospy.Time(0)
        self.last_direct_send = rospy.Time(0)
        self.last_plan_probe = rospy.Time(0)
        self.direct_retry_after = rospy.Time(0)
        self.phase = "WAIT_MISSIONS"

        self.state_pub = rospy.Publisher(
            "official_baseline/state", String, queue_size=1, latch=True)
        rospy.Subscriber("odom", Odometry, self._odom_cb, queue_size=20)
        rospy.Subscriber(
            self.map_topic, OccupancyGrid, self._map_cb, queue_size=1)
        # Subscribe to every mission, matching the four-way synchronization
        # contract used by send_missions.py.  Only this robot's mission is acted
        # upon.
        for rid in ROBOTS:
            rospy.Subscriber(
                "/{}/mission_goal".format(rid), PoseStamped,
                lambda msg, rr=rid: self._mission_cb(rr, msg), queue_size=1)

        self.move_client = actionlib.SimpleActionClient(
            "move_base", MoveBaseAction)

        self._publish_phase("WAIT_MISSIONS")
        rospy.on_shutdown(self._shutdown)
        rospy.Timer(rospy.Duration(max(0.2, self.check_period)), self._tick)
        rospy.loginfo(
            "[official-then-go %s] supervisor ready map=%s",
            self.robot, rospy.resolve_name(self.map_topic))

    def _publish_phase(self, phase):
        if phase != self.phase:
            rospy.loginfo(
                "[official-then-go %s] %s -> %s",
                self.robot, self.phase, phase)
        self.phase = phase
        self.state_pub.publish(String(data=phase))

    def _mission_cb(self, rid, msg):
        self.missions[rid] = (
            float(msg.pose.position.x), float(msg.pose.position.y))

    def _odom_cb(self, msg):
        self.pose = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y))

    def _map_cb(self, msg):
        self.map_msg = msg

    def _own_goal(self):
        return self.missions.get(self.robot)

    def _goal_cell_known_free(self):
        goal = self._own_goal()
        msg = self.map_msg
        if goal is None or msg is None or msg.info.resolution <= 0.0:
            return False
        u = int(math.floor(
            (goal[0] - msg.info.origin.position.x) / msg.info.resolution))
        v = int(math.floor(
            (goal[1] - msg.info.origin.position.y) / msg.info.resolution))
        if not (0 <= u < msg.info.width and 0 <= v < msg.info.height):
            return False
        value = msg.data[v * msg.info.width + u]
        return 0 <= value < 65

    def _mission_known_free_path(self):
        """Check connectivity without querying move_base during an active goal."""
        if not self._goal_cell_known_free() or self.pose is None:
            return False
        msg = self.map_msg
        width, height = msg.info.width, msg.info.height
        res = msg.info.resolution
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y
        sx = int(math.floor((self.pose[0] - ox) / res))
        sy = int(math.floor((self.pose[1] - oy) / res))
        goal = self._own_goal()
        gx = int(math.floor((goal[0] - ox) / res))
        gy = int(math.floor((goal[1] - oy) / res))
        if not (0 <= sx < width and 0 <= sy < height):
            return False
        free = lambda x, y: 0 <= msg.data[y * width + x] < 65
        if not free(sx, sy):
            # A robot may occupy a cell marked by sensor/raster noise.
            seeds = [(sx + dx, sy + dy) for dx in range(-3, 4)
                     for dy in range(-3, 4)
                     if 0 <= sx + dx < width and 0 <= sy + dy < height
                     and free(sx + dx, sy + dy)]
            if not seeds:
                return False
            sx, sy = min(seeds, key=lambda p:
                         (p[0] - sx) ** 2 + (p[1] - sy) ** 2)
        start = sy * width + sx
        target = gy * width + gx
        visited = bytearray(width * height)
        visited[start] = 1
        queue = deque([start])
        while queue:
            idx = queue.popleft()
            if idx == target:
                return True
            x, y = idx % width, idx // width
            for nx, ny in ((x - 1, y), (x + 1, y),
                           (x, y - 1), (x, y + 1)):
                if not (0 <= nx < width and 0 <= ny < height):
                    continue
                nxt = ny * width + nx
                if not visited[nxt] and free(nx, ny):
                    visited[nxt] = 1
                    queue.append(nxt)
        return False

    def _mission_reached(self):
        goal = self._own_goal()
        return bool(
            goal is not None and self.pose is not None and
            math.hypot(self.pose[0] - goal[0], self.pose[1] - goal[1])
            <= self.reached_tol)

    def _start_official_explore(self):
        if self.explore_proc is not None:
            return
        os.makedirs(self.log_dir, exist_ok=True)
        log_path = os.path.join(
            self.log_dir, "official_explore_{}.log".format(self.robot))
        self.explore_log = open(log_path, "ab", buffering=0)
        command = [
            "rosrun", "explore_lite", "explore",
            "__ns:=/{}".format(self.robot),
            "__name:=official_explore",
            "_robot_base_frame:={}/base_link".format(self.robot),
            "_costmap_topic:={}".format(self.map_topic),
            "_costmap_updates_topic:={}".format(self.map_updates_topic),
            "_visualize:=false",
            "_planner_frequency:={}".format(self.planner_frequency),
            "_progress_timeout:={}".format(self.progress_timeout),
            "_potential_scale:={}".format(self.potential_scale),
            "_orientation_scale:=0.0",
            "_gain_scale:={}".format(self.gain_scale),
            "_min_frontier_size:={}".format(self.min_frontier_size),
            "_goal_greedy:={}".format(
                str(self.goal_greedy).lower()),
            "_persistent_exploration:={}".format(
                str(self.persistent_exploration).lower()),
            "_blacklist_ttl:={}".format(self.blacklist_ttl),
        ]
        if self.goal_aware_explore or self.goal_greedy:
            own_goal = self._own_goal()
            if own_goal is None:
                raise RuntimeError(
                    "target-directed exploration requires the assigned mission")
            command.extend([
                "_goal_bias_scale:={}".format(self.goal_bias_scale),
                "_mission_goal_frame:=world",
                "_mission_goal_x:={:.6f}".format(own_goal[0]),
                "_mission_goal_y:={:.6f}".format(own_goal[1]),
            ])
        self.explore_proc = subprocess.Popen(
            command, stdout=self.explore_log, stderr=subprocess.STDOUT,
            start_new_session=True)
        self._publish_phase("EXPLORE")
        rospy.loginfo(
            "[official-then-go %s] explore_lite pid=%d goal_greedy=%s "
            "persistent=%s blacklist_ttl=%.1f goal_bias=%.3f log=%s",
            self.robot, self.explore_proc.pid, self.goal_greedy,
            self.persistent_exploration, self.blacklist_ttl,
            self.goal_bias_scale if self.goal_aware_explore else 0.0,
            log_path)

    def _stop_official_explore(self):
        proc = self.explore_proc
        if proc is None:
            return
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGINT)
                proc.wait(timeout=5.0)
            except (ProcessLookupError, subprocess.TimeoutExpired):
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                    proc.wait(timeout=2.0)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        self.explore_proc = None
        if self.explore_log is not None:
            self.explore_log.close()
            self.explore_log = None

    def _send_direct_goal(self):
        goal_xy = self._own_goal()
        if goal_xy is None:
            return False
        if not self.move_client.wait_for_server(rospy.Duration(2.0)):
            rospy.logwarn_throttle(
                5.0, "[official-then-go %s] move_base action unavailable",
                self.robot)
            return False
        goal = MoveBaseGoal()
        goal.target_pose.header.stamp = rospy.Time.now()
        goal.target_pose.header.frame_id = "world"
        goal.target_pose.pose.position.x = goal_xy[0]
        goal.target_pose.pose.position.y = goal_xy[1]
        goal.target_pose.pose.orientation.w = 1.0
        self.direct_active = True
        self.direct_cancel_pending = False
        self.last_direct_send = rospy.Time.now()
        self.direct_last_progress = self.last_direct_send
        self.direct_checkpoint_pose = self.pose
        self.direct_best_goal_distance = (
            math.hypot(self.pose[0] - goal_xy[0], self.pose[1] - goal_xy[1])
            if self.pose is not None else float("inf"))
        self.move_client.send_goal(goal, done_cb=self._direct_done)
        self._publish_phase("THEN_GO")
        rospy.loginfo(
            "[official-then-go %s] direct mission sent (%.3f, %.3f)",
            self.robot, goal_xy[0], goal_xy[1])
        return True

    def _direct_done(self, status, _result):
        self.direct_active = False
        was_stalled = self.direct_cancel_pending
        self.direct_cancel_pending = False
        if status == GoalStatus.SUCCEEDED or self._mission_reached():
            self._publish_phase("DONE")
            return
        if rospy.is_shutdown():
            return
        rospy.logwarn(
            "[official-then-go %s] direct action ended status=%d; resuming exploration",
            self.robot, status)
        self.direct_retry_after = rospy.Time.now() + rospy.Duration(
            45.0 if was_stalled else 15.0)
        self._start_official_explore()

    def _tick(self, _event):
        if self._mission_reached():
            self._stop_official_explore()
            self._publish_phase("DONE")
            return

        if self.phase == "WAIT_MISSIONS":
            if all(rid in self.missions for rid in ROBOTS):
                self._publish_phase("WAIT_MAP")
            else:
                return

        if self.phase == "WAIT_MAP":
            if self.map_msg is not None and self.pose is not None:
                self._start_official_explore()
            return

        if self.phase == "EXPLORE":
            now = rospy.Time.now()
            if (self._goal_cell_known_free() and
                    now >= self.direct_retry_after and
                    (now - self.last_plan_probe).to_sec() >= self.plan_probe_sec):
                self.last_plan_probe = now
                if not self._mission_known_free_path():
                    return
                self._stop_official_explore()
                # Explicitly cancel the former client's goal.  The new action
                # then preempts any late status from Explore Lite cleanly.
                self.move_client.cancel_all_goals()
                rospy.loginfo(
                    "[official-then-go %s] mission connected by known free space",
                    self.robot)
                if not self._send_direct_goal():
                    self._start_official_explore()
            return

        if self.phase == "THEN_GO":
            now = rospy.Time.now()
            if self.direct_active:
                if self.pose is not None and self.direct_checkpoint_pose is not None:
                    moved = math.hypot(
                        self.pose[0] - self.direct_checkpoint_pose[0],
                        self.pose[1] - self.direct_checkpoint_pose[1])
                    goal_xy = self._own_goal()
                    remaining = math.hypot(
                        self.pose[0] - goal_xy[0],
                        self.pose[1] - goal_xy[1])
                    if (moved >= self.direct_motion_m or
                            remaining <= self.direct_best_goal_distance - 0.15):
                        self.direct_checkpoint_pose = self.pose
                        self.direct_best_goal_distance = min(
                            remaining, self.direct_best_goal_distance)
                        self.direct_last_progress = now
                if (not self.direct_cancel_pending and
                        (now - self.direct_last_progress).to_sec() >=
                        self.direct_stall_sec):
                    rospy.logwarn(
                        "[official-then-go %s] direct action stalled for %.1fs; "
                        "resuming frontier exploration", self.robot,
                        self.direct_stall_sec)
                    self.direct_cancel_pending = True
                    self.move_client.cancel_goal()
                return
            if not self.direct_cancel_pending and (
                    now - self.last_direct_send).to_sec() >= self.retry_sec:
                self._send_direct_goal()

    def _shutdown(self):
        try:
            self.move_client.cancel_all_goals()
        except Exception:
            pass
        self._stop_official_explore()


def main():
    rospy.init_node("official_then_go_supervisor")
    OfficialThenGoSupervisor()
    rospy.spin()


if __name__ == "__main__":
    main()
