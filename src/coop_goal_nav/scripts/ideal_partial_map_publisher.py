#!/usr/bin/env python3
"""Reveal a Gazebo world's occupancy only along each robot's true-pose rays.

The complete world grid remains private to this process.  Every robot receives
an independent, initially unknown OccupancyGrid; only ray-visible cells are
copied from the world grid.  Gazebo's world-source odometry supplies the pose,
and move_base/TEB still executes all motion in Gazebo.
"""

import math
import threading

import numpy as np
import rospy
from nav_msgs.msg import OccupancyGrid, Odometry

from reference_map_publisher import ReferenceMapPublisher


class IdealPartialMapPublisher:
    def __init__(self):
        if rospy.get_param("~publish_map", True):
            raise RuntimeError("ideal map source must keep its true grid private")
        source = ReferenceMapPublisher()
        self.truth = source.grid
        self.width = source.width
        self.height = source.height
        self.resolution = source.resolution
        self.min_x = source.min_x
        self.min_y = source.min_y
        self.range_m = float(rospy.get_param("~lidar_range", 6.0))
        self.samples = int(rospy.get_param("~lidar_samples", 360))
        self.ray_step = float(rospy.get_param("~ray_step", self.resolution * 0.5))
        self.rate_hz = float(rospy.get_param("~map_rate", 2.0))
        self.robots = [str(name).strip("/") for name in
                       rospy.get_param("~robots", ["tb06", "tb08", "tb10", "tb12"])]
        if not self.robots or self.range_m <= 0 or self.samples < 8 or self.ray_step <= 0 or self.rate_hz <= 0:
            raise ValueError("invalid ideal-map sensor or robot parameters")

        self.lock = threading.RLock()
        self.poses = {}
        self.maps = {name: np.full(self.truth.shape, -1, dtype=np.int8)
                     for name in self.robots}
        self.published = set()
        self.publishers = {}
        self.subscribers = []
        self.directions = [
            (math.cos(2.0 * math.pi * i / self.samples),
             math.sin(2.0 * math.pi * i / self.samples))
            for i in range(self.samples)
        ]
        for name in self.robots:
            self.publishers[name] = rospy.Publisher(
                "/{}/map".format(name), OccupancyGrid, queue_size=1, latch=True)
            self.subscribers.append(rospy.Subscriber(
                "/{}/odom".format(name), Odometry,
                self._odom_cb, callback_args=name, queue_size=1))
        rospy.Timer(rospy.Duration(1.0 / self.rate_hz), self._tick)
        rospy.loginfo(
            "[ideal_partial_map] %dx%d %.3fm; rays=%d range=%.2fm; robot maps private",
            self.width, self.height, self.resolution, self.samples, self.range_m)

    def _odom_cb(self, msg, name):
        # The trapmaze Gazebo model explicitly uses odometrySource=world.
        with self.lock:
            self.poses[name] = (float(msg.pose.pose.position.x),
                                float(msg.pose.pose.position.y))

    def _cell(self, x, y):
        return (int(math.floor((x - self.min_x) / self.resolution)),
                int(math.floor((y - self.min_y) / self.resolution)))

    def _reveal(self, name, x, y):
        observed = self.maps[name]
        changed = False
        start_u, start_v = self._cell(x, y)
        if not (0 <= start_u < self.width and 0 <= start_v < self.height):
            return False
        max_steps = int(math.ceil(self.range_m / self.ray_step))
        for dx, dy in self.directions:
            last = None
            for step in range(max_steps + 1):
                distance = min(step * self.ray_step, self.range_m)
                u, v = self._cell(x + distance * dx, y + distance * dy)
                if not (0 <= u < self.width and 0 <= v < self.height):
                    break
                if last == (u, v):
                    continue
                last = (u, v)
                truth_value = self.truth[v, u]
                if observed[v, u] != truth_value:
                    observed[v, u] = truth_value
                    changed = True
                if truth_value >= 100:
                    break
        return changed

    def _message(self, name):
        msg = OccupancyGrid()
        msg.header.stamp = rospy.Time.now()
        msg.header.frame_id = name + "/map"
        msg.info.map_load_time = msg.header.stamp
        msg.info.resolution = self.resolution
        msg.info.width = self.width
        msg.info.height = self.height
        msg.info.origin.position.x = self.min_x
        msg.info.origin.position.y = self.min_y
        msg.info.origin.orientation.w = 1.0
        msg.data = self.maps[name].reshape(-1).tolist()
        return msg

    def _tick(self, _event):
        with self.lock:
            poses = dict(self.poses)
        for name, pose in poses.items():
            if self._reveal(name, pose[0], pose[1]) or name not in self.published:
                self.publishers[name].publish(self._message(name))
                self.published.add(name)


if __name__ == "__main__":
    rospy.init_node("ideal_partial_map_publisher")
    IdealPartialMapPublisher()
    rospy.spin()
