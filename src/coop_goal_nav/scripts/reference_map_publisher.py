#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Publish a Gazebo world's collision geometry as a display-only occupancy map.

The rasterization intentionally matches scripts/sim/grid_simulator.py so Gazebo
and the lightweight simulator show the same ground-truth maze background.
"""

import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import rospy
from nav_msgs.msg import OccupancyGrid


FREE = 0
OCCUPIED = 100


def parse_pose(element):
    if element is None or not element.text:
        return [0.0] * 6
    values = [float(value) for value in element.text.strip().split()]
    values += [0.0] * (6 - len(values))
    return values[:6]


def compose_2d(parent, child):
    px, py, parent_yaw = parent
    cx, cy, _cz, _roll, _pitch, child_yaw = child
    cos_yaw = math.cos(parent_yaw)
    sin_yaw = math.sin(parent_yaw)
    return (
        px + cos_yaw * cx - sin_yaw * cy,
        py + sin_yaw * cx + cos_yaw * cy,
        parent_yaw + child_yaw,
    )


class ReferenceMapPublisher:
    def __init__(self):
        world_file = os.path.expanduser(rospy.get_param("~world_file"))
        self.topic = rospy.get_param("~topic", "/reference_map")
        self.frame_id = rospy.get_param("~frame_id", "world").lstrip("/")
        self.resolution = float(rospy.get_param("~resolution", 0.05))
        self.min_x = float(rospy.get_param("~min_x", -13.5))
        self.max_x = float(rospy.get_param("~max_x", 12.5))
        self.min_y = float(rospy.get_param("~min_y", -13.0))
        self.max_y = float(rospy.get_param("~max_y", 13.2))
        self.wall_inflate = float(rospy.get_param("~wall_inflate", 0.05))
        self.robot_radius = float(rospy.get_param("~robot_radius", 0.05))
        # Collision boxes whose bottom edge is at or above this height are
        # door/window lintels: the robot and its 2D lidar (z~0.07 m) pass under
        # them, so they must not be projected into the 2D occupancy grid.
        # Full-height walls start at z=0 and are unaffected.
        self.obstacle_top_m = float(rospy.get_param("~obstacle_top_m", 0.30))
        self.publish_map = bool(rospy.get_param("~publish_map", True))

        if not os.path.isfile(world_file):
            raise RuntimeError("world file not found: {}".format(world_file))
        if self.resolution <= 0.0 or self.max_x <= self.min_x or self.max_y <= self.min_y:
            raise RuntimeError("invalid reference-map resolution or bounds")

        self.width = int(math.ceil((self.max_x - self.min_x) / self.resolution))
        self.height = int(math.ceil((self.max_y - self.min_y) / self.resolution))
        self.grid = np.full((self.height, self.width), FREE, dtype=np.int16)

        boxes = self._read_collision_boxes(world_file)
        for box in boxes:
            self._rasterize_box(box)
        self._inflate_obstacles()

        self.publisher = None
        if self.publish_map:
            self.publisher = rospy.Publisher(self.topic, OccupancyGrid, queue_size=1, latch=True)
            self.publisher.publish(self._make_message())
        rospy.loginfo(
            "[reference_map] published %s from %s: %dx%d, res=%.3f, boxes=%d, frame=%s",
            self.topic, world_file, self.width, self.height, self.resolution,
            len(boxes), self.frame_id)

    def _read_collision_boxes(self, world_file):
        root = ET.parse(world_file).getroot()
        boxes = []
        for model in root.findall(".//model"):
            if model.attrib.get("name", "") == "ground_plane":
                continue
            model_pose = parse_pose(model.find("pose"))
            model_tf = (model_pose[0], model_pose[1], model_pose[5])
            for link in model.findall("link"):
                link_pose = parse_pose(link.find("pose"))
                link_tf = compose_2d(model_tf, link_pose)
                for collision in link.findall("collision"):
                    size_element = collision.find("./geometry/box/size")
                    if size_element is None or not size_element.text:
                        continue
                    size_x, size_y, size_z = [
                        float(value) for value in size_element.text.strip().split()[:3]
                    ]
                    if size_z < 0.2:
                        continue
                    collision_pose = parse_pose(collision.find("pose"))
                    center_z = model_pose[2] + link_pose[2] + collision_pose[2]
                    if center_z - 0.5 * size_z >= self.obstacle_top_m:
                        # Overhead lintel: the opening below stays traversable.
                        continue
                    collision_tf = compose_2d(link_tf, collision_pose)
                    boxes.append((collision_tf[0], collision_tf[1], collision_tf[2],
                                  size_x, size_y))
        return boxes

    def _world_to_cell(self, x, y):
        u = int(math.floor((x - self.min_x) / self.resolution))
        v = int(math.floor((y - self.min_y) / self.resolution))
        return (
            min(max(u, 0), self.width - 1),
            min(max(v, 0), self.height - 1),
        )

    def _rasterize_box(self, box):
        center_x, center_y, yaw, size_x, size_y = box
        size_x += 2.0 * self.wall_inflate
        size_y += 2.0 * self.wall_inflate
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)

        corners = []
        for local_x in (-size_x / 2.0, size_x / 2.0):
            for local_y in (-size_y / 2.0, size_y / 2.0):
                corners.append((
                    center_x + cos_yaw * local_x - sin_yaw * local_y,
                    center_y + sin_yaw * local_x + cos_yaw * local_y,
                ))
        u0, v0 = self._world_to_cell(min(point[0] for point in corners),
                                     min(point[1] for point in corners))
        u1, v1 = self._world_to_cell(max(point[0] for point in corners),
                                     max(point[1] for point in corners))

        for v in range(max(0, v0 - 1), min(self.height, v1 + 2)):
            world_y = self.min_y + (v + 0.5) * self.resolution
            for u in range(max(0, u0 - 1), min(self.width, u1 + 2)):
                world_x = self.min_x + (u + 0.5) * self.resolution
                delta_x = world_x - center_x
                delta_y = world_y - center_y
                local_x = cos_yaw * delta_x + sin_yaw * delta_y
                local_y = -sin_yaw * delta_x + cos_yaw * delta_y
                if abs(local_x) <= size_x / 2.0 and abs(local_y) <= size_y / 2.0:
                    self.grid[v, u] = OCCUPIED

    def _inflate_obstacles(self):
        radius_cells = int(round(self.robot_radius / self.resolution))
        if radius_cells <= 0:
            return
        occupied_cells = np.argwhere(self.grid >= OCCUPIED)
        inflated = self.grid.copy()
        for v, u in occupied_cells:
            for dv in range(-radius_cells, radius_cells + 1):
                for du in range(-radius_cells, radius_cells + 1):
                    if du * du + dv * dv > radius_cells * radius_cells:
                        continue
                    vv = v + dv
                    uu = u + du
                    if 0 <= uu < self.width and 0 <= vv < self.height:
                        inflated[vv, uu] = OCCUPIED
        self.grid = inflated

    def _make_message(self):
        message = OccupancyGrid()
        message.header.stamp = rospy.Time.now()
        message.header.frame_id = self.frame_id
        message.info.map_load_time = message.header.stamp
        message.info.resolution = self.resolution
        message.info.width = self.width
        message.info.height = self.height
        message.info.origin.position.x = self.min_x
        message.info.origin.position.y = self.min_y
        message.info.origin.orientation.w = 1.0
        message.data = self.grid.astype(np.int8).reshape(-1).tolist()
        return message


def main():
    rospy.init_node("reference_map_publisher", anonymous=False)
    ReferenceMapPublisher()
    rospy.spin()


if __name__ == "__main__":
    main()
