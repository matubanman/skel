#!/usr/bin/env python3
"""Publish each baseline robot's history trail and mission endpoints for RViz.

Topics
------
/tbXX/grid_sim_history_path : nav_msgs/Path, full accumulated trail in `world`
/baseline_viz/markers      : visualization_msgs/MarkerArray with mission goals,
                             current endpoints and text labels.

The RViz profile already contains enabled Path displays for
/tbXX/grid_sim_history_path; add one MarkerArray display for
/baseline_viz/markers to see goals/endpoints.
"""
import csv
import math
import os

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry, Path
from std_msgs.msg import ColorRGBA
from visualization_msgs.msg import Marker, MarkerArray

ROBOTS = ['tb06', 'tb08', 'tb10', 'tb12']
LABELS = {'tb06': 'R1', 'tb08': 'R2', 'tb10': 'R3', 'tb12': 'R4'}
COLORS = {
    'tb06': (1.0, 0.30, 0.21),
    'tb08': (0.30, 0.73, 0.84),
    'tb10': (0.00, 0.63, 0.53),
    'tb12': (0.95, 0.61, 0.50),
}


class BaselineHistoryViz(object):
    def __init__(self):
        self.frame_id = str(rospy.get_param('~frame_id', 'world')).lstrip('/')
        self.mission_file = str(rospy.get_param('~mission_file', '')).strip()
        self.min_step_m = float(rospy.get_param('~min_step_m', 0.05))
        self.rate_hz = max(0.2, float(rospy.get_param('~publish_rate', 1.0)))

        self.paths = {r: [] for r in ROBOTS}
        self.last_xy = {}
        self.goals = {}
        self._mission_loaded = False

        self.path_pubs = {
            r: rospy.Publisher('/{}/grid_sim_history_path'.format(r),
                               Path, queue_size=1)
            for r in ROBOTS
        }
        self.marker_pub = rospy.Publisher('/baseline_viz/markers',
                                          MarkerArray, queue_size=1)
        for robot in ROBOTS:
            rospy.Subscriber('/{}/odom'.format(robot), Odometry,
                             self._odom_cb, callback_args=robot, queue_size=10)
        rospy.Timer(rospy.Duration(1.0 / self.rate_hz), self._tick)
        rospy.Timer(rospy.Duration(1.0), self._load_missions)
        rospy.loginfo('[baseline_viz] frame=%s mission_file=%s',
                      self.frame_id, self.mission_file or '<none>')

    def _odom_cb(self, msg, robot):
        p = msg.pose.pose.position
        xy = (float(p.x), float(p.y))
        last = self.last_xy.get(robot)
        if last is None or math.hypot(xy[0] - last[0], xy[1] - last[1]) >= self.min_step_m:
            self.paths[robot].append(xy)
            self.last_xy[robot] = xy
            if len(self.paths[robot]) > 40000:
                self.paths[robot] = self.paths[robot][::2]

    def _load_missions(self, _event):
        if self._mission_loaded:
            return
        if not self.mission_file or not os.path.isfile(self.mission_file):
            return
        try:
            with open(self.mission_file, newline='') as stream:
                for row in csv.DictReader(stream):
                    robot = row.get('robot', '').strip()
                    if robot not in ROBOTS:
                        continue
                    self.goals[robot] = (float(row['goal_x']), float(row['goal_y']))
        except Exception as exc:  # noqa: BLE001
            rospy.logwarn('[baseline_viz] cannot parse mission file: %s', exc)
            return
        if self.goals:
            self._mission_loaded = True
            rospy.loginfo('[baseline_viz] mission goals: %s', self.goals)

    @staticmethod
    def _color(rgb, alpha=1.0):
        c = ColorRGBA()
        c.r, c.g, c.b, c.a = rgb[0], rgb[1], rgb[2], alpha
        return c

    def _text_marker(self, marker_id, xy, text, rgb, z=0.55):
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = rospy.Time.now()
        marker.ns = 'labels'
        marker.id = marker_id
        marker.type = Marker.TEXT_VIEW_FACING
        marker.action = Marker.ADD
        marker.pose.position.x = xy[0]
        marker.pose.position.y = xy[1]
        marker.pose.position.z = z
        marker.pose.orientation.w = 1.0
        marker.scale.z = 0.28
        marker.color = self._color(rgb)
        marker.text = text
        return marker

    def _sphere_marker(self, marker_id, xy, rgb, diameter=0.24, z=0.18, ns='goals'):
        marker = Marker()
        marker.header.frame_id = self.frame_id
        marker.header.stamp = rospy.Time.now()
        marker.ns = ns
        marker.id = marker_id
        marker.type = Marker.SPHERE
        marker.action = Marker.ADD
        marker.pose.position.x = xy[0]
        marker.pose.position.y = xy[1]
        marker.pose.position.z = z
        marker.pose.orientation.w = 1.0
        marker.scale.x = diameter
        marker.scale.y = diameter
        marker.scale.z = diameter
        marker.color = self._color(rgb)
        return marker

    def _tick(self, _event):
        stamp = rospy.Time.now()
        markers = MarkerArray()
        for index, robot in enumerate(ROBOTS):
            points = self.paths[robot]
            if points:
                path = Path()
                path.header.frame_id = self.frame_id
                path.header.stamp = stamp
                for (x, y) in points:
                    pose = PoseStamped()
                    pose.header = path.header
                    pose.pose.position.x = x
                    pose.pose.position.y = y
                    pose.pose.orientation.w = 1.0
                    path.poses.append(pose)
                self.path_pubs[robot].publish(path)

                rgb = COLORS[robot]
                end = points[-1]
                markers.markers.append(self._sphere_marker(
                    index * 10 + 2, end, rgb, diameter=0.18, z=0.14,
                    ns='endpoints'))
                markers.markers.append(self._text_marker(
                    index * 10 + 3, end,
                    '{} end'.format(LABELS[robot]), rgb))
            if robot in self.goals:
                rgb = COLORS[robot]
                goal = self.goals[robot]
                markers.markers.append(self._sphere_marker(
                    index * 10, goal, (0.10, 0.85, 0.20),
                    diameter=0.30, z=0.20, ns='mission_goals'))
                markers.markers.append(self._text_marker(
                    index * 10 + 1, goal,
                    '{} goal ({:.1f},{:.1f})'.format(
                        LABELS[robot], goal[0], goal[1]),
                    (0.10, 0.85, 0.20)))
        if markers.markers:
            self.marker_pub.publish(markers)


if __name__ == '__main__':
    rospy.init_node('baseline_history_viz')
    BaselineHistoryViz()
    rospy.spin()
