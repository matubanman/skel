#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Gazebo-only dynamic alignment between each private GMapping map frame and world.

This node is intended for the current simulator configuration where the
Gazebo differential-drive plugin uses odometrySource=world. In that setup,
the numeric odometry coordinates are already expressed in the Gazebo world
reference. GMapping still publishes its normal map_i -> odom_i correction.

We therefore publish, for every robot:

    T_world_map_i = T_odom_i_map_i = inverse(T_map_i_odom_i)

so that:

    T_world_map_i * T_map_i_odom_i = I.

Do NOT use this node unchanged on the real robots. On real robots, odom is a
local drifting wheel-odometry frame; cancelling map->odom would also cancel
GMapping's odometry correction.
"""

import rospy
import tf2_ros
from geometry_msgs.msg import TransformStamped


DEFAULT_ROBOTS = ["tb06", "tb08", "tb10", "tb12"]


class DynamicWorldMapTF(object):
    def __init__(self):
        self.world_frame = str(rospy.get_param("~world_frame", "world")).strip("/")
        self.robots = [str(x).strip("/") for x in rospy.get_param("~robots", DEFAULT_ROBOTS)]
        self.rate_hz = float(rospy.get_param("~rate", 20.0))
        self.lookup_timeout = float(rospy.get_param("~lookup_timeout", 0.05))

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(20.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster()

        self.ready = set()

        rospy.loginfo(
            "[dynamic_world_map_tf] Gazebo alignment enabled: world=%s robots=%s rate=%.1fHz",
            self.world_frame,
            ",".join(self.robots),
            self.rate_hz,
        )
        rospy.logwarn(
            "[dynamic_world_map_tf] Gazebo-only node. Do not use on real robots with local wheel odometry."
        )

    def _publish_one(self, robot):
        map_frame = robot + "/map"
        odom_frame = robot + "/odom"

        try:
            # tf2: lookup_transform(target, source, ...)
            # returns T_target_source.  Therefore this is T_odom_map,
            # exactly the inverse of GMapping's T_map_odom.
            t_odom_map = self.tf_buffer.lookup_transform(
                odom_frame,
                map_frame,
                rospy.Time(0),
                rospy.Duration(self.lookup_timeout),
            )
        except (tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(
                3.0,
                "[dynamic_world_map_tf] waiting for %s <-> %s: %s"
                % (map_frame, odom_frame, str(exc)),
            )
            return

        out = TransformStamped()
        out.header.stamp = rospy.Time.now()
        out.header.frame_id = self.world_frame
        out.child_frame_id = map_frame

        out.transform.translation.x = t_odom_map.transform.translation.x
        out.transform.translation.y = t_odom_map.transform.translation.y
        out.transform.translation.z = t_odom_map.transform.translation.z
        out.transform.rotation.x = t_odom_map.transform.rotation.x
        out.transform.rotation.y = t_odom_map.transform.rotation.y
        out.transform.rotation.z = t_odom_map.transform.rotation.z
        out.transform.rotation.w = t_odom_map.transform.rotation.w

        self.tf_broadcaster.sendTransform(out)

        if robot not in self.ready:
            self.ready.add(robot)
            rospy.loginfo(
                "[dynamic_world_map_tf] aligned %s: publishing %s -> %s",
                robot,
                self.world_frame,
                map_frame,
            )

    def spin(self):
        rate = rospy.Rate(self.rate_hz)
        while not rospy.is_shutdown():
            for robot in self.robots:
                self._publish_one(robot)
            rate.sleep()


if __name__ == "__main__":
    rospy.init_node("dynamic_world_map_tf")
    DynamicWorldMapTF().spin()
