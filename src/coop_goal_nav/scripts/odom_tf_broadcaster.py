#!/usr/bin/env python
# -*- coding: utf-8 -*-

import rospy
import tf
from nav_msgs.msg import Odometry


class OdomTfBroadcaster(object):
    def __init__(self):
        self.odom_topic = rospy.get_param("~odom_topic", "odom")
        self.odom_frame = rospy.get_param("~odom_frame", "odom")
        self.base_frame = rospy.get_param("~base_frame", "base_link")
        self.use_odom_stamp = rospy.get_param("~use_odom_stamp", False)

        self.br = tf.TransformBroadcaster()
        self._last_stamp = None
        self.sub = rospy.Subscriber(self.odom_topic, Odometry, self.odom_cb, queue_size=20)

        rospy.loginfo(
            "Broadcasting odometry TF from %s as %s -> %s (use_odom_stamp=%s)",
            rospy.resolve_name(self.odom_topic),
            self.odom_frame,
            self.base_frame,
            self.use_odom_stamp,
        )

    def odom_cb(self, msg):
        if self.use_odom_stamp and msg.header.stamp != rospy.Time():
            stamp = msg.header.stamp
            if self._last_stamp is not None and stamp == self._last_stamp:
                return
            self._last_stamp = stamp
        else:
            stamp = rospy.Time.now()

        pose = msg.pose.pose
        self.br.sendTransform(
            (pose.position.x, pose.position.y, pose.position.z),
            (
                pose.orientation.x,
                pose.orientation.y,
                pose.orientation.z,
                pose.orientation.w,
            ),
            stamp,
            self.base_frame,
            self.odom_frame,
        )


def main():
    rospy.init_node("odom_tf_broadcaster")
    OdomTfBroadcaster()
    rospy.spin()


if __name__ == "__main__":
    main()
