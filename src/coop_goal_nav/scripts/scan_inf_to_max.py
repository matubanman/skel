#!/usr/bin/env python3
import copy
import math

import rospy
from sensor_msgs.msg import LaserScan


class ScanInfToMax:
    def __init__(self):
        input_topic = rospy.get_param("~input_topic", "scan_raw")
        output_topic = rospy.get_param("~output_topic", "scan")
        self.max_range = float(rospy.get_param("~max_range", 5.5))
        self.epsilon = float(rospy.get_param("~epsilon", 0.01))

        self.pub = rospy.Publisher(output_topic, LaserScan, queue_size=5)
        self.sub = rospy.Subscriber(input_topic, LaserScan, self._scan_cb, queue_size=5)

        rospy.loginfo(
            "scan_inf_to_max: %s -> %s, max_range=%.3f",
            rospy.resolve_name(input_topic),
            rospy.resolve_name(output_topic),
            self.max_range,
        )

    def _scan_cb(self, msg):
        out = copy.copy(msg)
        out.ranges = list(msg.ranges)
        replacement = min(self.max_range, msg.range_max - self.epsilon)
        out.range_max = max(out.range_max, self.max_range)

        for i, value in enumerate(out.ranges):
            if (not math.isfinite(value)) or value > self.max_range:
                out.ranges[i] = replacement

        self.pub.publish(out)


if __name__ == "__main__":
    rospy.init_node("scan_inf_to_max")
    ScanInfToMax()
    rospy.spin()
