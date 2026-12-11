#!/usr/bin/env python3
"""Regression tests for world-to-move_base goal-frame dispatch."""
import importlib.util
import math
import os

import numpy as np
import rospy
from geometry_msgs.msg import TransformStamped


SCRIPT = os.path.join(
    os.path.dirname(__file__), "..", "scripts", "decision_node.py")
SPEC = importlib.util.spec_from_file_location("decision_node_under_test", SCRIPT)
DECISION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DECISION)


class FakeTfBuffer(object):
    def __init__(self, transform):
        self.transform = transform
        self.calls = []

    def lookup_transform(self, target, source, stamp, timeout):
        self.calls.append((target, source, stamp.to_sec(), timeout.to_sec()))
        return self.transform


def _node(actionlib=True):
    node = DECISION.DecisionNode.__new__(DECISION.DecisionNode)
    node.robot = "tb12"
    node.frame = "world"
    node.move_base_global_frame = "tb12/map"
    node.goal_tf_timeout_sec = 0.10
    node._ac = object() if actionlib else None
    return node


def test_action_goal_uses_latest_tf_and_map_frame():
    tfm = TransformStamped()
    tfm.header.frame_id = "tb12/map"
    tfm.child_frame_id = "world"
    tfm.transform.translation.x = 10.0
    tfm.transform.translation.y = 20.0
    tfm.transform.rotation.z = math.sqrt(0.5)
    tfm.transform.rotation.w = math.sqrt(0.5)  # target<-world: +90 deg

    node = _node(actionlib=True)
    node._tf_buffer = FakeTfBuffer(tfm)
    pose = node._move_base_goal_pose((1.0, 2.0))

    assert pose is not None
    assert pose.header.frame_id == "tb12/map"
    assert pose.header.stamp.to_sec() == 0.0
    assert abs(pose.pose.position.x - 8.0) < 1e-9
    assert abs(pose.pose.position.y - 21.0) < 1e-9
    assert node._tf_buffer.calls == [("tb12/map", "world", 0.0, 0.1)], \
        "goal conversion must query the latest available TF, never Time.now()"
    print("OK1 action goal is transformed to robot/map with Time(0)")


def test_topic_only_simulator_keeps_world_contract_at_time_zero():
    node = _node(actionlib=False)
    pose = node._move_base_goal_pose((3.0, 4.0))
    assert pose.header.frame_id == "world"
    assert pose.header.stamp.to_sec() == 0.0
    assert (pose.pose.position.x, pose.pose.position.y) == (3.0, 4.0)
    print("OK2 topic-only simulator keeps world-frame goal contract")


def test_decision_map_view_uses_latest_world_from_map_tf():
    tfm = TransformStamped()
    tfm.header.frame_id = "world"
    tfm.child_frame_id = "tb12/map"
    tfm.transform.translation.y = 3.08
    tfm.transform.rotation.w = 1.0

    node = _node(actionlib=True)
    node.map_tf_timeout_sec = 0.10
    node._tf_buffer = FakeTfBuffer(tfm)
    grid = np.zeros((40, 40), np.int16)
    grid[8, 12] = 100
    node._map = (grid, 0.10, -2.0, -2.0, 0.0, "tb12/map")

    view = node._map_view_in_world()
    expected = (-2.0 + 1.25, -2.0 + 0.85 + 3.08)
    assert view is not None
    assert view.world_to_cell(*expected) == (8, 12)
    assert view.is_occupied(expected)
    assert node._tf_buffer.calls == [("world", "tb12/map", 0.0, 0.1)]
    print("OK3 decision map uses latest world<-robot/map TF")


def main():
    test_action_goal_uses_latest_tf_and_map_frame()
    test_topic_only_simulator_keeps_world_contract_at_time_zero()
    test_decision_map_view_uses_latest_world_from_map_tf()
    print("\nALL PASS (test_goal_frame_dispatch)")


if __name__ == "__main__":
    main()
