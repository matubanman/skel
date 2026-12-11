"""Arrival-pose isolation tests; no ROS/Gazebo dependency."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from coop_nav2.arrival_monitor import (reached_by_point_or_segment,
                                       select_arrival_pose)


def test_default_keeps_tf_planning_pose():
    planning = (4.0, 5.0)
    gazebo_raw = (4.6, 5.2)
    assert select_arrival_pose(planning, gazebo_raw, False) == planning
    print("OK1 默认模式不读取 Gazebo raw odom")


def test_gazebo_mode_selects_truth_only_for_arrival():
    planning = (0.18, 0.0)
    gazebo_raw = (0.663, 0.0)
    arrival = select_arrival_pose(planning, gazebo_raw, True)
    assert arrival == gazebo_raw
    assert reached_by_point_or_segment((0.0, 0.0), planning, None, 0.6)
    assert not reached_by_point_or_segment((0.0, 0.0), arrival, None, 0.6), \
        "SLAM 估计已到但 Gazebo 真值仍在阈值外时不得提前结束"
    print("OK2 Gazebo world-source odom 纠正提前到达判定")


def test_arrival_segment_prevents_sample_skip():
    assert reached_by_point_or_segment(
        (0.0, 0.0), (-1.0, 0.0), (1.0, 0.0), 0.35)
    assert not reached_by_point_or_segment(
        (0.0, 0.0), (-1.0, 1.0), (1.0, 1.0), 0.35)
    print("OK3 到达真值轨迹段保留防漏判定")


def test_experiment_terminal_tolerance_boundary():
    """The Gazebo recorder and decision node must resolve the same threshold."""
    goal = (0.0, 0.0)
    pose = (0.498, 0.0)
    assert reached_by_point_or_segment(goal, pose, None, 0.6)
    assert not reached_by_point_or_segment(goal, pose, None, 0.35)
    print("OK4 Gazebo 0.6 m 任务阈值覆盖 0.498 m 实际到达样例")


if __name__ == "__main__":
    test_default_keeps_tf_planning_pose()
    test_gazebo_mode_selects_truth_only_for_arrival()
    test_arrival_segment_prevents_sample_skip()
    test_experiment_terminal_tolerance_boundary()
    print("ALL arrival monitor tests passed")
