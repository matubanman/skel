"""一键跑全部 v2 单测(不依赖 ROS/Gazebo)。用法:python3 test/run_all.py"""
import os
import subprocess
import sys

HERE = os.path.dirname(__file__)
TESTS = ["test_frontier_to_port.py", "test_candidate_set.py", "test_bellman.py",
         "test_joint_port_assignment.py",
         "test_route_information_reward.py",
         "test_action_goal_tracker.py",
         "test_arrival_monitor.py",
         "test_assistance.py",
         "test_route_exec.py", "test_state_machine.py", "test_expand_phase.py",
         "test_expand_candidate_gate.py", "test_boundary_commit.py",
         "test_transformed_map_view.py"]


def main():
    fail = 0
    for t in TESTS:
        print("=" * 60)
        print("RUN", t)
        r = subprocess.run([sys.executable, os.path.join(HERE, t)])
        if r.returncode != 0:
            fail += 1
    print("=" * 60)
    if fail:
        print("FAILED: %d/%d 测试文件未通过" % (fail, len(TESTS)))
        sys.exit(1)
    print("ALL %d 测试文件全部通过" % len(TESTS))


if __name__ == "__main__":
    main()
