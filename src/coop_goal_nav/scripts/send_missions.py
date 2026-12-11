#!/usr/bin/env python3
"""Publish all four boundary missions after distance-aware assignment."""

import itertools
import math
import os
import time

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry


ROBOTS = tuple(os.environ.get(
    "ROBOTS", "tb06 tb08 tb10 tb12").split())


def _env_float(name, default):
    return float(os.environ.get(name, default))


def _env_bool(name, default=True):
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


def _target_pool():
    return [
        (_env_float("TB06_MISSION_X", 3.0),
         _env_float("TB06_MISSION_Y", -8.0)),
        (_env_float("TB08_MISSION_X", 9.0),
         _env_float("TB08_MISSION_Y", 9.0)),
        (_env_float("TB10_MISSION_X", -8.0),
         _env_float("TB10_MISSION_Y", -1.0)),
        (_env_float("TB12_MISSION_X", 0.0),
         _env_float("TB12_MISSION_Y", 6.0)),
    ]


def _robot_positions(timeout):
    positions = {}
    for robot in ROBOTS:
        topic = "/{}/odom".format(robot)
        msg = rospy.wait_for_message(topic, Odometry, timeout=timeout)
        positions[robot] = (
            float(msg.pose.pose.position.x),
            float(msg.pose.pose.position.y))
    return positions


def _far_assignment(positions, targets):
    """Maximize the shortest robot-goal distance, then total distance."""
    best_key = None
    best_perm = None
    for permutation in itertools.permutations(targets):
        distances = [
            math.hypot(permutation[index][0] - positions[robot][0],
                       permutation[index][1] - positions[robot][1])
            for index, robot in enumerate(ROBOTS)
        ]
        key = (min(distances), sum(distances))
        if best_key is None or key > best_key:
            best_key = key
            best_perm = permutation
    return dict(zip(ROBOTS, best_perm)), best_key


def _fixed_assignment(targets):
    return dict(zip(ROBOTS, targets))


def _goal_message(frame_id, target):
    msg = PoseStamped()
    msg.header.stamp = rospy.Time.now()
    msg.header.frame_id = frame_id
    msg.pose.position.x = target[0]
    msg.pose.position.y = target[1]
    msg.pose.orientation.w = 1.0
    return msg


def main():
    rospy.init_node("send_missions", anonymous=True)
    frame_id = os.environ.get("FRAME_ID", "world")
    assign_far = _env_bool("ASSIGN_FAR_TARGETS", True)
    odom_timeout = _env_float("ODOM_TIMEOUT", 5.0)
    connection_timeout = _env_float("CONNECTION_TIMEOUT", 25.0)
    repeat = max(1, int(os.environ.get("REPEAT", "2")))
    targets = _target_pool()

    positions = _robot_positions(odom_timeout)
    if assign_far:
        assignment, score = _far_assignment(positions, targets)
        rospy.loginfo(
            "far assignment selected: minimum_distance=%.2f total_distance=%.2f",
            score[0], score[1])
    else:
        assignment = _fixed_assignment(targets)

    # Write the final assignment to a file so the recorder (and any tooling) can
    # read the goals WITHOUT subscribing to /<r>/mission_goal. Keeping non-decision
    # subscribers off those topics is what makes the connection-count wait below
    # exact: each publisher then reaches len(ROBOTS) connections only when ALL FOUR
    # decision nodes are wired, so we never publish before a slow-to-connect node
    # (e.g. tb06 <-> /tb12/mission_goal under heavy startup load) is ready.
    mission_file = os.environ.get("MISSION_FILE", "/tmp/mission_assignment.csv")
    try:
        with open(mission_file, "w") as f:
            f.write("robot,goal_x,goal_y\n")
            for robot in ROBOTS:
                gx, gy = assignment[robot]
                f.write("{},{:.4f},{:.4f}\n".format(robot, gx, gy))
    except OSError as exc:
        rospy.logwarn("could not write mission file %s: %s", mission_file, exc)

    publishers = {
        robot: rospy.Publisher(
            "/{}/mission_goal".format(robot), PoseStamped,
            queue_size=1, latch=True)
        for robot in ROBOTS
    }

    # Wait until EVERY publisher sees all len(ROBOTS) decision-node subscribers
    # before publishing. With the recorder off these topics, get_num_connections()
    # reaching len(ROBOTS) means all four decision nodes are connected on that
    # topic -- so the burst below cannot miss a node whose XMLRPC connection was
    # still pending. A generous timeout covers slow connection on a loaded machine.
    deadline = time.monotonic() + connection_timeout
    while not rospy.is_shutdown():
        counts = [pub.get_num_connections() for pub in publishers.values()]
        if all(c >= len(ROBOTS) for c in counts):
            rospy.loginfo("all decision subscribers connected: %s", counts)
            break
        if time.monotonic() >= deadline:
            rospy.logwarn("mission publishers did not see all decision subscribers "
                          "before %.0fs timeout (counts=%s); publishing anyway",
                          connection_timeout, counts)
            break
        rospy.sleep(0.1)

    print("mission assignment:")
    for robot in ROBOTS:
        sx, sy = positions[robot]
        gx, gy = assignment[robot]
        distance = math.hypot(gx - sx, gy - sy)
        print("  {}: pose=({:.2f},{:.2f}) -> goal=({:.2f},{:.2f}) distance={:.2f}m".format(
            robot, sx, sy, gx, gy, distance))

    # The decision-side all-mission gate provides the release barrier: no car
    # moves while only a subset of these four messages has arrived. A single
    # latched burst is fragile: a decision node whose subscription to one
    # /<r>/mission_goal is not yet fully wired when we publish (and then exit,
    # dropping the latch) misses that mission and hangs at "barrier waiting 3/4"
    # forever. Since decision._mission_cb is idempotent for a repeated identical
    # mission (own-mission unlock fires once; team-observed reset only on a
    # coordinate change), we simply KEEP re-publishing for a hold window so every
    # decision node -- however late it subscribes -- receives all four.
    hold_sec = _env_float("PUBLISH_HOLD_SEC", 8.0)
    period = 1.0 / max(1.0, _env_float("PUBLISH_HOLD_RATE", 3.0))
    rounds = 0
    deadline = time.monotonic() + max(0.0, hold_sec)
    while not rospy.is_shutdown() and time.monotonic() < deadline:
        stamp = rospy.Time.now()
        for robot in ROBOTS:
            msg = _goal_message(frame_id, assignment[robot])
            msg.header.stamp = stamp
            publishers[robot].publish(msg)
        rounds += 1
        rospy.sleep(period)
    print("All {} mission goals published ({} rounds over {:.0f}s); "
          "decision nodes may now leave the wait gate.".format(
              len(ROBOTS), rounds, hold_sec))


if __name__ == "__main__":
    try:
        main()
    except (rospy.ROSInterruptException, rospy.ROSException) as exc:
        raise SystemExit("ERROR: {}".format(exc))
