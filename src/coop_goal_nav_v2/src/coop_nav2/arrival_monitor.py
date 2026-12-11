"""Pure helpers for selecting and evaluating the mission-arrival pose.

The navigation pose and the evaluation pose deliberately remain separate.
In Gazebo, a differential-drive plugin configured with ``odometrySource=world``
publishes world-coordinate numeric values even when the message frame_id is a
robot odom frame.  Those values are useful for an objective arrival check, but
must not leak into SLAM-map indexing, graph construction, port scoring, or goal
dispatch.
"""
import math


def select_arrival_pose(planning_pose, raw_odom_pose,
                        use_world_source_odom_for_arrival=False):
    """Return the pose used only for mission-arrival evaluation.

    The default returns the already transformed planning pose, preserving the
    generic/real-robot behaviour.  The optional mode returns the raw numeric
    odometry position, whose caller must have established that the simulator's
    odometry source is the Gazebo world.
    """
    if use_world_source_odom_for_arrival:
        return raw_odom_pose
    return planning_pose


def reached_by_point_or_segment(goal, current_pose, previous_pose, tolerance_m):
    """Whether a pose sample or its preceding segment entered the goal disk."""
    if goal is None or current_pose is None:
        return False
    if math.hypot(current_pose[0] - goal[0],
                  current_pose[1] - goal[1]) <= tolerance_m:
        return True
    if previous_pose is None:
        return False
    return _point_segment_distance(goal, previous_pose, current_pose) <= tolerance_m


def _point_segment_distance(point, start, end):
    ax, ay = start
    bx, by = end
    vx, vy = bx - ax, by - ay
    wx, wy = point[0] - ax, point[1] - ay
    segment_sq = vx * vx + vy * vy
    if segment_sq <= 1e-12:
        return math.hypot(wx, wy)
    fraction = max(0.0, min(1.0, (wx * vx + wy * vy) / segment_sq))
    closest_x = ax + fraction * vx
    closest_y = ay + fraction * vy
    return math.hypot(point[0] - closest_x, point[1] - closest_y)
