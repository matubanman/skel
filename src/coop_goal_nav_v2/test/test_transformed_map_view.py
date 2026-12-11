#!/usr/bin/env python3
"""Regression tests for map-frame drift isolation at the MapView boundary."""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from coop_nav2.expand_candidate_gate import (  # noqa: E402
    ExpandCandidateGate, ExpandCandidateGateConfig)
from coop_nav2.frontier_detector import FrontierDetector  # noqa: E402
from coop_nav2.map_utils import (  # noqa: E402
    MapView, RigidTransform2D, WorldMapView)


def _close_xy(a, b, eps=1e-8):
    return abs(a[0] - b[0]) <= eps and abs(a[1] - b[1]) <= eps


def test_rotated_origin_and_outer_tf_roundtrip_and_queries():
    grid = np.zeros((14, 18), np.int16)
    grid[6, 9] = 100
    native = MapView(
        grid, 0.20, origin=(-1.4, 0.7, math.radians(11.0)))
    tf_world_map = RigidTransform2D(
        8.0, -3.08, math.radians(73.0))
    world = WorldMapView(native, tf_world_map)

    obstacle_world = world.cell_to_world(6, 9)
    assert world.world_to_cell(*obstacle_world) == (6, 9)
    assert world.is_occupied(obstacle_world)
    assert not world.is_free(obstacle_world)

    a = world.cell_to_world(6, 5)
    b = world.cell_to_world(6, 12)
    assert world.line_crosses_known_obstacle(a, b)
    assert not world.line_known_free(a, b)

    rows, cols = np.ogrid[3:8, 4:11]
    xs, ys = world.cell_centers_to_world(rows, cols)
    assert xs.shape == (5, 7) and ys.shape == (5, 7)
    assert _close_xy((xs[3, 5], ys[3, 5]), world.cell_to_world(6, 9))
    print("OK1 rotated OccupancyGrid origin + map->world TF round-trip")


def test_three_metre_drift_is_applied_once():
    grid = np.zeros((60, 60), np.int16)
    native = MapView(grid, 0.10, origin=(-3.0, -3.0))
    tf_world_map = RigidTransform2D(0.0, 3.08, 0.0)
    world = WorldMapView(native, tf_world_map)

    local_safe = native.cell_to_world(11, 42)
    world_safe = world.cell_to_world(11, 42)
    assert _close_xy(world_safe, (local_safe[0], local_safe[1] + 3.08))
    assert world.world_to_cell(*world_safe) == (11, 42)
    assert _close_xy(tf_world_map.inverse_point(world_safe), local_safe)
    assert world.is_free(world_safe)
    # This is the former bug: treating the native point as world addresses a
    # different grid cell (or leaves the map) instead of the intended target.
    assert world.world_to_cell(*local_safe) != (11, 42)
    print("OK2 3.08 m map drift is corrected exactly once")


def test_frontier_position_safe_point_and_direction_are_world_values():
    grid = np.full((30, 30), -1, np.int16)
    grid[5:25, 5:16] = 0
    grid[4, 4:17] = 100
    grid[25, 4:17] = 100
    grid[4:26, 4] = 100
    native = MapView(grid, 0.10, origin=(-1.5, -1.5))
    transform = RigidTransform2D(4.0, -2.0, math.pi / 2.0)
    world = WorldMapView(native, transform)
    detector = FrontierDetector(
        min_area_cells=1, min_unknown_contact_cells=1,
        min_obstacle_dist_m=0.0, inset_m=0.20, min_length_m=0.0)

    robot_world = transform.transform_point(native.cell_to_world(12, 10))
    observations = detector.detect(world, robot_world, "tb12", 1.0)
    assert len(observations) == 1
    obs = observations[0]
    assert world.is_frontier(obs.position)
    assert world.is_free(obs.safe_position)
    assert abs(obs.outward_dir[0]) < 1e-8
    assert obs.outward_dir[1] > 0.999999
    assert obs.safe_position[1] < obs.position[1]
    print("OK3 frontier position/safe point/direction all leave in world frame")


class _Port(object):
    def __init__(self, position, outward_dir):
        self.position = position
        self.outward_dir = outward_dir


def test_expand_forward_profile_is_rigid_transform_invariant():
    grid = np.full((80, 80), -1, np.int16)
    grid[:, :40] = 0
    native = MapView(grid, 0.10, origin=(-4.0, -4.0))
    transform = RigidTransform2D(2.7, -1.3, math.radians(37.0))
    world = WorldMapView(native, transform)
    gate = ExpandCandidateGate(ExpandCandidateGateConfig(
        unknown_forward_min_m=0.05, unknown_depth_m=1.20,
        unknown_half_width_m=0.60))

    local_port = _Port((0.0, 0.0), (1.0, 0.0))
    world_port = _Port(
        transform.transform_point(local_port.position),
        transform.transform_vector(local_port.outward_dir))
    local_profile = gate._forward_profile(native, local_port)
    world_profile = gate._forward_profile(world, world_port)
    assert np.allclose(local_profile, world_profile, atol=1e-12), \
        (local_profile, world_profile)
    print("OK4 EXPAND forward evidence is invariant to map/world drift")


def main():
    test_rotated_origin_and_outer_tf_roundtrip_and_queries()
    test_three_metre_drift_is_applied_once()
    test_frontier_position_safe_point_and_direction_are_world_values()
    test_expand_forward_profile_is_rigid_transform_invariant()
    print("\nALL PASS (test_transformed_map_view)")


if __name__ == "__main__":
    main()
