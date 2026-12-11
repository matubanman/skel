"""Pure-Python checks for the opt-in goal-conditioned joint score."""
import math
import os
import sys
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.bellman_selector import BellmanConfig, BellmanSelector
from coop_nav2.goal_route_potential import GoalRoutePotential
from coop_nav2.map_utils import MapView


def port(uid, xy, outward=(1.0, 0.0), node=1):
    return SimpleNamespace(canonical_uid=uid, position=xy, safe_position=xy,
                           outward_dir=outward, anchor_node_id=node,
                           terminal_cost=0.0, info_gain=0.7)


def evidence(info=0.8, depth=0.7, blockage=0.0):
    return SimpleNamespace(unknown_ratio=info, unknown_depth=depth,
                           blockage_ratio=blockage)


class RouteInformationRewardTests(unittest.TestCase):
    def test_potential_detours_around_known_wall(self):
        grid = np.zeros((20, 20), dtype=np.int8)
        grid[:, 10] = 100
        grid[2, 10] = 0
        mv = MapView(grid, 1.0)
        field = GoalRoutePotential(mv, (12.5, 10.5),
                                   [(8.5, 10.5), (8.5, 2.5)],
                                   cell_size_m=1.0)
        self.assertGreater(field.cost_at((8.5, 10.5)),
                           field.cost_at((8.5, 2.5)))

    def test_goal_outside_current_map_has_unknown_extension(self):
        mv = MapView(np.full((10, 10), -1, dtype=np.int8), 1.0)
        field = GoalRoutePotential(mv, (12.5, 5.5), [(4.5, 5.5)],
                                   cell_size_m=1.0)
        self.assertTrue(math.isfinite(field.cost_at((4.5, 5.5))))

    def test_new_score_uses_goal_route_and_independent_blockage(self):
        grid = np.full((30, 30), -1, dtype=np.int8)
        grid[:, 15] = 100
        grid[3, 15] = -1
        mv = MapView(grid, 1.0)
        cfg = BellmanConfig(select_mode="greedy",
                            joint_reward_model="route_information",
                            route_cell_size_m=1.0,
                            route_probe_distance_m=0.5)
        selector = BellmanSelector(cfg)
        ports = [port("near_wall", (12.5, 17.5), node=1),
                 port("near_gap", (12.5, 3.5), node=2)]
        graph = SimpleNamespace(skeleton_dist=lambda _robot, _port: 1.0)
        evidence_by_uid = {p.canonical_uid: evidence() for p in ports}
        scores = selector.score_candidates_for_joint_assignment(
            ports, graph, 0, (10.5, 10.5), (18.5, 17.5),
            evidence_by_uid=evidence_by_uid, map_view=mv, now_sec=1.0)
        self.assertEqual(set(scores), {"near_wall", "near_gap"})
        self.assertGreater(scores["near_gap"], scores["near_wall"])
        self.assertTrue(all(math.isfinite(s) for s in scores.values()))
        # Risk is only the independent blockage measure, not the old risk
        # composite that already includes information and depth.
        evidence_by_uid["near_gap"] = evidence(blockage=1.0)
        reduced = selector.score_candidates_for_joint_assignment(
            ports, graph, 0, (10.5, 10.5), (18.5, 17.5),
            evidence_by_uid=evidence_by_uid, map_view=mv, now_sec=1.1)
        self.assertAlmostEqual(scores["near_gap"] - reduced["near_gap"], 0.10)

    def test_known_wall_immediately_outside_port_excludes_it(self):
        grid = np.full((10, 10), -1, dtype=np.int8)
        grid[5, 6] = 100
        mv = MapView(grid, 1.0)
        selector = BellmanSelector(BellmanConfig(
            select_mode="greedy", joint_reward_model="route_information"))
        p = port("blocked", (5.95, 5.5))
        graph = SimpleNamespace(skeleton_dist=lambda _robot, _port: 1.0)
        scores = selector.score_candidates_for_joint_assignment(
            [p], graph, 0, (4.5, 5.5), (8.5, 5.5),
            evidence_by_uid={p.canonical_uid: evidence()}, map_view=mv)
        self.assertEqual(scores, {})


if __name__ == "__main__":
    unittest.main()
