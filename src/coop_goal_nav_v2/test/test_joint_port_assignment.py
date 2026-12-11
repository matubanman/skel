"""Pure-Python tests for the opt-in robot--port matching prototype."""
import itertools
import os
import random
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.joint_port_assignment import (ScoreRow, SnapshotUnavailable,
                                             solve_common_snapshot)
from coop_nav2.bellman_selector import BellmanConfig, BellmanSelector
from coop_nav2.joint_assignment_coordinator import JointAssignmentCoordinator


def row(robot, scores, epoch=4, registry="ports-v2", stamp=10.0):
    return ScoreRow(robot, epoch, registry, stamp, scores)


class JointPortAssignmentTests(unittest.TestCase):
    def test_previous_complete_epoch_and_commit_lock(self):
        coordinator = JointAssignmentCoordinator(["r1", "r2"], epoch_sec=2.0)
        first = ScoreRow("r1", 1, "v1", 2.1, {"p1": 10, "p2": 9}, 2, "p2")
        second = ScoreRow("r2", 1, "v1", 2.2, {"p1": 10, "p2": 1}, 2, "")
        coordinator.ingest(first, 2.2)
        with self.assertRaises(SnapshotUnavailable):
            coordinator.solve(4.1)
        coordinator.ingest(second, 2.3)
        epoch, assignment, total = coordinator.solve(4.1)
        self.assertEqual(epoch, 1)
        self.assertEqual(assignment, {"r1": "p2", "r2": "p1"})
        self.assertEqual(total, 19)

    def test_version_mismatch_does_not_apply_joint_decision(self):
        coordinator = JointAssignmentCoordinator(["r1", "r2"])
        coordinator.ingest(row("r1", {"p1": 1}, epoch=1, registry="v1", stamp=2.1), 2.2)
        coordinator.ingest(row("r2", {"p1": 1}, epoch=1, registry="v2", stamp=2.1), 2.2)
        with self.assertRaises(SnapshotUnavailable):
            coordinator.solve(4.1)

    def test_private_maps_can_have_different_port_sets(self):
        coordinator = JointAssignmentCoordinator(["r1", "r2"])
        coordinator.ingest(row("r1", {"p1": 2}, epoch=1,
                               registry="canonical_uid_min_lex_v1", stamp=2.1), 2.2)
        coordinator.ingest(row("r2", {"p2": 3}, epoch=1,
                               registry="canonical_uid_min_lex_v1", stamp=2.1), 2.2)
        _, assignment, _ = coordinator.solve(4.1)
        self.assertEqual(assignment, {"r1": "p1", "r2": "p2"})

    def test_score_export_matches_existing_greedy_selection(self):
        graph = SimpleNamespace(skeleton_dist=lambda robot_node, port_node: float(port_node))
        ports = [SimpleNamespace(canonical_uid="p1", safe_position=(1.0, 0.0),
                                 position=(1.0, 0.0), outward_dir=(1.0, 0.0),
                                 info_gain=0.7, anchor_node_id=1, terminal_cost=0.0),
                 SimpleNamespace(canonical_uid="p2", safe_position=(2.0, 0.0),
                                 position=(2.0, 0.0), outward_dir=(1.0, 0.0),
                                 info_gain=0.5, anchor_node_id=2, terminal_cost=0.0)]
        selector = BellmanSelector(BellmanConfig(select_mode="greedy"))
        scores = selector.score_candidates_for_joint_assignment(
            ports, graph, 0, (0.0, 0.0), (4.0, 0.0))
        self.assertIsNone(selector._committed_uid)
        selected = selector.select(ports, graph, 0, (0.0, 0.0), (4.0, 0.0))
        expected = {b.uid: b.reward - min(1.0, b.skel_dist / 15.0)
                    for b in selected.breakdowns}
        self.assertEqual(scores, expected)

    def test_joint_assignment_avoids_duplicate_independent_choice(self):
        rows = [row("r1", {"p1": 10, "p2": 9}),
                row("r2", {"p1": 10, "p2": 1})]
        assignment, total = solve_common_snapshot(rows, ["r1", "r2"])
        self.assertEqual(assignment, {"r1": "p2", "r2": "p1"})
        self.assertEqual(total, 19)

    def test_idle_when_all_eligible_scores_negative(self):
        assignment, total = solve_common_snapshot(
            [row("r1", {"p1": -1}), row("r2", {})], ["r1", "r2"],
            idle_utility=0)
        self.assertEqual(assignment, {"r1": None, "r2": None})
        self.assertEqual(total, 0)

    def test_preserves_explicit_valid_commitment(self):
        rows = [row("r1", {"p1": 1, "p2": 100}),
                row("r2", {"p1": 9, "p2": 2})]
        assignment, total = solve_common_snapshot(
            rows, ["r1", "r2"], locked={"r1": "p1"})
        self.assertEqual(assignment, {"r1": "p1", "r2": "p2"})
        self.assertEqual(total, 3)

    def test_incomplete_or_inconsistent_snapshot_rejected(self):
        with self.assertRaises(SnapshotUnavailable):
            solve_common_snapshot([row("r1", {"p": 1})], ["r1", "r2"])
        with self.assertRaises(SnapshotUnavailable):
            solve_common_snapshot([row("r1", {"p": 1}),
                                   row("r2", {"p": 2}, epoch=5)], ["r1", "r2"])
        with self.assertRaises(SnapshotUnavailable):
            solve_common_snapshot([row("r1", {"p": 1}, stamp=1)], ["r1"],
                                  now_sec=10, max_age_sec=2)
        with self.assertRaises(SnapshotUnavailable):
            solve_common_snapshot([row("r1", {"p": 1}), row("r2", {"p": 2})],
                                  ["r1", "r2"], locked={"r1": "p", "r2": "p"})

    def test_deterministic_for_identical_rows(self):
        rows = [row("r2", {"p1": 1, "p2": 1}),
                row("r1", {"p1": 1, "p2": 1})]
        first = solve_common_snapshot(rows, ["r2", "r1"])[0]
        second = solve_common_snapshot(list(reversed(rows)), ["r1", "r2"])[0]
        self.assertEqual(first, second)
        self.assertEqual(set(first.values()), {"p1", "p2"})

    def test_small_random_cases_against_brute_force(self):
        rng = random.Random(612)
        for _ in range(80):
            n = rng.randrange(1, 5)
            m = rng.randrange(0, 5)
            robots = ["r%d" % i for i in range(n)]
            ports = ["p%d" % j for j in range(m)]
            scores = {i: {p: rng.randrange(-4, 8) for p in ports
                          if rng.randrange(3) != 0} for i in robots}
            got, value = solve_common_snapshot(
                [row(i, scores[i]) for i in robots], robots, idle_utility=0)
            best = float("-inf")
            for choices in itertools.product(*[[None] + list(scores[i]) for i in robots]):
                assigned = [p for p in choices if p is not None]
                if len(assigned) != len(set(assigned)):
                    continue
                best = max(best, sum(scores[i][p] if p else 0
                                     for i, p in zip(robots, choices)))
            self.assertEqual(value, best)
            self.assertEqual(len([p for p in got.values() if p is not None]),
                             len(set(p for p in got.values() if p is not None)))


if __name__ == "__main__":
    unittest.main()
