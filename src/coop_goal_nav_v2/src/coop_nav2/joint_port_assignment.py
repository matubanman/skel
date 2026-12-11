"""Experimental snapshot-level robot--port assignment.

This module does not publish score rows or change the running ROS policy.  A
caller must supply one eligible-port score row from every participating robot,
all computed for the same decision epoch and port-registry version.  The
matching guarantee is therefore conditional on a common, fresh snapshot.
"""

import math
from dataclasses import dataclass


class SnapshotUnavailable(ValueError):
    """The team does not have a common assignment snapshot."""


@dataclass(frozen=True)
class ScoreRow:
    robot_id: str
    epoch: int
    registry_version: str
    stamp: float
    scores: dict  # canonical port ID -> finite utility; absent means ineligible
    state: int = 2  # State.EXPAND; other states submit an empty row
    committed_port: str = ""


def greedy_utility(breakdown, w_geo=1.0, geo_scale_m=15.0):
    """Match BellmanSelector's existing fixed-weight greedy utility."""
    return (breakdown.reward - float(w_geo) *
            min(1.0, breakdown.skel_dist / max(0.1, float(geo_scale_m))))


def solve_common_snapshot(rows, expected_robot_ids, now_sec=None,
                          max_age_sec=None, idle_utility=None, locked=None):
    """Return (robot->port-or-None, team utility) for a common snapshot.

    ``locked`` reserves already committed ports.  It is deliberately explicit:
    the caller, not this optimizer, decides whether an approach commitment is
    still valid.  No assignment is returned for incomplete/stale snapshots.
    """
    expected = list(expected_robot_ids)
    robot_ids = sorted(set(expected))
    if len(robot_ids) != len(expected):
        raise SnapshotUnavailable("duplicate expected robot ID")
    if len(rows) != len(robot_ids):
        raise SnapshotUnavailable("incomplete team score rows")
    by_id = {r.robot_id: r for r in rows}
    if len(by_id) != len(rows) or set(by_id) != set(robot_ids):
        raise SnapshotUnavailable("duplicate or unexpected score row")
    if len({(r.epoch, r.registry_version) for r in rows}) != 1:
        raise SnapshotUnavailable("mixed decision epochs or registry versions")
    if max_age_sec is not None:
        if now_sec is None or max_age_sec < 0:
            raise ValueError("freshness check requires now_sec and nonnegative max_age_sec")
        for row in rows:
            age = float(now_sec) - float(row.stamp)
            if not math.isfinite(age) or age < 0 or age > max_age_sec:
                raise SnapshotUnavailable("stale or future score row")
    for row in rows:
        for port_id, score in row.scores.items():
            if not isinstance(port_id, str) or not port_id:
                raise ValueError("port IDs must be nonempty canonical strings")
            if not math.isfinite(score) or abs(score) > 1e9:
                raise ValueError("port utilities must be finite and bounded")
    if idle_utility is None:
        # Preserve the old policy's preference to explore whenever a valid
        # port exists.  Explicit idle values can instead encode a real wait or
        # fallback action and should be calibrated experimentally.
        values = [v for row in rows for v in row.scores.values()]
        idle_utility = min(values) - 1.0 if values else 0.0
    if not math.isfinite(idle_utility) or abs(idle_utility) > 1e10:
        raise ValueError("idle utility must be finite and bounded")

    locks = dict(locked or {})
    if not set(locks).issubset(by_id):
        raise ValueError("unknown robot in locked assignments")
    reserved = [p for p in locks.values() if p is not None]
    if len(reserved) != len(set(reserved)):
        raise SnapshotUnavailable("conflicting port commitments")
    for robot_id, port_id in locks.items():
        if port_id is not None and port_id not in by_id[robot_id].scores:
            raise SnapshotUnavailable("committed port is no longer eligible")

    assignment = dict(locks)
    active = [robot_id for robot_id in robot_ids if robot_id not in locks]
    ports = sorted(set().union(*(set(by_id[i].scores) for i in active)) - set(reserved)) if active else []
    if active:
        # Private dummy columns represent each robot's idle action.  All other
        # dummy columns, and missing eligibility edges, are forbidden.
        columns = [("port", p) for p in ports] + [("idle", i) for i in active]
        admissible = [abs(float(idle_utility))]
        admissible.extend(abs(float(v)) for i in active for v in by_id[i].scores.values())
        bound = max(admissible) + 1.0
        forbidden = (2 * len(active) + 2) * bound
        cost = []
        for robot_id in active:
            row = by_id[robot_id]
            cost.append([
                (-row.scores[key] if kind == "port" and key in row.scores else
                 -idle_utility if kind == "idle" and key == robot_id else forbidden)
                for kind, key in columns
            ])
        for row_idx, (robot_id, col_idx) in enumerate(zip(active, _minimum_cost_matching(cost))):
            kind, key = columns[col_idx]
            if cost[row_idx][col_idx] == forbidden:
                raise SnapshotUnavailable("no admissible assignment")
            assignment[robot_id] = key if kind == "port" else None

    total = sum(by_id[i].scores[p] if p is not None else idle_utility
                for i, p in assignment.items())
    return assignment, total


def _minimum_cost_matching(cost):
    """Rectangular Hungarian algorithm, n rows <= m columns, O(n^2 m)."""
    n = len(cost)
    m = len(cost[0])
    if n > m or any(len(row) != m for row in cost):
        raise ValueError("invalid matching cost matrix")
    u = [0.0] * (n + 1)
    v = [0.0] * (m + 1)
    p = [0] * (m + 1)
    way = [0] * (m + 1)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = float("inf")
            j1 = 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                cur = cost[i0 - 1][j - 1] - u[i0] - v[j]
                if cur < minv[j]:
                    minv[j] = cur
                    way[j] = j0
                if minv[j] < delta:
                    delta = minv[j]
                    j1 = j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                elif j:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    result = [None] * n
    for j in range(1, m + 1):
        if p[j]:
            result[p[j] - 1] = j - 1
    return result
