"""Assemble immutable team score rows and solve a prior complete epoch."""

import math

from .joint_port_assignment import SnapshotUnavailable, solve_common_snapshot


class JointAssignmentCoordinator:
    def __init__(self, robot_ids, epoch_sec=2.0, max_age_sec=5.0):
        self.robot_ids = tuple(sorted(set(robot_ids)))
        if len(self.robot_ids) != len(robot_ids):
            raise ValueError("duplicate robot IDs")
        self.epoch_sec = float(epoch_sec)
        self.max_age_sec = float(max_age_sec)
        if self.epoch_sec <= 0 or self.max_age_sec < self.epoch_sec:
            raise ValueError("invalid epoch duration or freshness window")
        self.rows = {}
        self.last_time = None

    def epoch(self, now):
        return int(math.floor(float(now) / self.epoch_sec))

    def ingest(self, row, now):
        if row.robot_id not in self.robot_ids:
            return False
        if self.last_time is not None and now < self.last_time - self.epoch_sec:
            self.rows.clear()  # /clock reset between Gazebo runs
        self.last_time = now
        current = self.epoch(now)
        if row.epoch < current - 3 or row.epoch > current + 1:
            return False
        epoch_rows = self.rows.setdefault(row.epoch, {})
        if row.robot_id in epoch_rows:
            # The first score row is immutable for that epoch. Repeated ROS
            # delivery must not let teammates solve different matrices.
            return epoch_rows[row.robot_id] == row
        epoch_rows[row.robot_id] = row
        for old in list(self.rows):
            if old < current - 3:
                self.rows.pop(old, None)
        return True

    def solve(self, now):
        """Return (epoch, assignment, utility), or raise SnapshotUnavailable."""
        current = self.epoch(now)
        for epoch in sorted((e for e in self.rows if e < current), reverse=True):
            batch = self.rows[epoch]
            if set(batch) != set(self.robot_ids):
                continue
            rows = [batch[i] for i in self.robot_ids]
            if any(now - r.stamp > self.max_age_sec or now < r.stamp for r in rows):
                continue
            if len({r.registry_version for r in rows}) != 1:
                continue
            active = [r for r in rows if r.state == 2]
            if not active:
                return epoch, {}, 0.0
            locked = {r.robot_id: r.committed_port for r in active
                      if r.committed_port and r.committed_port in r.scores}
            assignment, utility = solve_common_snapshot(
                active, [r.robot_id for r in active], now_sec=now,
                max_age_sec=self.max_age_sec, locked=locked)
            return epoch, assignment, utility
        raise SnapshotUnavailable("no complete fresh common epoch")
