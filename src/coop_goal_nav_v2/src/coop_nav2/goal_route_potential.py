"""Strategic goal cost on a coarse *hypothetical* occupancy grid.

Known walls are forbidden; unknown cells have cost ``1 + unknown_penalty``.
This field ranks ports only.  It is never a path or safety certificate for
move_base, which continues to use the robot's private known-free costmap.
"""

import heapq
import math

import numpy as np


class GoalRoutePotential(object):
    def __init__(self, map_view, goal_xy, query_points=(), cell_size_m=0.20,
                 unknown_penalty=0.30, max_side_cells=320):
        if map_view is None or map_view.res <= 0 or goal_xy is None:
            raise ValueError("a valid map and goal are required")
        if cell_size_m <= 0 or unknown_penalty < 0 or max_side_cells < 8:
            raise ValueError("invalid strategic-grid parameters")
        self.map_view = map_view
        points = [goal_xy] + list(query_points)
        fine_cells = [map_view.world_to_cell(*xy) for xy in points]
        low_r = min([0] + [r for r, _ in fine_cells])
        high_r = max([map_view.h - 1] + [r for r, _ in fine_cells])
        low_c = min([0] + [c for _, c in fine_cells])
        high_c = max([map_view.w - 1] + [c for _, c in fine_cells])
        factor = max(1, int(math.ceil(cell_size_m / map_view.res)),
                     int(math.ceil((high_r - low_r + 1) / float(max_side_cells - 4))),
                     int(math.ceil((high_c - low_c + 1) / float(max_side_cells - 4))))
        self.factor = factor
        self.step_m = factor * map_view.res
        self.r0 = low_r // factor - 1
        self.c0 = low_c // factor - 1
        self.h = high_r // factor - self.r0 + 2
        self.w = high_c // factor - self.c0 + 2
        self.weight = np.full((self.h, self.w), 1.0 + unknown_penalty, dtype=np.float32)
        grid = map_view.grid
        for r in range(self.h):
            fr0 = (self.r0 + r) * factor
            fr1 = fr0 + factor
            rr0, rr1 = max(0, fr0), min(map_view.h, fr1)
            if rr0 >= rr1:
                continue
            for c in range(self.w):
                fc0 = (self.c0 + c) * factor
                fc1 = fc0 + factor
                cc0, cc1 = max(0, fc0), min(map_view.w, fc1)
                if cc0 >= cc1:
                    continue
                block = grid[rr0:rr1, cc0:cc1]
                # Conservative pooling of known walls; partial/outside blocks
                # retain an unknown cost instead of pretending they are free.
                if np.any(block >= map_view.occ_threshold):
                    self.weight[r, c] = np.inf
                elif (fr0 >= 0 and fr1 <= map_view.h and
                      fc0 >= 0 and fc1 <= map_view.w and np.all(block >= 0)):
                    self.weight[r, c] = 1.0
        self.distance = np.full((self.h, self.w), np.inf, dtype=np.float64)
        origin = self._index(goal_xy)
        if origin is not None and math.isfinite(float(self.weight[origin])):
            self._dijkstra(origin)

    def _index(self, xy):
        fr, fc = self.map_view.world_to_cell(*xy)
        r = fr // self.factor - self.r0
        c = fc // self.factor - self.c0
        if 0 <= r < self.h and 0 <= c < self.w:
            return r, c
        return None

    def _dijkstra(self, origin):
        self.distance[origin] = 0.0
        heap = [(0.0, origin[0], origin[1])]
        while heap:
            distance, r, c = heapq.heappop(heap)
            if distance > self.distance[r, c]:
                continue
            for dr, dc, length in ((1, 0, 1.0), (-1, 0, 1.0),
                                   (0, 1, 1.0), (0, -1, 1.0),
                                   (1, 1, math.sqrt(2)), (1, -1, math.sqrt(2)),
                                   (-1, 1, math.sqrt(2)), (-1, -1, math.sqrt(2))):
                nr, nc = r + dr, c + dc
                if not (0 <= nr < self.h and 0 <= nc < self.w):
                    continue
                if not math.isfinite(float(self.weight[nr, nc])):
                    continue
                # Do not cross a known wall diagonally at a grid corner.
                if dr and dc and (not math.isfinite(float(self.weight[r + dr, c])) or
                                  not math.isfinite(float(self.weight[r, c + dc]))):
                    continue
                step = self.step_m * length * 0.5 * (
                    float(self.weight[r, c]) + float(self.weight[nr, nc]))
                nd = distance + step
                if nd < self.distance[nr, nc]:
                    self.distance[nr, nc] = nd
                    heapq.heappush(heap, (nd, nr, nc))

    def cost_at(self, xy):
        index = self._index(xy)
        return float(self.distance[index]) if index is not None else float("inf")
