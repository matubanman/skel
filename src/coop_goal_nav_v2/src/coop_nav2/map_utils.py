"""map_utils —— 本车 OccupancyGrid 的只读视图。

设计对应:阶段2 §2 `map_utils.MapView`。纯 numpy 实现;cv2 仅用于加速间隙距离场,
不可用时自动回退纯 numpy chamfer。不 import rospy —— ROS 层负责把 OccupancyGrid 转成
(grid, resolution, origin) 再构造 MapView,保证本模块可脱 ROS 单测。

Gazebo/SLAM 中每车 ``<robot>/map`` 会相对公共 ``world`` 漂移。
``WorldMapView`` 把这个刚体变换收口在视图边界：决策层所有输入/输出
仍为 world 坐标，而占据、可达性和视线查询总是在原生 map 栅格内进行。

占用约定(ROS 标准):-1 未知;0..100 占用概率;>=occ_threshold 视为已知墙。
栅格索引:grid[row, col],row 对应 y(向上),col 对应 x(向右)。
"""
import math
from collections import deque

import numpy as np

try:
    import cv2  # 仅用于间隙距离场加速
except Exception:  # pragma: no cover - cv2 缺失时回退
    cv2 = None

SQRT2 = math.sqrt(2.0)


class RigidTransform2D(object):
    """Planar ``target <- source`` rigid transform, independent of ROS."""

    __slots__ = ("x", "y", "yaw", "cos", "sin")

    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.x = float(x)
        self.y = float(y)
        self.yaw = float(yaw)
        self.cos = math.cos(self.yaw)
        self.sin = math.sin(self.yaw)

    def transform_point(self, xy):
        px, py = float(xy[0]), float(xy[1])
        return (self.x + self.cos * px - self.sin * py,
                self.y + self.sin * px + self.cos * py)

    def inverse_point(self, xy):
        dx, dy = float(xy[0]) - self.x, float(xy[1]) - self.y
        return (self.cos * dx + self.sin * dy,
                -self.sin * dx + self.cos * dy)

    def transform_vector(self, xy):
        vx, vy = float(xy[0]), float(xy[1])
        return (self.cos * vx - self.sin * vy,
                self.sin * vx + self.cos * vy)

    def transform_arrays(self, x, y):
        """Vectorised point transform for numpy-broadcastable arrays."""
        return (self.x + self.cos * x - self.sin * y,
                self.y + self.sin * x + self.cos * y)


class MapView(object):
    def __init__(self, grid, resolution, origin=(0.0, 0.0), occ_threshold=65):
        """Native OccupancyGrid view.

        ``origin`` is ``(x, y)`` or ``(x, y, yaw)`` in this view's public
        coordinate frame.  The optional yaw is the OccupancyGrid origin pose;
        old callers using an axis-aligned two-tuple retain identical behaviour.
        """
        self.grid = np.asarray(grid)
        self.h, self.w = self.grid.shape
        self.res = float(resolution)
        self.ox, self.oy = float(origin[0]), float(origin[1])
        self.origin_yaw = float(origin[2]) if len(origin) >= 3 else 0.0
        self._origin_cos = math.cos(self.origin_yaw)
        self._origin_sin = math.sin(self.origin_yaw)
        self.occ_threshold = int(occ_threshold)
        # 三掩膜(懒计算)
        self._free = None
        self._unknown = None
        self._obstacle = None
        self._clear = None  # 间隙距离场(米)

    # ---------- 掩膜 ----------
    @property
    def unknown_mask(self):
        if self._unknown is None:
            self._unknown = self.grid < 0
        return self._unknown

    @property
    def obstacle_mask(self):
        if self._obstacle is None:
            self._obstacle = self.grid >= self.occ_threshold
        return self._obstacle

    @property
    def free_mask(self):
        if self._free is None:
            self._free = (self.grid >= 0) & (self.grid < self.occ_threshold)
        return self._free

    # ---------- 坐标 ----------
    def world_to_cell(self, x, y):
        dx, dy = float(x) - self.ox, float(y) - self.oy
        gx = self._origin_cos * dx + self._origin_sin * dy
        gy = -self._origin_sin * dx + self._origin_cos * dy
        c = int(math.floor(gx / self.res))
        r = int(math.floor(gy / self.res))
        return r, c

    def cell_to_world(self, r, c):
        gx = (c + 0.5) * self.res
        gy = (r + 0.5) * self.res
        x = self.ox + self._origin_cos * gx - self._origin_sin * gy
        y = self.oy + self._origin_sin * gx + self._origin_cos * gy
        return x, y

    def cell_centers_to_world(self, rows, cols):
        """Vectorised ``cell_to_world`` for numpy-broadcastable indices."""
        gx = (cols + 0.5) * self.res
        gy = (rows + 0.5) * self.res
        return (self.ox + self._origin_cos * gx - self._origin_sin * gy,
                self.oy + self._origin_sin * gx + self._origin_cos * gy)

    def grid_vector_to_world(self, dc, dr):
        """Rotate a grid-axis vector into this view's public frame."""
        return (self._origin_cos * dc - self._origin_sin * dr,
                self._origin_sin * dc + self._origin_cos * dr)

    def cell_bounds_for_world_radius(self, xy, radius):
        """Cell AABB covering a public-frame square around ``xy``.

        All four corners are transformed.  Using only two diagonal corners is
        incorrect when the grid and public frame have a relative rotation.
        Bounds are intentionally unclipped so callers can apply their own map
        limits exactly as before.
        """
        px, py = float(xy[0]), float(xy[1])
        rad = max(0.0, float(radius))
        cells = [self.world_to_cell(px + sx * rad, py + sy * rad)
                 for sx in (-1.0, 1.0) for sy in (-1.0, 1.0)]
        rows = [rc[0] for rc in cells]
        cols = [rc[1] for rc in cells]
        return min(rows), max(rows), min(cols), max(cols)

    def in_bounds(self, r, c):
        return 0 <= r < self.h and 0 <= c < self.w

    # ---------- 点查询 ----------
    def _cell_val_mask(self, xy, mask):
        r, c = self.world_to_cell(xy[0], xy[1])
        if not self.in_bounds(r, c):
            return False
        return bool(mask[r, c])

    def is_known(self, xy):
        r, c = self.world_to_cell(xy[0], xy[1])
        if not self.in_bounds(r, c):
            return False
        return self.grid[r, c] >= 0

    def is_free(self, xy):
        return self._cell_val_mask(xy, self.free_mask)

    def is_occupied(self, xy):
        return self._cell_val_mask(xy, self.obstacle_mask)

    def is_frontier(self, xy):
        """点所在格是否仍是严格前沿:已知自由且 4 邻至少一个未知格。"""
        r, c = self.world_to_cell(xy[0], xy[1])
        if not self.in_bounds(r, c) or not self.free_mask[r, c]:
            return False
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            rr, cc = r + dr, c + dc
            if self.in_bounds(rr, cc) and self.unknown_mask[rr, cc]:
                return True
        return False

    # ---------- 间隙距离场(到最近墙,米) ----------
    def clearance_field(self):
        if self._clear is not None:
            return self._clear
        obst = self.obstacle_mask
        if not obst.any():
            # 无墙 -> 全图间隙给一个大值
            self._clear = np.full((self.h, self.w), self.res * max(self.h, self.w), np.float32)
            return self._clear
        if cv2 is not None:
            free_u8 = (~obst).astype(np.uint8)
            dpx = cv2.distanceTransform(free_u8, cv2.DIST_L2, 5)
            self._clear = dpx.astype(np.float32) * self.res
        else:
            self._clear = self._chamfer(obst).astype(np.float32) * self.res
        return self._clear

    def clearance_at(self, xy):
        r, c = self.world_to_cell(xy[0], xy[1])
        if not self.in_bounds(r, c):
            return 0.0
        return float(self.clearance_field()[r, c])

    def _chamfer(self, obst):
        """纯 numpy 两遍 chamfer 距离(cell 数,近似欧氏),cv2 缺失时回退。"""
        INF = float(self.h + self.w) * 2.0
        d = np.where(obst, 0.0, INF).astype(np.float64)
        H, W = self.h, self.w
        for r in range(H):
            for c in range(W):
                v = d[r, c]
                if r > 0:
                    v = min(v, d[r - 1, c] + 1.0)
                    if c > 0:
                        v = min(v, d[r - 1, c - 1] + SQRT2)
                    if c < W - 1:
                        v = min(v, d[r - 1, c + 1] + SQRT2)
                if c > 0:
                    v = min(v, d[r, c - 1] + 1.0)
                d[r, c] = v
        for r in range(H - 1, -1, -1):
            for c in range(W - 1, -1, -1):
                v = d[r, c]
                if r < H - 1:
                    v = min(v, d[r + 1, c] + 1.0)
                    if c > 0:
                        v = min(v, d[r + 1, c - 1] + SQRT2)
                    if c < W - 1:
                        v = min(v, d[r + 1, c + 1] + SQRT2)
                if c < W - 1:
                    v = min(v, d[r, c + 1] + 1.0)
                d[r, c] = v
        return d

    # ---------- 可达性 ----------
    def _snap_free_cell(self, r, c, radius=6):
        """把 (r,c) 吸附到最近的自由格(小半径内)。找不到返回 None。"""
        free = self.free_mask
        if self.in_bounds(r, c) and free[r, c]:
            return r, c
        best = None
        best_d = None
        for dr in range(-radius, radius + 1):
            for dc in range(-radius, radius + 1):
                rr, cc = r + dr, c + dc
                if self.in_bounds(rr, cc) and free[rr, cc]:
                    d = dr * dr + dc * dc
                    if best_d is None or d < best_d:
                        best_d, best = d, (rr, cc)
        return best

    def reachable_mask(self, seed_xy):
        """从 seed 出发,自由格 4-连通泛洪,返回可达自由格布尔掩膜。"""
        free = self.free_mask
        out = np.zeros((self.h, self.w), bool)
        r0, c0 = self.world_to_cell(seed_xy[0], seed_xy[1])
        snap = self._snap_free_cell(r0, c0)
        if snap is None:
            return out
        q = deque([snap])
        out[snap[0], snap[1]] = True
        while q:
            r, c = q.popleft()
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.h and 0 <= cc < self.w and free[rr, cc] and not out[rr, cc]:
                    out[rr, cc] = True
                    q.append((rr, cc))
        return out

    def reachable(self, seed_xy, xy, _cache=None):
        m = self.reachable_mask(seed_xy)
        r, c = self.world_to_cell(xy[0], xy[1])
        snap = self._snap_free_cell(r, c, radius=3)
        if snap is None:
            return False
        return bool(m[snap[0], snap[1]])

    # ---------- 视线 ----------
    def line_known_free(self, a_xy, b_xy):
        """a->b 直线经过的格全部已知且非墙 -> True(遇未知或墙 -> False)。"""
        r0, c0 = self.world_to_cell(a_xy[0], a_xy[1])
        r1, c1 = self.world_to_cell(b_xy[0], b_xy[1])
        for (r, c) in _bresenham(r0, c0, r1, c1):
            if not self.in_bounds(r, c):
                return False
            v = self.grid[r, c]
            if v < 0 or v >= self.occ_threshold:  # 未知 或 墙
                return False
        return True

    def line_known_free_with_clearance(self, a_xy, b_xy,
                                       min_clearance_m=0.0):
        """Whether the whole segment is known/free with obstacle clearance.

        ``move_base`` plans on an inflated costmap, whereas the decision map
        stores raw occupancy probabilities.  A raw-free cell immediately next
        to a wall can therefore be an unusable (high inflated-cost) navigation
        goal.  This query keeps the zero-clearance behaviour identical to
        :meth:`line_known_free`, and otherwise checks every rasterised segment
        cell against the same obstacle distance field used elsewhere in this
        module.  Unknown cells remain forbidden regardless of clearance.
        """
        threshold = max(0.0, float(min_clearance_m))
        clear = self.clearance_field() if threshold > 0.0 else None
        r0, c0 = self.world_to_cell(a_xy[0], a_xy[1])
        r1, c1 = self.world_to_cell(b_xy[0], b_xy[1])
        for (r, c) in _bresenham(r0, c0, r1, c1):
            if not self.in_bounds(r, c):
                return False
            v = self.grid[r, c]
            if v < 0 or v >= self.occ_threshold:
                return False
            if clear is not None and float(clear[r, c]) + 1e-6 < threshold:
                return False
        return True

    def line_known_free_with_clearance_escape(self, a_xy, b_xy,
                                              min_clearance_m=0.0,
                                              require_threshold=True):
        """Known/free LOS that can safely leave a low-clearance start cell.

        A robot can legitimately find its centre slightly inside the decision
        layer's conservative clearance contour (SLAM quantisation and costmap
        inflation use different grids).  Applying the ordinary strict query to
        the *start* cell then creates a trap: every otherwise safe target is
        rejected, including one that moves directly away from the wall.

        This query keeps the endpoint contract strict.  When the start is
        below ``min_clearance_m``, every rasterised cell before reaching the
        threshold must have non-decreasing obstacle clearance; after reaching
        it, the rest of the segment must remain above the threshold.  Thus it
        permits only an outward escape, never motion along/toward the wall or
        through unknown space.  If the start is already safe, behaviour is
        exactly the same as :meth:`line_known_free_with_clearance`.

        ``require_threshold=False`` is only for scanning an unfinished prefix:
        it accepts a still-low-clearance endpoint when the prefix has remained
        monotone.  Such a prefix is not dispatchable; the executor still calls
        the default strict form before returning a move_base target.
        """
        threshold = max(0.0, float(min_clearance_m))
        if threshold <= 0.0:
            return self.line_known_free(a_xy, b_xy)

        clear = self.clearance_field()
        r0, c0 = self.world_to_cell(a_xy[0], a_xy[1])
        r1, c1 = self.world_to_cell(b_xy[0], b_xy[1])
        cells = _bresenham(r0, c0, r1, c1)
        if not cells:
            return False

        # Do not exempt unknown/occupied/out-of-map starts.  The exception is
        # solely for a known-free cell inside a conservative clearance contour.
        sr, sc = cells[0]
        if (not self.in_bounds(sr, sc)
                or self.grid[sr, sc] < 0
                or self.grid[sr, sc] >= self.occ_threshold):
            return False
        start_clear = float(clear[sr, sc])
        if start_clear + 1e-6 >= threshold:
            return self.line_known_free_with_clearance(
                a_xy, b_xy, threshold)

        peak = start_clear
        reached_threshold = False
        for r, c in cells:
            if not self.in_bounds(r, c):
                return False
            v = self.grid[r, c]
            if v < 0 or v >= self.occ_threshold:
                return False
            d = float(clear[r, c])
            if not reached_threshold:
                # Compare against the best clearance reached so far, rather
                # than only the preceding cell.  This also rejects a sequence
                # of small cumulative moves back toward a wall.
                if d + 1e-6 < peak:
                    return False
                peak = max(peak, d)
                if d + 1e-6 >= threshold:
                    reached_threshold = True
            elif d + 1e-6 < threshold:
                return False
        return reached_threshold or not require_threshold

    def bfs_path(self, start_xy, goal_xy, downsample=4):
        """本车已知自由空间 BFS 路径:start->goal 绕开墙(供 BOUNDARY 参考路线)。
        goal 不在自由域内则退到最近可达自由格;完全不可达返回 []。返回 world 折线(已降采样)。"""
        free = self.free_mask
        r0, c0 = self.world_to_cell(start_xy[0], start_xy[1])
        s = self._snap_free_cell(r0, c0, radius=4)
        if s is None:
            return []
        rg, cg = self.world_to_cell(goal_xy[0], goal_xy[1])
        gcell = self._snap_free_cell(rg, cg, radius=6)
        parent = {s: None}
        q = deque([s])
        best = s
        best_d = (s[0] - rg) ** 2 + (s[1] - cg) ** 2
        reached = None
        while q:
            r, c = q.popleft()
            if gcell is not None and (r, c) == gcell:
                reached = (r, c)
                break
            d = (r - rg) ** 2 + (c - cg) ** 2   # 记录最接近目标的已访问格(兜底)
            if d < best_d:
                best_d, best = d, (r, c)
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                rr, cc = r + dr, c + dc
                if 0 <= rr < self.h and 0 <= cc < self.w and free[rr, cc] and (rr, cc) not in parent:
                    parent[(rr, cc)] = (r, c)
                    q.append((rr, cc))
        end = reached if reached is not None else best
        cells = []
        cur = end
        while cur is not None:
            cells.append(cur)
            cur = parent[cur]
        cells.reverse()
        if len(cells) < 2:
            return []
        pts = [self.cell_to_world(cells[0][0], cells[0][1])]
        for i in range(1, len(cells) - 1, max(1, downsample)):
            pts.append(self.cell_to_world(cells[i][0], cells[i][1]))
        pts.append(self.cell_to_world(cells[-1][0], cells[-1][1]))
        return pts

    def line_crosses_known_obstacle(self, a_xy, b_xy, min_run_m=0.0):
        """a->b 是否连续穿过足够厚的【已知墙】。

        ``min_run_m<=0`` 保持原来的严格语义：命中任意一个占用格即返回 True，
        供执行器逐段安全检查使用。构建共享骨架图时可传入一个很小的连续厚度，
        避免 SLAM 中 1~2 格动态障碍残影把真实连通骨架切断。
        未知格和自由格都会中断连续占用计数。
        """
        r0, c0 = self.world_to_cell(a_xy[0], a_xy[1])
        r1, c1 = self.world_to_cell(b_xy[0], b_xy[1])
        min_cells = max(1, int(math.ceil(max(0.0, float(min_run_m)) / self.res - 1e-9)))
        occupied_run = 0
        for (r, c) in _bresenham(r0, c0, r1, c1):
            if self.in_bounds(r, c) and self.grid[r, c] >= self.occ_threshold:
                occupied_run += 1
                if occupied_run >= min_cells:
                    return True
            else:
                occupied_run = 0
        return False


class WorldMapView(MapView):
    """Expose a native map grid through a world-coordinate public API.

    ``native_to_world`` is the latest TF ``world <- <robot>/map``.  All
    inherited MapView algorithms keep operating on native row/column masks;
    polymorphic coordinate conversion ensures their point arguments and
    returned paths/frontiers remain in the shared world frame.
    """

    def __init__(self, native_view, native_to_world):
        if not isinstance(native_view, MapView):
            raise TypeError("native_view must be a MapView")
        if not isinstance(native_to_world, RigidTransform2D):
            raise TypeError("native_to_world must be a RigidTransform2D")
        self.native_view = native_view
        self.native_to_world = native_to_world
        # Initialise masks/caches from the same immutable grid.  Native origin
        # is retained only for internal cell conversion; public methods below
        # always include the outer map->world transform.
        super(WorldMapView, self).__init__(
            native_view.grid, native_view.res,
            origin=(native_view.ox, native_view.oy,
                    native_view.origin_yaw),
            occ_threshold=native_view.occ_threshold)

    def world_to_cell(self, x, y):
        nx, ny = self.native_to_world.inverse_point((x, y))
        return self.native_view.world_to_cell(nx, ny)

    def cell_to_world(self, r, c):
        return self.native_to_world.transform_point(
            self.native_view.cell_to_world(r, c))

    def cell_centers_to_world(self, rows, cols):
        nx, ny = self.native_view.cell_centers_to_world(rows, cols)
        return self.native_to_world.transform_arrays(nx, ny)

    def grid_vector_to_world(self, dc, dr):
        native_vector = self.native_view.grid_vector_to_world(dc, dr)
        return self.native_to_world.transform_vector(native_vector)


def _bresenham(r0, c0, r1, c1):
    """整数 Bresenham,产出 (row,col) 序列(含端点)。"""
    cells = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        cells.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return cells
