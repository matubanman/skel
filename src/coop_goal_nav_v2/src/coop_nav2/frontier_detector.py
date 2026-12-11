"""frontier_detector —— 本车可达前沿检测。

设计对应:阶段2 §2 `frontier_detector.FrontierDetector` + 补订#11。
职责单一:只回答"当前本车 OccupancyGrid 里有哪些【可达】前沿"。
硬约束(与旧 _extract_mos_frontiers 的根本区别):
  - 【不截断】:无 top-N(旧 mos_max_candidates≤10 删除)。
  - 【不打分】:不排序、不掺目标方向/信息增益优先级。
  - 【不融合】:不做队友覆盖抑制、不碰全局地图。
  - 【不丢弃】:补订#11 —— 允许用基本噪声、长度和障碍净空阈值定义"什么算前沿",
    但一旦某簇通过阈值成为 FrontierObservation,就【全部】输出,后续环节禁止静默丢。
"""
import math
from collections import deque

import numpy as np


class FrontierObservation(object):
    __slots__ = ("position", "safe_position", "outward_dir", "size",
                 "info_gain", "source_robot", "stamp")

    def __init__(self, position, safe_position, outward_dir, size,
                 info_gain, source_robot, stamp):
        self.position = position          # 前沿代表点(world)
        self.safe_position = safe_position  # 已知自由区内可导航点(world)
        self.outward_dir = outward_dir    # 已知->未知 单位向量
        self.size = size                  # 前沿簇像元数
        self.info_gain = info_gain        # [0,1] 本车图估计
        self.source_robot = source_robot
        self.stamp = stamp

    def __repr__(self):
        return "Frontier(pos=(%.2f,%.2f) size=%d ig=%.2f)" % (
            self.position[0], self.position[1], self.size, self.info_gain)


class FrontierDetector(object):
    def __init__(self, min_area_cells=4, min_unknown_contact_cells=2,
                 min_obstacle_dist_m=0.35, info_radius_m=1.0, inset_m=0.35,
                 min_length_m=0.40):
        # 全是"噪声/占位阈值"(补订#11):只决定什么算前沿,不做排序/优先级/删除
        self.min_area_cells = int(min_area_cells)
        self.min_unknown_contact_cells = int(min_unknown_contact_cells)
        self.min_obstacle_dist_m = float(min_obstacle_dist_m)
        self.info_radius_m = float(info_radius_m)
        self.inset_m = float(inset_m)
        self.min_length_m = float(min_length_m)

    def detect(self, mv, robot_xy, robot_name="", stamp=0.0):
        """返回本车可达前沿的【全部】FrontierObservation(不排序、不截断)。"""
        reach = mv.reachable_mask(robot_xy)
        unknown = mv.unknown_mask
        H, W = mv.h, mv.w

        # 前沿格 = 可达自由格 且 4-邻含未知
        up = np.zeros_like(unknown)
        up[1:, :] |= unknown[:-1, :]
        up[:-1, :] |= unknown[1:, :]
        up[:, 1:] |= unknown[:, :-1]
        up[:, :-1] |= unknown[:, 1:]
        fcells = reach & up

        # 必须在聚簇前裁掉贴墙像元。旧实现只检查内移后的 safe_position，
        # 导致贴墙代表点可通过“向自由区吸附安全点”绕过净空门槛。
        if self.min_obstacle_dist_m > 0.0:
            fcells &= mv.clearance_field() >= self.min_obstacle_dist_m

        if not fcells.any():
            return []

        # 8-连通聚簇(纯 numpy BFS)
        labels = self._label(fcells)
        # 前沿近似为一像元宽曲线，因此 cell 数 * resolution 可作为长度。
        # 按米设下限可避免 0.025/0.05 m 地图使用同一 cell 阈值时行为不一致。
        min_component_cells = max(
            self.min_area_cells,
            int(math.ceil(max(0.0, self.min_length_m) / mv.res)))
        out = []
        for lab in range(1, labels[1] + 1):
            comp = np.argwhere(labels[0] == lab)  # [(r,c),...]
            if comp.shape[0] < min_component_cells:
                continue  # 噪声地板

            # 未知接触计数(占位阈值)
            uc = 0
            for (r, c) in comp:
                for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and unknown[rr, cc]:
                        uc += 1
                        break
            if uc < self.min_unknown_contact_cells:
                continue

            fobs = self._make_observation(mv, comp, unknown, reach, robot_name, stamp)
            if fobs is not None:
                out.append(fobs)
        return out

    # ---------- 单簇 -> 观测 ----------
    def _make_observation(self, mv, comp, unknown, reach, robot_name, stamp):
        H, W = mv.h, mv.w
        centroid = comp.mean(axis=0)  # (r,c)
        # 代表格 = 最靠近质心的簇格
        d2 = ((comp - centroid) ** 2).sum(axis=1)
        rep_r, rep_c = comp[int(np.argmin(d2))]
        rep_xy = mv.cell_to_world(rep_r, rep_c)

        # outward:代表格及邻域指向未知的平均方向
        ox = oy = 0.0
        for (r, c) in comp:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if dr == 0 and dc == 0:
                        continue
                    rr, cc = r + dr, c + dc
                    if 0 <= rr < H and 0 <= cc < W and unknown[rr, cc]:
                        ox += dc
                        oy += dr
        n = math.hypot(ox, oy)
        if n < 1e-9:
            return None
        # ``ox,oy`` are expressed in grid axes.  A robot map can be rotated
        # relative to the shared world frame, so publish/consume the direction
        # only after the MapView has rotated it into its public coordinates.
        outward = mv.grid_vector_to_world(ox / n, oy / n)
        world_n = math.hypot(outward[0], outward[1])
        if world_n < 1e-9:
            return None
        outward = (outward[0] / world_n, outward[1] / world_n)

        # 安全点:沿 -outward 内移到已知自由区,吸附最近可达自由格
        sx = rep_xy[0] - outward[0] * self.inset_m
        sy = rep_xy[1] - outward[1] * self.inset_m
        sr, sc = mv.world_to_cell(sx, sy)
        snap = mv._snap_free_cell(sr, sc, radius=4)
        if snap is None or not reach[snap[0], snap[1]]:
            # 退回代表格自身若可达
            if reach[rep_r, rep_c]:
                snap = (rep_r, rep_c)
            else:
                return None
        safe_xy = mv.cell_to_world(snap[0], snap[1])

        # 占位阈值:安全点净空
        if mv.clearance_at(safe_xy) < self.min_obstacle_dist_m:
            return None

        info = self._info_gain(mv, rep_xy)
        return FrontierObservation(
            position=rep_xy, safe_position=safe_xy, outward_dir=outward,
            size=int(comp.shape[0]), info_gain=info,
            source_robot=robot_name, stamp=stamp)

    def _info_gain(self, mv, xy):
        """代表点周围一个圆盘内未知占比 -> [0,1]。"""
        rad = max(1, int(round(self.info_radius_m / mv.res)))
        r0, c0 = mv.world_to_cell(xy[0], xy[1])
        unknown = mv.unknown_mask
        rlo, rhi = max(0, r0 - rad), min(mv.h, r0 + rad + 1)
        clo, chi = max(0, c0 - rad), min(mv.w, c0 + rad + 1)
        sub = unknown[rlo:rhi, clo:chi]
        if sub.size == 0:
            return 0.0
        return float(sub.mean())

    # ---------- 8-连通标记 ----------
    @staticmethod
    def _label(mask):
        H, W = mask.shape
        lab = np.zeros((H, W), np.int32)
        cur = 0
        for r in range(H):
            for c in range(W):
                if mask[r, c] and lab[r, c] == 0:
                    cur += 1
                    q = deque([(r, c)])
                    lab[r, c] = cur
                    while q:
                        rr, cc = q.popleft()
                        for dr in (-1, 0, 1):
                            for dc in (-1, 0, 1):
                                if dr == 0 and dc == 0:
                                    continue
                                nr, nc = rr + dr, cc + dc
                                if 0 <= nr < H and 0 <= nc < W and mask[nr, nc] and lab[nr, nc] == 0:
                                    lab[nr, nc] = cur
                                    q.append((nr, nc))
        return lab, cur
