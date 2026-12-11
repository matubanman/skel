"""boundary_controller —— 照搬 v1 `_boundary_filter_and_score_frontiers` 的边界扫描选点法。

v1 方法(直接迁移,非重写):每 tick 对【全部可达前沿】(4-连通,构造上都可达,绝不硬拒)按
"边界方向偏置"软评分,再【硬排序 (rear, -score)】:
  score = w_progress·progress_gain(朝目标角推进) + w_alignment·align(沿扫描切向)
        - w_band·off(离本侧墙越远越扣) - band_excess_penalty·max(0,off-band)(超带额外扣)
        - w_distance·d + w_area·log1p(area)
  rear  = 掉头候选(anti_turnback:d≥min_dist 且 align<cos(angle))
排序把【前向(rear=0)一律排在回头(rear=1)前】,同档按 score 降序 —— 于是:
  · 边界前方有可推进前沿 -> 一直朝前扫(一探到底、不折返);
  · 前方被墙堵死(死胡同)-> 回头前沿才成首选,绕墙继续。
每车分一条边(side_id 顺时针:0下 1右 2上 3左),ref 方向 = 该边朝下一角的切向。
无任何可达前沿时沿边界线朝目标角步进(v1 `_boundary_step_target`),不冻结。纯 Python。
"""
import math

_TANGENT = {0: (1.0, 0.0), 1: (0.0, 1.0), 2: (-1.0, 0.0), 3: (0.0, -1.0)}   # 顺时针切向
_INWARD = {0: (0.0, 1.0), 1: (-1.0, 0.0), 2: (0.0, -1.0), 3: (1.0, 0.0)}    # 指向场内
_START = {0: "x_min,y_min", 1: "x_max,y_min", 2: "x_max,y_max", 3: "x_min,y_max"}


class BoundaryConfig(object):
    def __init__(self, **kw):
        # v1 边界评分权重(照搬默认值)
        self.w_progress = kw.get("w_progress", 3.0)
        self.w_alignment = kw.get("w_alignment", 2.0)
        self.w_band = kw.get("w_band", 1.2)
        self.band_excess_penalty = kw.get("band_excess_penalty", 0.8)
        self.w_distance = kw.get("w_distance", 0.25)
        self.w_area = kw.get("w_area", 0.05)
        self.boundary_band_m = kw.get("boundary_band_m", 1.6)
        # v1 anti_turnback(硬回头判据)
        self.turnback_enable = kw.get("turnback_enable", True)
        self.turnback_angle_deg = kw.get("turnback_angle_deg", 120.0)
        self.turnback_min_dist_m = kw.get("turnback_min_dist_m", 0.8)
        # v1 无前沿时沿边界线步进
        self.waypoint_step_m = kw.get("waypoint_step_m", 1.4)
        self.inward_offset_m = kw.get("inward_offset_m", 0.0)


class BoundaryController(object):
    def __init__(self, cfg=None, side_id=0, arena=(-13.5, 12.45, -13.0, 13.15)):
        self.cfg = cfg or BoundaryConfig()
        self.side_id = int(side_id) % 4
        self.x_min, self.x_max, self.y_min, self.y_max = arena
        self.last_mode = ""            # 诊断:forward / rear / step
        self.n_frontiers = 0

    def reset(self):                    # v1 逐 tick 重评分,无承诺状态
        self.last_mode = ""

    def step(self, frontiers, robot_xy, now=0.0):
        """返回 (target_safe_xy, frontier_or_None)。照搬 v1:软评分 + (rear,-score) 排序。"""
        self.n_frontiers = len(frontiers)
        if frontiers:
            scored = self._score(frontiers, robot_xy)
            scored.sort(key=lambda g: (g[0], -g[1]))     # 前向(rear=0)优先,同档 score 降序
            self.last_mode = "rear" if scored[0][0] else "forward"
            f = scored[0][2]
            return f.safe_position, f
        # 无可达前沿 -> 沿边界线朝目标角步进(不冻结)
        self.last_mode = "step"
        return self._step_target(robot_xy), None

    # ---------- v1 边界方向软评分 ----------
    def _score(self, frontiers, robot_xy):
        cp = self._progress(robot_xy)
        tx, ty = _TANGENT[self.side_id]
        rear_cos = math.cos(math.radians(max(0.0, min(180.0, self.cfg.turnback_angle_deg))))
        out = []
        for f in frontiers:
            xy = f.safe_position
            pg = self._progress(xy) - cp                 # 朝目标角推进量
            dx, dy = xy[0] - robot_xy[0], xy[1] - robot_xy[1]
            d = math.hypot(dx, dy)
            align = (dx * tx + dy * ty) / d if d > 1e-9 else 1.0
            off = self._wall_dist(xy)                    # 离本侧墙(≈off_sweep_line)
            band_excess = max(0.0, off - self.cfg.boundary_band_m)
            rear = 1 if (self.cfg.turnback_enable and d >= self.cfg.turnback_min_dist_m
                         and align < rear_cos) else 0
            area = float(getattr(f, "size", 0) or 0)
            score = (self.cfg.w_progress * pg + self.cfg.w_alignment * align
                     - self.cfg.w_band * off - self.cfg.band_excess_penalty * band_excess
                     - self.cfg.w_distance * d + self.cfg.w_area * math.log1p(area))
            out.append((rear, score, f))
        return out

    # ---------- v1 无前沿沿边界线步进 ----------
    def _step_target(self, robot_xy):
        tx, ty = _TANGENT[self.side_id]
        p = self._progress(robot_xy) + self.cfg.waypoint_step_m
        sx, sy = self._side_start()
        ix, iy = _INWARD[self.side_id]
        return (sx + tx * p + ix * self.cfg.inward_offset_m,
                sy + ty * p + iy * self.cfg.inward_offset_m)

    # ---------- 分侧几何 ----------
    def _wall_dist(self, xy):
        x, y = xy
        return (y - self.y_min, self.x_max - x, self.y_max - y, x - self.x_min)[self.side_id]

    def _progress(self, xy):
        x, y = xy
        if self.side_id == 0:
            return x - self.x_min
        if self.side_id == 1:
            return y - self.y_min
        if self.side_id == 2:
            return self.x_max - x
        return self.y_max - y

    def _side_start(self):
        return {0: (self.x_min, self.y_min), 1: (self.x_max, self.y_min),
                2: (self.x_max, self.y_max), 3: (self.x_min, self.y_max)}[self.side_id]
