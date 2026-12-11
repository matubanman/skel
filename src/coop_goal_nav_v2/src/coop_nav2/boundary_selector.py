"""boundary_selector —— BOUNDARY 阶段自主选前沿(BoundaryFrontierSelector)。

设计对应:阶段2 §4.2。只回答"BOUNDARY 当前该走向哪个前沿安全点",【不碰端口注册表、
不做注册/执行】。评分近似 J^B = w_progress·Φp + w_boundary·Φb − w_dist·D − w_conflict·Φc。
纯 Python。
"""
import math


class BoundaryConfig(object):
    def __init__(self, **kw):
        self.w_progress = kw.get("w_progress", 1.0)   # 信息/未探进展
        self.w_size = kw.get("w_size", 0.3)           # 前沿规模
        self.w_dist = kw.get("w_dist", 0.15)          # 本车路径代价(米)
        self.w_conflict = kw.get("w_conflict", 1.5)   # 与队友冲突
        self.conflict_radius_m = kw.get("conflict_radius_m", 1.5)


class BoundaryFrontierSelector(object):
    def __init__(self, cfg=None):
        self.cfg = cfg or BoundaryConfig()

    def select(self, frontiers, robot_xy, teammates_xy=None):
        if not frontiers:
            return None
        teammates_xy = teammates_xy or []
        best, best_s = None, None
        smax = max((f.size for f in frontiers), default=1) or 1
        for f in frontiers:
            d = math.hypot(f.position[0] - robot_xy[0], f.position[1] - robot_xy[1])
            conflict = 0.0
            for txy in teammates_xy:
                if math.hypot(f.position[0] - txy[0], f.position[1] - txy[1]) <= self.cfg.conflict_radius_m:
                    conflict = 1.0
                    break
            s = (self.cfg.w_progress * f.info_gain
                 + self.cfg.w_size * (f.size / float(smax))
                 - self.cfg.w_dist * d
                 - self.cfg.w_conflict * conflict)
            if best_s is None or s > best_s:
                best_s, best = s, f
        return best
