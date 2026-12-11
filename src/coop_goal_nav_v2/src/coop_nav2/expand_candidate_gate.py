"""EXPAND 候选资格与端口前向价值证据。

基础候选先由 PortRegistry 保证全队 OPEN、ATTACHED、骨架连通；本模块再执行两条
任务语义硬约束：端口不能是本车地图内部点，并且必须“前方确有未知信息”或“靠近
自身目标”。对合法候选继续量化目标方向、目标推进、未知纵深和已知横墙阻断，交给
BellmanSelector 排序。队友骨架经过仍只是冲突项，因为队友骨架末端本身可能正是有用
的全局前沿，不能把它与“已进入队友地图内部”混为一谈。
"""
import math

import numpy as np


class ExpandCandidateGateConfig(object):
    def __init__(self, **kw):
        self.min_unknown_ratio = float(kw.get("min_unknown_ratio", 0.20))
        self.unknown_forward_min_m = float(kw.get("unknown_forward_min_m", 0.05))
        self.unknown_depth_m = float(kw.get("unknown_depth_m", 1.20))
        self.unknown_half_width_m = float(kw.get("unknown_half_width_m", 0.60))
        self.dead_end_center_half_width_m = float(
            kw.get("dead_end_center_half_width_m", 0.30))
        self.dead_end_slice_m = float(kw.get("dead_end_slice_m", 0.20))
        self.dead_end_w_shallow = float(kw.get("dead_end_w_shallow", 0.50))
        self.dead_end_w_low_info = float(kw.get("dead_end_w_low_info", 0.30))
        self.dead_end_w_blocked = float(kw.get("dead_end_w_blocked", 0.20))
        self.min_goal_progress_m = float(kw.get("min_goal_progress_m", 0.50))
        self.goal_probe_distance_m = float(kw.get("goal_probe_distance_m", 1.00))
        self.goal_port_radius_m = float(kw.get("goal_port_radius_m", 2.00))
        # 完整端口价值决策消融时关闭：端口只能凭未知信息获得资格，且不再
        # 形成近目标优先子集。默认开启，保持正常算法行为不变。
        self.goal_port_priority_enable = _as_bool(
            kw.get("goal_port_priority_enable", True))


class CandidateEvidence(object):
    __slots__ = ("uid", "unknown_ratio", "unknown_depth", "blockage_ratio",
                 "dead_end_risk", "goal_progress", "goal_distance", "goal_alignment",
                 "leads_unknown", "toward_goal", "near_goal", "team_explored",
                 "inside_local_map", "used_remote_evidence", "eligible", "reason")

    def __init__(self, uid, unknown_ratio, unknown_depth, blockage_ratio,
                 dead_end_risk, goal_progress, goal_distance, goal_alignment,
                 leads_unknown, toward_goal, near_goal, team_explored,
                 inside_local_map, used_remote_evidence=False):
        self.uid = uid
        self.unknown_ratio = float(unknown_ratio)
        self.unknown_depth = float(unknown_depth)
        self.blockage_ratio = float(blockage_ratio)
        self.dead_end_risk = float(dead_end_risk)
        self.goal_progress = float(goal_progress)
        self.goal_distance = float(goal_distance)
        self.goal_alignment = float(goal_alignment)
        self.leads_unknown = bool(leads_unknown)
        self.toward_goal = bool(toward_goal)
        self.near_goal = bool(near_goal)
        self.team_explored = bool(team_explored)
        self.inside_local_map = bool(inside_local_map)
        self.used_remote_evidence = bool(used_remote_evidence)
        self.eligible = (not self.inside_local_map) and (self.leads_unknown or self.near_goal)
        if self.inside_local_map:
            self.reason = "inside-local-map"
        elif not self.eligible:
            self.reason = "no-unknown-or-near-goal"
        elif self.near_goal:
            self.reason = "near-goal"
        elif self.leads_unknown and self.toward_goal:
            self.reason = "unknown+goal"
        elif self.leads_unknown:
            self.reason = "unknown"
        elif self.toward_goal:
            self.reason = "goal"
        else:
            self.reason = "open"
        if self.team_explored:
            self.reason += "+team-covered-soft"
        if self.used_remote_evidence:
            self.reason += "+remote-idb"


class ExpandCandidateGate(object):
    def __init__(self, cfg=None):
        self.cfg = cfg or ExpandCandidateGateConfig()

    def evaluate(self, ports, map_view, robot_xy, goal_xy, team_explored_uids=None,
                 fallback_evidence_by_uid=None, local_firsthand_uids=None):
        """返回 (eligible_uids, evidence_list)。内部点/无探索价值点在此硬剔除。"""
        team_explored = set(team_explored_uids or ())
        fallback = fallback_evidence_by_uid or {}
        local_firsthand = set(local_firsthand_uids or ())
        evidence = []
        for port in ports:
            profile, local_available, local_informed = self._forward_profile_with_availability(
                map_view, port)
            used_remote = False
            # A full-size OccupancyGrid may cover the remote coordinates while
            # containing only UNKNOWN there.  That is not a local observation:
            # prefer the teammate's first-hand tuple unless this robot itself
            # directly owns the port observation.  Any locally known cells (in
            # particular a wall) keep local authority.
            use_fallback = (not local_available or
                            (not local_informed and
                             port.canonical_uid not in local_firsthand))
            if use_fallback and port.canonical_uid in fallback:
                profile = fallback[port.canonical_uid]
                used_remote = True
            unknown_ratio, unknown_depth, blockage_ratio = profile
            goal_progress = self._goal_progress(port, robot_xy, goal_xy)
            goal_distance = self._goal_distance(port, goal_xy)
            goal_alignment = self._goal_alignment(port, goal_xy)
            risk = self._dead_end_risk(unknown_ratio, unknown_depth, blockage_ratio)
            inside_local = bool(
                map_view is not None and map_view.is_known(port.position)
                and not map_view.is_frontier(port.position))
            ev = CandidateEvidence(
                port.canonical_uid,
                unknown_ratio,
                unknown_depth,
                blockage_ratio,
                risk,
                goal_progress,
                goal_distance,
                goal_alignment,
                unknown_ratio >= self.cfg.min_unknown_ratio,
                goal_progress >= self.cfg.min_goal_progress_m,
                (self.cfg.goal_port_priority_enable
                 and goal_distance <= self.cfg.goal_port_radius_m),
                port.canonical_uid in team_explored,
                inside_local,
                used_remote_evidence=used_remote)
            evidence.append(ev)

        return {ev.uid for ev in evidence if ev.eligible}, evidence

    @staticmethod
    def priority_uids(evidence):
        """近目标是选择优先级，不改变完整候选集合。"""
        return {ev.uid for ev in evidence if ev.eligible and ev.near_goal}

    def _forward_profile(self, mv, port):
        profile, _available, _informed = self._forward_profile_with_availability(mv, port)
        return profile

    def _forward_profile_with_availability(self, mv, port):
        if mv is None:
            return (0.0, 0.0, 0.0), False, False
        ux, uy = port.outward_dir or (0.0, 0.0)
        norm = math.hypot(ux, uy)
        if norm < 1e-9:
            return (0.0, 0.0, 0.0), False, False
        ux, uy = ux / norm, uy / norm
        px, py = port.position
        depth = max(self.cfg.unknown_forward_min_m, self.cfg.unknown_depth_m)
        half_width = max(0.0, self.cfg.unknown_half_width_m)
        radius = math.hypot(depth, half_width)

        r0, r1, c0, c1 = mv.cell_bounds_for_world_radius(
            (px, py), radius)
        rlo, rhi = max(0, r0), min(mv.h - 1, r1)
        clo, chi = max(0, c0), min(mv.w - 1, c1)
        if rlo > rhi or clo > chi:
            return (0.0, 0.0, 0.0), False, False

        rows, cols = np.ogrid[rlo:rhi + 1, clo:chi + 1]
        world_x, world_y = mv.cell_centers_to_world(rows, cols)
        dx = world_x - px
        dy = world_y - py
        forward = dx * ux + dy * uy
        lateral = np.abs(dx * uy - dy * ux)
        window = ((forward >= self.cfg.unknown_forward_min_m)
                  & (forward <= depth) & (lateral <= half_width))
        count = int(np.count_nonzero(window))
        if count <= 0:
            return (0.0, 0.0, 0.0), False, False
        local_grid = mv.grid[rlo:rhi + 1, clo:chi + 1]
        local_informed = bool(np.any((local_grid >= 0) & window))
        unknown = mv.unknown_mask[rlo:rhi + 1, clo:chi + 1]
        unknown_window = unknown & window
        unknown_ratio = float(np.count_nonzero(unknown_window)) / float(count)

        # 取未知像元前向坐标的 90 分位，避免单个激光阴影把纵深虚高到 1。
        uf = forward[unknown_window]
        if uf.size:
            robust_far = float(np.percentile(uf, 90.0))
            denom = max(mv.res, depth - self.cfg.unknown_forward_min_m)
            unknown_depth = _clamp01(
                (robust_far - self.cfg.unknown_forward_min_m) / denom)
        else:
            unknown_depth = 0.0

        # 只检查走廊中心，避免把正常狭长通道两侧墙误判成死胡同。某一纵向
        # 分片若出现横墙，其占用比例会接近 1；取最大分片阻断率。
        center = lateral <= max(mv.res, self.cfg.dead_end_center_half_width_m)
        obstacle = mv.obstacle_mask[rlo:rhi + 1, clo:chi + 1]
        slice_m = max(mv.res, self.cfg.dead_end_slice_m)
        blockage = 0.0
        f = self.cfg.unknown_forward_min_m
        slice_step = max(mv.res, 0.5 * slice_m)  # 50%重叠，避免横墙恰落在分片边界被稀释
        while f <= depth + 1e-9:
            sl = window & center & (forward >= f) & (forward < f + slice_m)
            n = int(np.count_nonzero(sl))
            if n:
                blockage = max(blockage, float(np.count_nonzero(obstacle & sl)) / float(n))
            f += slice_step
        return (unknown_ratio, unknown_depth, _clamp01(blockage)), True, local_informed

    def _dead_end_risk(self, info, depth, blocked):
        ws = max(0.0, self.cfg.dead_end_w_shallow)
        wi = max(0.0, self.cfg.dead_end_w_low_info)
        wb = max(0.0, self.cfg.dead_end_w_blocked)
        total = ws + wi + wb
        if total <= 1e-9:
            return 0.0
        return _clamp01((ws * (1.0 - depth) + wi * (1.0 - info) + wb * blocked) / total)

    def _goal_progress(self, port, robot_xy, goal_xy):
        if robot_xy is None or goal_xy is None:
            return float("-inf")
        ux, uy = port.outward_dir or (0.0, 0.0)
        norm = math.hypot(ux, uy)
        if norm < 1e-9:
            return float("-inf")
        ux, uy = ux / norm, uy / norm
        safe = port.safe_position or port.position
        probe = (safe[0] + ux * self.cfg.goal_probe_distance_m,
                 safe[1] + uy * self.cfg.goal_probe_distance_m)
        # 候选的全局目标推进：真的走到 probe 后，相比当前位置净接近目标多少。
        # 到端口的骨架代价由 skeleton_dist 单独折扣；outward 是否指向目标则由
        # goal_alignment 独立给出有符号惩奖，两者分别表达“去哪”和“口朝哪”。
        robot_d = math.hypot(robot_xy[0] - goal_xy[0], robot_xy[1] - goal_xy[1])
        probe_d = math.hypot(probe[0] - goal_xy[0], probe[1] - goal_xy[1])
        return robot_d - probe_d

    @staticmethod
    def _goal_distance(port, goal_xy):
        if goal_xy is None:
            return float("inf")
        # “端口靠近目标”使用真实边界端口位置，而非内缩后的执行安全点。
        return math.hypot(port.position[0] - goal_xy[0], port.position[1] - goal_xy[1])

    @staticmethod
    def _goal_alignment(port, goal_xy):
        if goal_xy is None:
            return 0.0
        ux, uy = port.outward_dir or (0.0, 0.0)
        gx, gy = goal_xy[0] - port.position[0], goal_xy[1] - port.position[1]
        un, gn = math.hypot(ux, uy), math.hypot(gx, gy)
        if un < 1e-9 or gn < 1e-9:
            return 0.0
        return max(-1.0, min(1.0, (ux * gx + uy * gy) / (un * gn)))


def _clamp01(v):
    return max(0.0, min(1.0, float(v)))


def _as_bool(v):
    """兼容 YAML/rosparam bool 以及 launch 传入的 true/false 字符串。"""
    if isinstance(v, str):
        return v.strip().lower() in ("1", "true", "yes", "on")
    return bool(v)
