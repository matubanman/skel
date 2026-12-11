"""机会式队友目标确认控制器。

只在本车 BOUNDARY/EXPAND 主任务执行期间，针对尚未被团队观测的队友目标，
寻找一个本车地图内已知、直线可达且净空足够的短距离观察点。协助目标仅临时
覆盖本拍执行子目标，不修改顶层状态、不清 Bellman 端口承诺，也不把未知任务点
直接交给导航器。

max_detour_m 按保守的“去观察点再返回原位置”2*d 估计，因此即使观察方向与
主路线完全相反，额外路程仍有明确上界。多个机器人通过 intent 中的协助声明，
按 (估计代价, robot_name) 确定性仲裁。
"""
import math


class AssistConfig(object):
    def __init__(self, **kw):
        self.enable = bool(kw.get("enable", True))
        self.confirm_radius_m = float(kw.get("confirm_radius_m", 4.8))
        self.trigger_radius_m = float(kw.get("trigger_radius_m", 7.0))
        self.max_detour_m = float(kw.get("max_detour_m", 3.0))
        self.max_duration_sec = float(kw.get("max_duration_sec", 8.0))
        self.cooldown_sec = float(kw.get("cooldown_sec", 30.0))
        self.min_progress_m = float(kw.get("min_progress_m", 0.30))
        self.reached_tol_m = float(kw.get("reached_tol_m", 0.35))
        self.confirm_wait_sec = float(kw.get("confirm_wait_sec", 1.0))
        self.min_clearance_m = float(kw.get("min_clearance_m", 0.35))


class AssistDecision(object):
    __slots__ = ("target", "owner", "goal_index", "estimated_detour_m",
                 "active", "started", "ended", "success", "reason")

    def __init__(self, target=None, owner=None, goal_index=-1,
                 estimated_detour_m=0.0, active=False, started=False,
                 ended=False, success=False, reason=""):
        self.target = target
        self.owner = owner
        self.goal_index = int(goal_index)
        self.estimated_detour_m = float(estimated_detour_m)
        self.active = bool(active)
        self.started = bool(started)
        self.ended = bool(ended)
        self.success = bool(success)
        self.reason = reason


class AssistController(object):
    def __init__(self, robot_name, robots, cfg=None):
        self.robot_name = robot_name
        self.robots = list(robots)
        self.cfg = cfg or AssistConfig()
        self.observed_mask_latched = 0
        self._owner = None
        self._goal_index = -1
        self._goal = None
        self._viewpoint = None
        self._started_at = None
        self._estimated_detour_m = 0.0
        self._viewpoint_reached_at = None
        self._cooldown_until = {}

    @property
    def active(self):
        return self._goal_index >= 0 and self._viewpoint is not None

    def claim(self):
        """返回供 RobotIntent 广播的 (goal_index, estimated_detour_m)。"""
        if not self.active:
            return -1, 0.0
        return self._goal_index, self._estimated_detour_m

    def reset(self):
        self.observed_mask_latched = 0
        self._cooldown_until.clear()
        self._clear_active()

    def update_observed_mask(self, mask):
        self.observed_mask_latched |= int(mask)
        return self.observed_mask_latched

    def step(self, map_view, robot_xy, missions, now, allow_assist,
             observed_mask=0, owner_states=None, claims=None, main_target=None):
        """返回本拍协助决策；target 非空时由 ROS 壳临时覆盖主执行子目标。

        missions: {robot_name: (x,y)}；owner_states: {robot_name: state}；
        claims: {goal_index: (estimated_cost, claimant_robot)}。
        """
        mask = self.update_observed_mask(observed_mask)
        owner_states = owner_states or {}
        claims = claims or {}

        if self.active:
            bit = 1 << self._goal_index
            if mask & bit:
                return self._finish(now, True, "goal-observed")
            if not self.cfg.enable or not allow_assist:
                return self._finish(now, False, "own-task-preempt")
            if owner_states.get(self._owner) in (3, 4):  # NORMAL/REACHED
                return self._finish(now, False, "owner-already-normal")
            better = claims.get(self._goal_index)
            if better is not None and self._claim_better(
                    better[0], better[1], self._estimated_detour_m, self.robot_name):
                return self._finish(now, False, "better-helper-claim")
            if self._started_at is not None and now - self._started_at >= self.cfg.max_duration_sec:
                return self._finish(now, False, "assist-timeout")
            if not self._viewpoint_still_safe(map_view, robot_xy):
                return self._finish(now, False, "viewpoint-no-longer-safe")
            if _dist(robot_xy, self._viewpoint) <= self.cfg.reached_tol_m:
                # move_base/simulator 通常在目标容差边缘就报告到达；在观察点保持
                # 一个地图更新窗口，避免同拍“到点”先于激光地图回调而误判失败。
                if self._viewpoint_reached_at is None:
                    self._viewpoint_reached_at = float(now)
                if now - self._viewpoint_reached_at >= self.cfg.confirm_wait_sec:
                    return self._finish(now, False, "viewpoint-reached-without-observation")
                return self._active_decision("observe-wait")
            self._viewpoint_reached_at = None
            return self._active_decision("continue")

        if not self.cfg.enable or not allow_assist or map_view is None or robot_xy is None:
            return AssistDecision(reason="disabled-or-state-blocked")

        best = None
        for idx, owner in enumerate(self.robots):
            if owner == self.robot_name or owner not in missions:
                continue
            bit = 1 << idx
            if mask & bit:
                continue
            if owner_states.get(owner) in (3, 4):
                continue
            if now < self._cooldown_until.get(idx, float("-inf")):
                continue
            goal = missions[owner]
            if self._main_segment_will_observe(map_view, robot_xy, main_target, goal):
                continue                    # 主路线自然会扫到，不必抢占
            viewpoint, cost = self._find_viewpoint(map_view, robot_xy, goal)
            if viewpoint is None:
                continue
            other = claims.get(idx)
            if other is not None and self._claim_better(
                    other[0], other[1], cost, self.robot_name):
                continue
            key = (cost, owner)
            if best is None or key < best[0]:
                best = (key, idx, owner, tuple(goal), viewpoint, cost)

        if best is None:
            return AssistDecision(reason="no-cheap-unobserved-teammate-goal")

        _, idx, owner, goal, viewpoint, cost = best
        self._goal_index = idx
        self._owner = owner
        self._goal = goal
        self._viewpoint = viewpoint
        self._started_at = float(now)
        self._estimated_detour_m = cost
        self._viewpoint_reached_at = None
        d = self._active_decision("acquire")
        d.started = True
        return d

    def _active_decision(self, reason):
        return AssistDecision(
            target=self._viewpoint, owner=self._owner, goal_index=self._goal_index,
            estimated_detour_m=self._estimated_detour_m, active=True, reason=reason)

    def _finish(self, now, success, reason):
        idx, owner, cost = self._goal_index, self._owner, self._estimated_detour_m
        if idx >= 0 and not success:
            self._cooldown_until[idx] = float(now) + self.cfg.cooldown_sec
        self._clear_active()
        return AssistDecision(owner=owner, goal_index=idx, estimated_detour_m=cost,
                              ended=True, success=success, reason=reason)

    def _clear_active(self):
        self._owner = None
        self._goal_index = -1
        self._goal = None
        self._viewpoint = None
        self._started_at = None
        self._estimated_detour_m = 0.0
        self._viewpoint_reached_at = None

    @staticmethod
    def _claim_better(other_cost, other_robot, own_cost, own_robot):
        return (float(other_cost), str(other_robot)) < (float(own_cost), str(own_robot))

    def _find_viewpoint(self, mv, robot_xy, goal):
        d = _dist(robot_xy, goal)
        trigger = max(self.cfg.confirm_radius_m, self.cfg.trigger_radius_m)
        if d > trigger or d <= 1e-9:
            return None, 0.0
        # 若当前位置本来就在可确认范围且无遮挡，只需等正常激光更新，不抢占主路线。
        if d <= self.cfg.confirm_radius_m and not mv.line_crosses_known_obstacle(robot_xy, goal):
            return None, 0.0

        max_outbound = max(0.0, 0.5 * self.cfg.max_detour_m)
        required = max(0.0, d - self.cfg.confirm_radius_m + mv.res)
        start = max(required, self.cfg.min_progress_m)
        if start > max_outbound + 1e-9:
            return None, 0.0

        ux, uy = (goal[0] - robot_xy[0]) / d, (goal[1] - robot_xy[1]) / d
        t = start
        while t <= min(max_outbound, d - mv.res) + 1e-9:
            raw = (robot_xy[0] + ux * t, robot_xy[1] + uy * t)
            rr, cc = mv.world_to_cell(raw[0], raw[1])
            if mv.in_bounds(rr, cc):
                p = mv.cell_to_world(rr, cc)
                progress = d - _dist(p, goal)
                cost = 2.0 * _dist(robot_xy, p)  # 最坏去而复返的保守上界
                if (progress >= self.cfg.min_progress_m
                        and _dist(p, goal) <= self.cfg.confirm_radius_m
                        and cost <= self.cfg.max_detour_m + 1e-9
                        and mv.is_free(p)
                        and mv.clearance_at(p) >= self.cfg.min_clearance_m
                        and mv.line_known_free(robot_xy, p)
                        and not mv.line_crosses_known_obstacle(p, goal)):
                    return p, cost
            t += max(mv.res, 0.05)
        return None, 0.0

    def _viewpoint_still_safe(self, mv, robot_xy):
        return (mv is not None and mv.is_free(self._viewpoint)
                and mv.clearance_at(self._viewpoint) >= self.cfg.min_clearance_m
                and mv.line_known_free(robot_xy, self._viewpoint)
                and not mv.line_crosses_known_obstacle(self._viewpoint, self._goal))

    def _main_segment_will_observe(self, mv, robot_xy, main_target, goal):
        if main_target is None:
            return False
        q = _closest_point_on_segment(goal, robot_xy, main_target)
        if _dist(q, goal) > self.cfg.confirm_radius_m:
            return False
        return not mv.line_crosses_known_obstacle(q, goal)


def _closest_point_on_segment(p, a, b):
    vx, vy = b[0] - a[0], b[1] - a[1]
    seg2 = vx * vx + vy * vy
    if seg2 <= 1e-12:
        return tuple(a)
    t = ((p[0] - a[0]) * vx + (p[1] - a[1]) * vy) / seg2
    t = max(0.0, min(1.0, t))
    return a[0] + t * vx, a[1] + t * vy


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
