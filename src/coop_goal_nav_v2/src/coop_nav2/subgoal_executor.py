"""subgoal_executor —— 统一路线约束子目标执行器(三态共用,补订 C8)。

设计对应:阶段2 §2 `RouteConstrainedSubgoalExecutor` + §九 + §10 补订#8。
核心规则:沿参考路线方向,选本车图上【最近、已知、可达、安全】的点作 move_base 子目标:
    q = argmax d_ρ(car, q)  s.t.  q ∈ 已知free ∧ Reach(car,q)=1 ∧ d_ρ ≤ L_lookahead
必须实现:路线重采样(RouteBuilder)、进度协调(单调)、最近可执行子目标、子目标停滞、
规划失败缩短 lookahead(补订#8:靠真实 move_base 反馈枚举)、长时间停滞检测、路线失效检测、
本车图对当前段安全验证。纯 Python;move_base 反馈由 decision_node 传入枚举(库层可脱 ROS 单测)。
"""
import math


# move_base 反馈枚举(补订#8:decision_node 由 actionlib/status 映射进来)
class Feedback(object):
    NONE = None
    ACTIVE = 0
    SUCCEEDED = 1
    ABORTED = 2
    REJECTED = 3
    LOST = 4


class Subgoal(object):
    __slots__ = ("xy", "valid", "route_fail", "reason")

    def __init__(self, xy, valid, reason="", route_fail=False):
        self.xy = xy
        self.valid = valid          # 是否产出了可发的子目标
        self.route_fail = route_fail  # 参考路线失效(墙/规划反复失败)-> 上层重规划
        self.reason = reason

    def __repr__(self):
        return "Subgoal(%s valid=%s route_fail=%s %s)" % (
            None if self.xy is None else ("(%.2f,%.2f)" % (self.xy[0], self.xy[1])),
            self.valid, self.route_fail, self.reason)


def subgoal_dispatchable(subgoal, route_failure_seen=False,
                         direct_action_stall=False):
    """Single safety gate before publishing/sending a move_base target.

    Some route failures can still carry the last geometrically valid point for
    diagnostics and visualisation.  Such a point must never be dispatched in
    the same tick as ``route_fail``; doing so would immediately undo recovery
    handling.  ``route_failure_seen`` preserves that decision even if a later
    optional layer temporarily replaces the displayed ``Subgoal`` object.
    """
    return bool(
        not route_failure_seen and not direct_action_stall
        and subgoal is not None and not subgoal.route_fail
        and subgoal.valid and subgoal.xy is not None)


class ExecutorConfig(object):
    def __init__(self, **kw):
        self.lookahead_m = kw.get("lookahead_m", 4.0)
        self.lookahead_min_m = kw.get("lookahead_min_m", 1.0)
        self.lookahead_shrink = kw.get("lookahead_shrink", 0.5)
        self.require_los = kw.get("subgoal_require_los", True)
        self.stall_sec = kw.get("stall_sec", 5.0)
        self.stall_move_m = kw.get("stall_move_m", 0.5)
        # ``best_xy is None`` means that the executor cannot produce any
        # known/free/reachable point on the committed route.  It needs its own
        # timer: the ordinary motion-stall edge is evaluated above, but there
        # is no target to execute and the old early return used to hide that
        # edge forever.
        self.no_reachable_sec = kw.get("no_reachable_sec", self.stall_sec)
        self.plan_fail_max = kw.get("plan_fail_max", 3)
        self.progress_window = kw.get("progress_window", 40)  # 进度前搜索窗(重采样点数)
        self.normal_corridor_radius_m = kw.get("normal_corridor_radius_m", 1.50)
        self.route_wall_min_run_m = kw.get("route_wall_min_run_m", 0.075)
        # The occupancy map can label a cell free even though move_base's
        # inflated costmap makes it unusable.  Zero preserves the generic/grid
        # behaviour; the Gazebo stable profile supplies its inflation radius.
        self.min_clearance_m = kw.get("min_clearance_m", 0.0)
        # If SLAM places the robot just inside the conservative clearance
        # contour, allow one short outward target.  The endpoint still has to
        # meet min_clearance_m and the whole escape LOS must monotonically gain
        # clearance.  A lower bound avoids an immediate move_base success from
        # xy_goal_tolerance without actually leaving the contour; the upper
        # bound keeps this a local execution recovery, not a route shortcut.
        self.clearance_escape_min_m = kw.get("clearance_escape_min_m", 0.25)
        self.clearance_escape_max_m = kw.get("clearance_escape_max_m", 0.60)
        # Repeated stalls at the same spot (e.g. a route hugging a door jamb)
        # temporarily raise the admissible clearance so the executor stops
        # re-issuing the same wall-adjacent point.  A successful motion resets
        # the extra margin.
        self.stall_escalate_count = int(kw.get("stall_escalate_count", 2))
        self.stall_escalate_radius_m = kw.get("stall_escalate_radius_m", 1.0)
        self.clearance_step_m = kw.get("clearance_step_m", 0.10)
        self.clearance_max_m = kw.get("clearance_max_m", 0.45)
        # Corridor projections normally follow the topology reference, which
        # can hug a wall when part of the corridor is still unknown.  Prefer a
        # reachable point at least this much wider than the base clearance
        # (i.e. nearer the corridor centre) when one exists inside the
        # projection radius; fall back to the tightest-to-reference point.
        self.clearance_preference_m = kw.get("clearance_preference_m", 0.10)


class RouteConstrainedSubgoalExecutor(object):
    def __init__(self, builder, cfg=None):
        self.builder = builder
        self.cfg = cfg or ExecutorConfig()
        self._route = None
        self._pts = []
        self._progress = 0
        self._lookahead = self.cfg.lookahead_m
        self._plan_fail = 0
        self._last_feedback = Feedback.NONE
        self._ref_xy = None
        self._ref_t = None
        self._no_reachable_since = None
        self._no_reachable_reported = False
        self._wall_failure_reported = False
        self._stall_anchor = None
        self._stall_streak = 0
        self._adaptive_clearance = 0.0

    # ---------- 路线切换(承诺/目标变化时由上层调用) ----------
    def set_route(self, route):
        self._route = route
        self._pts = self.builder.resample(route.pts)
        self._progress = 0
        self._lookahead = self.cfg.lookahead_m
        self._plan_fail = 0
        self._last_feedback = Feedback.NONE
        self._ref_xy = None
        self._ref_t = None
        self._no_reachable_since = None
        self._no_reachable_reported = False
        self._wall_failure_reported = False
        self._reset_stall_escalation()

    def update_route_geometry(self, route, robot_xy=None):
        """Refresh one committed route without resetting execution evidence.

        A merged SLAM skeleton is rebuilt continuously, so the coordinates and
        even the number of nodes on the route can change slightly while the
        selected port remains the same.  Treating every such refresh as a new
        commitment used to clear the motion-stall window, shortened lookahead
        and accumulated move_base failures.  That allowed an infeasible action
        to be retried indefinitely while the robot remained stationary.

        This method changes only the route geometry.  The current commitment's
        motion/failure state is deliberately preserved.  Progress is projected
        onto the refreshed polyline so the executor can continue from the
        robot's current position rather than from a stale point index.
        """
        new_pts = self.builder.resample(route.pts)
        old_progress_xy = None
        if self._pts:
            old_i = min(max(0, self._progress), len(self._pts) - 1)
            old_progress_xy = self._pts[old_i]

        self._route = route
        self._pts = new_pts
        if not new_pts:
            self._progress = 0
        else:
            anchor = tuple(robot_xy) if robot_xy is not None else old_progress_xy
            if anchor is None:
                self._progress = min(self._progress, len(new_pts) - 1)
            else:
                nearest = min(
                    range(len(new_pts)), key=lambda i: _d(anchor, new_pts[i]))
                # Clamp a backward jump along the refreshed route: a route
                # re-snap could put the nearest point behind the robot and
                # reverse the commanded direction.  Allow at most 0.5 m.
                if old_progress_xy is not None and len(new_pts) >= 2:
                    old_near = min(
                        range(len(new_pts)),
                        key=lambda i: _d(old_progress_xy, new_pts[i]))
                    if nearest + 1 < old_near:
                        s_new = 0.0
                        s_old = 0.0
                        for i in range(len(new_pts) - 1):
                            seg = _d(new_pts[i], new_pts[i + 1])
                            if i < nearest:
                                s_new += seg
                            if i < old_near:
                                s_old += seg
                        if s_old - s_new > 0.5:
                            nearest = old_near
                self._progress = nearest

        # A materially refreshed geometry deserves a fresh wall check, but it
        # must not erase stall timers, feedback edges, lookahead shrinkage or
        # the no-reachable timer for this same committed port.
        self._wall_failure_reported = False

    @property
    def progress(self):
        return self._progress

    # ---------- 每 tick ----------
    def step(self, mv, robot_xy, now=0.0, feedback=Feedback.NONE,
             stall_suppressed=False):
        if not self._pts:
            return Subgoal(None, False, "no-route")

        # 1) 真实运动与停滞窗口。move_base 正在执行 recovery 时暂停
        # 本地 stall 检测，避免在清图/旋转恢复期再发 cancel。
        stalled, moved = self._update_stall(
            robot_xy, now, suppressed=stall_suppressed)
        if moved:
            self._restore_after_execution_progress()
            self._clear_no_reachable()
            self._reset_stall_escalation()
        if stalled:
            self._escalate_stall_clearance(robot_xy)
        if stall_suppressed:
            # Give the route a fresh, complete observation window after a
            # move_base recovery behaviour finishes.
            self._clear_no_reachable()

        # 2) 规划反馈 -> 调 lookahead(补订#8)
        route_fail_plan = self._apply_feedback(feedback)

        # 3) 进度协调(单调不后退)
        self._advance_progress(robot_xy)

        # 4) 本车图可达域 + 沿路线取最远可达安全点
        reach = mv.reachable_mask(robot_xy)
        best_xy, hit_unknown, used_corridor_projection = self._farthest_reachable(
            mv, reach, robot_xy)

        # 5) 路线失效检测:当前前视段穿【已知墙】
        wall_fail = self._segment_hits_wall(mv, robot_xy)
        # 走廊偏移点也必须与机器人直线可达，不能再用“Navfn可以绕墙”
        # 掩盖参考骨架穿过本车已知墙的事实。
        if wall_fail:
            # A persistent wall is one failure episode, not one failure per
            # decision tick.  The first edge asks the upper layer to replan;
            # subsequent ticks remain safely non-dispatchable until either the
            # map clears the wall or set_route() installs a replacement.
            if not self._wall_failure_reported:
                self._wall_failure_reported = True
                return Subgoal(best_xy, best_xy is not None,
                               "route-fail:wall (own-map blocked)", route_fail=True)
            return Subgoal(best_xy, False, "route-blocked:wall (await replan)")
        self._wall_failure_reported = False
        if route_fail_plan:
            return Subgoal(best_xy, best_xy is not None,
                           "route-fail:planning (lookahead@min still aborted)", route_fail=True)
        if best_xy is None:
            if self._no_reachable_since is None:
                self._no_reachable_since = float(now)
            elapsed = max(0.0, float(now) - self._no_reachable_since)
            timeout = max(0.0, float(self.cfg.no_reachable_sec))
            if (not stall_suppressed and not self._no_reachable_reported
                    and elapsed >= timeout):
                # Edge-triggered: keep the route blocked on later ticks, but
                # do not cause a cancel/retry storm while the topology is
                # still disconnected and no safe subgoal exists.
                self._no_reachable_reported = True
                return Subgoal(
                    None, False,
                    "route-fail:no-reachable (%.1fs without safe subgoal)" % timeout,
                    route_fail=True)
            return Subgoal(None, False, "no-reachable-subgoal-on-route")
        self._clear_no_reachable()
        reason = "ok"
        if used_corridor_projection:
            reason = "soft-corridor (own-map straight-line-safe projection)"
        elif hit_unknown:
            reason = "drive-and-sense (route enters unknown; hold at known edge)"
        if stalled:
            # 停滞以单次 route-fail 边沿上报。ROS 层会保留当前
            # route action 直到 move_base 自身 recovery 到达终态，不在此处
            # 反复 cancel/重发而打断恢复行为。
            return Subgoal(best_xy, False,
                           "route-fail:stall (%.1fs no progress)" % self.cfg.stall_sec,
                           route_fail=True)
        return Subgoal(best_xy, True, reason)

    def _clear_no_reachable(self):
        self._no_reachable_since = None
        self._no_reachable_reported = False

    def _effective_clearance(self):
        """Base route clearance plus the temporary stall-escalation margin."""
        return max(0.0, float(self.cfg.min_clearance_m),
                   float(self._adaptive_clearance))

    def _escalate_stall_clearance(self, robot_xy):
        """Raise the admissible clearance after repeated stalls in one spot.

        A route that passes a door jamb or a tight corner can be geometrically
        valid yet impossible for TEB to follow: the robot reaches the point,
        cannot rotate, stalls, and the same point is re-issued forever.  Two
        stall edges within ``stall_escalate_radius_m`` increase the clearance
        by ``clearance_step_m`` (capped at ``clearance_max_m``), which forces
        the executor to choose a wider approach.  Real motion resets it.
        """
        radius = max(0.0, float(self.cfg.stall_escalate_radius_m))
        anchor = self._stall_anchor
        if anchor is None or _d(robot_xy, anchor) > radius:
            self._stall_anchor = tuple(robot_xy)
            self._stall_streak = 1
            return
        self._stall_streak += 1
        if self._stall_streak < max(1, int(self.cfg.stall_escalate_count)):
            return
        base = max(0.0, float(self.cfg.min_clearance_m))
        cap = max(base, float(self.cfg.clearance_max_m))
        self._adaptive_clearance = min(
            cap, self._effective_clearance() + max(0.0, float(self.cfg.clearance_step_m)))
        self._stall_streak = 0
        self._stall_anchor = None

    def _reset_stall_escalation(self):
        self._stall_anchor = None
        self._stall_streak = 0
        self._adaptive_clearance = 0.0

    # ---------- 内部 ----------
    def _apply_feedback(self, feedback):
        # action 终态会在多个 decision tick 中保持不变，因此只能按
        # ABORTED/REJECTED 的转移边沿累计，不能每拍重复缩 lookahead。
        failure_edge = (feedback in (Feedback.ABORTED, Feedback.REJECTED)
                        and feedback != self._last_feedback)
        success_edge = (feedback == Feedback.SUCCEEDED
                        and feedback != self._last_feedback)
        self._last_feedback = feedback
        if failure_edge:
            self._plan_fail += 1
            self._lookahead = max(self.cfg.lookahead_min_m, self._lookahead * self.cfg.lookahead_shrink)
            if self._plan_fail >= self.cfg.plan_fail_max and self._lookahead <= self.cfg.lookahead_min_m + 1e-6:
                return True
        elif success_edge:
            self._restore_after_execution_progress()
        # ACTIVE 仅表示 action server 接受了目标，并不证明规划或车体
        # 已恢复，所以不能用 ACTIVE 清空历史失败。
        return False

    def _restore_after_execution_progress(self):
        """只有 action 成功或车体真实位移达阈值才恢复默认前视距离。"""
        self._plan_fail = 0
        self._lookahead = self.cfg.lookahead_m

    def _advance_progress(self, robot_xy):
        n = len(self._pts)
        lo = self._progress
        hi = min(n, lo + self.cfg.progress_window)
        best_i, best_d = lo, None
        for i in range(lo, hi):
            d = _d(robot_xy, self._pts[i])
            if best_d is None or d < best_d:
                best_d, best_i = d, i
        self._progress = max(self._progress, best_i)  # 单调:绝不后退

    def _farthest_reachable(self, mv, reach, robot_xy):
        """从 progress 起沿路线累计弧长<=lookahead,取最远【可达+已知free+(LOS)】点。
        返回 (best_xy, hit_unknown):hit_unknown 表示路线在前方进入未知而在此停边缘。"""
        best = None
        best_from_corridor = False
        hit_unknown = False
        acc = 0.0
        prev = self._pts[self._progress]
        # Route-forward direction at the current progress.  Corridor
        # projections must never select a point behind the robot: at a 90-deg
        # door the lookahead reference can be beyond the corner, and the old
        # unrestricted projection picked a point back along the corridor,
        # making the robot reverse direction at every replan.
        forward = None
        if len(self._pts) >= 2:
            i0 = min(self._progress, len(self._pts) - 1)
            i1 = min(i0 + 1, len(self._pts) - 1)
            fx = self._pts[i1][0] - self._pts[i0][0]
            fy = self._pts[i1][1] - self._pts[i0][1]
            fn = math.hypot(fx, fy)
            if fn > 1e-6:
                forward = (fx / fn, fy / fn)
        for j in range(self._progress, len(self._pts)):
            if j > self._progress:
                acc += _d(self._pts[j - 1], self._pts[j])
            if acc > self._lookahead:
                break
            ref = self._pts[j]
            pt = ref if self._admissible(mv, reach, robot_xy, ref) else None
            # NORMAL 与 EXPAND 都只把骨架拓扑当作走廊引导，不强制
            # move_base 子目标精确落在骨架采样点。骨架点受栅格化、融合漂移
            # 或净空约束影响而不可派发时，允许在同一骨架走廊内选择最近的
            # 本车已知、可达、直线LOS/净空合格自由点。端口选择与骨架分支不变。
            projected = False
            if (pt is None
                    and getattr(self._route, "source", None) in ("normal", "expand")):
                pt = self._nearest_reachable_near_reference(
                    mv, reach, robot_xy, ref, forward=forward)
                projected = pt is not None
            if pt is not None:
                best = pt
                best_from_corridor = projected
            else:
                # A low-clearance start is not itself dispatchable, and the
                # first few resampled route points may also be below the target
                # contour.  Do not mistake those safe outward prefixes for an
                # unknown/wall boundary.  Continue only while the prefix is
                # known/free, monotonically gains clearance, and remains inside
                # the short escape radius; _admissible remains the sole gate
                # that can turn a later >=threshold point into a target.
                if self._clearance_escape_prefix(mv, robot_xy, ref):
                    continue
                hit_unknown = True   # 路线撞到未知/墙 -> 停在最后一个可达点
                break
        if best is None:
            # 连 progress 点都不可直达 -> 朝它给一个可达的近点
            best = self._nearest_reachable_toward(mv, reach, robot_xy, self._pts[self._progress])
            best_from_corridor = False
        return best, hit_unknown, best_from_corridor

    def _admissible(self, mv, reach, robot_xy, pt):
        if not mv.is_free(pt):
            return False
        if not _reach_at(reach, mv, pt):
            return False
        clearance = self._effective_clearance()
        if clearance > 0.0 and mv.clearance_at(pt) + 1e-6 < clearance:
            return False
        if self.cfg.require_los:
            start_clearance = mv.clearance_at(robot_xy)
            if clearance > 0.0 and start_clearance + 1e-6 < clearance:
                escape_d = _d(robot_xy, pt)
                if (escape_d + 1e-6 < max(
                            0.0, float(self.cfg.clearance_escape_min_m))
                        or escape_d > max(
                            0.0, float(self.cfg.clearance_escape_max_m)) + 1e-6):
                    return False
                if not mv.line_known_free_with_clearance_escape(
                        robot_xy, pt, clearance):
                    return False
            elif not mv.line_known_free_with_clearance(
                    robot_xy, pt, clearance):
                return False
        elif not mv.line_known_free(robot_xy, pt):
            # Straight-line obstacle freedom is a hard invariant.  The legacy
            # flag may disable the extra whole-segment clearance check, but it
            # may never permit a target behind a known wall or unknown cell.
            return False
        return True

    def _nearest_reachable_toward(self, mv, reach, robot_xy, target):
        # 沿 car->target 方向按小步找最远仍可直达点
        d = _d(robot_xy, target)
        if d < 1e-6:
            # The zero-length fallback is still a candidate and must obey the
            # same endpoint clearance contract as every forward sample.
            return (tuple(robot_xy)
                    if self._admissible(mv, reach, robot_xy, robot_xy)
                    else None)
        ux, uy = (target[0] - robot_xy[0]) / d, (target[1] - robot_xy[1]) / d
        best = None
        s = mv.res

        clearance = self._effective_clearance()
        start_clearance = mv.clearance_at(robot_xy)
        if clearance > 0.0 and start_clearance + 1e-6 < clearance:
            # In escape mode the first sample normally remains below the
            # 0.20 m endpoint threshold.  That is an unfinished, safe prefix,
            # not a reason to stop scanning.  Scan no farther than the local
            # recovery bound and only break on actual geometric invalidity or
            # loss of clearance; dispatch still requires _admissible below.
            lo = max(0.0, float(self.cfg.clearance_escape_min_m))
            hi = max(0.0, float(self.cfg.clearance_escape_max_m))
            limit = min(d, hi)
            peak = start_clearance
            t = s
            while t <= limit + 1e-9:
                p = (robot_xy[0] + ux * t, robot_xy[1] + uy * t)
                if not mv.is_known(p) or not mv.is_free(p):
                    break
                current_clearance = mv.clearance_at(p)
                if current_clearance + 1e-6 < peak:
                    break
                peak = max(peak, current_clearance)
                if (t + 1e-6 >= lo
                        and current_clearance + 1e-6 >= clearance
                        and self._admissible(mv, reach, robot_xy, p)):
                    best = p
                t += s
            return best

        t = s
        while t <= d:
            p = (robot_xy[0] + ux * t, robot_xy[1] + uy * t)
            if self._admissible(mv, reach, robot_xy, p):
                best = p
            else:
                break
            t += s
        return best

    def _clearance_escape_prefix(self, mv, robot_xy, pt):
        """Whether ``pt`` is a safe but not-yet-dispatchable escape prefix."""
        clearance = self._effective_clearance()
        if (clearance <= 0.0
                or mv.clearance_at(robot_xy) + 1e-6 >= clearance):
            return False
        if _d(robot_xy, pt) > max(
                0.0, float(self.cfg.clearance_escape_max_m)) + 1e-6:
            return False
        return mv.line_known_free_with_clearance_escape(
            robot_xy, pt, clearance, require_threshold=False)

    def _nearest_reachable_near_reference(self, mv, reach, robot_xy, ref,
                                          forward=None):
        radius = max(0.0, float(self.cfg.normal_corridor_radius_m))
        if radius <= 0.0:
            return None
        rr, cc = mv.world_to_cell(ref[0], ref[1])
        cells = int(math.ceil(radius / max(1e-6, mv.res)))
        best, best_score = None, None
        best_wide, best_wide_score = None, None
        wide_threshold = (max(0.0, float(self.cfg.min_clearance_m))
                          + max(0.0, float(self.cfg.clearance_preference_m)))
        for r in range(max(0, rr - cells), min(mv.h, rr + cells + 1)):
            for c in range(max(0, cc - cells), min(mv.w, cc + cells + 1)):
                xy = mv.cell_to_world(r, c)
                dr = _d(xy, ref)
                if dr > radius or not self._corridor_admissible(
                        mv, reach, robot_xy, xy):
                    continue
                if forward is not None:
                    vx = xy[0] - robot_xy[0]
                    vy = xy[1] - robot_xy[1]
                    if vx * forward[0] + vy * forward[1] < -0.05:
                        continue  # never project behind the route direction
                # 以贴近拓扑参考点为主，轻微偏好离机器人更远的自由点，避免在
                # 同一横截面反复选择身后格。
                score = dr - 0.02 * _d(xy, robot_xy)
                if best_score is None or score < best_score:
                    best, best_score = xy, score
                if (wide_threshold > 0.0
                        and mv.clearance_at(xy) + 1e-6 >= wide_threshold):
                    if best_wide_score is None or score < best_wide_score:
                        best_wide, best_wide_score = xy, score
        return best_wide if best_wide is not None else best

    def _corridor_admissible(self, mv, reach, robot_xy, pt):
        """Own-map safety gate for a soft topology-corridor projection.

        The shared skeleton supplies only branch/direction information, but it
        may not justify a target behind an obstacle.  Every projected endpoint
        must therefore be connected to the robot by a fully known/free straight
        segment; when clearance is enabled, every cell on that segment must also
        meet the same clearance threshold.  If the robot starts inside the
        conservative clearance contour, retain the existing short monotonic
        escape contract.
        """
        if not mv.is_free(pt) or not _reach_at(reach, mv, pt):
            return False
        clearance = self._effective_clearance()
        if clearance > 0.0 and mv.clearance_at(pt) + 1e-6 < clearance:
            return False
        start_clearance = mv.clearance_at(robot_xy)
        if clearance > 0.0 and start_clearance + 1e-6 < clearance:
            escape_d = _d(robot_xy, pt)
            if (escape_d + 1e-6 < max(
                        0.0, float(self.cfg.clearance_escape_min_m))
                    or escape_d > max(
                        0.0, float(self.cfg.clearance_escape_max_m)) + 1e-6):
                return False
            return mv.line_known_free_with_clearance_escape(
                robot_xy, pt, clearance)
        if self.cfg.require_los:
            return mv.line_known_free_with_clearance(
                robot_xy, pt, clearance)
        return mv.line_known_free(robot_xy, pt)

    def _segment_hits_wall(self, mv, robot_xy):
        # 检查拓扑折线的逐段安全性，不能检查 car->远端点的直线弦：迷宫路线
        # 绕墙拐弯时弦必然穿墙，会把合法骨架路线误判失败并导致半路停车。
        acc = 0.0
        for j in range(self._progress + 1, len(self._pts)):
            a, b = self._pts[j - 1], self._pts[j]
            acc += _d(a, b)
            if mv.line_crosses_known_obstacle(
                    a, b, min_run_m=self.cfg.route_wall_min_run_m):
                return True
            if acc > self._lookahead:
                break
        return False

    def _update_stall(self, robot_xy, now, suppressed=False):
        if suppressed:
            # recovery 期间的原地旋转/短停属于 move_base 内部恢复动作。
            # 重置本地窗口，宽限结束后重新完整观察 stall_sec。
            self._ref_xy = None
            self._ref_t = None
            return False, False
        if self._ref_xy is None:
            self._ref_xy, self._ref_t = tuple(robot_xy), now
            return False, False
        if _d(robot_xy, self._ref_xy) >= self.cfg.stall_move_m:
            self._ref_xy, self._ref_t = tuple(robot_xy), now
            return False, True
        if (now - self._ref_t) >= self.cfg.stall_sec:
            # 产生边沿事件而不是每拍持续触发，避免恢复过程自身形成 cancel/send 风暴。
            self._ref_xy, self._ref_t = tuple(robot_xy), now
            return True, False
        return False, False


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _reach_at(reach, mv, xy):
    r, c = mv.world_to_cell(xy[0], xy[1])
    snap = mv._snap_free_cell(r, c, radius=2)
    if snap is None:
        return False
    return bool(reach[snap[0], snap[1]])
