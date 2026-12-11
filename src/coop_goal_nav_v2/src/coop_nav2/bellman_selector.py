"""bellman_selector —— EXPAND 端口选择器。

设计对应:阶段2 §2 `bellman_selector.BellmanSelector` + §10 补订#5/#10。
职责单一:收【已建好的候选端口集】-> 逐候选 reward 分解 -> 六模式选点 -> 承诺/切换。
【不判断端口是否存在】(那是 PortRegistry 的事)。

- reward 同时考虑目标距离、有符号出口方向、实际目标推进、未知面积/纵深、死胡同风险与冲突
- 论文自适应权重:
    rho=known_area/task_area, ell=1-exp(-path/L0),
    eta=clip(beta*rho+(1-beta)*ell,0,1),
    w_goal(t)=w_goal_min+(w_goal_max-w_goal_min)*eta,
    w_info(t)=w_info_max-(w_info_max-w_info_min)*eta
- 两段距离(补订#5):V = exp(−(skel_dist + terminal_cost)/L)·reward
- 六模式(同候选集,异选点规则):
    nearest     : argmin(skel_dist + terminal_cost),完整端口价值决策消融
    goc/gog     : argmin(||port_position-goal||_2),Goal-Only 端口选择消融
    goc_plus    : 按端口 outward 前探点到目标距离选点；目标距离近似等价时限制无意义拓扑绕行
    greedy      : argmax reward − w_geo·geo_norm(无距离折扣)
    bellman     : argmax V(逐候选骨架流长折扣)—— 默认
    bellman_only: 分支 DP,沿骨架分支传播折扣值取最优叶(补订:sole 并入此模式)
- no_fallback 永久:空候选 = 报明确失败,绝不退回 MOS(补订 C6)。
- 承诺/切换:xy/uid 承诺;失效立即释放;连续 switch_ticks 次显著更优(≥hysteresis)才切。
"""
import math

from .goal_route_potential import GoalRoutePotential


class BellmanConfig(object):
    def __init__(self, **kw):
        self.select_mode = kw.get("select_mode", "greedy")   # nearest|goc|gog|goc_plus|greedy|bellman|bellman_only
        self.length_L_m = kw.get("length_L_m", 8.0)
        self.w_goal = kw.get("w_goal", 5.0)
        self.w_goaldir = kw.get("w_goaldir", 1.0)
        self.w_goal_progress = kw.get("w_goal_progress", 1.0)
        self.goal_progress_scale_m = kw.get("goal_progress_scale_m", 1.0)
        self.w_info = kw.get("w_info", 1.5)
        # 默认关闭只为保持纯库旧调用兼容；ROS 运行参数 params.yaml 明确开启。
        self.adaptive_enable = bool(kw.get("adaptive_enable", False))
        self.adaptive_beta = kw.get("adaptive_beta", 0.55)
        self.adaptive_path_scale_m = kw.get("adaptive_path_scale_m", 120.0)
        self.w_goal_min = kw.get("w_goal_min", 2.0)
        self.w_goal_max = kw.get("w_goal_max", 5.0)
        self.w_info_min = kw.get("w_info_min", 0.8)
        self.w_info_max = kw.get("w_info_max", 2.5)
        self.w_depth = kw.get("w_depth", 1.0)
        self.w_risk = kw.get("w_risk", 4.0)      # 补订#10:dead_end_risk 权重(≠DEAD 状态)
        self.w_conf = kw.get("w_conf", 1.0)
        self.w_geo = kw.get("w_geo", 1.0)         # 仅 greedy
        self.goal_scale_m = kw.get("goal_scale_m", 8.0)
        self.geo_scale_m = kw.get("geo_scale_m", 15.0)
        # GOC+：用端口前方真正要探查的位置而非边界中心衡量目标方向。
        # 拓扑路程不是加权评分项，只在目标距离差小于 tie_margin 时打破近似平局，
        # 因此不会压过一个在目标方向上明显更好的远端端口。
        self.goc_plus_probe_distance_m = kw.get("goc_plus_probe_distance_m", 1.0)
        self.goc_plus_max_topology_detour_m = kw.get(
            "goc_plus_max_topology_detour_m", 15.0)
        self.goc_plus_goal_tie_margin_m = kw.get(
            "goc_plus_goal_tie_margin_m", 0.5)
        self.hysteresis = kw.get("hysteresis", 0.15)
        self.switch_ticks = kw.get("switch_ticks", 3)
        self.maxdepth = kw.get("maxdepth", 60)
        # Opt-in replacement for the score rows used by team matching only.
        self.joint_reward_model = kw.get("joint_reward_model", "legacy")
        self.route_unknown_penalty = float(kw.get("route_unknown_penalty", 0.30))
        self.route_cell_size_m = float(kw.get("route_cell_size_m", 0.20))
        self.route_cache_sec = float(kw.get("route_cache_sec", 1.0))
        self.route_probe_distance_m = float(kw.get("route_probe_distance_m", 0.50))
        self.route_reference_min_m = float(kw.get("route_reference_min_m", 1.0))
        self.route_temperature = float(kw.get("route_temperature", 0.50))
        self.route_info_depth_floor = float(kw.get("route_info_depth_floor", 0.30))
        self.route_goal_coupling_floor = float(kw.get("route_goal_coupling_floor", 0.30))
        self.route_w_target = float(kw.get("route_w_target", 0.65))
        self.route_w_explore = float(kw.get("route_w_explore", 0.25))
        self.route_w_blockage = float(kw.get("route_w_blockage", 0.10))


class AdaptiveWeights(object):
    """一拍共享的自适应进程与权重，直接对应论文式(10)--(13)。"""
    __slots__ = ("enabled", "coverage", "path_progress", "eta",
                 "w_goal", "w_info", "goal_aux_scale", "info_aux_scale",
                 "path_length_m")

    def __init__(self, enabled, coverage, path_progress, eta,
                 w_goal, w_info, goal_aux_scale, info_aux_scale, path_length_m):
        self.enabled = bool(enabled)
        self.coverage = float(coverage)
        self.path_progress = float(path_progress)
        self.eta = float(eta)
        self.w_goal = float(w_goal)
        self.w_info = float(w_info)
        self.goal_aux_scale = float(goal_aux_scale)
        self.info_aux_scale = float(info_aux_scale)
        self.path_length_m = float(path_length_m)

    def __repr__(self):
        return ("Adaptive(on=%s rho=%.3f ell=%.3f eta=%.3f "
                "w_goal=%.3f w_info=%.3f L=%.2f)"
                % (self.enabled, self.coverage, self.path_progress, self.eta,
                   self.w_goal, self.w_info, self.path_length_m))


class RewardBreakdown(object):
    __slots__ = ("uid", "goal_pull", "goal_distance", "goal_probe_distance",
                 "goal_dir", "goal_progress", "info",
                 "unknown_depth", "blockage", "dead_end_risk", "conflict",
                 "reward", "skel_dist", "terminal_cost", "bellman")

    def __init__(self, uid):
        self.uid = uid
        self.goal_pull = self.goal_dir = self.goal_progress = self.info = 0.0
        self.goal_distance = float("inf")
        self.goal_probe_distance = float("inf")
        self.unknown_depth = self.blockage = 0.0
        self.dead_end_risk = self.conflict = 0.0
        self.reward = 0.0
        self.skel_dist = self.terminal_cost = 0.0
        self.bellman = 0.0

    def as_dict(self):
        return {k: getattr(self, k) for k in self.__slots__}

    def __repr__(self):
        return ("R(%s r=%.3f V=%.3f pull=%.2f dg=%.2f dq=%.2f dir=%.2f prog=%.2f i=%.2f depth=%.2f risk=%.2f conf=%.2f d=%.2f+%.2f)"
                % (self.uid, self.reward, self.bellman, self.goal_pull,
                   self.goal_distance, self.goal_probe_distance, self.goal_dir,
                   self.goal_progress, self.info, self.unknown_depth, self.dead_end_risk,
                   self.conflict, self.skel_dist, self.terminal_cost))


class SelectionResult(object):
    __slots__ = ("port", "mode", "breakdowns", "committed", "switched",
                 "failure", "reason", "adaptive")

    def __init__(self, port, mode, breakdowns, committed=False, switched=False,
                 failure=False, reason="", adaptive=None):
        self.port = port                 # 选中 Port,或 None(失败)
        self.mode = mode
        self.breakdowns = breakdowns      # [RewardBreakdown,...] 所有候选(§十六 要求全量分解)
        self.committed = committed        # 保持原承诺
        self.switched = switched          # 本 tick 切换了端口
        self.failure = failure            # 空候选=系统候选失败(no_fallback)
        self.reason = reason
        self.adaptive = adaptive          # AdaptiveWeights，本拍所有候选共用


class BellmanSelector(object):
    def __init__(self, cfg=None):
        self.cfg = cfg or BellmanConfig()
        self._committed_uid = None
        self._challenge_uid = None
        self._challenge_count = 0
        self._coverage_ratio = 0.0
        self._path_length_m = 0.0
        self._route_potential_cache = None

    def reset(self):
        self._committed_uid = None
        self._challenge_uid = None
        self._challenge_count = 0

    @property
    def L(self):
        return max(0.5, self.cfg.length_L_m)

    def set_progress(self, coverage_ratio, path_length_m):
        """接收感知/里程层的一拍进程量；选点时只读，不改变候选或承诺。"""
        self._coverage_ratio = _clip01(coverage_ratio)
        self._path_length_m = max(0.0, float(path_length_m))

    def adaptive_weights(self):
        """按论文公式计算当前动态权重；关闭时严格退化到原固定权重。"""
        rho = _clip01(self._coverage_ratio)
        path_m = max(0.0, self._path_length_m)
        l0 = max(1e-6, float(self.cfg.adaptive_path_scale_m))
        ell = _clip01(1.0 - math.exp(-path_m / l0))
        beta = _clip01(self.cfg.adaptive_beta)
        eta = _clip01(beta * rho + (1.0 - beta) * ell)
        if not self.cfg.adaptive_enable:
            return AdaptiveWeights(False, rho, ell, eta, self.cfg.w_goal,
                                   self.cfg.w_info, 1.0, 1.0, path_m)
        wg_lo = min(float(self.cfg.w_goal_min), float(self.cfg.w_goal_max))
        wg_hi = max(float(self.cfg.w_goal_min), float(self.cfg.w_goal_max))
        wi_lo = min(float(self.cfg.w_info_min), float(self.cfg.w_info_max))
        wi_hi = max(float(self.cfg.w_info_min), float(self.cfg.w_info_max))
        w_goal = wg_lo + (wg_hi - wg_lo) * eta
        w_info = wi_hi - (wi_hi - wi_lo) * eta
        # 方向/实际推进属于论文 Phi_T 的目标特征，未知纵深属于信息特征；
        # 用相应动态权重相对上界同步缩放，且在权重到达上界时恢复原系数。
        goal_aux_scale = (w_goal / wg_hi) if wg_hi > 1e-9 else 0.0
        info_aux_scale = (w_info / wi_hi) if wi_hi > 1e-9 else 0.0
        return AdaptiveWeights(True, rho, ell, eta, w_goal, w_info,
                               goal_aux_scale, info_aux_scale, path_m)

    # ================= reward =================
    def _reward(self, p, graph, robot_node, robot_xy, goal_xy, active_uids,
                weights, evidence=None):
        bd = RewardBreakdown(p.canonical_uid)
        pxy = p.safe_position or p.position
        d_goal = math.hypot(pxy[0] - goal_xy[0], pxy[1] - goal_xy[1]) if goal_xy else 0.0
        # GOC/GOG 的 z_p 使用真实端口代表点，而不是为实体执行内缩的
        # safe_position。该值只参与 Goal-Only 消融，不进入完整模型。
        bd.goal_distance = (math.hypot(
            p.position[0] - goal_xy[0], p.position[1] - goal_xy[1])
            if goal_xy else float("inf"))
        probe_xy = self._goc_plus_probe_point(p)
        bd.goal_probe_distance = (math.hypot(
            probe_xy[0] - goal_xy[0], probe_xy[1] - goal_xy[1])
            if goal_xy else float("inf"))
        bd.goal_pull = math.exp(-d_goal / max(0.1, self.cfg.goal_scale_m)) if goal_xy else 0.0
        if evidence is None:
            bd.goal_dir = self._goal_dir(robot_xy, pxy, goal_xy)
            bd.info = max(0.0, min(1.0, p.info_gain))
            bd.unknown_depth = bd.info
            bd.dead_end_risk = max(0.0, 1.0 - bd.info)
        else:
            bd.goal_dir = max(-1.0, min(1.0, evidence.goal_alignment))
            bd.goal_progress = math.tanh(
                evidence.goal_progress / max(0.1, self.cfg.goal_progress_scale_m))
            bd.info = max(0.0, min(1.0, evidence.unknown_ratio))
            bd.unknown_depth = max(0.0, min(1.0, evidence.unknown_depth))
            bd.blockage = max(0.0, min(1.0, evidence.blockage_ratio))
            bd.dead_end_risk = max(0.0, min(1.0, evidence.dead_end_risk))
        bd.conflict = 1.0 if p.canonical_uid in active_uids else 0.0
        bd.reward = (weights.w_goal * bd.goal_pull
                     + weights.goal_aux_scale * self.cfg.w_goaldir * bd.goal_dir
                     + weights.goal_aux_scale * self.cfg.w_goal_progress * bd.goal_progress
                     + weights.w_info * bd.info
                     + weights.info_aux_scale * self.cfg.w_depth * bd.unknown_depth
                     - self.cfg.w_risk * bd.dead_end_risk
                     - self.cfg.w_conf * bd.conflict)
        bd.skel_dist = graph.skeleton_dist(robot_node, p.anchor_node_id)
        bd.terminal_cost = p.terminal_cost
        d = bd.skel_dist + bd.terminal_cost
        if math.isinf(d):
            bd.bellman = float("-inf")
        else:
            bd.bellman = math.exp(-d / self.L) * bd.reward
        return bd

    @staticmethod
    def _goal_dir(robot_xy, pxy, goal_xy):
        if robot_xy is None or goal_xy is None:
            return 0.0
        ax, ay = pxy[0] - robot_xy[0], pxy[1] - robot_xy[1]
        bx, by = goal_xy[0] - robot_xy[0], goal_xy[1] - robot_xy[1]
        na, nb = math.hypot(ax, ay), math.hypot(bx, by)
        if na < 1e-9 or nb < 1e-9:
            return 0.0
        return max(0.0, (ax * bx + ay * by) / (na * nb))

    def _goc_plus_probe_point(self, port):
        """Return q_p=safe_p+l_probe*u_p; fall back to the port center."""
        ux, uy = port.outward_dir or (0.0, 0.0)
        norm = math.hypot(ux, uy)
        if norm < 1e-9:
            return tuple(port.position)
        base = port.safe_position or port.position
        scale = max(0.0, float(self.cfg.goc_plus_probe_distance_m)) / norm
        return (base[0] + ux * scale, base[1] + uy * scale)

    def _select_goc_plus(self, bmap):
        """Select by probe-to-goal distance with a topology near-tie guard.

        A hard topology cutoff can suppress a distant but directionally correct
        port.  Here the globally best probe remains selected unless the best
        topologically reasonable candidate loses by no more than
        ``goal_tie_margin``.  Topology therefore resolves only goal-equivalent
        choices; it cannot override a clear goal-direction advantage.
        """
        goal_d = {u: b.goal_probe_distance for u, b in bmap.items()}
        topo_d = {u: b.skel_dist + b.terminal_cost for u, b in bmap.items()}
        global_best = min(goal_d, key=lambda u: (goal_d[u], topo_d[u], u))

        finite_topo = [d for d in topo_d.values() if math.isfinite(d)]
        if not finite_topo:
            return global_best, "goc-plus-probe-argmin(no-topology-fallback)"
        min_topo = min(finite_topo)
        detour = max(0.0, float(self.cfg.goc_plus_max_topology_detour_m))
        reasonable = [u for u, d in topo_d.items()
                      if math.isfinite(d) and d <= min_topo + detour]
        if not reasonable or global_best in reasonable:
            return global_best, "goc-plus-probe-argmin"

        bounded_best = min(
            reasonable, key=lambda u: (goal_d[u], topo_d[u], u))
        tie_margin = max(0.0, float(self.cfg.goc_plus_goal_tie_margin_m))
        if goal_d[bounded_best] <= goal_d[global_best] + tie_margin:
            return bounded_best, "goc-plus-topology-near-tie"
        return global_best, "goc-plus-goal-advantage-override"

    # ================= 分支 DP(bellman_only) =================
    def _branch_dp(self, graph, robot_node, node_reward):
        """node_reward: {anchor_nid: (leaf_value, uid)}。返回 (value, uid)。"""
        L = self.L
        maxdepth = self.cfg.maxdepth
        best_seen = {"val": float("-inf"), "uid": None}

        def bv(u, visited, depth):
            own = node_reward.get(u)
            best_val = own[0] if own else float("-inf")
            best_uid = own[1] if own else None
            if depth < maxdepth:
                for w, c in graph.neighbors(u).items():
                    if w in visited:
                        continue
                    cv, cu = bv(w, visited | {w}, depth + 1)
                    disc = math.exp(-c / L) * cv
                    if disc > best_val:
                        best_val, best_uid = disc, cu
            return best_val, best_uid

        val, uid = bv(robot_node, {robot_node}, 0)
        best_seen["val"], best_seen["uid"] = val, uid
        return best_seen["val"], best_seen["uid"]

    # ================= 选点 =================
    def score_candidates_for_joint_assignment(self, candidates, graph, robot_node,
                                              robot_xy, goal_xy, active_uids=None,
                                              evidence_by_uid=None, map_view=None,
                                              now_sec=None):
        """Export a score row for the opt-in team assignment.

        The caller is responsible for the same candidate/evidence gate used by
        ``select``.  ``legacy`` exactly preserves the old greedy utility;
        ``route_information`` uses the private map only for strategic ranking.
        Neither mode mutates the selector's existing commitment.
        """
        if self.cfg.select_mode != "greedy":
            raise ValueError("joint-assignment score export requires greedy mode")
        if self.cfg.joint_reward_model == "route_information":
            return self._route_information_scores(
                candidates, graph, robot_node, robot_xy, goal_xy,
                evidence_by_uid or {}, map_view, now_sec)
        if self.cfg.joint_reward_model != "legacy":
            raise ValueError("unknown joint reward model: %s" % self.cfg.joint_reward_model)
        active_uids = active_uids or set()
        evidence_by_uid = evidence_by_uid or {}
        weights = self.adaptive_weights()
        scores = {}
        for port in candidates:
            breakdown = self._reward(
                port, graph, robot_node, robot_xy, goal_xy, active_uids,
                weights, evidence=evidence_by_uid.get(port.canonical_uid))
            if not math.isfinite(breakdown.skel_dist):
                continue
            scores[port.canonical_uid] = (
                breakdown.reward - self.cfg.w_geo *
                min(1.0, breakdown.skel_dist /
                    max(0.1, self.cfg.geo_scale_m)))
        return scores

    def _route_information_scores(self, candidates, graph, robot_node,
                                  robot_xy, goal_xy, evidence_by_uid,
                                  map_view, now_sec):
        """Target-conditioned, bounded strategic benefit for team matching.

        This score cannot grant motion feasibility: candidates have already
        passed the original graph/evidence gate, and the local executor still
        checks every dispatchable subgoal against the private map.
        """
        if map_view is None or goal_xy is None or robot_xy is None:
            return {}
        cfg = self.cfg
        if cfg.route_temperature <= 0 or cfg.route_reference_min_m <= 0:
            raise ValueError("route temperature and reference minimum must be positive")
        if any(w < 0 for w in (cfg.route_w_target, cfg.route_w_explore,
                              cfg.route_w_blockage)):
            raise ValueError("route benefit weights must be nonnegative")
        probes = {}
        for port in candidates:
            probe = self._strategic_probe(port, map_view)
            if probe is not None:
                probes[port.canonical_uid] = probe
        if not probes:
            return {}
        probe_cells = [map_view.world_to_cell(*xy) for xy in probes.values()]
        probe_envelope = (min([0] + [r for r, _ in probe_cells]),
                          max([map_view.h - 1] + [r for r, _ in probe_cells]),
                          min([0] + [c for _, c in probe_cells]),
                          max([map_view.w - 1] + [c for _, c in probe_cells]))
        cache_key = (tuple(goal_xy), map_view.h, map_view.w, map_view.res,
                     map_view.ox, map_view.oy, map_view.origin_yaw,
                     getattr(getattr(map_view, "native_to_world", None), "x", None),
                     getattr(getattr(map_view, "native_to_world", None), "y", None),
                     getattr(getattr(map_view, "native_to_world", None), "yaw", None),
                     probe_envelope)
        cache = self._route_potential_cache
        valid_age = (now_sec is not None and cache is not None and
                     cache[0] is not None and
                     0 <= now_sec - cache[0] <= max(0.0, cfg.route_cache_sec))
        if valid_age and cache[1] == cache_key:
            potential = cache[2]
        else:
            potential = GoalRoutePotential(
                map_view, goal_xy, probes.values(),
                cell_size_m=cfg.route_cell_size_m,
                unknown_penalty=cfg.route_unknown_penalty)
            self._route_potential_cache = (now_sec, cache_key, potential)
        reference = math.hypot(robot_xy[0] - goal_xy[0],
                               robot_xy[1] - goal_xy[1])
        scores = {}
        depth_floor = _clip01(cfg.route_info_depth_floor)
        goal_floor = _clip01(cfg.route_goal_coupling_floor)
        for port in candidates:
            uid = port.canonical_uid
            probe = probes.get(uid)
            ev = evidence_by_uid.get(uid)
            if probe is None or ev is None:
                continue
            skel = graph.skeleton_dist(robot_node, port.anchor_node_id)
            unknown_cost = potential.cost_at(probe)
            if not math.isfinite(skel) or not math.isfinite(unknown_cost):
                continue
            safe = port.safe_position or port.position
            to_probe = math.hypot(safe[0] - probe[0], safe[1] - probe[1])
            estimated_cost = skel + max(0.0, port.terminal_cost) + to_probe + unknown_cost
            detour = max(0.0, estimated_cost - reference) / max(
                reference, cfg.route_reference_min_m)
            target = math.exp(-detour / cfg.route_temperature)
            opportunity = (_clip01(ev.unknown_ratio) *
                           (depth_floor + (1.0 - depth_floor) *
                            _clip01(ev.unknown_depth)) *
                           (goal_floor + (1.0 - goal_floor) * target))
            scores[uid] = (cfg.route_w_target * target +
                           cfg.route_w_explore * opportunity -
                           cfg.route_w_blockage * _clip01(ev.blockage_ratio))
        return scores

    def _strategic_probe(self, port, map_view):
        """Choose the first unobserved cell in the port's outward direction.

        A known wall before that cell invalidates this *hypothetical* exit.
        A near-goal port with no unobserved cell uses the probe limit instead.
        """
        ux, uy = port.outward_dir or (0.0, 0.0)
        norm = math.hypot(ux, uy)
        if norm < 1e-9:
            return None
        ux, uy = ux / norm, uy / norm
        reach = max(0.10, self.cfg.route_probe_distance_m)
        min_probe = min(reach, max(0.15, self.cfg.route_cell_size_m))
        step = max(0.05, min(map_view.res, 0.10))
        start = port.position
        last = tuple(start)
        samples = int(math.ceil(reach / step))
        for k in range(1, samples + 1):
            distance = min(reach, k * step)
            xy = (start[0] + ux * distance, start[1] + uy * distance)
            if map_view.is_occupied(xy):
                return None
            last = xy
            if distance >= min_probe and not map_view.is_known(xy):
                return xy
        return last

    def select(self, candidates, graph, robot_node, robot_xy, goal_xy, now=0.0,
               active_uids=None, evidence_by_uid=None):
        active_uids = active_uids or set()
        evidence_by_uid = evidence_by_uid or {}
        weights = self.adaptive_weights()
        if not candidates:
            # no_fallback:空候选 = 明确失败,绝不退回 MOS
            return SelectionResult(None, self.cfg.select_mode, [], failure=True,
                                   reason="empty_candidates (no_fallback: hold/report, never MOS)",
                                   adaptive=weights)

        bmap = {}      # uid -> RewardBreakdown
        pmap = {}      # uid -> Port
        for p in candidates:
            bd = self._reward(
                p, graph, robot_node, robot_xy, goal_xy, active_uids, weights,
                evidence=evidence_by_uid.get(p.canonical_uid))
            bmap[p.canonical_uid] = bd
            pmap[p.canonical_uid] = p
        breakdowns = list(bmap.values())

        mode = self.cfg.select_mode
        if mode == "nearest":
            # 完整端口价值决策消融：候选构造、OPEN状态、骨架连通和安全执行
            # 全部保留；选点只使用实际拓扑到达代价，不读取 reward 中的目标、
            # 信息、风险或冲突项。用 uid 作等距时的确定性次级键。
            distance = {u: b.skel_dist + b.terminal_cost for u, b in bmap.items()}
            valmap = {u: -d for u, d in distance.items()}
            raw_best = min(distance, key=lambda u: (distance[u], u))
        elif mode in ("goc", "gog"):
            # Goal-Only Choice/Greedy ablation:
            #   p* = argmin_{p in C_valid} ||z_p-g||_2.
            # 不读取骨架距离、信息、风险、冲突或完整 reward。
            distance = {u: b.goal_distance for u, b in bmap.items()}
            valmap = {u: -d for u, d in distance.items()}
            raw_best = min(distance, key=lambda u: (distance[u], u))
            goc_reason = "goal-only-euclidean-argmin"
        elif mode == "goc_plus":
            # GOC+ 不恢复多属性加权。目标项仍是首要判据，但从端口中心 z_p
            # 改为前探点 q_p；拓扑路程只处理目标距离近似相同的候选。
            distance = {u: b.goal_probe_distance for u, b in bmap.items()}
            valmap = {u: -d for u, d in distance.items()}
            raw_best, goc_reason = self._select_goc_plus(bmap)
        elif mode == "greedy":
            valmap = {u: b.reward - self.cfg.w_geo * min(1.0, (b.skel_dist / max(0.1, self.cfg.geo_scale_m)))
                      for u, b in bmap.items()}
            raw_best = max(valmap, key=lambda u: valmap[u])
        elif mode == "bellman_only":
            node_reward = {}
            for u, b in bmap.items():
                lv = math.exp(-b.terminal_cost / self.L) * b.reward
                a = pmap[u].anchor_node_id
                if a not in node_reward or lv > node_reward[a][0]:
                    node_reward[a] = (lv, u)
            _, raw_best = self._branch_dp(graph, robot_node, node_reward)
            valmap = {u: b.bellman for u, b in bmap.items()}
            if raw_best is None:
                raw_best = max(valmap, key=lambda u: valmap[u])
        else:  # bellman
            valmap = {u: b.bellman for u, b in bmap.items()}
            raw_best = max(valmap, key=lambda u: valmap[u])

        if mode in ("goc", "gog", "goc_plus"):
            # Goal-only 系列不使用多属性模型的分值迟滞；端口级 APPROACH/PROBE
            # 承诺仍由 ExpandController 管理。
            switched = (self._committed_uid is not None
                        and self._committed_uid != raw_best)
            self._committed_uid = raw_best
            self._challenge_uid, self._challenge_count = None, 0
            return SelectionResult(
                pmap[raw_best], mode, breakdowns, committed=not switched,
                switched=switched, reason=goc_reason,
                adaptive=weights)

        pick_uid, committed, switched, reason = self._apply_commitment(raw_best, valmap)
        self._committed_uid = pick_uid
        return SelectionResult(pmap[pick_uid], mode, breakdowns, committed=committed,
                               switched=switched, reason=reason, adaptive=weights)

    def _apply_commitment(self, raw_best, valmap):
        held = self._committed_uid if self._committed_uid in valmap else None
        if held is None:
            self._challenge_uid, self._challenge_count = None, 0
            reason = "acquire" if self._committed_uid is None else "released->reacquire"
            return raw_best, False, (self._committed_uid is not None), reason
        if raw_best == held:
            self._challenge_uid, self._challenge_count = None, 0
            return held, True, False, "hold(committed==best)"
        # 有挑战者:需连续 switch_ticks 次显著更优(≥hysteresis)
        margin = valmap[raw_best] - valmap[held]
        if margin >= self.cfg.hysteresis:
            if self._challenge_uid == raw_best:
                self._challenge_count += 1
            else:
                self._challenge_uid, self._challenge_count = raw_best, 1
            if self._challenge_count >= self.cfg.switch_ticks:
                self._challenge_uid, self._challenge_count = None, 0
                return raw_best, False, True, "switch(consistent-better x%d)" % self.cfg.switch_ticks
            return held, True, False, "hold(challenger building %d/%d)" % (
                self._challenge_count, self.cfg.switch_ticks)
        self._challenge_uid, self._challenge_count = None, 0
        return held, True, False, "hold(margin<hysteresis)"


def _clip01(value):
    return max(0.0, min(1.0, float(value)))
