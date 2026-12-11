"""expand_controller —— EXPAND 内部三子阶段状态机(§10:SELECT / APPROACH / PROBE)。

顶层 FSM 不变(WAIT/BOUNDARY/EXPAND/NORMAL/REACHED);EXPAND→NORMAL 由可达证书在顶层抢占,
与本控制器无关——证书一 admit,顶层立刻离开 EXPAND,本控制器当拍产出被丢弃。因此三阶段机
只治理"在 EXPAND 内怎么朝目标探",不会挡住已修好的收敛。

三阶段(§10):
  SELECT  : 建全队有效前沿候选，再按未知探索/近目标语义门控；近目标集合优先选择
            -> 当前模式选端口 -> 记 canonical UID 承诺
            -> 建骨架参考路线 -> 转 APPROACH。空候选=no_fallback 保持(不发目标,不退 MOS)。
  APPROACH: 沿共享骨架到端口锚、末端接 safe_position(统一执行器);到 safe_position 转 PROBE。
            期间持续重评完整候选，但只接受 Bellman 去抖后的显著更优挑战者。
  PROBE   : 短距离跨越前沿时保持承诺，不重选；把参考路线延伸到
            q_probe = safe + d_probe·û(沿 outward 推过端口去探)，避免在开口两侧摇摆；
            端口被一手判 CLOSED/DEAD(自然离开候选集)或到达 probe 距离 -> 正常关闭 -> 回 SELECT 重选。

【#7 暂缓】§10 规定异常(承诺端口消失/挂接丢/无路线/move_base 失败/无子目标/状态冲突)
必须闩锁停车。本版本把异常降级为"回 SELECT + 记诊断",以保住"无论何种情况都朝目标前进、
到达即停"的收敛不变量。日后接 fault_manager 时,把 _to_select 的异常分支换成 latch 即可。
本控制器不产子目标本身(交 decision_node 的统一执行器),只决定 phase / 参考路线 / 承诺。纯 Python。
"""
import math

from .route_builder import Route


class ExpandPhase(object):
    SELECT = 0
    APPROACH = 1
    PROBE = 2
    NAMES = {0: "SELECT", 1: "APPROACH", 2: "PROBE"}


class ExpandConfig(object):
    def __init__(self, **kw):
        self.approach_reached_tol_m = kw.get("approach_reached_tol_m", 0.30)
        self.approach_reselect = bool(kw.get("approach_reselect", True))
        self.probe_distance_m = kw.get("probe_distance_m", 1.0)
        self.probe_reached_tol_m = kw.get("probe_reached_tol_m", 0.25)
        self.commitment_timeout_sec = kw.get("commitment_timeout_sec", 60.0)
        self.joint_assignment_enable = bool(kw.get("joint_assignment_enable", False))


class ExpandPlan(object):
    """一拍产出:参考路线 + 承诺端口 + 阶段 + 诊断;子目标由 decision_node 的统一执行器产。"""
    __slots__ = ("route", "port", "candidates", "phase", "reason", "sel_res", "promise")

    def __init__(self, route, port, candidates, phase, reason, sel_res=None, promise=None):
        self.route = route
        self.port = port
        self.candidates = candidates
        self.phase = phase
        self.reason = reason
        self.sel_res = sel_res          # SelectionResult(供 §16 全量分解日志),SELECT/APPROACH 重评拍有
        self.promise = promise          # 承诺端口 canonical uid(执行器换路判据)


class ExpandController(object):
    def __init__(self, selector, builder, cfg=None):
        self.selector = selector
        self.builder = builder
        self.cfg = cfg or ExpandConfig()
        self.phase = ExpandPhase.SELECT
        self.commit_uid = None
        self.commit_t = 0.0
        self.probe_target = None
        self.last_reason = ""

    def reset(self):
        """任务变化 / 重新进入探索时复位:回 SELECT,清承诺(连带释放选择器承诺)。"""
        self.phase = ExpandPhase.SELECT
        self.commit_uid = None
        self.probe_target = None
        self.selector.reset()
        self.last_reason = "reset"

    # ---------- 每 tick ----------
    def step(self, registry, graph, rnode, robot_xy, goal, now, active_uids,
             excluded_uids=None, allowed_uids=None, priority_uids=None,
             evidence_by_uid=None, assigned_uid=None, assignment_ready=False):
        # 保持 registry 的最小 duck-typed 接口兼容:先取标准候选,再做本车局部探索排除。
        cands = registry.candidates(graph, rnode) if rnode is not None else []
        excluded = set(excluded_uids or ())
        if excluded:
            cands = [p for p in cands if p.canonical_uid not in excluded]
        # None 表示旧调用方不启用语义门；空 set 表示门控明确判定无合法候选。
        if allowed_uids is not None:
            allowed = set(allowed_uids)
            cands = [p for p in cands if p.canonical_uid in allowed]
        priority = set(priority_uids or ())
        # GOC/GOG 的定义域是完整的 C_valid；近目标端口仍可凭 gate
        # 成为合法候选，但不能先把候选集裁成一个 priority 子集。
        if getattr(getattr(self.selector, "cfg", None), "select_mode", None) in (
                "goc", "gog", "goc_plus"):
            priority.clear()
        commit_port = self._find_commit(cands)
        # 近目标是“选择优先级”而不是候选资格：完整 cands 保留供诊断/RViz，
        # 但出现近目标口时立即释放普通探索承诺并从优先子集中重选。
        if priority and commit_port is not None and commit_port.canonical_uid not in priority:
            commit_port = None

        # 承诺失效(端口离开候选集:消失/CLOSED/DEAD/detach/不连通)。#7缓 -> 回 SELECT
        if self.phase != ExpandPhase.SELECT and commit_port is None:
            self._to_select("commit-left-candidates")
        # 承诺超时(久攻不下)-> 回 SELECT 重选,保运动防卡死
        elif self.phase != ExpandPhase.SELECT and (now - self.commit_t) > self.cfg.commitment_timeout_sec:
            self._to_select("commit-timeout")
            commit_port = None

        if self.phase == ExpandPhase.SELECT:
            return self._select(cands, graph, rnode, robot_xy, goal, now, active_uids,
                                priority, evidence_by_uid,
                                assigned_uid=assigned_uid,
                                assignment_ready=assignment_ready)
        if self.phase == ExpandPhase.APPROACH:
            return self._approach(commit_port, graph, rnode, robot_xy, goal, now,
                                  active_uids, cands, priority, evidence_by_uid)
        return self._probe(commit_port, graph, rnode, robot_xy, cands)

    # ---------- 阶段实现 ----------
    def _select(self, cands, graph, rnode, robot_xy, goal, now, active_uids,
                priority_uids=None, evidence_by_uid=None,
                assigned_uid=None, assignment_ready=False):
        priority = set(priority_uids or ())
        selection_cands = ([p for p in cands if p.canonical_uid in priority]
                           if priority else cands)
        if self.cfg.joint_assignment_enable and assignment_ready:
            selection_cands = [p for p in selection_cands
                               if p.canonical_uid == assigned_uid]
        res = self.selector.select(
            selection_cands, graph, rnode, robot_xy, goal, now, active_uids,
            evidence_by_uid=evidence_by_uid)
        if res.port is None:
            # no_fallback:空候选/选择失败 = 保持(不发目标)。收敛靠顶层 admit->NORMAL 抢占
            return ExpandPlan(None, None, cands, ExpandPhase.SELECT,
                              "hold:%s" % res.reason, sel_res=res)
        port = res.port
        self.commit_uid = port.canonical_uid
        self.commit_t = now
        self.phase = ExpandPhase.APPROACH
        route = self.builder.expand_route(graph, rnode, port)
        return ExpandPlan(route, port, cands, ExpandPhase.APPROACH,
                          "select->approach:%s" % res.reason, sel_res=res,
                          promise=port.canonical_uid)

    def _approach(self, port, graph, rnode, robot_xy, goal, now,
                  active_uids, cands, priority_uids=None, evidence_by_uid=None):
        safe = port.safe_position or port.position
        if _d(robot_xy, safe) <= self.cfg.approach_reached_tol_m:
            self.phase = ExpandPhase.PROBE
            self.probe_target = self._probe_point(port)
            return self._probe(port, graph, rnode, robot_xy, cands)  # 同拍进 PROBE,产 probe 路线

        # 新地图和队友消息每拍都会生成新候选。APPROACH 不再完全盲目锁定，
        # 而是让同一 BellmanSelector 继续比较。selector 内部的 hysteresis +
        # switch_ticks 保证只有连续显著更优的端口才真正替换承诺。
        res = None
        if self.cfg.approach_reselect and not self.cfg.joint_assignment_enable:
            priority = set(priority_uids or ())
            selection_cands = ([p for p in cands if p.canonical_uid in priority]
                               if priority else cands)
            res = self.selector.select(
                selection_cands, graph, rnode, robot_xy, goal, now, active_uids,
                evidence_by_uid=evidence_by_uid)
            if res.port is not None and res.port.canonical_uid != port.canonical_uid:
                port = res.port
                self.commit_uid = port.canonical_uid
                self.commit_t = now
                self.probe_target = None
                route = self.builder.expand_route(graph, rnode, port)
                return ExpandPlan(
                    route, port, cands, ExpandPhase.APPROACH,
                    "approach-switch:%s" % res.reason, sel_res=res,
                    promise=port.canonical_uid)

        route = self.builder.expand_route(graph, rnode, port)
        reason = "approach-reselect:%s" % res.reason if res is not None else "approach"
        return ExpandPlan(route, port, cands, ExpandPhase.APPROACH, reason,
                          sel_res=res, promise=port.canonical_uid)

    def _probe(self, port, graph, rnode, robot_xy, cands):
        qp = self.probe_target or self._probe_point(port)
        base = self.builder.expand_route(graph, rnode, port)
        route = Route(list(base.pts) + [tuple(qp)], "expand", promise_uid=port.canonical_uid)
        if _d(robot_xy, qp) <= self.cfg.probe_reached_tol_m:
            self._to_select("probe-reached")           # 正常关闭(§10.3 允许重选)
            return ExpandPlan(route, port, cands, ExpandPhase.SELECT, "probe-done->select",
                              promise=port.canonical_uid)
        return ExpandPlan(route, port, cands, ExpandPhase.PROBE, "probe",
                          promise=port.canonical_uid)

    # ---------- 内部 ----------
    def _find_commit(self, cands):
        if self.commit_uid is None:
            return None
        for p in cands:
            if p.canonical_uid == self.commit_uid:
                return p
        return None

    def _to_select(self, reason):
        self.phase = ExpandPhase.SELECT
        self.commit_uid = None
        self.probe_target = None
        self.selector.reset()          # 释放选择器承诺,允许重新 acquire
        self.last_reason = reason

    def _probe_point(self, port):
        safe = port.safe_position or port.position
        u = port.outward_dir or (0.0, 0.0)
        n = math.hypot(u[0], u[1])
        if n < 1e-9:
            return tuple(safe)
        k = self.cfg.probe_distance_m / n
        return (safe[0] + u[0] * k, safe[1] + u[1] * k)


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])
