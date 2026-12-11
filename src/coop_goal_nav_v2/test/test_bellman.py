"""阶段4 单测:Bellman 选点 + 可达证书(任务书§十七"Bellman")。

Bellman 覆盖:
  1) 相同 reward 更近端口价值更高;
  2) 信息价值增大端口价值增大;
  3) 不同机器人目标 -> 同一端口不同价值;
  4) 回退机制不因微小变化反复切换(hysteresis);
  5) 显著更优挑战者连续 switch_ticks 次后切换;
  6) 当前端口失效可立即改选;
  7) 空候选 = 明确失败(no_fallback),不退回 MOS。
  8) 论文 rho/ell/eta 动态权重公式与关闭退化;
  9) 早期信息优先、后期目标优先的实际选点切换。
可达证书覆盖:挂接/连通/间隔三条件与;不要求本车图覆盖完整路径。
不依赖 ROS。
"""
import math
import os
import sys
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.graph_model import GraphModel
from coop_nav2.map_utils import MapView
from coop_nav2.port_registry import PortRegistry
from coop_nav2.port_descriptor import PortState
from coop_nav2.frontier_detector import FrontierObservation
from coop_nav2.bellman_selector import BellmanSelector, BellmanConfig
from coop_nav2.reachability_certificate import GoalReachabilityCertifier
from coop_nav2.route_builder import Route, RouteBuilder, NormalRouteCommitment


def mkf(pos, outward=(0.0, 1.0), robot="tb06", stamp=1.0, info=0.5):
    return FrontierObservation(position=pos, safe_position=pos, outward_dir=outward,
                               size=6, info_gain=info, source_robot=robot, stamp=stamp)


def _line_graph(n=6, step=1.0):
    """一条直链 0-1-2-...-(n-1),节点在 (i*step, 0)。"""
    nodes = [(i * step, 0.0, 0.5) for i in range(n)]
    edges = [((i * step, 0.0), ((i + 1) * step, 0.0)) for i in range(n - 1)]
    return GraphModel(attach_max_r=0.6).build(nodes, edges, own_map=None)


def test_closer_higher_value():
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    # 两端口:一个挂近节点1、一个挂远节点4;reward 相同(只用 w_info,info 都 0.5)
    reg.ingest_frontier(mkf((1.0, 0.05), info=0.5))
    reg.ingest_frontier(mkf((4.0, 0.05), info=0.5))
    reg.reattach_all(g)
    cfg = BellmanConfig(select_mode="bellman", w_goal=0, w_goaldir=0, w_risk=0, w_conf=0, w_info=1.0)
    sel = BellmanSelector(cfg)
    res = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), None)
    assert res.port is not None and abs(res.port.position[0] - 1.0) < 1e-6, "应选更近端口"
    bd = {b.uid: b for b in res.breakdowns}
    v_near = [b for b in res.breakdowns if abs(b.skel_dist - 1.0) < 1e-6][0].bellman
    v_far = [b for b in res.breakdowns if abs(b.skel_dist - 4.0) < 1e-6][0].bellman
    assert v_near > v_far, "相同 reward:更近端口 V 更高"
    print("OK1 相同 reward,更近端口价值更高")


def test_info_up_value_up():
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    # 同一挂接距离(都挂节点2),info 不同 -> reward/V 随 info 增大
    reg.ingest_frontier(mkf((2.0, 0.05), outward=(0.0, 1.0), info=0.8))
    reg.ingest_frontier(mkf((2.0, -0.05), outward=(0.0, -1.0), info=0.3))  # 异向,另一个端口,也挂节点2
    reg.reattach_all(g)
    cfg = BellmanConfig(select_mode="bellman", w_goal=0, w_goaldir=0, w_risk=0, w_conf=0, w_info=1.0)
    sel = BellmanSelector(cfg)
    res = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), None)
    hi = [b for b in res.breakdowns if b.info > 0.6][0]
    lo = [b for b in res.breakdowns if b.info < 0.4][0]
    assert hi.bellman > lo.bellman, "info 大 -> V 大"
    assert res.port.info_gain > 0.6, "应选高信息端口"
    print("OK2 信息价值增大,端口价值增大")


def test_goal_changes_value():
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    p = reg.ingest_frontier(mkf((3.0, 0.05), info=0.5))
    reg.reattach_all(g)
    cfg = BellmanConfig(select_mode="bellman", w_goal=5.0, w_goaldir=0.5, w_info=1.5, w_risk=0)
    sel = BellmanSelector(cfg)
    cand = reg.candidates(g, 0)
    r_near = sel.select(cand, g, 0, (0.0, 0.0), goal_xy=(3.2, 0.0)).breakdowns[0]
    r_far = sel.select(cand, g, 0, (0.0, 0.0), goal_xy=(30.0, 0.0)).breakdowns[0]
    assert r_near.goal_pull > r_far.goal_pull, "目标近时 goal_pull 更大"
    assert abs(r_near.reward - r_far.reward) > 1e-6, "不同目标 -> 同端口不同价值"
    print("OK3 不同机器人目标 -> 同一端口不同价值")


def test_hysteresis_no_oscillation():
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    reg.ingest_frontier(mkf((2.0, 0.05), outward=(0.0, 1.0), info=0.50))
    reg.ingest_frontier(mkf((2.0, -0.05), outward=(0.0, -1.0), info=0.52))  # 略优,差<hysteresis
    reg.reattach_all(g)
    cfg = BellmanConfig(select_mode="bellman", w_goal=0, w_goaldir=0, w_risk=0, w_conf=0,
                        w_info=1.0, hysteresis=0.15, switch_ticks=3)
    sel = BellmanSelector(cfg)
    cand = reg.candidates(g, 0)
    first = sel.select(cand, g, 0, (0.0, 0.0), None)
    committed = first.port.canonical_uid
    for _ in range(5):
        r = sel.select(cand, g, 0, (0.0, 0.0), None)
        assert r.port.canonical_uid == committed and not r.switched, "微小差异不应切换"
    print("OK4 微小差异不引发反复切换(hysteresis)")


def test_consistent_better_switches_after_required_ticks():
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    held = reg.ingest_frontier(
        mkf((2.0, 0.05), outward=(0.0, 1.0), info=0.50))
    challenger = reg.ingest_frontier(
        mkf((2.0, -0.05), outward=(0.0, -1.0), info=0.10))
    reg.reattach_all(g)
    cfg = BellmanConfig(select_mode="bellman", w_goal=0, w_goaldir=0,
                        w_risk=0, w_conf=0, w_info=1.0,
                        hysteresis=0.15, switch_ticks=3)
    sel = BellmanSelector(cfg)
    cand = reg.candidates(g, 0)
    first = sel.select(cand, g, 0, (0.0, 0.0), None)
    assert first.port is held

    # 模拟新地图让挑战端口信息价值突然显著升高。
    challenger.info_gain = 1.0
    r1 = sel.select(cand, g, 0, (0.0, 0.0), None)
    r2 = sel.select(cand, g, 0, (0.0, 0.0), None)
    r3 = sel.select(cand, g, 0, (0.0, 0.0), None)
    assert r1.port is held and r2.port is held
    assert r3.port is challenger and r3.switched
    assert "consistent-better x3" in r3.reason
    print("OK5 显著更优挑战者连续3拍后才切换")


def test_committed_failure_reselect():
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    p1 = reg.ingest_frontier(mkf((1.0, 0.05), outward=(0.0, 1.0), info=0.9))   # 承诺它
    p2 = reg.ingest_frontier(mkf((4.0, 0.05), outward=(0.0, 1.0), info=0.5))
    reg.reattach_all(g)
    cfg = BellmanConfig(select_mode="bellman", w_goal=0, w_goaldir=0, w_risk=0, w_info=1.0)
    sel = BellmanSelector(cfg)
    r0 = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), None)
    assert r0.port.canonical_uid == p1.canonical_uid
    # p1 探到死 -> 立刻失效,应立即改选 p2
    reg.mark_dead(p1.canonical_uid, "tb06", stamp=9.0)
    r1 = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), None)
    assert r1.port.canonical_uid == p2.canonical_uid, "承诺端口失效应立即改选"
    print("OK6 当前端口失效可立即改选")


def test_empty_candidates_failure_no_fallback():
    g = _line_graph(6)
    sel = BellmanSelector(BellmanConfig(select_mode="bellman"))
    res = sel.select([], g, 0, (0.0, 0.0), None)
    assert res.failure and res.port is None and "no_fallback" in res.reason, \
        "空候选必须报明确失败,不退回 MOS"
    print("OK7 空候选=明确失败(no_fallback),不退回 MOS")


def test_bellman_only_branch_dp():
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    reg.ingest_frontier(mkf((1.0, 0.05), info=0.5))
    reg.ingest_frontier(mkf((5.0, 0.05), info=0.5))
    reg.reattach_all(g)
    sel = BellmanSelector(BellmanConfig(select_mode="bellman_only", w_goal=0, w_goaldir=0,
                                        w_risk=0, w_info=1.0))
    res = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), None)
    assert abs(res.port.position[0] - 1.0) < 1e-6, "bellman_only 分支 DP 应选近端口"
    print("OK8 bellman_only 分支 DP 正常选点(三模式并存)")


def test_nearest_ignores_complete_port_reward():
    """Nearest-Open只看拓扑到达距离，目标/信息/风险权重不得改变结果。"""
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    near = reg.ingest_frontier(mkf((1.0, 0.05), info=0.0))
    far = reg.ingest_frontier(mkf((4.0, 0.05), info=1.0))
    reg.reattach_all(g)
    sel = BellmanSelector(BellmanConfig(
        select_mode="nearest", w_goal=1000.0, w_goaldir=1000.0,
        w_goal_progress=1000.0, w_info=1000.0, w_depth=1000.0,
        w_risk=1000.0, w_conf=1000.0))
    res = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), (4.0, 0.0))
    assert res.port is near, "nearest不能被远端口的目标/信息奖励吸引"
    assert res.port is not far
    print("OK8a nearest忽略目标/信息/风险/冲突奖励,只选拓扑近端口")


def test_nearest_includes_terminal_cost():
    """端口安全点离锚点很远时，末端代价必须计入最近端口定义。"""
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    near_anchor = reg.ingest_frontier(mkf((1.0, 0.05), info=0.5))
    farther_anchor = reg.ingest_frontier(mkf((3.0, 0.05), info=0.5))
    reg.reattach_all(g)
    near_anchor.terminal_cost = 5.0
    farther_anchor.terminal_cost = 0.0
    sel = BellmanSelector(BellmanConfig(select_mode="nearest"))
    res = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), None)
    assert res.port is farther_anchor, "应按skeleton_dist+terminal_cost选择"
    print("OK8b nearest计入锚点到安全点的terminal_cost")


def test_goc_is_exact_goal_only_euclidean_argmin():
    """GOC只按真实端口坐标到任务目标的欧氏距离，且目标变化后立即取新argmin。"""
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    robot_near = reg.ingest_frontier(mkf((1.0, 0.05), info=1.0))
    goal_near = reg.ingest_frontier(mkf((4.0, 0.05), info=0.0))
    reg.reattach_all(g)
    sel = BellmanSelector(BellmanConfig(
        select_mode="goc", w_goal=0.0, w_goaldir=0.0,
        w_goal_progress=0.0, w_info=1000.0, w_depth=1000.0,
        w_risk=1000.0, w_conf=1000.0, w_geo=1000.0,
        hysteresis=999.0, switch_ticks=999))
    candidates = reg.candidates(g, 0)

    first = sel.select(candidates, g, 0, (0.0, 0.0), (4.1, 0.05))
    assert first.port is goal_near
    assert first.reason == "goal-only-euclidean-argmin"
    distances = {b.uid: b.goal_distance for b in first.breakdowns}
    assert distances[goal_near.canonical_uid] < distances[robot_near.canonical_uid]

    second = sel.select(candidates, g, 0, (0.0, 0.0), (0.9, 0.05))
    assert second.port is robot_near and second.switched
    print("OK8c GOC严格执行端口到目标欧氏距离argmin,不受奖励/迟滞影响")


def test_goc_plus_scores_forward_probe_instead_of_port_center():
    """GOC+ uses the actual outward probe side, not only the boundary center."""
    g = _line_graph(5)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    center_near_wrong_way = reg.ingest_frontier(
        mkf((1.0, 0.05), outward=(-1.0, 0.0)))
    center_far_right_way = reg.ingest_frontier(
        mkf((3.0, 0.05), outward=(-1.0, 0.0)))
    reg.reattach_all(g)
    sel = BellmanSelector(BellmanConfig(
        select_mode="goc_plus", goc_plus_probe_distance_m=1.0,
        goc_plus_max_topology_detour_m=100.0,
        goc_plus_goal_tie_margin_m=0.5))
    res = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), (1.9, 0.05))
    assert res.port is center_far_right_way
    bd = {b.uid: b for b in res.breakdowns}
    assert (bd[center_near_wrong_way.canonical_uid].goal_distance
            < bd[center_far_right_way.canonical_uid].goal_distance)
    assert (bd[center_near_wrong_way.canonical_uid].goal_probe_distance
            > bd[center_far_right_way.canonical_uid].goal_probe_distance)
    print("OK8d GOC+按outward前探点而非端口中心判断目标方向")


def test_goc_plus_topology_only_breaks_goal_near_tie():
    """A long topological detour loses only when probe goal distances are tied."""
    g = _line_graph(20)
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    topo_near = reg.ingest_frontier(mkf((2.0, 0.05), outward=(1.0, 0.0)))
    topo_far = reg.ingest_frontier(mkf((18.0, 0.05), outward=(-1.0, 0.0)))
    reg.reattach_all(g)
    sel = BellmanSelector(BellmanConfig(
        select_mode="goc_plus", goc_plus_probe_distance_m=1.0,
        goc_plus_max_topology_detour_m=5.0,
        goc_plus_goal_tie_margin_m=0.5))
    candidates = reg.candidates(g, 0)

    tied = sel.select(candidates, g, 0, (0.0, 0.0), (10.1, 0.05))
    assert tied.port is topo_near
    assert tied.reason == "goc-plus-topology-near-tie"

    # The same remote port remains selectable once its goal advantage exceeds
    # the near-tie margin, despite being outside the topology detour band.
    clear = sel.select(candidates, g, 0, (0.0, 0.0), (12.0, 0.05))
    assert clear.port is topo_far
    assert clear.reason == "goc-plus-goal-advantage-override"
    print("OK8e GOC+拓扑界只解近似平局,远端口目标优势明显时不被过滤")


def _evidence(port, direction, progress, info=0.7, depth=0.8, risk=0.1, blocked=0.0):
    return SimpleNamespace(
        goal_alignment=direction, goal_progress=progress,
        unknown_ratio=info, unknown_depth=depth,
        blockage_ratio=blocked, dead_end_risk=risk)


def test_adaptive_weight_formula_and_fixed_fallback():
    cfg = BellmanConfig(
        adaptive_enable=True, adaptive_beta=0.25,
        adaptive_path_scale_m=10.0,
        w_goal_min=1.0, w_goal_max=5.0,
        w_info_min=0.5, w_info_max=2.5)
    sel = BellmanSelector(cfg)
    sel.set_progress(coverage_ratio=0.4, path_length_m=10.0)
    a = sel.adaptive_weights()
    ell = 1.0 - math.exp(-1.0)
    eta = 0.25 * 0.4 + 0.75 * ell
    assert abs(a.coverage - 0.4) < 1e-12
    assert abs(a.path_progress - ell) < 1e-12
    assert abs(a.eta - eta) < 1e-12
    assert abs(a.w_goal - (1.0 + 4.0 * eta)) < 1e-12
    assert abs(a.w_info - (2.5 - 2.0 * eta)) < 1e-12

    fixed = BellmanSelector(BellmanConfig(
        adaptive_enable=False, w_goal=7.0, w_info=3.0,
        w_goal_min=0.0, w_goal_max=99.0,
        w_info_min=0.0, w_info_max=99.0))
    fixed.set_progress(1.0, 1000.0)
    af = fixed.adaptive_weights()
    assert not af.enabled and af.w_goal == 7.0 and af.w_info == 3.0
    print("OK8c 自适应公式精确实现；关闭时严格退化为固定权重")


def test_adaptive_selection_moves_from_information_to_goal():
    g = _line_graph(6)
    reg = PortRegistry("tb06", assoc_radius_m=0.2)
    goal_port = reg.ingest_frontier(
        mkf((1.0, 0.05), outward=(0.0, 1.0), info=0.0))
    info_port = reg.ingest_frontier(
        mkf((4.0, 0.05), outward=(0.0, -1.0), info=1.0))
    reg.reattach_all(g)
    evidence = {
        goal_port.canonical_uid: _evidence(
            goal_port, 0.0, 0.0, info=0.0, depth=0.0, risk=0.0),
        info_port.canonical_uid: _evidence(
            info_port, 0.0, 0.0, info=1.0, depth=0.0, risk=0.0),
    }
    sel = BellmanSelector(BellmanConfig(
        select_mode="greedy", adaptive_enable=True, adaptive_beta=1.0,
        w_goal_min=1.0, w_goal_max=8.0,
        w_info_min=0.5, w_info_max=4.0,
        goal_scale_m=1.0, w_goaldir=0.0, w_goal_progress=0.0,
        w_depth=0.0, w_risk=0.0, w_conf=0.0, w_geo=0.0))
    candidates = reg.candidates(g, 0)

    sel.set_progress(0.0, 0.0)
    early = sel.select(
        candidates, g, 0, (0.0, 0.0), (1.0, 0.05),
        evidence_by_uid=evidence)
    assert early.port is info_port
    assert early.adaptive.w_info > early.adaptive.w_goal

    sel.reset()
    sel.set_progress(1.0, 0.0)
    late = sel.select(
        candidates, g, 0, (0.0, 0.0), (1.0, 0.05),
        evidence_by_uid=evidence)
    assert late.port is goal_port
    assert late.adaptive.w_goal > late.adaptive.w_info
    print("OK8d 自适应选点:早期信息端口优先，后期目标端口优先")


def test_outward_goal_direction_and_progress_are_signed():
    g = _line_graph(4)
    reg = PortRegistry("tb06", assoc_radius_m=0.2)
    toward = reg.ingest_frontier(mkf((2.0, 0.08), outward=(1.0, 0.0), info=0.5))
    away = reg.ingest_frontier(mkf((2.0, -0.08), outward=(-1.0, 0.0), info=0.5))
    reg.reattach_all(g)
    ev = {
        toward.canonical_uid: _evidence(toward, 1.0, 1.0),
        away.canonical_uid: _evidence(away, -1.0, -1.0),
    }
    sel = BellmanSelector(BellmanConfig(
        select_mode="bellman", w_goal=0.0, w_goaldir=1.0,
        w_goal_progress=1.0, w_info=0.0, w_depth=0.0,
        w_risk=0.0, w_conf=0.0))
    res = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), (10.0, 0.0),
                     evidence_by_uid=ev)
    assert res.port is toward
    b = {x.uid: x for x in res.breakdowns}
    assert b[toward.canonical_uid].goal_dir > 0.9
    assert b[away.canonical_uid].goal_dir < -0.9
    assert b[toward.canonical_uid].bellman > b[away.canonical_uid].bellman
    print("OK9 outward背离目标和负推进会扣分,相关出口优先")


def test_predicted_dead_end_loses_to_deep_frontier():
    g = _line_graph(4)
    reg = PortRegistry("tb06", assoc_radius_m=0.2)
    deep = reg.ingest_frontier(mkf((2.0, 0.08), outward=(0.0, 1.0), info=0.5))
    dead = reg.ingest_frontier(mkf((2.0, -0.08), outward=(0.0, -1.0), info=0.5))
    reg.reattach_all(g)
    ev = {
        deep.canonical_uid: _evidence(deep, 0.0, 0.0, info=0.8, depth=1.0, risk=0.05),
        dead.canonical_uid: _evidence(dead, 0.0, 0.0, info=0.2, depth=0.15,
                                                    risk=0.9, blocked=1.0),
    }
    sel = BellmanSelector(BellmanConfig(
        select_mode="bellman", w_goal=0.0, w_goaldir=0.0,
        w_goal_progress=0.0, w_info=1.5, w_depth=1.0,
        w_risk=4.0, w_conf=0.0))
    res = sel.select(reg.candidates(g, 0), g, 0, (0.0, 0.0), None,
                     evidence_by_uid=ev)
    assert res.port is deep
    print("OK10 深未知端口优先于浅未知横墙封闭端口")


# ---------------- 可达证书 ----------------
def test_cert_admit_and_reject():
    g = _line_graph(6)
    cert = GoalReachabilityCertifier(attach_radius_m=0.6, goal_attach_min_radius_m=0.6,
                                     goal_attach_margin_m=0.25, disk_overlap_margin_m=0.20)
    # 机器人挂节点0,目标在节点5 附近 -> 落在自由盘(0.05<=max(0.5+0.25,0.6))、连通、逐跳盘重叠 -> admit
    c1 = cert.check(g, 0, (5.0, 0.05))
    assert c1.admit_normal and c1.goal_attached and c1.robot_goal_connected and c1.route_traversable
    # 目标离所有节点很远(超出自由盘)-> 不可挂接
    c2 = cert.check(g, 0, (5.0, 9.0))
    assert (not c2.admit_normal) and (not c2.goal_attached)
    print("OK9 可达证书(route-admit):clearance-disk 挂接 + 连通 + 逐跳盘重叠;超盘目标被拒")


def test_cert_disconnected():
    # 两段不连通:0-1-2 与 8-9
    nodes = [(0.0, 0.0, 0.5), (1.0, 0.0, 0.5), (2.0, 0.0, 0.5), (8.0, 0.0, 0.5), (9.0, 0.0, 0.5)]
    edges = [((0.0, 0.0), (1.0, 0.0)), ((1.0, 0.0), (2.0, 0.0)), ((8.0, 0.0), (9.0, 0.0))]
    g = GraphModel(attach_max_r=0.6).build(nodes, edges)
    cert = GoalReachabilityCertifier(attach_radius_m=0.6)
    c = cert.check(g, 0, (9.0, 0.05))
    assert c.goal_attached and (not c.robot_goal_connected) and (not c.admit_normal)
    print("OK10 可达证书:目标挂上但与机器人不连通 -> 拒进 NORMAL")


def test_graph_wall_prune_ignores_short_slam_artifacts():
    """共享骨架拓扑容忍短噪点，但连续真墙仍须切断；严格默认语义保持不变。"""
    grid = np.zeros((5, 12), np.int16)
    mv = MapView(grid, resolution=0.025, origin=(0.0, 0.0), occ_threshold=65)
    a, b = (0.0125, 0.0625), (0.2625, 0.0625)
    nodes = [(a[0], a[1], 0.3), (b[0], b[1], 0.3)]
    edges = [(a, b)]

    # 两个连续伪占用格仅 0.05m：严格检查能看到，但 0.075m 拓扑门不应断边。
    grid[2, 4:6] = 100
    assert mv.line_crosses_known_obstacle(a, b)
    tolerant = GraphModel().build(
        nodes, edges, own_map=mv, wall_prune_min_run_m=0.075)
    assert tolerant.connected(0, 1), "1~2格 SLAM 残影不应切断真实骨架"

    # 连续三个占用格达到 0.075m：判作真实墙并切断。
    grid[2, 6] = 100
    blocked = GraphModel().build(
        nodes, edges, own_map=mv, wall_prune_min_run_m=0.075)
    assert not blocked.connected(0, 1), "连续占用达到阈值必须裁掉跨墙边"
    print("OK11 骨架裁边:容忍1~2格SLAM残影,连续真墙仍切断")


def test_normal_route_never_fakes_disconnected_straight_line():
    nodes = [(0.0, 0.0, 0.5), (2.0, 0.0, 0.5)]
    graph = GraphModel().build(nodes, [])
    route = RouteBuilder().normal_route(graph, 0, 1, (2.0, 0.0))
    assert route.pts == [], "骨架不连通时不得伪造挂接点到目标直线"
    print("OK12 NORMAL空路径:不伪造直线骨架路线")


def test_normal_route_commitment_survives_graph_disconnect():
    committed = NormalRouteCommitment()
    valid = Route([(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)], "normal")
    empty_after_disconnect = Route([], "normal")
    assert committed.acquire(valid) is valid
    assert committed.acquire(empty_after_disconnect) is valid
    assert committed.current().pts == valid.pts, "断连空路径不得覆盖正在执行的NORMAL骨架路线"

    # 执行失效与融合拓扑恢复可能分属不同 decision tick。
    # 重规划请求必须跨帧保留，否则旧承诺会永久卡住。
    committed.mark_failed()
    assert committed.needs_replan()
    assert committed.acquire(empty_after_disconnect) is valid
    assert committed.needs_replan(), "拓扑仍断连时不得丢失跨帧重规划请求"

    replacement = Route([(1.0, 0.0), (1.0, 1.0), (2.0, 0.0)], "normal")
    assert not committed.replace(empty_after_disconnect)
    assert committed.current() is valid
    assert committed.needs_replan()
    assert committed.replace(replacement)
    assert committed.current() is replacement, "仅完整合法重规划可替换承诺路线"
    assert not committed.needs_replan(), "合法新路线替换后应消费重规划请求"

    committed.clear()
    assert committed.current() is None
    print("OK13 NORMAL路线承诺:融合图断连续行,空路径不覆盖,合法重规划才替换")


def test_team_seen_goal_uses_nearest_connected_topology_node():
    nodes = [(0.0, 0.0, 0.4), (1.0, 0.0, 0.4), (2.0, 0.0, 0.4)]
    edges = [((0.0, 0.0), (1.0, 0.0)), ((1.0, 0.0), (2.0, 0.0))]
    graph = GraphModel().build(nodes, edges)
    goal = (2.0, 1.2)  # 已被队友扫描，但离中轴骨架1.2m，旧0.8m挂接证书会拒绝
    cert = GoalReachabilityCertifier().check(graph, 0, goal)
    assert not cert.goal_attached
    route = RouteBuilder().normal_topology_route(graph, 0, goal)
    assert route.pts[:3] == [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0)]
    assert route.pts[-1] == goal and route.goal_node == 2
    print("OK14 队友已扫描的离轴目标:不受固定挂接盘限制,沿最近连通拓扑分支引导")


def main():
    test_closer_higher_value()
    test_info_up_value_up()
    test_goal_changes_value()
    test_hysteresis_no_oscillation()
    test_consistent_better_switches_after_required_ticks()
    test_committed_failure_reselect()
    test_empty_candidates_failure_no_fallback()
    test_bellman_only_branch_dp()
    test_nearest_ignores_complete_port_reward()
    test_nearest_includes_terminal_cost()
    test_goc_is_exact_goal_only_euclidean_argmin()
    test_goc_plus_scores_forward_probe_instead_of_port_center()
    test_goc_plus_topology_only_breaks_goal_near_tie()
    test_adaptive_weight_formula_and_fixed_fallback()
    test_adaptive_selection_moves_from_information_to_goal()
    test_outward_goal_direction_and_progress_are_signed()
    test_predicted_dead_end_loses_to_deep_frontier()
    test_cert_admit_and_reject()
    test_cert_disconnected()
    test_graph_wall_prune_ignores_short_slam_artifacts()
    test_normal_route_never_fakes_disconnected_straight_line()
    test_normal_route_commitment_survives_graph_disconnect()
    test_team_seen_goal_uses_nearest_connected_topology_node()
    print("\nALL PASS (test_bellman)")


if __name__ == "__main__":
    main()
