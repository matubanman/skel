"""EXPAND 候选语义门与前向价值证据单测。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.expand_candidate_gate import ExpandCandidateGate, ExpandCandidateGateConfig
from coop_nav2.map_utils import MapView


class Port(object):
    def __init__(self, uid, position, outward=(1.0, 0.0), safe=None):
        self.canonical_uid = uid
        self.position = position
        self.safe_position = safe if safe is not None else position
        self.outward_dir = outward


def gate(**kw):
    cfg = dict(min_unknown_ratio=0.20, unknown_forward_min_m=0.05,
               unknown_depth_m=1.20, unknown_half_width_m=0.60,
               dead_end_center_half_width_m=0.30, dead_end_slice_m=0.20,
               dead_end_w_shallow=0.50, dead_end_w_low_info=0.30,
               dead_end_w_blocked=0.20,
               min_goal_progress_m=0.50, goal_probe_distance_m=1.0,
               goal_port_radius_m=2.0)
    cfg.update(kw)
    return ExpandCandidateGate(ExpandCandidateGateConfig(**cfg))


def known_map():
    return MapView(np.zeros((80, 80), np.int16), 0.1, origin=(-4.0, -4.0))


def test_unknown_direction_is_eligible():
    grid = np.zeros((80, 80), np.int16)
    grid[:, 41:] = -1                    # x>0.1 为未知
    mv = MapView(grid, 0.1, origin=(-4.0, -4.0))
    p = Port("p-info", (0.05, 0.05), outward=(1.0, 0.0), safe=(-0.25, 0.05))
    allowed, evs = gate().evaluate([p], mv, robot_xy=(-2.0, 0.0), goal_xy=(-3.0, 0.0))
    assert p.canonical_uid in allowed and evs[0].leads_unknown
    assert not evs[0].toward_goal, "即使背离目标，只要确有未知信息也允许"
    print("OK1 前方未知信息充分 -> 可进入 EXPAND 候选")


def test_internal_point_rejected_even_toward_goal():
    p = Port("p-goal", (3.0, 0.0), outward=(1.0, 0.0))
    allowed, evs = gate().evaluate([p], known_map(), robot_xy=(0.0, 0.0), goal_xy=(10.0, 0.0))
    assert not allowed and evs[0].toward_goal and evs[0].inside_local_map
    assert evs[0].reason == "inside-local-map"
    print("OK2 地图内部点即使朝目标推进也不能进入候选")


def test_neither_unknown_nor_near_goal_rejected():
    p = Port("p-useless", (0.2, 0.0), outward=(-1.0, 0.0))
    allowed, evs = gate().evaluate([p], known_map(), robot_xy=(0.0, 0.0), goal_xy=(10.0, 0.0))
    assert not allowed and not evs[0].eligible
    assert evs[0].reason == "inside-local-map"
    print("OK3 无未知价值且不靠近目标的点被剔除")


def test_team_skeleton_coverage_is_soft_only():
    grid = np.zeros((80, 80), np.int16)
    grid[:, 41:] = -1
    mv = MapView(grid, 0.1, origin=(-4.0, -4.0))
    p = Port("p-covered", (0.05, 0.05), outward=(1.0, 0.0))
    allowed, evs = gate().evaluate(
        [p], mv, robot_xy=(-2.0, 0.0), goal_xy=(10.0, 0.0),
        team_explored_uids={p.canonical_uid})
    assert allowed == {"p-covered"} and evs[0].team_explored and evs[0].eligible
    assert evs[0].reason.endswith("team-covered-soft")
    print("OK4 队友骨架覆盖 -> 仅软证据，不删除全局OPEN")


def test_near_goal_is_eligible_even_when_outward_points_away():
    # 端口在本车地图范围外，不能由本车判内部；全队 OPEN 资格由注册表保证。
    p = Port("p-near", (9.0, 0.0), outward=(-1.0, 0.0))
    allowed, evs = gate().evaluate(
        [p], known_map(), robot_xy=(8.0, 0.0), goal_xy=(10.0, 0.0))
    assert allowed == {"p-near"}
    assert evs[0].near_goal and not evs[0].toward_goal
    assert evs[0].goal_alignment < -0.9
    assert evs[0].reason == "near-goal"
    print("OK5 端口本身贴近目标 -> 即使 outward 暂时背离也进入候选")


def test_near_goal_hard_prioritizes_over_far_information_port():
    grid = np.zeros((80, 80), np.int16)
    grid[:, 41:] = -1
    mv = MapView(grid, 0.1, origin=(-4.0, -4.0))
    far_info = Port("p-far-info", (0.05, 0.05), outward=(1.0, 0.0))
    near_goal = Port("p-near-goal", (9.0, 0.0), outward=(-1.0, 0.0))
    allowed, evs = gate().evaluate(
        [far_info, near_goal], mv, robot_xy=(-2.0, 0.0), goal_xy=(10.0, 0.0))
    assert allowed == {"p-far-info", "p-near-goal"}, "完整候选集合必须保留所有OPEN"
    by_uid = {ev.uid: ev for ev in evs}
    assert by_uid["p-near-goal"].eligible
    assert by_uid["p-far-info"].eligible
    assert gate().priority_uids(evs) == {"p-near-goal"}
    print("OK6 近目标端口形成优先子集，但普通OPEN仍在完整候选集合")


def test_team_covered_near_goal_remains_priority_open():
    grid = np.zeros((80, 80), np.int16)
    grid[:, 41:] = -1
    mv = MapView(grid, 0.1, origin=(-4.0, -4.0))
    far_info = Port("p-far-info", (0.05, 0.05), outward=(1.0, 0.0))
    covered_near = Port("p-covered-near", (9.0, 0.0), outward=(-1.0, 0.0))
    allowed, evs = gate().evaluate(
        [far_info, covered_near], mv, robot_xy=(-2.0, 0.0), goal_xy=(10.0, 0.0),
        team_explored_uids={"p-covered-near"})
    assert allowed == {"p-far-info", "p-covered-near"}
    assert gate().priority_uids(evs) == {"p-covered-near"}
    print("OK7 队友骨架不能否决持续OPEN的近目标前沿")


def test_goal_port_priority_can_be_disabled_for_nearest_ablation():
    """完整价值消融时，近目标不能单独获得候选资格或形成优先子集。"""
    p = Port("p-near", (9.0, 0.0), outward=(-1.0, 0.0))
    disabled = gate(goal_port_priority_enable=False)
    allowed, evs = disabled.evaluate(
        [p], known_map(), robot_xy=(8.0, 0.0), goal_xy=(10.0, 0.0))
    assert not allowed
    assert not evs[0].near_goal and not evs[0].eligible
    assert disabled.priority_uids(evs) == set()

    # launch/rosparam 即使传字符串 false，也必须正确关闭。
    disabled_string = gate(goal_port_priority_enable="false")
    allowed2, evs2 = disabled_string.evaluate(
        [p], known_map(), robot_xy=(8.0, 0.0), goal_xy=(10.0, 0.0))
    assert not allowed2 and not evs2[0].near_goal
    print("OK7a nearest消融关闭近目标特殊准入和硬优先")


def test_deep_unknown_has_lower_dead_end_risk_than_shallow_blocked_pocket():
    # deep: +x 全部未知；shallow:仅端口后0.25m未知，再由横墙封住。
    deep = np.zeros((80, 80), np.int16)
    deep[:, 41:] = -1
    shallow = np.zeros((80, 80), np.int16)
    shallow[:, 41:44] = -1
    shallow[:, 44:46] = 100
    p = Port("p", (0.05, 0.05), outward=(1.0, 0.0), safe=(-0.25, 0.05))
    _a, de = gate().evaluate(
        [p], MapView(deep, 0.1, origin=(-4.0, -4.0)), (-2.0, 0.0), (10.0, 0.0))
    _b, se = gate().evaluate(
        [p], MapView(shallow, 0.1, origin=(-4.0, -4.0)), (-2.0, 0.0), (10.0, 0.0))
    assert de[0].unknown_depth > se[0].unknown_depth
    assert de[0].dead_end_risk < se[0].dead_end_risk
    assert se[0].blockage_ratio > 0.5
    print("OK8 浅未知且被横墙封住的端口获得更高死胡同风险")


def test_goal_progress_measures_whole_candidate_advance():
    p = Port("p", (1.0, 0.0), outward=(1.0, 0.0), safe=(0.7, 0.0))
    _a, ea = gate().evaluate([p], known_map(), (-3.0, 0.0), (10.0, 0.0))
    _b, eb = gate().evaluate([p], known_map(), (3.0, 2.0), (10.0, 0.0))
    assert ea[0].goal_progress > eb[0].goal_progress
    assert ea[0].goal_progress > 3.0
    print("OK9 目标推进量化当前位置真正去到probe后的全局净接近量")


def test_out_of_grid_port_uses_remote_idb_only_as_fallback():
    mv = known_map()
    remote = Port("p-remote", (9.0, 9.0), outward=(1.0, 0.0))
    fallback = {"p-remote": (0.82, 0.71, 0.13)}
    allowed, evs = gate(goal_port_priority_enable=False).evaluate(
        [remote], mv, robot_xy=(0.0, 0.0), goal_xy=(12.0, 9.0),
        fallback_evidence_by_uid=fallback)
    ev = evs[0]
    assert allowed == {"p-remote"}
    assert ev.used_remote_evidence and ev.reason.endswith("+remote-idb")
    assert abs(ev.unknown_ratio - 0.82) < 1e-12
    assert abs(ev.unknown_depth - 0.71) < 1e-12
    assert abs(ev.blockage_ratio - 0.13) < 1e-12

    # When the local grid covers the window, its evidence wins.  A known
    # internal/free region must not be resurrected by a teammate tuple.
    local = Port("p-local", (0.0, 0.0), outward=(1.0, 0.0))
    allowed2, evs2 = gate(goal_port_priority_enable=False).evaluate(
        [local], mv, robot_xy=(-1.0, 0.0), goal_xy=(12.0, 0.0),
        fallback_evidence_by_uid={"p-local": (1.0, 1.0, 0.0)})
    assert not allowed2 and not evs2[0].used_remote_evidence

    # The array may cover a teammate port but contain UNKNOWN only.  With no
    # local first-hand observation this is still remote territory, so use the
    # source tuple instead of the generic local (1,1,0) estimate.
    unknown_grid = np.full((80, 80), -1, np.int16)
    unknown_mv = MapView(unknown_grid, 0.1, origin=(-4.0, -4.0))
    unknown_port = Port("p-unknown", (0.0, 0.0), outward=(1.0, 0.0))
    _allowed3, evs3 = gate(goal_port_priority_enable=False).evaluate(
        [unknown_port], unknown_mv, robot_xy=(-1.0, 0.0), goal_xy=(3.0, 0.0),
        fallback_evidence_by_uid={"p-unknown": (0.66, 0.55, 0.44)})
    assert evs3[0].used_remote_evidence
    assert abs(evs3[0].unknown_ratio - 0.66) < 1e-12

    # The direct observer is allowed to derive its own forward profile even
    # when that profile is intentionally dominated by unknown cells.
    _allowed4, evs4 = gate(goal_port_priority_enable=False).evaluate(
        [unknown_port], unknown_mv, robot_xy=(-1.0, 0.0), goal_xy=(3.0, 0.0),
        fallback_evidence_by_uid={"p-unknown": (0.66, 0.55, 0.44)},
        local_firsthand_uids={"p-unknown"})
    assert not evs4[0].used_remote_evidence
    assert evs4[0].unknown_ratio > 0.99
    print("OK10 界外/纯未知远端窗口回退队友I/D/B；本车已知或一手证据优先")


if __name__ == "__main__":
    test_unknown_direction_is_eligible()
    test_internal_point_rejected_even_toward_goal()
    test_neither_unknown_nor_near_goal_rejected()
    test_team_skeleton_coverage_is_soft_only()
    test_near_goal_is_eligible_even_when_outward_points_away()
    test_near_goal_hard_prioritizes_over_far_information_port()
    test_team_covered_near_goal_remains_priority_open()
    test_goal_port_priority_can_be_disabled_for_nearest_ablation()
    test_deep_unknown_has_lower_dead_end_risk_than_shallow_blocked_pocket()
    test_goal_progress_measures_whole_candidate_advance()
    test_out_of_grid_port_uses_remote_idb_only_as_fallback()
    print("test_expand_candidate_gate: ALL PASS")
