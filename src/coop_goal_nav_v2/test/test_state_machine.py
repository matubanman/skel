"""阶段6 单测:状态机守卫 + BOUNDARY 选前沿 + 协作融合(补订 C11/C12/C13/#13)。不依赖 ROS。"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.state_machine import StateMachine, State
from coop_nav2.boundary_selector import BoundaryFrontierSelector
from coop_nav2.frontier_detector import FrontierObservation
from coop_nav2.cooperation_manager import CooperationManager
from coop_nav2.port_registry import PortRegistry
from coop_nav2.port_descriptor import pack_port_evidence, unpack_port_evidence


def mkf(pos, info=0.5, size=6):
    return FrontierObservation(pos, pos, (1.0, 0.0), size, info, "tb06", 0.0)


def test_state_flow():
    sm = StateMachine()
    assert sm.state == State.WAIT_MISSION
    # 缺全队 mission -> 不动
    sm.advance(False, True, False, False, False)
    assert sm.state == State.WAIT_MISSION
    # 齐 -> BOUNDARY
    sm.advance(True, True, False, False, False)
    assert sm.state == State.BOUNDARY
    # BOUNDARY 无任务事件、未遇队友 -> 保持
    sm.advance(True, True, False, False, False)
    assert sm.state == State.BOUNDARY
    # 遇队友 -> EXPAND(普通退出不变,补订 C13)
    sm.advance(True, True, True, False, False)
    assert sm.state == State.EXPAND, "遇队友 -> EXPAND"
    # EXPAND + admit(目标已观测+合法路线)-> NORMAL
    sm.advance(True, True, True, True, False)
    assert sm.state == State.NORMAL
    # NORMAL admit 短暂掉线【不自动回 EXPAND】(§2.3 禁 auto-EXPAND;latch 由 decision_node 保 sticky)
    sm.advance(True, True, True, False, False)
    assert sm.state == State.NORMAL, "NORMAL 不得自动回 EXPAND"
    # 到达 -> REACHED
    sm.advance(True, True, True, True, True)
    assert sm.state == State.REACHED
    print("OK1 状态机:WAIT->BOUNDARY->EXPAND->NORMAL(不自动退)->REACHED")


def test_boundary_preempt_normal():
    """§8.3 行为②:BOUNDARY 中目标被观测+合法路线 -> 直接抢占进 NORMAL(未遇队友也可)。"""
    sm = StateMachine(State.BOUNDARY)
    sm.advance(True, True, False, True, False)          # admit=True, met=False
    assert sm.state == State.NORMAL, "BOUNDARY 目标可达 -> 抢占 NORMAL"
    print("OK5 行为②:BOUNDARY --目标观测+路线--> NORMAL 抢占")


def test_reached_from_any_state():
    """§8.5/§8.6 行为③:BOUNDARY / EXPAND / NORMAL 经过目标 -> 立即 REACHED(全局)。"""
    for st in (State.BOUNDARY, State.EXPAND, State.NORMAL):
        sm = StateMachine(st)
        sm.advance(True, True, False, False, True)      # reached=True
        assert sm.state == State.REACHED, "%s 经过目标应立即 REACHED" % State.NAMES[st]
    print("OK6 行为③:BOUNDARY/EXPAND/NORMAL 经过目标 -> REACHED(全局)")


def test_boundary_selector_avoids_teammate():
    sel = BoundaryFrontierSelector()
    fs = [mkf((2.0, 0.0), info=0.6), mkf((2.2, 0.0), info=0.6)]
    # 队友挤在 (2.2,0) 附近 -> 应避开它选另一个
    pick = sel.select(fs, robot_xy=(0.0, 0.0), teammates_xy=[(2.2, 0.0)])
    assert abs(pick.position[0] - 2.0) < 1e-6, "应避开队友占据的前沿"
    print("OK2 BOUNDARY 选前沿:避开队友占据处")


def test_coop_met_and_active():
    coop = CooperationManager("tb06", active_radius_m=1.0, intent_timeout_sec=100.0)
    coop.update_intent("tb08", pose=(0.5, 0.0), goal=(2.0, 0.0), state=State.EXPAND, stamp=1.0)

    class _Map:
        def line_known_free(self, a, b):
            return True
    assert coop.met_teammate((0.0, 0.0), _Map(), now=1.0, meet_radius_m=1.2), "0.5m 内队友应判遇到"
    assert not coop.met_teammate((5.0, 0.0), _Map(), now=1.0, meet_radius_m=1.2), "远处不算遇到"

    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    reg.ingest_frontier(mkf((2.0, 0.0)))  # 队友 EXPAND 目标就在此口
    au = coop.active_uids(reg, now=1.0)
    assert len(au) == 1, "队友在探的端口应被标记 active(仅评分避让,不删候选)"
    print("OK3 协作:局部遇队友判定 + 队友 active 端口标记")


def test_teammate_goal_observation_mask():
    coop = CooperationManager("tb06", intent_timeout_sec=3.0)
    # robots顺序假定tb06/tb08/tb10/tb12；bit0表示队友已扫描到tb06目标。
    coop.update_intent("tb08", pose=(1.0, 0.0), goal=(5.0, 0.0),
                       state=State.EXPAND, stamp=10.0, observed_goal_mask=0b0001)
    assert coop.teammate_observed_goal(0b0001, now=12.9) == "tb08"
    assert coop.teammate_observed_goal(0b0010, now=12.9) is None
    assert coop.teammate_observed_goal(0b0001, now=13.1) is None, "过期意图不能触发目标观测"
    print("OK8 队友目标观测位掩码:新鲜一手扫描立即共享,超时不误触发")


def test_coop_no_echo_firsthand_only():
    """补订#13:本车只播自身一手观测;队友回声(observer==本车)被丢弃。"""
    reg = PortRegistry("tb06", assoc_radius_m=0.3)
    reg.ingest_frontier(mkf((2.0, 0.0)))               # 本车一手
    coop = CooperationManager("tb06")
    msgs = coop.own_port_msgs(reg, now=1.0)
    assert len(msgs) == 1 and msgs[0]["observer_robot"] == "tb06"
    # 把本车自己的消息喂回接收端 -> 应被丢弃(防回声)
    n = coop.ingest_port_msgs(reg, msgs)
    assert n == 0, "observer==本车 的回声应被丢弃(补订#13)"
    print("OK4 协作:只播一手 + 丢弃自身回声(无二手转发)")


def test_compact_firsthand_idb_transport():
    """One uint32 preserves one observer's I/D/B without relaying it."""
    original = (0.81, 0.63, 0.17)
    restored = unpack_port_evidence(pack_port_evidence(*original))
    assert restored is not None
    assert max(abs(a - b) for a, b in zip(original, restored)) <= 0.5 / 255.0 + 1e-12

    src_reg = PortRegistry("tb06", assoc_radius_m=0.3)
    src_port = src_reg.ingest_frontier(mkf((2.0, 0.0)))
    src_port.set_observation_evidence("tb06", *original, stamp=2.0)
    src = CooperationManager("tb06", evidence_timeout_sec=30.0)
    msgs = src.own_port_msgs(src_reg, now=3.0)
    assert len(msgs) == 1 and msgs[0]["evidence_q"] != 0

    dst_reg = PortRegistry("tb08", assoc_radius_m=0.3)
    dst = CooperationManager("tb08", evidence_timeout_sec=30.0)
    msgs[0]["evidence_at"] = 3.0
    assert dst.ingest_port_msgs(dst_reg, msgs) == 1
    received = dst_reg.all_ports()[0].latest_observation_evidence(
        now=3.0, max_age_sec=30.0, exclude_observer="tb08")
    assert received is not None and received[4] == "tb06"
    assert max(abs(a - b) for a, b in zip(original, received[:3])) <= 0.5 / 255.0 + 1e-12

    # Expired source evidence is explicitly invalidated instead of being
    # refreshed forever by periodic PortArray publication.
    expired = src.own_port_msgs(src_reg, now=40.0)
    assert expired[0]["evidence_q"] == 0
    expired[0]["evidence_at"] = 40.0
    dst.ingest_port_msgs(dst_reg, expired)
    assert dst_reg.all_ports()[0].latest_observation_evidence(
        now=40.0, max_age_sec=30.0, exclude_observer="tb08") is None
    print("OK4a 量化一手I/D/B传输、来源绑定与超时失效")


def test_team_skeleton_must_cross_outward_to_cover():
    reg = PortRegistry("tb06")
    p = reg.ingest_frontier(FrontierObservation(
        (2.0, 0.0), (1.65, 0.0), (1.0, 0.0), 6, 0.5, "tb06", 1.0))
    coop = CooperationManager("tb06")
    # 已知侧/入口附近的队友骨架不能误判为已探索。
    near_or_behind = {"tb08": [(1.5, 0.0), (2.10, 0.05)]}
    assert p.canonical_uid not in coop.skeleton_explored_uids(
        reg, near_or_behind, forward_m=0.35, lateral_m=0.6, max_distance_m=1.2)
    # 沿 outward 穿过端口 0.5m 且横向仅 0.1m -> 已探索。
    crossed = {"tb08": [(2.50, 0.10)]}
    assert p.canonical_uid in coop.skeleton_explored_uids(
        reg, crossed, forward_m=0.35, lateral_m=0.6, max_distance_m=1.2)
    # 隔壁平行骨架横向过远不能误判。
    parallel = {"tb08": [(2.50, 0.80)]}
    assert p.canonical_uid not in coop.skeleton_explored_uids(
        reg, parallel, forward_m=0.35, lateral_m=0.6, max_distance_m=1.2)
    # 新 EXPAND 覆盖带允许弯曲通道横向偏移，但仍要求真正越过端口前方。
    curved = {"tb08": [(2.50, 0.90)]}
    assert p.canonical_uid in coop.skeleton_explored_uids(
        reg, curved, forward_m=0.25, lateral_m=1.0, max_distance_m=2.0)
    entrance_only = {"tb08": [(2.10, 0.05)]}
    assert p.canonical_uid not in coop.skeleton_explored_uids(
        reg, entrance_only, forward_m=0.25, lateral_m=1.0, max_distance_m=2.0)
    print("OK7 队友骨架仅沿 outward 真正穿过端口才判已探索")


def main():
    test_state_flow()
    test_boundary_preempt_normal()
    test_reached_from_any_state()
    test_boundary_selector_avoids_teammate()
    test_coop_met_and_active()
    test_teammate_goal_observation_mask()
    test_coop_no_echo_firsthand_only()
    test_compact_firsthand_idb_transport()
    test_team_skeleton_must_cross_outward_to_cover()
    print("\nALL PASS (test_state_machine)")


if __name__ == "__main__":
    main()
