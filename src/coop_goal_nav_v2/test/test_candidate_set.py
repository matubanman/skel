"""阶段3 单测:EXPAND 候选集合(任务书§十七"候选集合")。

覆盖(基础候选 = OPEN ∧ ATTACHED ∧ 骨架与机器人连通；运行层可按明确探索证据排除):
  1) OPEN + 骨架连通 -> 进候选;
  2) 位于本车地图外但骨架连通的队友端口 -> 进候选;
  3) CLOSED / DEAD -> 不进候选;
  4) 队友正在探的端口仍在候选(注册表不因队友活动删候选);
  5) 本车地图不可达不能删已连通端口(注册表无 own-map 过滤);
  6) DETACHED 的 OPEN 端口不进候选但保留 OPEN(补订#15);
  7) 挂到不连通分量的端口 -> 不进候选;
  8) 跨 uid 同一物理端口合并成一个 canonical(补订#14)。
  9) 队友 OPEN Port 进入本车已知区且不再是真实前沿 -> 本车一手 CLOSED;
 10) 当前真实前沿由 refreshed UID 保护,不因代表格已知而误关;
 11) 未刷新但仍严格接触未知区的队友前沿不误关;
  12) UID 级显式故障/人工排除接口仍可用;
  13) 严格全队模式下,任一车 CLOSED 后不能被另一车较新 OPEN 复活。
不依赖 ROS / Gazebo。
"""
import math
import os
import sys
from collections import defaultdict, deque

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.port_registry import PortRegistry
from coop_nav2.port_descriptor import PortState, AttachmentState
from coop_nav2.frontier_detector import FrontierObservation
from coop_nav2.graph_model import GraphModel


class MockGraph(object):
    """阶段4 GraphModel 的最小 mock:节点+边+连通+最近节点(带挂接半径)。"""
    def __init__(self, nodes, edges, attach_max_r=1.0):
        self.nodes = dict(nodes)          # {nid:(x,y)}
        self.attach_max_r = attach_max_r
        self.adj = defaultdict(set)
        for a, b in edges:
            self.adj[a].add(b)
            self.adj[b].add(a)

    def node_exists(self, nid):
        return nid in self.nodes

    def node_xy(self, nid):
        return self.nodes[nid]

    def nearest_node(self, xy):
        best, bd = None, None
        for nid, (x, y) in self.nodes.items():
            d = math.hypot(xy[0] - x, xy[1] - y)
            if bd is None or d < bd:
                bd, best = d, nid
        if best is None or bd > self.attach_max_r:
            return None, float("inf")
        return best, bd

    def connected(self, a, b):
        if a not in self.nodes or b not in self.nodes:
            return False
        seen = {a}
        q = deque([a])
        while q:
            u = q.popleft()
            if u == b:
                return True
            for v in self.adj[u]:
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        return b in seen


def mkf(pos, outward, robot="tb06", stamp=1.0):
    return FrontierObservation(position=pos, safe_position=pos, outward_dir=outward,
                               size=6, info_gain=0.5, source_robot=robot, stamp=stamp)


def _base_graph():
    # 连通分量1(机器人的):1-2-3 链;分量2(孤立):9
    nodes = {1: (0.0, 0.0), 2: (1.0, 0.0), 3: (2.0, 0.0), 9: (10.0, 0.0)}
    edges = [(1, 2), (2, 3)]
    return MockGraph(nodes, edges), 1


def test_open_connected_in():
    g, rn = _base_graph()
    reg = PortRegistry("tb06")
    reg.ingest_frontier(mkf((2.0, 0.1), (0.0, 1.0), stamp=1.0))   # 挂 node3
    reg.reattach_all(g)
    c = reg.candidates(g, rn)
    assert len(c) == 1 and c[0].anchor_node_id == 3
    print("OK1 OPEN + 骨架连通 -> 进候选")


def test_teammate_out_of_map_in():
    g, rn = _base_graph()
    reg = PortRegistry("tb06")
    # 队友一手 Port.msg:本车地图里也许根本看不见,但骨架(全局)连通 -> 应进候选
    reg.ingest_port_msg("tb08", 7, "tb08", position=(1.0, 0.1), safe_position=(1.0, 0.1),
                        outward_dir=(0.0, 1.0), state=PortState.OPEN, observed_at=1.0)
    reg.reattach_all(g)
    c = reg.candidates(g, rn)
    assert len(c) == 1 and "tb08:7" in c[0].alias_uids
    print("OK2 界外但骨架连通的队友端口 -> 进候选")


def test_closed_dead_excluded():
    g, rn = _base_graph()
    reg = PortRegistry("tb06")
    p = reg.ingest_frontier(mkf((2.0, 0.1), (0.0, 1.0), stamp=1.0))
    q = reg.ingest_frontier(mkf((2.0, -0.1), (0.0, -1.0), stamp=1.0))  # 异向,另一个端口,挂 node3
    reg.mark_dead(p.canonical_uid, "tb06", stamp=5.0)
    reg.mark_closed(q.canonical_uid, "tb06", stamp=5.0)
    reg.reattach_all(g)
    c = reg.candidates(g, rn)
    assert len(c) == 0, "DEAD/CLOSED 不得进候选,实得 %d" % len(c)
    assert p.global_state == PortState.DEAD and q.global_state == PortState.CLOSED
    print("OK3 CLOSED / DEAD 不进候选")


def test_teammate_active_still_candidate():
    g, rn = _base_graph()
    reg = PortRegistry("tb06")
    p = reg.ingest_frontier(mkf((2.0, 0.1), (0.0, 1.0), stamp=1.0))
    # 队友也对同一口发一手 OPEN(模拟队友正在探)-> 注册表不因此删候选
    reg.ingest_port_msg(p.source_robot, p.local_port_id, "tb08", position=(2.0, 0.1),
                        safe_position=(2.0, 0.1), outward_dir=(0.0, 1.0),
                        state=PortState.OPEN, observed_at=2.0)
    reg.reattach_all(g)
    c = reg.candidates(g, rn)
    assert len(c) == 1, "队友正在探的端口应仍在候选(只在评分里避让)"
    print("OK4 队友正在探的端口仍在候选(注册表不因队友活动删候选)")


def test_no_own_map_filter():
    g, rn = _base_graph()
    reg = PortRegistry("tb06")
    # 从不给注册表任何 own-map 可达信息:OPEN+ATTACHED+连通即候选
    reg.ingest_frontier(mkf((2.0, 0.1), (0.0, 1.0), stamp=1.0))
    reg.reattach_all(g)
    assert len(reg.candidates(g, rn)) == 1, "注册表不得因 own-map 不可达删已连通端口"
    print("OK5 无 own-map 过滤:本车不可达不能删已连通端口")


def test_detached_open_not_candidate_but_open():
    g, rn = _base_graph()
    reg = PortRegistry("tb06")
    p = reg.ingest_frontier(mkf((50.0, 50.0), (0.0, 1.0), stamp=1.0))  # 离所有节点很远
    reg.reattach_all(g)
    assert p.attachment == AttachmentState.DETACHED and p.global_state == PortState.OPEN
    assert len(reg.candidates(g, rn)) == 0, "DETACHED 不进候选"
    print("OK6 DETACHED 的 OPEN 端口不进候选但保留 OPEN(补订#15)")


def test_disconnected_component_excluded():
    g, rn = _base_graph()
    reg = PortRegistry("tb06")
    reg.ingest_frontier(mkf((10.0, 0.05), (0.0, 1.0), stamp=1.0))  # 挂孤立 node9
    reg.reattach_all(g)
    assert len(reg.candidates(g, rn)) == 0, "挂在不连通分量的端口不进候选"
    print("OK7 挂到不连通分量的端口 -> 不进候选")


def test_cross_uid_merge():
    reg = PortRegistry("tb06")
    reg.ingest_port_msg("A", 5, "A", position=(2.0, 0.0), safe_position=(2.0, 0.0),
                        outward_dir=(1.0, 0.0), state=PortState.OPEN, observed_at=1.0)
    reg.ingest_port_msg("B", 3, "B", position=(2.05, 0.02), safe_position=(2.05, 0.02),
                        outward_dir=(1.0, 0.0), state=PortState.OPEN, observed_at=1.0)
    assert len(reg) == 1, "同一物理端口跨 uid 应合并为 1,实得 %d" % len(reg)
    p = reg.all_ports()[0]
    assert p.canonical_uid == "A:5", "canonical 应取字典序最小 alias,实为 %s" % p.canonical_uid
    assert p.alias_uids == {"A:5", "B:3"}
    assert set(p.observations.keys()) == {"A", "B"}, "两车一手观测都应保留"
    print("OK8 跨 uid 同一物理端口合并成一个 canonical(min_lex),观测都保留")


class _KnownMap(object):
    def is_known(self, _xy):
        return True

    def is_frontier(self, _xy):
        return False


class _KnownFrontierMap(_KnownMap):
    def is_frontier(self, _xy):
        return True


def test_teammate_known_nonfrontier_closed():
    reg = PortRegistry("tb06")
    p = reg.ingest_port_msg("tb08", 7, "tb08", position=(1.0, 0.1), safe_position=(0.8, 0.1),
                            outward_dir=(1.0, 0.0), state=PortState.OPEN, observed_at=1.0)
    closed = reg.close_known_nonfrontiers(set(), _KnownMap(), "tb06", stamp=2.0)
    assert closed == [p.canonical_uid]
    assert p.global_state == PortState.CLOSED and p.observations["tb06"].state == PortState.CLOSED
    print("OK9 队友 OPEN Port 进入本车已知区且已非前沿 -> 本车一手 CLOSED")


def test_refreshed_frontier_not_closed():
    reg = PortRegistry("tb06")
    p = reg.ingest_frontier(mkf((1.0, 0.1), (1.0, 0.0), stamp=1.0))
    closed = reg.close_known_nonfrontiers({p.canonical_uid}, _KnownMap(), "tb06", stamp=2.0)
    assert not closed and p.global_state == PortState.OPEN
    print("OK10 当前真实前沿受 refreshed UID 保护,已知代表格不被误关")


def test_unrefreshed_team_frontier_still_open():
    reg = PortRegistry("tb06")
    p = reg.ingest_port_msg("tb08", 7, "tb08", position=(1.0, 0.1), safe_position=(0.8, 0.1),
                            outward_dir=(1.0, 0.0), state=PortState.OPEN, observed_at=1.0)
    closed = reg.close_known_nonfrontiers(set(), _KnownFrontierMap(), "tb06", stamp=2.0)
    assert not closed and p.global_state == PortState.OPEN
    print("OK11 队友端口仍严格接触未知区时保持 OPEN,不因代表格已知误关")


def test_explicit_explored_uid_excluded():
    g, rn = _base_graph()
    reg = PortRegistry("tb06")
    p = reg.ingest_frontier(mkf((2.0, 0.1), (0.0, 1.0), stamp=1.0))
    reg.reattach_all(g)
    assert len(reg.candidates(g, rn)) == 1
    assert len(reg.candidates(g, rn, excluded_uids={p.canonical_uid})) == 0
    assert p.global_state == PortState.OPEN, "局部探索排除不应伪造 CLOSED 状态"
    print("OK12 有明确探索证据的 UID 从候选排除,但不伪造一手状态")


def test_any_map_closed_cannot_be_reopened():
    """运行配置语义：任一地图确认内部后，该物理端口不再是全队前沿。"""
    g, rn = _base_graph()
    reg = PortRegistry("tb06", reopen_on_firsthand_open=False)
    p = reg.ingest_port_msg(
        "tb08", 7, "tb08", position=(2.0, 0.1), safe_position=(2.0, 0.1),
        outward_dir=(0.0, 1.0), state=PortState.OPEN, observed_at=1.0)
    reg.mark_closed(p.canonical_uid, "tb06", stamp=2.0)
    # tb08 地图滞后，仍在持续发布更新的 OPEN；不得覆盖 tb06 的内部证据。
    reg.ingest_port_msg(
        "tb08", 7, "tb08", position=(2.0, 0.1), safe_position=(2.0, 0.1),
        outward_dir=(0.0, 1.0), state=PortState.OPEN, observed_at=9.0)
    reg.reattach_all(g)
    assert p.global_state == PortState.CLOSED
    assert not reg.candidates(g, rn)
    print("OK13 任一车地图内部 CLOSED 为全队硬否决,较新 OPEN 不复活")


class _VisibilityMap(object):
    def __init__(self, visible):
        self.visible = set(visible)

    def line_known_free(self, _robot_xy, node_xy):
        return tuple(node_xy) in self.visible


def _fragmented_graph():
    # Node 0 is closest but isolated. Nodes 1-3 are the nearby corridor
    # component to which useful ports remain connected.
    return GraphModel(attach_max_r=1.5).build(
        [(0.10, 0.0), (0.40, 0.0), (0.80, 0.0), (1.20, 0.0)],
        [((0.40, 0.0), (0.80, 0.0)),
         ((0.80, 0.0), (1.20, 0.0))],
        wall_prune=False)


def test_robot_attachment_prefers_visible_corridor_over_nearest_fragment():
    g = _fragmented_graph()
    nid, dist = g.robot_attach_node(
        (0.0, 0.0), _VisibilityMap(g._xy.values()))
    assert nid == 1 and abs(dist - 0.40) < 1e-9, \
        "近处孤立碎片不得劫持 rnode，应挂主走廊分量"
    print("OK14 robot rnode 优先本车可见主走廊，不被最近孤岛劫持")


def test_robot_attachment_never_crosses_unknown_or_exceeds_radius():
    g = _fragmented_graph()
    # Main component is nearby but hidden by unknown/wall. Only the isolated
    # node is legal; component preference must never bypass own-map LOS.
    nid, dist = g.robot_attach_node(
        (0.0, 0.0), _VisibilityMap({(0.10, 0.0)}))
    assert nid == 0 and abs(dist - 0.10) < 1e-9
    nid, dist = g.robot_attach_node(
        (-2.0, 0.0), _VisibilityMap(g._xy.values()), max_r=0.50)
    assert nid is None and math.isinf(dist), \
        "无安全近邻时必须 hold，不得超半径伪造挂接"
    print("OK15 robot rnode 拒绝穿未知/墙与超半径挂接")


def main():
    test_open_connected_in()
    test_teammate_out_of_map_in()
    test_closed_dead_excluded()
    test_teammate_active_still_candidate()
    test_no_own_map_filter()
    test_detached_open_not_candidate_but_open()
    test_disconnected_component_excluded()
    test_cross_uid_merge()
    test_teammate_known_nonfrontier_closed()
    test_refreshed_frontier_not_closed()
    test_unrefreshed_team_frontier_still_open()
    test_explicit_explored_uid_excluded()
    test_any_map_closed_cannot_be_reopened()
    test_robot_attachment_prefers_visible_corridor_over_nearest_fragment()
    test_robot_attachment_never_crosses_unknown_or_exceeds_radius()
    print("\nALL PASS (test_candidate_set)")


if __name__ == "__main__":
    main()
