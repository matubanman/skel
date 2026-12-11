"""阶段5 单测:统一路线执行器(任务书§十七"路线执行")。

覆盖:
  1) 地图有完整路径 -> 直接取接近 lookahead 的最远可达子目标;
  2) 路线进入未知区 -> 子目标停在最近已知安全边缘(drive-and-sense);
  3) 地图扩展 -> 子目标沿路线前进;
  4) 不在路线节点处反复后退(进度单调);
  5) 路线穿本车已知墙 -> 明确 route-fail 原因;
  6) 规划反复失败(反馈)-> lookahead 缩到底后 route-fail:planning。
三态复用同一个执行器,仅参考路线来源不同(此处用 normal 直线路线验证执行核)。不依赖 ROS。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.map_utils import MapView
from coop_nav2.route_builder import Route, RouteBuilder
from coop_nav2.subgoal_executor import (RouteConstrainedSubgoalExecutor,
                                        ExecutorConfig, Feedback,
                                        subgoal_dispatchable)

RES = 0.1


def corridor(known_x, wall_x=None):
    """水平自由走廊 rows1..4,已知延伸到 known_x,之外未知;可选 wall_x 处竖墙。"""
    H, W = 6, 90
    g = np.full((H, W), -1, np.int16)
    kc = int(round(known_x / RES)) + 1
    g[1:5, 0:kc] = 0
    if wall_x is not None:
        wc = int(round(wall_x / RES))
        g[1:5, wc] = 100
    return MapView(g, RES, origin=(0.0, 0.0), occ_threshold=65)


def _route():
    pts = [(0.15, 0.25)] + [(float(x), 0.25) for x in range(1, 7)]
    return Route(pts, "normal")


def _exec():
    return RouteConstrainedSubgoalExecutor(RouteBuilder(0.25), ExecutorConfig(lookahead_m=4.0))


def test_complete_path_farthest():
    mv = corridor(known_x=5.0)
    ex = _exec()
    ex.set_route(_route())
    sg = ex.step(mv, (0.15, 0.25), now=0.0)
    assert sg.valid and 3.5 < sg.xy[0] < 4.35, "应取接近 lookahead 的最远可达点,x=%.2f" % sg.xy[0]
    assert mv.is_free(sg.xy), "子目标须已知自由"
    print("OK1 完整路径 -> 取接近 lookahead 的最远可达子目标 (x=%.2f)" % sg.xy[0])


def test_stop_at_known_edge():
    mv = corridor(known_x=3.0)
    ex = _exec()
    ex.set_route(_route())
    sg = ex.step(mv, (0.15, 0.25), now=0.0)
    assert sg.valid and sg.xy[0] < 3.2, "路线进未知应停已知边缘,x=%.2f" % sg.xy[0]
    assert mv.is_known(sg.xy), "子目标须已知"
    assert not mv.is_known((sg.xy[0] + 0.5, 0.25)), "边缘之外应是未知"
    print("OK2 路线进未知 -> 停最近已知安全边缘 (x=%.2f, drive-and-sense)" % sg.xy[0])


def test_subgoal_advances_on_map_growth():
    ex = _exec()
    ex.set_route(_route())
    sb = ex.step(corridor(known_x=3.0), (0.15, 0.25), now=0.0)   # 已知到 3
    sc = ex.step(corridor(known_x=6.0), (0.15, 0.25), now=0.1)   # 地图扩展到 6
    assert sc.xy[0] > sb.xy[0] + 0.5, "地图扩展后子目标应前进 %.2f->%.2f" % (sb.xy[0], sc.xy[0])
    print("OK3 地图扩展 -> 子目标沿路线前进 (%.2f -> %.2f)" % (sb.xy[0], sc.xy[0]))


def test_progress_monotone():
    mv = corridor(known_x=6.0)
    ex = _exec()
    ex.set_route(_route())
    ex.step(mv, (3.0, 0.25), now=0.0)      # 前进到 x=3
    p_after_fwd = ex.progress
    ex.step(mv, (2.5, 0.25), now=0.1)      # 稍回退
    assert ex.progress >= p_after_fwd, "进度不得后退(%d->%d)" % (p_after_fwd, ex.progress)
    print("OK4 进度单调,不在节点处反复后退")


def test_route_fail_wall():
    mv = corridor(known_x=6.0, wall_x=2.5)
    ex = _exec()
    ex.set_route(_route())
    sg = ex.step(mv, (0.15, 0.25), now=0.0)
    assert sg.route_fail and "wall" in sg.reason, "路线穿已知墙应报 route-fail:wall"
    held = ex.step(mv, (0.15, 0.25), now=0.1)
    assert not held.route_fail and not held.valid
    assert not subgoal_dispatchable(held), \
        "持续墙阻塞应安全等待重规划，不得每拍失败或重发"
    print("OK5 路线穿本车已知墙 -> 明确 route-fail:wall")


def test_route_fail_planning():
    mv = corridor(known_x=6.0)
    ex = _exec()
    ex.set_route(_route())
    # 三次【独立 action 尝试】失败；同一 ABORTED 终态会被
    # decision 多拍观测，但只能在边沿上计数一次。
    last = ex.step(mv, (0.15, 0.25), now=0.0, feedback=Feedback.ABORTED)
    assert not last.route_fail
    ex.step(mv, (0.15, 0.25), now=0.1, feedback=Feedback.ACTIVE)
    ex.step(mv, (0.15, 0.25), now=0.2, feedback=Feedback.ABORTED)
    ex.step(mv, (0.15, 0.25), now=0.3, feedback=Feedback.ACTIVE)
    last = ex.step(mv, (0.15, 0.25), now=0.4, feedback=Feedback.ABORTED)
    assert last.route_fail and "planning" in last.reason, \
        "规划反复失败、lookahead 缩到底应报 route-fail:planning"
    assert not subgoal_dispatchable(last), \
        "route-fail 即使保留了可视化 xy/valid 也不得立即重发"
    print("OK6 规划反复失败 -> lookahead 缩到底 -> route-fail:planning")


def test_active_does_not_erase_abort_history_but_motion_does():
    mv = corridor(known_x=6.0)
    ex = _exec()
    ex.set_route(_route())
    ex.step(mv, (0.15, 0.25), now=0.0, feedback=Feedback.ABORTED)
    assert ex._plan_fail == 1 and abs(ex._lookahead - 2.0) < 1e-9
    ex.step(mv, (0.15, 0.25), now=0.1, feedback=Feedback.ACTIVE)
    ex.step(mv, (0.15, 0.25), now=0.2, feedback=Feedback.ACTIVE)
    assert ex._plan_fail == 1 and abs(ex._lookahead - 2.0) < 1e-9, \
        "ACTIVE 只表示接受 goal，不得恢复 lookahead"
    ex.step(mv, (0.75, 0.25), now=1.0, feedback=Feedback.ACTIVE)
    assert ex._plan_fail == 0 and abs(ex._lookahead - 4.0) < 1e-9, \
        "车体真实位移达阈值后才恢复 lookahead"
    print("OK7 ACTIVE不清失败历史，真实运动才恢复前视距离")


def test_normal_topology_corridor_subgoal_can_leave_skeleton_axis():
    mv = corridor(known_x=6.0)
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.25), ExecutorConfig(
            lookahead_m=4.0, normal_corridor_radius_m=0.60,
            subgoal_require_los=True))
    # 拓扑参考线位于当前已知走廊上缘之外；执行目标应吸附到邻近自由走廊，
    # 而不是因骨架采样点本身未知就停住。
    route = Route([(0.15, 0.25), (1.0, 0.65), (5.0, 0.65)], "normal")
    ex.set_route(route)
    sg = ex.step(mv, (0.15, 0.25), now=0.0)
    assert sg.valid and sg.xy[0] > 0.5
    assert sg.xy[1] < 0.60 and mv.is_free(sg.xy)
    assert all(abs(sg.xy[1] - p[1]) > 1e-6 for p in route.pts[1:]), \
        "NORMAL move_base点应允许离开骨架轴线"
    print("OK8 NORMAL拓扑走廊引导:子目标可落在骨架附近自由空间而非骨架点")


def test_bent_topology_route_does_not_check_wall_crossing_chord():
    grid = np.zeros((50, 50), np.int16)
    grid[0:26, 20] = 100  # x=2墙到y=2.6；拓扑路线从y=3绕过
    mv = MapView(grid, 0.1, origin=(0.0, 0.0))
    route = Route([(1.0, 1.0), (1.0, 3.0), (3.0, 3.0)], "normal")
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.20), ExecutorConfig(lookahead_m=4.5, subgoal_require_los=True))
    ex.set_route(route)
    sg = ex.step(mv, (1.0, 1.0), now=0.0)
    assert sg.valid and not sg.route_fail, \
        "折线合法但首尾直线穿墙时不得误报route-fail"
    print("OK9 NORMAL折线逐段验墙:迷宫拐弯不再因直线弦穿墙而半路停车")


def test_stall_is_edge_triggered_route_failure():
    mv = corridor(known_x=6.0)
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.25), ExecutorConfig(
            lookahead_m=4.0, stall_sec=12.0, stall_move_m=0.5))
    ex.set_route(_route())
    assert not ex.step(mv, (0.15, 0.25), now=0.0).route_fail
    stalled = ex.step(mv, (0.15, 0.25), now=12.0)
    assert stalled.route_fail and not stalled.valid and "stall" in stalled.reason, \
        "持续静止必须上报不可重发的 route-fail:stall"
    after = ex.step(mv, (0.15, 0.25), now=12.1)
    assert not after.route_fail and after.valid, \
        "stall 应是单次恢复边沿，不能每拍制造 cancel/send 风暴"
    print("OK10 停滞看门狗产生单次 route-fail 恢复边沿")


def test_recovery_grace_suppresses_route_stall():
    mv = corridor(known_x=6.0)
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.25), ExecutorConfig(
            lookahead_m=4.0, stall_sec=12.0, stall_move_m=0.5))
    ex.set_route(_route())
    ex.step(mv, (0.15, 0.25), now=0.0)
    during = ex.step(
        mv, (0.15, 0.25), now=20.0, stall_suppressed=True)
    assert not during.route_fail
    assert not ex.step(mv, (0.15, 0.25), now=21.0).route_fail
    assert not ex.step(mv, (0.15, 0.25), now=32.9).route_fail
    after = ex.step(mv, (0.15, 0.25), now=33.0)
    assert after.route_fail and "stall" in after.reason, \
        "recovery 宽限结束后应重新给足完整 stall_sec"
    print("OK11 recovery期间不触发route stall，结束后重建完整观察窗")


def test_same_commitment_geometry_update_preserves_execution_state():
    mv = corridor(known_x=6.0)
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.25), ExecutorConfig(
            lookahead_m=4.0, lookahead_min_m=1.0,
            stall_sec=5.0, stall_move_m=0.5))
    first = Route([(0.15, 0.25), (6.0, 0.25)], "expand", promise_uid="tb06:105")
    ex.set_route(first)
    ex.step(mv, (0.15, 0.25), now=0.0, feedback=Feedback.ABORTED)
    assert ex._plan_fail == 1 and abs(ex._lookahead - 2.0) < 1e-9

    # Simulate a rebuilt merged skeleton with a changed node count and small
    # coordinate drift while the committed port remains tb06:105.
    refreshed = Route(
        [(0.16, 0.26), (2.0, 0.27), (4.0, 0.24), (6.02, 0.26)],
        "expand", promise_uid="tb06:105")
    ref_t = ex._ref_t
    ex.update_route_geometry(refreshed, robot_xy=(0.15, 0.25))
    assert ex._plan_fail == 1 and abs(ex._lookahead - 2.0) < 1e-9, \
        "同一端口的路线刷新不得清空规划失败历史"
    assert ex._ref_t == ref_t, \
        "同一端口的路线刷新不得重启停滞计时"

    ex.step(mv, (0.15, 0.25), now=2.0, feedback=Feedback.ACTIVE)
    stalled = ex.step(mv, (0.15, 0.25), now=5.0, feedback=Feedback.ACTIVE)
    assert stalled.route_fail and "stall" in stalled.reason, \
        "骨架持续刷新时，静止车辆仍必须按原观察窗报告stall"
    print("OK12 同一端口骨架刷新保留失败历史与停滞窗口")


def test_no_reachable_subgoal_times_out_as_one_failure_edge():
    # 全未知地图上没有任何可派发点；不得穿越未知区伪造目标。
    mv = MapView(np.full((20, 20), -1, np.int16), RES, origin=(0.0, 0.0))
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.25), ExecutorConfig(
            stall_sec=12.0, stall_move_m=0.5, no_reachable_sec=12.0))
    ex.set_route(Route([(0.1, 0.1), (1.0, 0.1)], "normal"))
    first = ex.step(mv, (0.1, 0.1), now=0.0)
    before = ex.step(mv, (0.1, 0.1), now=11.9)
    failed = ex.step(mv, (0.1, 0.1), now=12.0)
    held = ex.step(mv, (0.1, 0.1), now=12.1)
    assert not first.valid and not first.route_fail
    assert not before.valid and not before.route_fail
    assert failed.route_fail and not failed.valid and "no-reachable" in failed.reason, \
        "best_xy=None 也必须在超时后生成路线失效边沿"
    assert not held.route_fail and not held.valid and not subgoal_dispatchable(held), \
        "失效只上报一次，后续安全等待地图/路线恢复"
    print("OK12 无可达安全子目标持续超时 -> 单次route-fail边沿")


def test_motion_resets_no_reachable_timeout():
    mv = MapView(np.full((30, 30), -1, np.int16), RES, origin=(0.0, 0.0))
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.25), ExecutorConfig(
            stall_sec=12.0, stall_move_m=0.5, no_reachable_sec=12.0))
    ex.set_route(Route([(0.1, 0.1), (1.5, 0.1)], "normal"))
    ex.step(mv, (0.1, 0.1), now=0.0)
    moved = ex.step(mv, (0.7, 0.1), now=11.0)
    too_early = ex.step(mv, (0.7, 0.1), now=12.0)
    assert not moved.route_fail and not too_early.route_fail, \
        "车体真实移动后应重建无可达点超时窗"
    failed = ex.step(mv, (0.7, 0.1), now=23.0)
    assert failed.route_fail and "no-reachable" in failed.reason
    print("OK13 真实位移会重置无可达子目标超时窗")


def _fine_open_map(obstacle_rc):
    grid = np.zeros((80, 80), np.int16)
    grid[obstacle_rc] = 100
    return MapView(grid, 0.025, origin=(0.0, 0.0), occ_threshold=65)


def test_clearance_gate_rejects_raw_free_endpoint_next_to_wall():
    # The endpoint is raw occupancy=0 but only one 2.5 cm cell from a wall;
    # this is exactly the mismatch seen when move_base applies inflation.
    mv = _fine_open_map((40, 40))
    robot = mv.cell_to_world(40, 20)
    endpoint = mv.cell_to_world(40, 39)
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.25), ExecutorConfig(
            min_clearance_m=0.20, subgoal_require_los=True))
    reach = mv.reachable_mask(robot)
    assert mv.is_free(endpoint) and mv.line_known_free(robot, endpoint)
    assert 0.0 < mv.clearance_at(endpoint) < 0.051
    assert not ex._admissible(mv, reach, robot, endpoint), \
        "raw-free but 2.5cm-from-wall endpoint must not reach move_base"
    endpoint_reach = mv.reachable_mask(endpoint)
    assert ex._nearest_reachable_toward(
        mv, endpoint_reach, endpoint, endpoint) is None, \
        "zero-length fallback is also a candidate and must obey clearance"
    print("OK14 净空门拒绝距墙2.5cm的raw-free子目标")


def test_clearance_gate_rejects_los_that_skims_wall():
    # Both endpoints have >=20 cm clearance, and the raw LOS never enters the
    # obstacle cell.  Its middle passes one cell below the wall and must still
    # be rejected as an inflated-costmap-infeasible segment.
    mv = _fine_open_map((41, 40))
    robot = mv.cell_to_world(40, 20)
    endpoint = mv.cell_to_world(40, 60)
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.25), ExecutorConfig(
            min_clearance_m=0.20, subgoal_require_los=True))
    reach = mv.reachable_mask(robot)
    assert mv.clearance_at(robot) >= 0.20
    assert mv.clearance_at(endpoint) >= 0.20
    assert mv.line_known_free(robot, endpoint)
    assert not mv.line_known_free_with_clearance(robot, endpoint, 0.20)
    assert not ex._admissible(mv, reach, robot, endpoint), \
        "safe endpoints cannot excuse a LOS segment that skims a wall"
    print("OK15 净空门检查整段LOS并拒绝中途贴墙")


def test_clearance_gate_accepts_segment_with_twenty_centimetre_clearance():
    mv = _fine_open_map((60, 40))
    robot = mv.cell_to_world(20, 20)
    endpoint = mv.cell_to_world(20, 60)
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.25), ExecutorConfig(
            min_clearance_m=0.20, subgoal_require_los=True))
    reach = mv.reachable_mask(robot)
    assert mv.clearance_at(endpoint) >= 0.20
    assert mv.line_known_free_with_clearance(robot, endpoint, 0.20)
    assert ex._admissible(mv, reach, robot, endpoint), \
        "known/free/reachable LOS with >=20cm clearance should remain valid"
    print("OK16 具有至少20cm净空的子目标和LOS保持可执行")


def test_normal_corridor_offsets_subgoal_away_from_wall():
    grid = np.zeros((100, 100), np.int16)
    grid[40, 10:80] = 100
    mv = MapView(grid, 0.025, origin=(0.0, 0.0), occ_threshold=65)
    robot = mv.cell_to_world(20, 20)
    # The skeleton axis is one cell below the wall.  NORMAL may leave that
    # axis inside its existing corridor, but the dispatched point and its LOS
    # must meet the 20 cm gate.
    route = Route(
        [robot, mv.cell_to_world(39, 20), mv.cell_to_world(39, 70)],
        "normal")
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            lookahead_m=2.0, normal_corridor_radius_m=0.60,
            min_clearance_m=0.20, subgoal_require_los=True))
    ex.set_route(route)
    sg = ex.step(mv, robot, now=0.0)
    assert sg.valid and sg.xy is not None
    assert mv.clearance_at(sg.xy) + 1e-6 >= 0.20
    assert mv.line_known_free_with_clearance(robot, sg.xy, 0.20)
    assert abs(sg.xy[1] - mv.cell_to_world(39, 20)[1]) > 0.10, \
        "corridor fallback should offset a wall-hugging skeleton reference"
    print("OK17 NORMAL走廊将贴墙骨架参考偏移到满足净空的可执行点")


def test_expand_corridor_offsets_subgoal_away_from_wall():
    grid = np.zeros((100, 100), np.int16)
    grid[40, 10:80] = 100
    mv = MapView(grid, 0.025, origin=(0.0, 0.0), occ_threshold=65)
    robot = mv.cell_to_world(20, 20)
    # EXPAND 与 NORMAL 复用同一拓扑走廊投影：端口/骨架路线保持不变，
    # 但贴墙的骨架参考点不能直接交给 move_base，应偏移到本车安全自由格。
    route = Route(
        [robot, mv.cell_to_world(39, 20), mv.cell_to_world(39, 70)],
        "expand", promise_uid="tb08:port")
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            lookahead_m=2.0, normal_corridor_radius_m=0.60,
            min_clearance_m=0.20, subgoal_require_los=True))
    ex.set_route(route)
    sg = ex.step(mv, robot, now=0.0)
    assert sg.valid and not sg.route_fail and sg.xy is not None
    assert mv.clearance_at(sg.xy) + 1e-6 >= 0.20
    assert mv.line_known_free_with_clearance(robot, sg.xy, 0.20)
    assert abs(sg.xy[1] - mv.cell_to_world(39, 20)[1]) > 0.10, \
        "EXPAND corridor fallback should offset a wall-hugging skeleton reference"
    assert ex._route.promise_uid == "tb08:port", \
        "走廊投影不得改变EXPAND的战略端口承诺"
    print("OK18 EXPAND走廊将贴墙骨架参考偏移到满足净空的可执行点")


def test_expanded_corridor_reaches_offset_between_sixty_and_eighty_cm():
    # 参考骨架落在未知区；唯一已知可达自由带距参考线约0.65m。
    # 0.60m旧范围找不到点，0.80m新范围应能在同一走廊内投影成功。
    grid = np.full((120, 120), -1, np.int16)
    grid[10:15, 5:90] = 0
    mv = MapView(grid, 0.025, origin=(0.0, 0.0), occ_threshold=65)
    robot = mv.cell_to_world(12, 20)
    ref = mv.cell_to_world(40, 40)
    reach = mv.reachable_mask(robot)

    old = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            normal_corridor_radius_m=0.60, subgoal_require_los=True))
    widened = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            normal_corridor_radius_m=0.80, subgoal_require_los=True))
    assert old._nearest_reachable_near_reference(
        mv, reach, robot, ref) is None, \
        "0.60m旧走廊不应越界吸附0.65m外的自由带"
    shifted = widened._nearest_reachable_near_reference(
        mv, reach, robot, ref)
    assert shifted is not None and mv.is_free(shifted)
    offset = np.hypot(shifted[0] - ref[0], shifted[1] - ref[1])
    assert 0.60 < offset <= 0.80 + 1e-6
    assert mv.line_known_free(robot, shifted)
    print("OK19 走廊由0.60m放宽到0.80m，可吸附约%.2fm偏移自由点" % offset)


def test_one_metre_corridor_reaches_offset_beyond_eighty_cm():
    # 唯一已知可达自由带距骨架参考约0.85m：0.80m找不到，1.00m可用。
    grid = np.full((140, 140), -1, np.int16)
    grid[5:10, 5:100] = 0
    mv = MapView(grid, 0.025, origin=(0.0, 0.0), occ_threshold=65)
    robot = mv.cell_to_world(7, 20)
    ref = mv.cell_to_world(43, 40)
    reach = mv.reachable_mask(robot)

    old = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            normal_corridor_radius_m=0.80, subgoal_require_los=True))
    widened = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            normal_corridor_radius_m=1.00, subgoal_require_los=True))
    assert old._nearest_reachable_near_reference(
        mv, reach, robot, ref) is None
    shifted = widened._nearest_reachable_near_reference(
        mv, reach, robot, ref)
    assert shifted is not None and mv.is_free(shifted)
    offset = np.hypot(shifted[0] - ref[0], shifted[1] - ref[1])
    assert 0.80 < offset <= 1.00 + 1e-6
    assert mv.line_known_free(robot, shifted)
    print("OK20 走廊由0.80m放宽到1.00m，可吸附约%.2fm偏移自由点" % offset)


def test_soft_corridor_rejects_known_reachable_non_los_target():
    # 队友骨架在本车地图中穿过一堵已知墙，但墙的上下存在已知绕行通道。
    # 即使投影目标属于同一已知自由连通域，也不得交给Navfn绕墙；最终派发点
    # 必须与机器人之间整段直线无障碍。
    grid = np.zeros((120, 120), np.int16)
    grid[10:105, 50] = 100
    mv = MapView(grid, 0.025, origin=(0.0, 0.0), occ_threshold=65)
    robot = mv.cell_to_world(60, 20)
    target = mv.cell_to_world(60, 70)
    route = Route([robot, target], "expand", promise_uid="tb08:drifted-port")
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            lookahead_m=2.0, normal_corridor_radius_m=1.50,
            min_clearance_m=0.20, subgoal_require_los=True))
    ex.set_route(route)
    reach = mv.reachable_mask(robot)
    assert _reach_at_for_test(reach, mv, target), \
        "目标应能沿本车已知自由域绕过墙到达"
    assert not mv.line_known_free(robot, target), \
        "该测试必须覆盖非LOS但本车地图可规划的目标"
    legacy_no_clearance = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            normal_corridor_radius_m=1.50,
            min_clearance_m=0.20, subgoal_require_los=False))
    assert not legacy_no_clearance._admissible(mv, reach, robot, target), \
        "即使关闭额外的整段净空检查，也绝不能接受隔墙目标"
    sg = ex.step(mv, robot, now=0.0)
    assert sg.valid and not sg.route_fail and subgoal_dispatchable(sg)
    assert mv.line_known_free_with_clearance(robot, sg.xy, 0.20), \
        "最终派发的走廊点必须与机器人直线安全可达"
    wall_x = mv.cell_to_world(60, 50)[0]
    assert sg.xy[0] < wall_x and abs(sg.xy[0] - target[0]) > 1e-6, \
        "不得选择墙后依赖Navfn绕行的目标，应停在本车直视可达一侧"
    assert ex._route.promise_uid == "tb08:drifted-port"
    print("OK21 漂移骨架穿本车已知墙时，只派发墙前直线安全点")


def test_low_clearance_start_can_escape_monotonically():
    grid = np.zeros((100, 100), np.int16)
    grid[40, :] = 100
    mv = MapView(grid, 0.025, origin=(0.0, 0.0), occ_threshold=65)
    robot = mv.cell_to_world(34, 20)  # about 0.15 m from the wall
    outward = mv.cell_to_world(20, 20)
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            min_clearance_m=0.20, subgoal_require_los=True,
            clearance_escape_min_m=0.25, clearance_escape_max_m=0.60))
    reach = mv.reachable_mask(robot)
    assert 0.10 < mv.clearance_at(robot) < 0.20
    assert not mv.line_known_free_with_clearance(robot, outward, 0.20), \
        "strict clearance LOS must still reject its low-clearance start"
    assert mv.line_known_free_with_clearance_escape(robot, outward, 0.20)
    assert ex._admissible(mv, reach, robot, outward), \
        "a short LOS that only gains clearance must let the robot escape"

    # A NORMAL reference that continues parallel to the wall must be allowed
    # to use its existing corridor to pick the short outward recovery point.
    route = Route([robot, mv.cell_to_world(34, 70)], "normal")
    ex.set_route(route)
    sg = ex.step(mv, robot, now=0.0)
    assert sg.valid and not sg.route_fail and sg.xy is not None
    assert 0.25 - 1e-6 <= np.hypot(
        sg.xy[0] - robot[0], sg.xy[1] - robot[1]) <= 0.60 + 1e-6
    assert mv.clearance_at(sg.xy) + 1e-6 >= 0.20
    assert mv.line_known_free_with_clearance_escape(robot, sg.xy, 0.20)
    print("OK22 低净空起点可在NORMAL走廊内短距离单调增净空逃逸")


def test_low_clearance_escape_rejects_initial_move_toward_obstacle():
    mv = _fine_open_map((40, 40))
    robot = mv.cell_to_world(40, 46)  # 0.15 m east of the obstacle
    # The endpoint is safe, but the straight segment first approaches the
    # obstacle and only then moves away to the north-west.
    unsafe_detour = mv.cell_to_world(20, 20)
    ex = RouteConstrainedSubgoalExecutor(
        RouteBuilder(0.10), ExecutorConfig(
            min_clearance_m=0.20, subgoal_require_los=True,
            clearance_escape_min_m=0.25, clearance_escape_max_m=2.0))
    reach = mv.reachable_mask(robot)
    assert 0.10 < mv.clearance_at(robot) < 0.20
    assert mv.clearance_at(unsafe_detour) >= 0.20
    assert mv.line_known_free(robot, unsafe_detour)
    assert not mv.line_known_free_with_clearance_escape(
        robot, unsafe_detour, 0.20), \
        "escape LOS must never initially move closer to a wall"
    assert not ex._admissible(mv, reach, robot, unsafe_detour)
    print("OK23 低净空逃逸拒绝先靠墙再离墙的线段")


def test_safe_start_keeps_strict_whole_segment_clearance():
    mv = _fine_open_map((41, 40))
    robot = mv.cell_to_world(40, 20)
    endpoint = mv.cell_to_world(40, 60)
    assert mv.clearance_at(robot) >= 0.20
    assert mv.clearance_at(endpoint) >= 0.20
    assert not mv.line_known_free_with_clearance_escape(
        robot, endpoint, 0.20), \
        "a safe start must not weaken the original strict full-LOS check"
    print("OK24 起点已安全时仍严格检查整段0.20m净空")


def test_non_normal_route_scans_past_unsafe_escape_prefix():
    grid = np.zeros((100, 100), np.int16)
    grid[40, :] = 100
    mv = MapView(grid, 0.025, origin=(0.0, 0.0), occ_threshold=65)
    robot = mv.cell_to_world(34, 20)  # about 0.15 m from the wall
    outward = mv.cell_to_world(8, 20)
    toward_wall = mv.cell_to_world(39, 20)
    cfg = ExecutorConfig(
        min_clearance_m=0.20, subgoal_require_los=True,
        clearance_escape_min_m=0.25, clearance_escape_max_m=0.60)

    # This directly covers the old bug: the first 2.5 cm sample is below the
    # endpoint threshold, but scanning must continue until a valid short point.
    direct = RouteConstrainedSubgoalExecutor(RouteBuilder(0.10), cfg)
    reach = mv.reachable_mask(robot)
    recovered = direct._nearest_reachable_toward(
        mv, reach, robot, outward)
    assert recovered is not None
    assert 0.25 - 1e-6 <= np.hypot(
        recovered[0] - robot[0], recovered[1] - robot[1]) <= 0.60 + 1e-6
    assert mv.clearance_at(recovered) + 1e-6 >= 0.20

    # EXPAND now shares the topology-corridor offset with NORMAL.  It must also
    # retain the existing low-clearance escape semantics on an outward route.
    outward_exec = RouteConstrainedSubgoalExecutor(RouteBuilder(0.10), cfg)
    outward_exec.set_route(Route([robot, outward], "expand"))
    sg = outward_exec.step(mv, robot, now=0.0)
    assert sg.valid and not sg.route_fail and sg.xy is not None
    assert mv.line_known_free_with_clearance_escape(robot, sg.xy, 0.20)

    # Disable the topology corridor in this focused fallback test so a route
    # aimed into the wall cannot be rescued by a lateral corridor projection.
    inward_cfg = ExecutorConfig(
        min_clearance_m=0.20, subgoal_require_los=True,
        normal_corridor_radius_m=0.0,
        clearance_escape_min_m=0.25, clearance_escape_max_m=0.60)
    inward_exec = RouteConstrainedSubgoalExecutor(RouteBuilder(0.10), inward_cfg)
    inward_exec.set_route(Route([robot, toward_wall], "expand"))
    blocked = inward_exec.step(mv, robot, now=0.0)
    assert not blocked.valid and blocked.xy is None, \
        "without a corridor, an EXPAND route toward the wall must remain blocked"
    print("OK25 非NORMAL路线跳过未达阈值的安全前缀，可向外逃逸但拒绝靠墙")


def _reach_at_for_test(reach, mv, xy):
    r, c = mv.world_to_cell(xy[0], xy[1])
    return mv.in_bounds(r, c) and bool(reach[r, c])


def main():
    test_complete_path_farthest()
    test_stop_at_known_edge()
    test_subgoal_advances_on_map_growth()
    test_progress_monotone()
    test_route_fail_wall()
    test_route_fail_planning()
    test_active_does_not_erase_abort_history_but_motion_does()
    test_normal_topology_corridor_subgoal_can_leave_skeleton_axis()
    test_bent_topology_route_does_not_check_wall_crossing_chord()
    test_stall_is_edge_triggered_route_failure()
    test_recovery_grace_suppresses_route_stall()
    test_same_commitment_geometry_update_preserves_execution_state()
    test_no_reachable_subgoal_times_out_as_one_failure_edge()
    test_motion_resets_no_reachable_timeout()
    test_clearance_gate_rejects_raw_free_endpoint_next_to_wall()
    test_clearance_gate_rejects_los_that_skims_wall()
    test_clearance_gate_accepts_segment_with_twenty_centimetre_clearance()
    test_normal_corridor_offsets_subgoal_away_from_wall()
    test_expand_corridor_offsets_subgoal_away_from_wall()
    test_expanded_corridor_reaches_offset_between_sixty_and_eighty_cm()
    test_one_metre_corridor_reaches_offset_beyond_eighty_cm()
    test_soft_corridor_rejects_known_reachable_non_los_target()
    test_low_clearance_start_can_escape_monotonically()
    test_low_clearance_escape_rejects_initial_move_toward_obstacle()
    test_safe_start_keeps_strict_whole_segment_clearance()
    test_non_normal_route_scans_past_unsafe_escape_prefix()
    print("\nALL PASS (test_route_exec)")


if __name__ == "__main__":
    main()
