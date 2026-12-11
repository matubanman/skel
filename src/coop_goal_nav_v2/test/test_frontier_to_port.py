"""阶段3 单测:前沿检测 -> 端口注册(任务书§十七"前沿到端口注册")。

覆盖:
  1) 检测器在有开口的图上产出前沿(方向朝未知);
  2) 一个前沿创建一个端口;
  3) 相邻但异向的两个前沿不误合并;
  4) 同一前沿多次观测不重复建端口(幂等);
  5) 前沿确认探尽 -> 按 uid 记 DEAD,空间邻居端口不受影响(补订#4);
  6) 任何输入前沿不被静默丢失(补订#11)。
  7) 稳定 Port 被更新前沿重新关联时,几何位置随最新观测推进。
不依赖 ROS / Gazebo。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.map_utils import MapView
from coop_nav2.frontier_detector import FrontierDetector, FrontierObservation
from coop_nav2.port_registry import PortRegistry
from coop_nav2.port_descriptor import PortState


def mkf(pos, outward, robot="tb06", stamp=0.0, safe=None):
    if safe is None:
        safe = (pos[0] - outward[0] * 0.25, pos[1] - outward[1] * 0.25)
    return FrontierObservation(position=pos, safe_position=safe, outward_dir=outward,
                               size=6, info_gain=0.5, source_robot=robot, stamp=stamp)


def _build_room_with_opening():
    """50x50 房间,四周墙,右侧 1.9m 宽开口通向未知(+x 方向)。"""
    H = W = 50
    g = np.full((H, W), -1, np.int16)
    g[5:40, 5:40] = 0                # 自由内室
    g[4, 4:41] = 100                 # 上墙
    g[40, 4:41] = 100                # 下墙
    g[4:41, 4] = 100                 # 左墙
    g[4:41, 40] = 100                # 右墙
    g[11:30, 40] = 0                 # 右侧宽开口(col40 rows11..29 变自由)
    return MapView(g, resolution=0.1, origin=(0.0, 0.0), occ_threshold=65)


def test_detector_basic():
    mv = _build_room_with_opening()
    det = FrontierDetector()
    fr = det.detect(mv, robot_xy=(1.05, 1.05), robot_name="tb06", stamp=1.0)
    assert len(fr) == 1, "应只检出 1 个前沿(右侧开口),实得 %d" % len(fr)
    f = fr[0]
    assert f.outward_dir[0] > 0.7, "开口应朝 +x,outward=%s" % (f.outward_dir,)
    assert f.position[0] > 3.9, "前沿代表点应在右侧开口,x=%.2f" % f.position[0]
    assert mv.is_frontier(f.position), "检测出的代表点必须满足严格前沿定义"
    assert mv.is_free(f.safe_position) and mv.reachable((1.05, 1.05), f.safe_position), "安全点应可达自由"
    print("OK1 检测器在开口图上产出 1 个朝 +x 的前沿,安全点可达")


def test_wall_shadow_frontier_filtered():
    """墙边未知小孔会形成严格前沿，但不应成为可导航探索入口。"""
    grid = np.full((40, 40), -1, np.int16)
    grid[5:35, 5:35] = 0
    grid[4, 4:36] = 100
    grid[35, 4:36] = 100
    grid[4:36, 4] = 100
    grid[4:36, 35] = 100
    # 紧贴上墙的 0.2 x 0.3 m 未知激光阴影。
    grid[5:7, 17:20] = -1
    mv = MapView(grid, resolution=0.1, origin=(0.0, 0.0), occ_threshold=65)

    loose = FrontierDetector(min_area_cells=1, min_length_m=0.0,
                             min_obstacle_dist_m=0.0)
    strict = FrontierDetector(min_area_cells=1, min_length_m=0.0,
                              min_obstacle_dist_m=0.35)
    assert loose.detect(mv, (2.0, 2.0)), "未过滤时应能复现墙边伪前沿"
    assert not strict.detect(mv, (2.0, 2.0)), "离墙不足 0.35m 的前沿应全部裁掉"
    print("OK1b 原始前沿净空筛选去除墙边未知小孔")


def test_short_frontier_filtered_by_metric_length():
    """按米过滤短开口，避免分辨率变化导致碎片数暴涨。"""
    grid = np.full((30, 30), -1, np.int16)
    grid[5:25, 5:20] = 0
    grid[4, 4:21] = 100
    grid[25, 4:21] = 100
    grid[4:26, 4] = 100
    grid[4:26, 20] = 100
    grid[13:16, 20] = 0       # 右墙仅留 0.3m 短开口
    mv = MapView(grid, resolution=0.1, origin=(0.0, 0.0), occ_threshold=65)

    loose = FrontierDetector(min_area_cells=1, min_length_m=0.0,
                             min_obstacle_dist_m=0.0)
    strict = FrontierDetector(min_area_cells=1, min_length_m=0.40,
                              min_obstacle_dist_m=0.0)
    assert loose.detect(mv, (1.0, 1.0)), "未启用长度门槛时应检出短开口"
    assert not strict.detect(mv, (1.0, 1.0)), "不足 0.40m 的前沿应被视为碎片"
    print("OK1c 米制最小长度筛掉短前沿碎片")


def test_one_frontier_one_port():
    reg = PortRegistry("tb06")
    p = reg.ingest_frontier(mkf((2.0, 0.0), (1.0, 0.0), stamp=1.0))
    assert len(reg) == 1 and p.global_state == PortState.OPEN
    assert p.canonical_uid == "tb06:0"
    print("OK2 一个前沿创建一个 OPEN 端口(uid=tb06:0)")


def test_two_adjacent_diff_dir_not_merged():
    reg = PortRegistry("tb06")
    reg.ingest_frontier(mkf((2.0, 0.0), (1.0, 0.0), stamp=1.0))   # 朝 +x
    reg.ingest_frontier(mkf((2.3, 0.0), (-1.0, 0.0), stamp=1.0))  # 距 0.3m<0.6 但朝 -x
    assert len(reg) == 2, "相邻但异向 -> 应为 2 个端口,实得 %d" % len(reg)
    print("OK3 相邻(0.3m)但异向的两个前沿不误合并 -> 2 端口")


def test_same_frontier_repeat_no_dup():
    reg = PortRegistry("tb06")
    for t in (1.0, 2.0, 3.0):
        reg.ingest_frontier(mkf((2.0, 0.0), (1.0, 0.0), stamp=t))
    assert len(reg) == 1, "同一前沿多次观测应仍 1 端口,实得 %d" % len(reg)
    p = reg.all_ports()[0]
    assert len(p.observations) == 1 and p.observations["tb06"].stamp == 3.0
    print("OK4 同一前沿重复观测幂等 -> 1 端口,只留最新一手")


def test_explored_dead_by_uid_neighbor_unaffected():
    reg = PortRegistry("tb06")
    p = reg.ingest_frontier(mkf((2.0, 0.0), (1.0, 0.0), stamp=1.0))
    q = reg.ingest_frontier(mkf((5.0, 0.0), (1.0, 0.0), stamp=1.0))  # 远处邻居
    reg.mark_dead(p.canonical_uid, "tb06", stamp=5.0)
    assert p.global_state == PortState.DEAD, "探尽端口应 DEAD"
    assert q.global_state == PortState.OPEN, "空间邻居端口不应受影响(补订#4)"
    assert len(reg) == 2, "DEAD 只改状态不删除端口"
    print("OK5 探尽 -> 按 uid 记 DEAD;空间邻居端口不受影响,端口不被删除")


def test_no_frontier_lost():
    reg = PortRegistry("tb06")
    pts = [(0.0, 0.0), (3.0, 0.0), (0.0, 3.0), (-3.0, 0.0), (0.0, -3.0), (6.0, 6.0)]
    ports = [reg.ingest_frontier(mkf(pt, (1.0, 0.0), stamp=1.0)) for pt in pts]
    assert len(reg) == len(pts), "6 个互异前沿应 6 端口(零丢失),实得 %d" % len(reg)
    for pt in pts:
        assert reg._associate(pt, (1.0, 0.0)) is not None, "前沿 %s 未能定位到端口(被丢?)" % (pt,)
    print("OK6 6 个互异前沿全部注册,零静默丢失(补订#11)")


def test_reobserved_frontier_updates_geometry():
    reg = PortRegistry("tb06", assoc_radius_m=0.6)
    p = reg.ingest_frontier(mkf((2.0, 0.0), (1.0, 0.0), stamp=1.0, safe=(1.75, 0.0)))
    q = reg.ingest_frontier(mkf((2.4, 0.0), (1.0, 0.0), stamp=2.0, safe=(2.15, 0.0)))
    assert p is q and len(reg) == 1, "推进 0.4m 仍应保持同一稳定 UID"
    assert q.position == (2.4, 0.0) and q.safe_position == (2.15, 0.0), \
        "Port 几何必须更新到最新真实前沿,实为 pos=%s safe=%s" % (q.position, q.safe_position)
    assert q.geometry_updated_at == 2.0
    print("OK7 重新关联的稳定 Port 几何随最新真实前沿推进")


def main():
    test_detector_basic()
    test_wall_shadow_frontier_filtered()
    test_short_frontier_filtered_by_metric_length()
    test_one_frontier_one_port()
    test_two_adjacent_diff_dir_not_merged()
    test_same_frontier_repeat_no_dup()
    test_explored_dead_by_uid_neighbor_unaffected()
    test_no_frontier_lost()
    test_reobserved_frontier_updates_geometry()
    print("\nALL PASS (test_frontier_to_port)")


if __name__ == "__main__":
    main()
