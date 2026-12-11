"""BOUNDARY 单测:照搬 v1 _boundary_filter_and_score_frontiers 的软评分选点。不依赖 ROS。

覆盖:
  1) 前向前沿一律排在回头前沿前(一探到底、不折返);
  2) 前方无可推进前沿(死胡同)-> 回头前沿才成首选(绕墙);
  3) 同为前向:更推进 + 更贴墙(离本侧墙近)得分更高;
  4) 无任何前沿 -> 沿边界线朝目标角步进(不冻结);
  5) 分侧切向顺时针(0下+x / 1右+y / 2上-x / 3左-y)。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.boundary_controller import BoundaryController, BoundaryConfig, _TANGENT
from coop_nav2.frontier_detector import FrontierObservation

ARENA = (-13.5, 12.45, -13.0, 13.15)


def mkf(safe, size=6):
    return FrontierObservation(safe, safe, (1.0, 0.0), size, 0.5, "tb06", 0.0)


def _ctl(side_id=0, **kw):
    return BoundaryController(BoundaryConfig(**kw), side_id=side_id, arena=ARENA)


def test_forward_preferred_over_rear():
    ctl = _ctl(side_id=0)                       # 下侧,切向 +x
    robot = (0.0, -12.0)                        # 贴底墙
    fwd = mkf((4.0, -12.0))                     # 前方(x 增)
    rear = mkf((-8.0, -12.0))                   # 身后(x 减,远)
    _xy, f = ctl.step([rear, fwd], robot)
    assert f is fwd and ctl.last_mode == "forward", "前向前沿应优先(一探到底、不折返)"
    print("OK1 前向优先:一探到底、不折返")


def test_rear_only_at_dead_end():
    ctl = _ctl(side_id=0)
    robot = (5.0, -12.0)
    rear = mkf((-3.0, -12.0))                   # 只有身后前沿(前方死胡同)
    _xy, f = ctl.step([rear], robot)
    assert f is rear and ctl.last_mode == "rear", "死胡同 -> 回头前沿绕墙"
    print("OK2 死胡同才回头(绕墙继续)")


def test_prefers_progress_and_wall_hug():
    ctl = _ctl(side_id=0)
    robot = (0.0, -12.0)
    far_fwd_wall = mkf((6.0, -12.0))            # 前进多 + 贴墙(off≈1.0)
    near_fwd_inner = mkf((2.0, -8.0))           # 前进少 + 离墙远(off≈5.0,超带)
    _xy, f = ctl.step([near_fwd_inner, far_fwd_wall], robot)
    assert f is far_fwd_wall, "更推进 + 更贴墙的前沿应胜出"
    print("OK3 评分:推进 + 贴墙优先")


def test_step_target_when_no_frontier():
    ctl = _ctl(side_id=0)
    robot = (0.0, -12.0)
    xy, f = ctl.step([], robot)
    assert f is None and ctl.last_mode == "step" and xy[0] > 0.0, "无前沿应沿边界线朝目标角步进"
    print("OK4 无前沿沿边界步进(不冻结)")


def test_side_tangent_clockwise():
    assert (_TANGENT[0] == (1.0, 0.0) and _TANGENT[1] == (0.0, 1.0)
            and _TANGENT[2] == (-1.0, 0.0) and _TANGENT[3] == (0.0, -1.0)), "分侧切向须顺时针"
    print("OK5 分侧切向顺时针:0下+x /1右+y /2上-x /3左-y")


def main():
    test_forward_preferred_over_rear()
    test_rear_only_at_dead_end()
    test_prefers_progress_and_wall_hug()
    test_step_target_when_no_frontier()
    test_side_tangent_clockwise()
    print("\nALL PASS (test_boundary_commit)")


if __name__ == "__main__":
    main()
