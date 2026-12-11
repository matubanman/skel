"""机会式队友目标确认控制器单测；不依赖 ROS。"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.assist_controller import AssistController, AssistConfig
from coop_nav2.map_utils import MapView


ROBOTS = ["tb06", "tb08", "tb10", "tb12"]
MISSIONS = {
    "tb06": (-8.0, -8.0),
    "tb08": (6.1, 0.0),
    "tb10": (8.0, 8.0),
    "tb12": (-8.0, 8.0),
}


def _map(wall=False):
    # 本车已知自由区延伸到 x=2m；队友目标仍在未知区。观察点约在 x=1.4m，
    # 到目标约4.7m，给6m激光保留稳定射线余量。
    res = 0.1
    grid = np.full((120, 180), -1, np.int16)
    ox, oy = -3.0, -6.0
    x_known = int(round((2.0 - ox) / res))
    grid[:, :x_known] = 0
    if wall:
        c = int(round((3.0 - ox) / res))
        grid[:, c:c + 2] = 100
    return MapView(grid, res, origin=(ox, oy))


def _controller(**kw):
    cfg = AssistConfig(confirm_radius_m=4.8, trigger_radius_m=7.0,
                       max_detour_m=3.0, max_duration_sec=8.0,
                       cooldown_sec=30.0, min_progress_m=0.3,
                       min_clearance_m=0.0, **kw)
    return AssistController("tb06", ROBOTS, cfg)


def test_acquire_and_confirm():
    ctl = _controller()
    d = ctl.step(_map(), (0.0, 0.0), MISSIONS, 10.0, True,
                 observed_mask=0, owner_states={}, claims={}, main_target=(-2.0, 0.0))
    assert d.active and d.started and d.owner == "tb08"
    assert d.estimated_detour_m <= 3.0
    assert abs(d.target[1]) < 0.11 and d.target[0] > 0.3
    done = ctl.step(_map(), (0.2, 0.0), MISSIONS, 11.0, True,
                    observed_mask=(1 << 1), owner_states={}, claims={})
    assert done.ended and done.success and not ctl.active
    print("OK1 近旁未观测队友目标触发有限绕行；观测位到达后立即恢复")


def test_known_wall_rejects_help():
    d = _controller().step(
        _map(wall=True), (0.0, 0.0), MISSIONS, 10.0, True,
        observed_mask=0, owner_states={}, claims={}, main_target=(-2.0, 0.0))
    assert not d.active
    print("OK2 观察射线存在已知墙时不协助")


def test_better_claim_and_owner_normal_reject():
    d1 = _controller().step(
        _map(), (0.0, 0.0), MISSIONS, 10.0, True,
        observed_mask=0, owner_states={}, claims={1: (0.5, "tb10")},
        main_target=(-2.0, 0.0))
    assert not d1.active
    d2 = _controller().step(
        _map(), (0.0, 0.0), MISSIONS, 10.0, True,
        observed_mask=0, owner_states={"tb08": 3}, claims={},
        main_target=(-2.0, 0.0))
    assert not d2.active
    print("OK3 更优协助声明或目标车已NORMAL时避免重复帮忙")


def test_timeout_cooldown_and_own_preempt():
    ctl = _controller()
    first = ctl.step(_map(), (0.0, 0.0), MISSIONS, 10.0, True,
                     main_target=(-2.0, 0.0))
    assert first.active
    end = ctl.step(_map(), (0.0, 0.0), MISSIONS, 18.1, True)
    assert end.ended and not end.success and end.reason == "assist-timeout"
    cool = ctl.step(_map(), (0.0, 0.0), MISSIONS, 20.0, True,
                    main_target=(-2.0, 0.0))
    assert not cool.active

    ctl2 = _controller()
    assert ctl2.step(_map(), (0.0, 0.0), MISSIONS, 10.0, True,
                     main_target=(-2.0, 0.0)).active
    preempt = ctl2.step(_map(), (0.0, 0.0), MISSIONS, 11.0, False)
    assert preempt.ended and preempt.reason == "own-task-preempt"
    print("OK4 超时冷却且自身NORMAL/REACHED可立即抢占协助")


def test_main_route_passive_observation_no_divert():
    ctl = _controller()
    d = ctl.step(_map(), (0.0, 0.0), MISSIONS, 10.0, True,
                 main_target=(1.7, 0.0))
    assert not d.active
    print("OK5 主路线本来就会进入确认范围时不额外绕行")


def main():
    test_acquire_and_confirm()
    test_known_wall_rejects_help()
    test_better_claim_and_owner_normal_reject()
    test_timeout_cooldown_and_own_preempt()
    test_main_route_passive_observation_no_divert()
    print("\nALL PASS (test_assistance)")


if __name__ == "__main__":
    main()
