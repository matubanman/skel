"""§10 单测:EXPAND 内部三子阶段 SELECT/APPROACH/PROBE(任务书§20.4)。

覆盖:
  1) SELECT 选到端口 -> 转 APPROACH,记承诺 uid;
  2) APPROACH 未到 safe -> 持续重评，选择器未接受挑战者时保持承诺;
  3) APPROACH 选择器去抖后接受新端口 -> 立即换承诺和路线;
  4) 到 safe_position -> 同拍进 PROBE,参考路线末端 = q_probe = safe + d·outward;
  5) PROBE 未到 q_probe -> 停 PROBE 且【不重新调用选择器】;
  6) 到 q_probe -> 正常关闭回 SELECT(§10.3 允许重选),释放选择器承诺;
  7) 承诺端口离开候选集(消失/CLOSED/DEAD)-> 回 SELECT;
  8) 空候选 -> no_fallback 保持(plan.port=None,不发目标)。
不依赖 ROS。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from coop_nav2.expand_controller import ExpandController, ExpandConfig, ExpandPhase


class FakePort(object):
    def __init__(self, uid, safe, outward=(1.0, 0.0), anchor=1):
        self.canonical_uid = uid
        self.safe_position = safe
        self.position = safe
        self.outward_dir = outward
        self.anchor_node_id = anchor


class _Res(object):
    def __init__(self, port, reason="acquire"):
        self.port = port
        self.reason = reason


class FakeSelector(object):
    """选择器桩:统计 select/reset 调用,返回候选集首个端口。"""
    def __init__(self):
        self.select_calls = 0
        self.reset_calls = 0
        self.accepted_port = None

    def reset(self):
        self.reset_calls += 1

    def select(self, cands, graph, rnode, robot_xy, goal, now, active,
               evidence_by_uid=None):
        self.select_calls += 1
        if self.accepted_port in cands:
            return _Res(self.accepted_port, "switch(consistent-better x3)")
        return _Res(cands[0] if cands else None)


class FakeBuilder(object):
    def expand_route(self, graph, rnode, port):
        # 用真 Route,保证 pts/末端语义与执行器一致
        from coop_nav2.route_builder import Route
        return Route([(0.0, 0.0), tuple(port.safe_position)], "expand",
                     promise_uid=port.canonical_uid)


class FakeReg(object):
    def __init__(self, cands):
        self.cands = cands

    def candidates(self, graph, rnode):
        return list(self.cands)


def _ctrl():
    sel = FakeSelector()
    ctl = ExpandController(sel, FakeBuilder(),
                           ExpandConfig(approach_reached_tol_m=0.30,
                                        probe_distance_m=1.0,
                                        probe_reached_tol_m=0.25,
                                        commitment_timeout_sec=60.0))
    return ctl, sel


def test_select_to_approach():
    p = FakePort("tb08:7", (5.0, 0.0))
    reg = FakeReg([p])
    ctl, sel = _ctrl()
    plan = ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), now=0.0, active_uids=set())
    assert plan.phase == ExpandPhase.APPROACH, plan.phase
    assert plan.port is p
    assert ctl.commit_uid == "tb08:7"
    assert sel.select_calls == 1
    print("[ok] SELECT -> APPROACH, 记承诺")


def test_approach_reselects_and_holds_when_selector_keeps_commit():
    p = FakePort("tb08:7", (5.0, 0.0))
    reg = FakeReg([p])
    ctl, sel = _ctrl()
    ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set())      # -> APPROACH
    plan = ctl.step(reg, None, 0, (1.0, 0.0), (10.0, 0.0), 1.0, set())  # 未到 safe
    assert plan.phase == ExpandPhase.APPROACH
    assert plan.port is p and ctl.commit_uid == p.canonical_uid
    assert sel.select_calls == 2, "APPROACH 应重评新候选"
    print("[ok] APPROACH 持续重评，无显著更优端口时持有承诺")


def test_approach_switches_after_selector_accepts_challenger():
    old = FakePort("old", (6.0, 0.0))
    better = FakePort("better", (2.0, 0.0))
    reg = FakeReg([old, better])
    ctl, sel = _ctrl()
    first = ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set())
    assert first.port is old and ctl.commit_uid == "old"
    # 真实 BellmanSelector 只会在 hysteresis + switch_ticks 通过后返回挑战者。
    sel.accepted_port = better
    switched = ctl.step(reg, None, 0, (0.5, 0.0), (10.0, 0.0), 1.0, set())
    assert switched.phase == ExpandPhase.APPROACH
    assert switched.port is better and ctl.commit_uid == "better"
    assert switched.promise == "better" and switched.route.promise_uid == "better"
    assert switched.reason.startswith("approach-switch:")
    print("[ok] APPROACH 接受去抖后挑战者，同拍更换承诺和路线")


def test_approach_reached_to_probe():
    p = FakePort("tb08:7", (5.0, 0.0), outward=(1.0, 0.0))
    reg = FakeReg([p])
    ctl, sel = _ctrl()
    ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set())
    plan = ctl.step(reg, None, 0, (4.9, 0.0), (10.0, 0.0), 2.0, set())  # 到 safe(<0.30)
    assert plan.phase == ExpandPhase.PROBE, plan.phase
    # q_probe = safe + 1.0*û = (6,0);参考路线末端应是 q_probe
    assert abs(plan.route.pts[-1][0] - 6.0) < 1e-6 and abs(plan.route.pts[-1][1]) < 1e-6
    assert sel.select_calls == 1, "进 PROBE 不得重选"
    print("[ok] 到 safe -> PROBE,路线延伸到 q_probe")


def test_probe_reached_to_select():
    p = FakePort("tb08:7", (5.0, 0.0), outward=(1.0, 0.0))
    reg = FakeReg([p])
    ctl, sel = _ctrl()
    ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set())
    ctl.step(reg, None, 0, (4.9, 0.0), (10.0, 0.0), 2.0, set())      # -> PROBE
    plan = ctl.step(reg, None, 0, (5.95, 0.0), (10.0, 0.0), 3.0, set())  # 到 q_probe(<0.25)
    assert plan.phase == ExpandPhase.SELECT, plan.phase
    assert ctl.commit_uid is None
    assert sel.select_calls == 1, "PROBE 期间不得重评换口"
    assert sel.reset_calls >= 1, "正常关闭应释放选择器承诺"
    print("[ok] 到 q_probe -> 正常关闭回 SELECT")


def test_commit_lost_back_to_select():
    p = FakePort("tb08:7", (5.0, 0.0))
    reg = FakeReg([p])
    ctl, sel = _ctrl()
    ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set())      # APPROACH, 承诺 tb08:7
    reg.cands = []                                                   # 端口离开候选集(CLOSED/DEAD/消失)
    plan = ctl.step(reg, None, 0, (1.0, 0.0), (10.0, 0.0), 1.0, set())
    assert plan.phase == ExpandPhase.SELECT
    assert plan.port is None                                         # 空候选 -> hold
    print("[ok] 承诺端口失效 -> 回 SELECT")


def test_empty_candidates_hold():
    reg = FakeReg([])
    ctl, sel = _ctrl()
    plan = ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set())
    assert plan.phase == ExpandPhase.SELECT
    assert plan.port is None and plan.route is None                  # no_fallback:不发目标
    print("[ok] 空候选 -> no_fallback 保持")


def test_allowed_uid_gate_filters_base_candidates():
    p1 = FakePort("local-near", (2.0, 0.0))
    p2 = FakePort("useful", (5.0, 0.0))
    reg = FakeReg([p1, p2])
    ctl, _sel = _ctrl()
    plan = ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set(),
                    allowed_uids={"useful"})
    assert plan.port is p2 and plan.candidates == [p2]
    print("[ok] EXPAND 只在语义门白名单内选端口")


def test_empty_allowed_uid_gate_blocks_all():
    reg = FakeReg([FakePort("local-near", (2.0, 0.0))])
    ctl, _sel = _ctrl()
    plan = ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set(),
                    allowed_uids=set())
    assert plan.port is None and plan.candidates == []
    print("[ok] 空白名单明确阻断全部基础候选")


def test_near_goal_whitelist_preempts_ordinary_approach_commitment():
    ordinary = FakePort("ordinary", (5.0, 0.0))
    near_goal = FakePort("near-goal", (9.0, 0.0))
    reg = FakeReg([ordinary, near_goal])
    ctl, sel = _ctrl()
    first = ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set(),
                     allowed_uids={"ordinary", "near-goal"})
    assert first.port is ordinary and first.phase == ExpandPhase.APPROACH
    # 完整候选仍含两个端口；近目标优先集使普通 APPROACH 承诺失效并同 tick 改选。
    second = ctl.step(reg, None, 0, (1.0, 0.0), (10.0, 0.0), 1.0, set(),
                      allowed_uids={"ordinary", "near-goal"},
                      priority_uids={"near-goal"})
    assert second.port is near_goal and second.phase == ExpandPhase.APPROACH
    assert second.candidates == [ordinary, near_goal], "近目标优先不能删除完整OPEN候选集合"
    assert ctl.commit_uid == "near-goal" and sel.select_calls == 2
    print("[ok] 近目标优先集立即抢占普通承诺，同时保留完整候选集合")


def test_joint_assignment_controls_select_without_approach_switch():
    p1 = FakePort("p1", (5.0, 0.0))
    p2 = FakePort("p2", (6.0, 0.0))
    reg = FakeReg([p1, p2])
    sel = FakeSelector()
    ctl = ExpandController(sel, FakeBuilder(),
                           ExpandConfig(joint_assignment_enable=True,
                                        approach_reselect=True))
    first = ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set(),
                     assigned_uid="p2", assignment_ready=True)
    assert first.port is p2 and ctl.commit_uid == "p2"
    sel.accepted_port = p1
    second = ctl.step(reg, None, 0, (1.0, 0.0), (10.0, 0.0), 1.0, set(),
                      assigned_uid="p1", assignment_ready=True)
    assert second.port is p2 and sel.select_calls == 1
    print("[ok] 联合分配控制SELECT，APPROACH保持已验证承诺")


def test_joint_idle_holds_without_dispatch():
    reg = FakeReg([FakePort("p1", (5.0, 0.0))])
    ctl = ExpandController(FakeSelector(), FakeBuilder(),
                           ExpandConfig(joint_assignment_enable=True))
    plan = ctl.step(reg, None, 0, (0.0, 0.0), (10.0, 0.0), 0.0, set(),
                    assigned_uid=None, assignment_ready=True)
    assert plan.port is None and plan.route is None
    print("[ok] 联合分配IDLE不会偷偷回退到独立抢端口")


if __name__ == "__main__":
    test_select_to_approach()
    test_approach_reselects_and_holds_when_selector_keeps_commit()
    test_approach_switches_after_selector_accepts_challenger()
    test_approach_reached_to_probe()
    test_probe_reached_to_select()
    test_commit_lost_back_to_select()
    test_empty_candidates_hold()
    test_allowed_uid_gate_filters_base_candidates()
    test_empty_allowed_uid_gate_blocks_all()
    test_near_goal_whitelist_preempts_ordinary_approach_commitment()
    test_joint_assignment_controls_select_without_approach_switch()
    test_joint_idle_holds_without_dispatch()
    print("test_expand_phase: ALL PASS")
