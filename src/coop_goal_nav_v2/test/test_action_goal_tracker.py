"""Unit tests for actionlib goal ownership and stale-callback filtering."""
import os
import queue
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from coop_nav2.action_goal_tracker import (ActionGoalTracker, ManualGoalOverride,
                                           MotionStallWatchdog,
                                           RecoveryGraceWindow,
                                           apply_goal_handle_transition,
                                           apply_goal_transition_snapshot,
                                           release_current_goal_handle,
                                           snapshot_goal_handle_transition,
                                           should_hold_stalled_route)
from coop_nav2.subgoal_executor import Feedback


def test_active_same_goal_is_never_periodically_preempted():
    tr = ActionGoalTracker()
    token = tr.begin((1.0, 2.0), 10.0)
    assert tr.mark_active(token)
    assert not tr.should_send((1.02, 2.01), 15.1, 0.30, 5.0)
    assert not tr.should_send((1.02, 2.01), 1000.0, 0.30, 5.0), \
        "ACTIVE 同目标经过任意时长也不得周期重发/抢占"
    assert tr.should_send((1.5, 2.0), 10.1, 0.30, 5.0), \
        "真正变化的执行子目标应能立即抢占"
    print("OK1 ACTIVE 同目标不再每5秒重复抢占")


def test_old_goal_callbacks_cannot_pollute_new_goal():
    tr = ActionGoalTracker()
    old = tr.begin((1.0, 0.0), 0.0)
    new = tr.begin((2.0, 0.0), 0.1)
    assert not tr.mark_done(old, 4), "旧 goal done_cb 必须被 token 丢弃"
    assert tr.feedback == Feedback.ACTIVE and tr.in_flight
    assert not tr.mark_active(old), "旧 goal active_cb 必须被 token 丢弃"
    assert tr.mark_active(new)
    assert tr.feedback == Feedback.ACTIVE
    print("OK2 旧 goal 的 done/active 回调不会污染当前 goal")


def test_terminal_feedback_and_controlled_retry():
    tr = ActionGoalTracker()
    token = tr.begin((1.0, 0.0), 10.0)
    assert tr.mark_done(token, 4)
    assert tr.feedback == Feedback.ABORTED and not tr.in_flight
    assert not tr.should_send((1.0, 0.0), 14.9, 0.30, 5.0)
    assert tr.should_send((1.0, 0.0), 15.0, 0.30, 5.0)

    token = tr.begin((1.0, 0.0), 15.0)
    assert tr.mark_done(token, 3)
    assert tr.feedback == Feedback.SUCCEEDED
    assert not tr.should_send((1.0, 0.0), 100.0, 0.30, 5.0), \
        "已成功的同目标不应重新发送"
    print("OK3 失败按间隔重试，成功目标不重发")


def test_direct_goal_motion_stall_is_edge_triggered():
    wd = MotionStallWatchdog(stall_sec=12.0, move_m=0.5)
    assert not wd.update(True, (0.0, 0.0), 0.0)
    assert not wd.update(True, (0.2, 0.0), 6.0)
    assert wd.update(True, (0.2, 0.0), 12.0)
    assert not wd.update(True, (0.2, 0.0), 12.1), \
        "watchdog 必须是边沿触发"
    assert not wd.update(False, (0.2, 0.0), 13.0)
    assert not wd.update(True, (0.2, 0.0), 20.0), \
        "action 不活动后应重新建立监测窗口"
    assert not wd.update(True, (0.8, 0.0), 25.0), \
        "真实位移达到阈值应刷新窗口"
    print("OK4 直达目标静止看门狗可恢复且不会每拍触发")


def test_cancel_handshake_blocks_replacement_until_terminal():
    tr = ActionGoalTracker(cancel_ack_timeout_sec=4.0, cancel_quiet_sec=0.25)
    tok = tr.begin((1.0, 0.0), 0.0)
    assert tr.request_cancel(0.5) and tr.cancel_pending
    assert not tr.should_send((2.0, 0.0), 0.6, 0.30, 5.0), \
        "cancel ACK 到达前，变化后的目标也不得重发"
    assert tr.mark_done(tok, 2, now=1.0) and not tr.cancel_pending
    assert not tr.should_send((2.0, 0.0), 1.1, 0.30, 5.0), \
        "PREEMPTED 后仍应遵守短静默窗"
    assert tr.should_send((2.0, 0.0), 1.3, 0.30, 5.0)
    print("OK5 cancel 后等匹配终态 + quiet，期间禁止重发")


def test_cancel_ack_timeout_is_bounded():
    tr = ActionGoalTracker(cancel_ack_timeout_sec=2.0, cancel_quiet_sec=0.25)
    tr.begin((1.0, 0.0), 0.0)
    tr.request_cancel(0.0)
    assert not tr.should_send((2.0, 0.0), 1.99, 0.30, 5.0)
    assert not tr.should_send((2.0, 0.0), 2.0, 0.30, 5.0)
    assert tr.cancel_timeout_count == 1 and not tr.cancel_pending
    assert tr.should_send((2.0, 0.0), 2.3, 0.30, 5.0)
    print("OK6 cancel ACK 丢失时有界超时，不会永久锁死")


def test_route_stall_holds_current_goal_during_recovery():
    tr = ActionGoalTracker()
    tok = tr.begin((1.0, 0.0), 0.0)
    assert should_hold_stalled_route(True), \
        "move_base recovery 宽限内必须保留当前 goal"
    assert tr.hold_until_terminal()
    assert not tr.cancel_pending
    assert not tr.should_send((2.0, 0.0), 100.0, 0.30, 5.0), \
        "route stall 后应让 move_base recovery 跑到终态，不得滚动抢占"
    assert tr.mark_done(tok, 4, now=101.0)
    assert tr.should_send((2.0, 0.0), 101.0, 0.30, 5.0)
    print("OK7 recovery 宽限内 route stall 保持当前 goal 到终态")


def test_route_stall_outside_recovery_uses_cancel_handshake():
    tr = ActionGoalTracker(cancel_ack_timeout_sec=4.0, cancel_quiet_sec=0.25)
    tok = tr.begin((1.0, 0.0), 0.0)
    assert not should_hold_stalled_route(False), \
        "非 recovery 的 ACTIVE 旧目标不得无限 hold"
    assert tr.request_cancel(12.0) and tr.cancel_pending
    assert not tr.should_send((2.0, 0.0), 12.1, 0.30, 5.0), \
        "route stall cancel 后必须等待匹配终态 ACK"
    assert tr.mark_done(tok, 2, now=12.2)
    assert not tr.should_send((2.0, 0.0), 12.3, 0.30, 5.0), \
        "终态 ACK 后仍应遵守 quiet window"
    assert tr.should_send((2.0, 0.0), 12.5, 0.30, 5.0)
    print("OK8 非 recovery route stall 走 cancel/ACK/quiet/retry")


class _FakeGoalHandle(object):
    def __init__(self, comm_state, status=0):
        self.comm_state = comm_state
        self.status = status

    def get_comm_state(self):
        return self.comm_state

    def get_goal_status(self):
        return self.status


def test_low_level_goal_handles_are_independently_filtered():
    tr = ActionGoalTracker()
    old = tr.begin((1.0, 0.0), 0.0)
    new = tr.begin((2.0, 0.0), 0.1)
    kind, accepted, _, _ = apply_goal_handle_transition(
        tr, old, _FakeGoalHandle(7, 4), 2, 7, 0.2)
    assert kind == "done" and not accepted and tr.in_flight
    kind, accepted, _, _ = apply_goal_handle_transition(
        tr, new, _FakeGoalHandle(2), 2, 7, 0.3)
    assert kind == "active" and accepted and tr.in_flight
    kind, accepted, _, status = apply_goal_handle_transition(
        tr, new, _FakeGoalHandle(7, 3), 2, 7, 1.0)
    assert kind == "done" and accepted and status == 3
    assert tr.feedback == Feedback.SUCCEEDED and not tr.in_flight
    print("OK9 mock ActionClient 独立 handle：旧终态不污染新 goal")


def test_only_current_accepted_done_releases_goal_handle():
    current = _FakeGoalHandle(2)
    old = _FakeGoalHandle(7, 4)
    assert release_current_goal_handle(
        current, old, "done", False) is current, \
        "旧 goal 的晚到 DONE 不得清掉当前 handle"
    assert release_current_goal_handle(
        current, current, "active", True) is current
    assert release_current_goal_handle(
        current, current, "done", False) is current
    assert release_current_goal_handle(
        current, current, "done", True) is None, \
        "当前 goal 的可接受 DONE 必须释放强引用"
    print("OK10 仅 current+accepted DONE 释放低层 goal handle")


def test_recovery_grace_window():
    grace = RecoveryGraceWindow(25.0)
    assert not grace.active(0.0)
    grace.note(10.0, "clear_costmap")
    assert grace.active(34.9) and grace.remaining(34.9) > 0.0
    assert not grace.active(35.0)
    grace.reset()
    assert not grace.active(11.0)
    print("OK11 recovery_status 提供 25s 本地 stall 宽限")


def test_transition_snapshot_breaks_action_owner_lock_inversion():
    """Action callback must finish even while the decision lock is held."""
    owner_lock = threading.Lock()
    action_lock = threading.RLock()
    events = queue.Queue()
    callback_done = threading.Event()
    handle = _FakeGoalHandle(2)

    def action_callback():
        # Real actionlib invokes transition_cb while holding this lock.
        with action_lock:
            events.put(snapshot_goal_handle_transition(
                1, handle, 2, 7, 1.0))
            callback_done.set()

    with owner_lock:
        worker = threading.Thread(target=action_callback)
        worker.start()
        assert callback_done.wait(0.5), \
            "action callback must not wait for decision lock under actionlib lock"
        # Equivalent to ClientGoalHandle.cancel(): once the callback returns,
        # taking the action lock while retaining the decision lock cannot cycle.
        with action_lock:
            pass
    worker.join(0.5)
    assert not worker.is_alive()

    tr = ActionGoalTracker()
    token = tr.begin((1.0, 0.0), 0.0)
    snapshot = events.get_nowait()
    snapshot = (token,) + snapshot[1:]
    kind, accepted, state, status, captured_handle = \
        apply_goal_transition_snapshot(tr, snapshot, 2, 7)
    assert (kind, accepted, state, status) == ("active", True, 2, None)
    assert captured_handle is handle and tr.in_flight
    print("OK12 transition snapshot avoids actionlib/decision AB-BA deadlock")


def test_manual_goal_override_has_exclusive_lifecycle():
    manual = ManualGoalOverride("tb06", timeout_sec=0.0)
    manual.activate((3.0, 4.0), "world", 10.0)
    assert manual.active
    # A decision-owned goal and an old retained manual terminal status cannot
    # bind or release this newly activated operator command.
    assert manual.observe_statuses([
        ("/tb06/decision_v2-7", 1, 10.1),
        ("/tb06/move_base-OLD", 3, 1.0)], 10.1) is None
    assert manual.active and manual.goal_id is None
    # The fresh move_base-generated simple-goal id owns the override.
    assert manual.observe_statuses([
        ("/tb06/move_base-NEW", 1, 10.2)], 10.2) is None
    assert manual.goal_id == "/tb06/move_base-NEW" and manual.active
    # Other goal ids cannot release it; its own terminal result can.
    assert manual.observe_statuses([
        ("/tb06/decision_v2-8", 3, 10.3)], 10.3) is None
    reason = manual.observe_statuses([
        ("/tb06/move_base-NEW", 3, 10.2)], 12.0)
    assert reason == "move_base-succeeded" and not manual.active
    print("OK13 RViz manual goal binds only its move_base id and blocks until terminal")


def test_manual_goal_arrival_timeout_and_frame_safety():
    manual = ManualGoalOverride("tb12", timeout_sec=0.0)
    manual.activate((1.0, 2.0), "world", 0.0)
    assert manual.update(1000.0, (1.1, 2.0), "tb12/map", 0.30) is None, \
        "不同坐标系不得用数值巧合伪造人工目标到达"
    assert manual.update(1000.0, (1.1, 2.0), "world", 0.30) == "reached"

    manual = ManualGoalOverride("tb12", timeout_sec=5.0)
    manual.activate((9.0, 9.0), "world", 20.0)
    assert manual.update(24.99, (0.0, 0.0), "world", 0.30) is None
    assert manual.update(25.0, (0.0, 0.0), "world", 0.30) == "timeout"
    print("OK14 manual override has frame-safe arrival and optional bounded timeout")


def main():
    test_active_same_goal_is_never_periodically_preempted()
    test_old_goal_callbacks_cannot_pollute_new_goal()
    test_terminal_feedback_and_controlled_retry()
    test_direct_goal_motion_stall_is_edge_triggered()
    test_cancel_handshake_blocks_replacement_until_terminal()
    test_cancel_ack_timeout_is_bounded()
    test_route_stall_holds_current_goal_during_recovery()
    test_route_stall_outside_recovery_uses_cancel_handshake()
    test_low_level_goal_handles_are_independently_filtered()
    test_only_current_accepted_done_releases_goal_handle()
    test_recovery_grace_window()
    test_transition_snapshot_breaks_action_owner_lock_inversion()
    test_manual_goal_override_has_exclusive_lifecycle()
    test_manual_goal_arrival_timeout_and_frame_safety()
    print("\nALL PASS (test_action_goal_tracker)")


if __name__ == "__main__":
    main()
