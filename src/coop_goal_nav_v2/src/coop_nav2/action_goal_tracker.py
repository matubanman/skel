"""ROS-free execution state used by the move_base action adapter.

Action callbacks are asynchronous.  A callback belonging to a preempted goal
may therefore arrive after a newer goal has already become active.  This
tracker gives every send a monotonically increasing token and accepts
callbacks only for the current token.

The tracker deliberately treats the interval between ``send_goal`` and the
``active_cb`` as active.  Otherwise a fast decision loop can send the same goal
again before actionlib has had time to acknowledge the first one.

An explicit stall cancellation is a two-phase operation: no replacement goal
may be sent until the old goal reaches a terminal state, or a bounded
acknowledgement timeout expires.  This prevents cancel/send races in
``move_base`` while still recovering if an action server drops the terminal
notification.
"""
import math

from coop_nav2.subgoal_executor import Feedback


class ActionGoalTracker(object):
    """Thread-compatible state container; its owner supplies the lock."""

    _FAILED = (Feedback.ABORTED, Feedback.REJECTED, Feedback.LOST)

    def __init__(self, cancel_ack_timeout_sec=2.0, cancel_quiet_sec=0.25):
        self._token = 0
        self.target = None
        self.sent_at = None
        self.feedback = Feedback.NONE
        self.in_flight = False
        self.cancel_ack_timeout_sec = max(0.0, float(cancel_ack_timeout_sec))
        self.cancel_quiet_sec = max(0.0, float(cancel_quiet_sec))
        self.cancel_pending = False
        self.cancel_requested_at = None
        self._quiet_until = None
        self.cancel_timeout_count = 0
        self.hold_preemptions = False

    @property
    def token(self):
        return self._token

    def should_send(self, target, now, update_min_m, failure_retry_sec):
        """Return whether an action goal should be sent.

        A materially changed target may preempt immediately.  An unchanged
        target is never resent while pending/active or after success.  A failed
        target may be retried, but only after the configured recovery interval.
        """
        now = float(now)
        self._refresh_cancel_timeout(now)
        if self.cancel_pending:
            return False
        if self._quiet_until is not None and now < self._quiet_until:
            return False
        if self.hold_preemptions and self.in_flight:
            return False
        if self.target is None:
            return True
        dx = float(target[0]) - self.target[0]
        dy = float(target[1]) - self.target[1]
        same = (dx * dx + dy * dy) ** 0.5 < max(0.0, float(update_min_m))
        if not same:
            return True
        if self.in_flight or self.feedback == Feedback.SUCCEEDED:
            return False
        if self.feedback in self._FAILED:
            if self.sent_at is None:
                return True
            return (now - self.sent_at) >= max(0.0, float(failure_retry_sec))
        # A current action with no terminal result is conservatively considered
        # owned by move_base; do not create a needless preemption cycle.
        return False

    def begin(self, target, now):
        """Record a new send and return the callback token for that goal."""
        self._token += 1
        self.target = (float(target[0]), float(target[1]))
        self.sent_at = float(now)
        self.feedback = Feedback.ACTIVE  # includes actionlib PENDING
        self.in_flight = True
        self.cancel_pending = False
        self.cancel_requested_at = None
        self._quiet_until = None
        self.hold_preemptions = False
        return self._token

    def mark_active(self, token):
        if token != self._token:
            return False
        self.feedback = Feedback.ACTIVE
        self.in_flight = True
        return True

    def mark_done(self, token, status, now=None):
        """Apply an actionlib GoalStatus value if it belongs to this goal."""
        if token != self._token:
            return False
        self.in_flight = False
        self.feedback = self._feedback_from_status(status, terminal=True)
        self.hold_preemptions = False
        if self.cancel_pending:
            self.cancel_pending = False
            self.cancel_requested_at = None
            if now is not None:
                self._quiet_until = float(now) + self.cancel_quiet_sec
        return True

    def mark_current_status(self, status, now=None):
        """Fallback for ``move_base/status`` when actionlib is unavailable."""
        self.feedback = self._feedback_from_status(status, terminal=False)
        self.in_flight = int(status) in (0, 1, 6, 7)
        if not self.in_flight:
            self.hold_preemptions = False
        if not self.in_flight and self.cancel_pending:
            self.cancel_pending = False
            self.cancel_requested_at = None
            if now is not None:
                self._quiet_until = float(now) + self.cancel_quiet_sec

    def mark_send_failed(self, token):
        if token != self._token:
            return False
        self.feedback = Feedback.LOST
        self.in_flight = False
        self.cancel_pending = False
        self.cancel_requested_at = None
        self.hold_preemptions = False
        return True

    def hold_until_terminal(self):
        """Keep the current action goal until move_base reports a terminal state.

        Route-executor stall observations use this instead of interrupting a
        recovery behaviour.  It only suppresses changed-target preemption; it
        does not fabricate feedback or alter the current target.
        """
        if not self.in_flight:
            return False
        self.hold_preemptions = True
        return True

    def request_cancel(self, now):
        """Begin a cancel/ack handshake for the current action goal.

        Returns ``False`` if there is no action goal to cancel.  The current
        token deliberately remains valid so its terminal transition can close
        the handshake.
        """
        if not self.in_flight:
            return False
        if not self.cancel_pending:
            self.cancel_pending = True
            self.cancel_requested_at = float(now)
        return True

    def mark_cancel_failed(self, now):
        """Release a handshake when publishing the cancel itself failed."""
        self.cancel_pending = False
        self.cancel_requested_at = None
        self.in_flight = False
        self.feedback = Feedback.LOST
        self._quiet_until = float(now) + self.cancel_quiet_sec
        self.hold_preemptions = False

    def invalidate(self, clear_target=True):
        """Make all outstanding callbacks stale (mission change/cancellation)."""
        self._token += 1
        self.in_flight = False
        self.feedback = Feedback.NONE
        self.cancel_pending = False
        self.cancel_requested_at = None
        self._quiet_until = None
        self.hold_preemptions = False
        if clear_target:
            self.target = None
            self.sent_at = None

    def _refresh_cancel_timeout(self, now):
        if not self.cancel_pending or self.cancel_requested_at is None:
            return False
        if (float(now) - self.cancel_requested_at) < self.cancel_ack_timeout_sec:
            return False
        self.cancel_pending = False
        self.cancel_requested_at = None
        self.in_flight = False
        self.feedback = Feedback.LOST
        self._quiet_until = float(now) + self.cancel_quiet_sec
        self.hold_preemptions = False
        self.cancel_timeout_count += 1
        return True

    @staticmethod
    def _feedback_from_status(status, terminal=False):
        status = int(status)
        if status in (0, 1, 6, 7):  # PENDING/ACTIVE/PREEMPTING/RECALLING
            return Feedback.ACTIVE
        if status == 3:
            return Feedback.SUCCEEDED
        if status == 4:
            return Feedback.ABORTED
        if status == 5:
            return Feedback.REJECTED
        if status == 9:
            return Feedback.LOST
        if terminal and status in (2, 8):  # unexpected external preempt/recall
            return Feedback.LOST
        return Feedback.NONE


class ManualGoalOverride(object):
    """ROS-free ownership gate for RViz ``move_base_simple/goal`` commands.

    The simple-goal subscriber inside ``move_base`` creates an action whose
    goal id belongs to ``/<robot>/move_base`` rather than to the decision
    node.  This tracker binds only that external id and keeps the algorithm
    blocked until the manual action terminates, reaches its target in the same
    frame, or is explicitly released.  A disabled timeout (zero) means that a
    human command can never lose priority merely because it is taking a long
    time.
    """

    _ACTIVE = (0, 1, 6, 7)       # PENDING/ACTIVE/PREEMPTING/RECALLING
    _TERMINAL = (2, 3, 4, 5, 8, 9)
    _STATUS_NAMES = {
        2: "preempted", 3: "succeeded", 4: "aborted",
        5: "rejected", 8: "recalled", 9: "lost",
    }

    def __init__(self, robot, timeout_sec=0.0, status_stamp_slop_sec=0.25):
        self.robot = str(robot).strip("/")
        self.timeout_sec = max(0.0, float(timeout_sec))
        self.status_stamp_slop_sec = max(0.0, float(status_stamp_slop_sec))
        self.active = False
        self.target = None
        self.target_frame = ""
        self.started_at = None
        self.goal_id = None
        self.last_reason = None

    def activate(self, target, target_frame, now):
        self.active = True
        self.target = (float(target[0]), float(target[1]))
        self.target_frame = str(target_frame or "").strip("/")
        self.started_at = float(now)
        self.goal_id = None
        self.last_reason = None

    def update(self, now, robot_xy=None, robot_frame="", reached_tol_m=0.30):
        """Return an end reason, or ``None`` while manual ownership remains."""
        if not self.active:
            return None
        now = float(now)
        if (self.timeout_sec > 0.0 and self.started_at is not None
                and (now - self.started_at) >= self.timeout_sec):
            return self.release("timeout")
        frame = str(robot_frame or "").strip("/")
        if (robot_xy is not None and self.target is not None
                and self.target_frame and self.target_frame == frame
                and math.hypot(float(robot_xy[0]) - self.target[0],
                               float(robot_xy[1]) - self.target[1])
                    <= max(0.0, float(reached_tol_m))):
            return self.release("reached")
        return None

    def observe_statuses(self, statuses, now):
        """Consume ``(goal_id, status, stamp_sec)`` tuples.

        A fresh ACTIVE/PENDING status is required before binding an id.  This
        prevents a retained terminal entry for an older RViz goal from ending
        a newly activated override before move_base has registered it.
        """
        if not self.active or self.started_at is None:
            return None
        prefix = "/%s/move_base" % self.robot
        eligible = []
        for goal_id, status, stamp in statuses:
            gid = str(goal_id or "")
            normalized = gid if gid.startswith("/") else "/" + gid
            if not normalized.startswith(prefix):
                continue
            stamp = float(stamp or 0.0)
            if stamp < (self.started_at - self.status_stamp_slop_sec):
                continue
            eligible.append((stamp, gid, int(status)))
        if self.goal_id is None:
            active = [entry for entry in eligible if entry[2] in self._ACTIVE]
            if not active:
                return None
            _, self.goal_id, _ = max(active, key=lambda entry: entry[0])
        matching = [entry for entry in eligible if entry[1] == self.goal_id]
        if not matching:
            return None
        _, _, status = max(matching, key=lambda entry: entry[0])
        if status in self._TERMINAL:
            return self.release("move_base-" + self._STATUS_NAMES.get(status, "terminal"))
        return None

    def release(self, reason="operator-release"):
        if not self.active:
            return None
        self.active = False
        self.last_reason = str(reason)
        return self.last_reason


class MotionStallWatchdog(object):
    """Edge-triggered physical-motion watchdog for direct action goals.

    Route-following goals are watched by ``RouteConstrainedSubgoalExecutor``.
    Direct NORMAL goals bypass that executor, so they need the same protection
    against an action that remains ACTIVE while the base is motionless.
    """

    def __init__(self, stall_sec=5.0, move_m=0.5):
        self.stall_sec = max(0.0, float(stall_sec))
        self.move_m = max(0.0, float(move_m))
        self._ref_xy = None
        self._ref_t = None

    def update(self, active, robot_xy, now):
        if not active or robot_xy is None:
            self.reset()
            return False
        xy = (float(robot_xy[0]), float(robot_xy[1]))
        now = float(now)
        if self._ref_xy is None:
            self._ref_xy, self._ref_t = xy, now
            return False
        if math.hypot(xy[0] - self._ref_xy[0], xy[1] - self._ref_xy[1]) >= self.move_m:
            self._ref_xy, self._ref_t = xy, now
            return False
        if (now - self._ref_t) >= self.stall_sec:
            self._ref_xy, self._ref_t = xy, now
            return True
        return False

    def reset(self):
        self._ref_xy = None
        self._ref_t = None


class RecoveryGraceWindow(object):
    """Suppress local stall cancellation shortly after move_base recovery.

    ``move_base`` recovery behaviours intentionally stop or rotate the robot.
    Treating that interval as an independent execution stall causes nested
    cancel/retry cycles.  The ROS layer calls :meth:`note` on every
    ``recovery_status`` message and queries :meth:`active` from its control
    loop; keeping this class ROS-free makes the timing contract testable.
    """

    def __init__(self, grace_sec=25.0):
        self.grace_sec = max(0.0, float(grace_sec))
        self.last_at = None
        self.last_name = None

    def note(self, now, name=None):
        self.last_at = float(now)
        self.last_name = name

    def active(self, now):
        return (self.last_at is not None
                and (float(now) - self.last_at) < self.grace_sec)

    def remaining(self, now):
        if not self.active(now):
            return 0.0
        return max(0.0, self.grace_sec - (float(now) - self.last_at))

    def reset(self):
        self.last_at = None
        self.last_name = None


def should_hold_stalled_route(recovery_grace_active):
    """Return whether a stalled route goal must be left with ``move_base``.

    Holding a goal is only useful while ``move_base`` is inside the bounded
    grace window opened by a recovery-status event.  Outside that window an
    ACTIVE goal may otherwise live forever (TEB's internal oscillation mode
    does not publish ``RecoveryStatus``), so the ROS adapter must use its
    normal cancel/terminal-ACK/quiet/retry handshake instead.
    """
    return bool(recovery_grace_active)


def apply_goal_handle_transition(tracker, token, goal_handle,
                                 active_comm_state, done_comm_state, now):
    """Consume one low-level ActionClient transition (mock-friendly helper).

    Returns ``(kind, accepted, comm_state, goal_status)``.  Intermediate
    communication states are intentionally ignored; ``move_base`` owns their
    progression and the tracker only needs ACTIVE plus the terminal result.
    """
    comm_state = goal_handle.get_comm_state()
    if comm_state == active_comm_state:
        return ("active", tracker.mark_active(token), comm_state, None)
    if comm_state == done_comm_state:
        status = goal_handle.get_goal_status()
        return ("done", tracker.mark_done(token, status, now=now),
                comm_state, status)
    return ("intermediate", True, comm_state, None)


def snapshot_goal_handle_transition(token, goal_handle,
                                    active_comm_state, done_comm_state, now):
    """Capture an actionlib transition without taking the owner's lock.

    ``actionlib`` invokes the user transition callback while holding the goal's
    internal ``CommStateMachine.mutex``.  A decision tick may simultaneously
    hold its own state lock and call ``ClientGoalHandle.cancel()``, which needs
    that same actionlib mutex.  Taking the decision lock directly in the
    callback therefore creates the classic AB/BA deadlock.

    This helper only reads the callback-owned goal state and returns an
    immutable snapshot.  The ROS adapter can enqueue it and apply it under the
    decision lock on the next tick, after actionlib has released its mutex.
    """
    comm_state = goal_handle.get_comm_state()
    status = (goal_handle.get_goal_status()
              if comm_state == done_comm_state else None)
    return (int(token), goal_handle, comm_state, status, float(now))


def apply_goal_transition_snapshot(tracker, snapshot,
                                   active_comm_state, done_comm_state):
    """Apply a captured transition without calling back into actionlib."""
    token, goal_handle, comm_state, status, now = snapshot
    if comm_state == active_comm_state:
        return ("active", tracker.mark_active(token), comm_state, None,
                goal_handle)
    if comm_state == done_comm_state:
        return ("done", tracker.mark_done(token, status, now=now),
                comm_state, status, goal_handle)
    return ("intermediate", True, comm_state, None, goal_handle)


def release_current_goal_handle(current_handle, callback_handle,
                                kind, accepted):
    """Drop the owner's strong reference after its current goal is DONE.

    The low-level actionlib manager stores goal state machines as weak
    references.  Keeping a completed ``ClientGoalHandle`` in the ROS adapter
    therefore keeps the DONE state machine alive and lets duplicate/late
    result publications reach it.  Only the accepted DONE transition for the
    currently owned handle may release that reference; a stale older goal
    must never clear a newer handle.
    """
    if kind == "done" and accepted and current_handle == callback_handle:
        return None
    return current_handle
