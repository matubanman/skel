"""state_machine —— 5 态状态机 + 旧版任务优先级(回退恢复任务§5.3/§6.1)。

WAIT_MISSION -> BOUNDARY -> EXPAND -> NORMAL -> REACHED

每 tick 判定顺序(等价迁移旧版 _choose_goal 的高优先级任务事件抢占):
  (1 故障 —— #7 暂缓,不在此)
  (2) 到达任务目标 -> REACHED     —— 【任意运动态 BOUNDARY/EXPAND/NORMAL 全局生效】(旧版 _select_state: d<=tol)
  (3) 目标已被可靠观测 且 存在合法共享骨架路线(admit)-> NORMAL 抢占
      —— 【可从 BOUNDARY / EXPAND 直接进 NORMAL】(旧版 _latch_team_goal_observation 在 boundary/expand 之前)
  (4) 普通转移:WAIT--全队+本车 mission-->BOUNDARY;BOUNDARY--局部遇队友-->EXPAND(补订 C13,唯一)
  (5) 普通执行(在 decision_node)

优先级(2)(3)不改 BOUNDARY 的"遇队友->EXPAND"普通退出,只是更高优先的任务事件。
NORMAL 不自动回 EXPAND(§2.3 禁 auto-EXPAND;admit 由 decision_node 的观测 latch 提供,一旦成立即 sticky)。
【删除】旧 S_ENTRY_SELECT / S_INTERIOR_EXPAND(补订 C12)。纯 Python。
"""


class State(object):
    WAIT_MISSION = 0
    BOUNDARY = 1
    EXPAND = 2
    NORMAL = 3
    REACHED = 4
    NAMES = {0: "WAIT_MISSION", 1: "BOUNDARY", 2: "EXPAND", 3: "NORMAL", 4: "REACHED"}


class StateMachine(object):
    def __init__(self, state=State.WAIT_MISSION):
        self.state = state

    def name(self):
        return State.NAMES[self.state]

    def reset(self):
        self.state = State.WAIT_MISSION

    def advance(self, has_all_missions, has_own_mission,
                met_teammate, admit_normal, reached):
        """按【任务优先级】推进一步;返回 (new_state, changed, reason)。
        admit_normal 由 decision_node 传入(观测 latch ∧ 合法路线,sticky);reached 为全局到达。"""
        s = self.state
        RUN = (State.BOUNDARY, State.EXPAND, State.NORMAL)
        # (2) 全局到达 -> REACHED(任意运动态,最高优先;旧版 _select_state 广泛判定)
        if reached and s in RUN:
            return self._set(State.REACHED, "reached goal (any state) -> REACHED")
        # (3) 目标已观测且存在合法路线 -> 抢占进 NORMAL(可从 BOUNDARY/EXPAND;已 NORMAL 则保持)
        if admit_normal and s in RUN:
            if s != State.NORMAL:
                return self._set(State.NORMAL, "goal observed + route admit -> NORMAL (preempt)")
            return self._set(State.NORMAL, "hold NORMAL (goal admit latched)")
        # (4) 普通转移
        if s == State.WAIT_MISSION:
            if has_all_missions and has_own_mission:
                return self._set(State.BOUNDARY, "all+own missions -> BOUNDARY")
        elif s == State.BOUNDARY:
            if met_teammate:
                return self._set(State.EXPAND, "skeleton connected to teammate -> EXPAND")
        # NORMAL 不自动回 EXPAND(§2.3 禁 auto-EXPAND);REACHED 终态
        return self._set(s, "stay")

    def _set(self, new, reason):
        changed = (new != self.state)
        self.state = new
        return new, changed, reason
