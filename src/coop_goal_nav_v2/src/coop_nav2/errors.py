"""errors —— 固定错误码(§14)+ 统一显式返回结构 ModuleResult(§15)。

设计对应任务书:
- §14:所有模块只能引用本文件的 E_* 常量,禁止在代码内拼接错误码字符串。
- §15:禁止用 `return None` / `return []` / `except: pass` 表示"无法继续";
        统一返回 ModuleResult(ok, value, code, reason, details)。
        正常但为空的结果也必须显式 code=OK_EMPTY,不得靠调用者猜测。

本文件不依赖 rospy —— 纯 Python,可单测。
"""
from dataclasses import dataclass, field

# ============================ 正常码 ============================
OK = "OK"               # 有值、成功
OK_EMPTY = "OK_EMPTY"   # 成功但结果为空(合法,非失败)

# ============================ 输入(§14) ============================
E_INPUT_MAP_MISSING = "E_INPUT_MAP_MISSING"
E_INPUT_MAP_STALE = "E_INPUT_MAP_STALE"
E_INPUT_ODOM_MISSING = "E_INPUT_ODOM_MISSING"
E_INPUT_ODOM_STALE = "E_INPUT_ODOM_STALE"
E_INPUT_MISSION_MISSING = "E_INPUT_MISSION_MISSING"
E_INPUT_SKELETON_MISSING = "E_INPUT_SKELETON_MISSING"
E_INPUT_SKELETON_STALE = "E_INPUT_SKELETON_STALE"

# ============================ 前沿(§14) ============================
E_FRONTIER_DETECTION_FAILED = "E_FRONTIER_DETECTION_FAILED"
E_FRONTIER_EMPTY_BOUNDARY = "E_FRONTIER_EMPTY_BOUNDARY"
E_FRONTIER_OUTPUT_INVALID = "E_FRONTIER_OUTPUT_INVALID"

# ============================ 端口(§14) ============================
E_PORT_DETECTED_NOT_REGISTERED = "E_PORT_DETECTED_NOT_REGISTERED"
E_PORT_UID_CONFLICT = "E_PORT_UID_CONFLICT"
E_PORT_STATE_CONFLICT = "E_PORT_STATE_CONFLICT"
E_PORT_ALIAS_CONFLICT = "E_PORT_ALIAS_CONFLICT"
E_PORT_OPEN_BUT_DETACHED = "E_PORT_OPEN_BUT_DETACHED"
E_PORT_COMMITTED_PORT_LOST = "E_PORT_COMMITTED_PORT_LOST"

# ============================ 骨架图(§14) ============================
E_GRAPH_ROBOT_NOT_ATTACHED = "E_GRAPH_ROBOT_NOT_ATTACHED"
E_GRAPH_PORT_NOT_ATTACHED = "E_GRAPH_PORT_NOT_ATTACHED"
E_GRAPH_GOAL_NOT_ATTACHED = "E_GRAPH_GOAL_NOT_ATTACHED"
E_GRAPH_NO_PATH = "E_GRAPH_NO_PATH"
E_GRAPH_ROUTE_CROSSES_WALL = "E_GRAPH_ROUTE_CROSSES_WALL"
E_GRAPH_COMPONENT_INVALID = "E_GRAPH_COMPONENT_INVALID"

# ============================ 选择器(§14) ============================
E_SELECT_EMPTY_CANDIDATES = "E_SELECT_EMPTY_CANDIDATES"
E_SELECT_GREEDY_FAILED = "E_SELECT_GREEDY_FAILED"
E_SELECT_BELLMAN_FAILED = "E_SELECT_BELLMAN_FAILED"
E_SELECT_BELLMAN_ONLY_FAILED = "E_SELECT_BELLMAN_ONLY_FAILED"

# ============================ 路线与子目标(§14) ============================
E_ROUTE_BUILD_FAILED = "E_ROUTE_BUILD_FAILED"
E_ROUTE_INVALID = "E_ROUTE_INVALID"
E_ROUTE_COMMITTED_LOST = "E_ROUTE_COMMITTED_LOST"
E_SUBGOAL_NO_POINT_ON_ROUTE = "E_SUBGOAL_NO_POINT_ON_ROUTE"
E_SUBGOAL_INVALID = "E_SUBGOAL_INVALID"

# ============================ move_base(§14) ============================
E_MOVEBASE_SERVER_UNAVAILABLE = "E_MOVEBASE_SERVER_UNAVAILABLE"
E_MOVEBASE_ABORTED = "E_MOVEBASE_ABORTED"
E_MOVEBASE_REJECTED = "E_MOVEBASE_REJECTED"
E_MOVEBASE_PREEMPTED_UNEXPECTED = "E_MOVEBASE_PREEMPTED_UNEXPECTED"
E_MOVEBASE_STALLED = "E_MOVEBASE_STALLED"

# ============================ 状态机(§14) ============================
E_STATE_INVALID_TRANSITION = "E_STATE_INVALID_TRANSITION"
E_STATE_EXPAND_PHASE_INVALID = "E_STATE_EXPAND_PHASE_INVALID"
E_STATE_COMMITMENT_INCONSISTENT = "E_STATE_COMMITMENT_INCONSISTENT"

# 严重度(§13.1 FaultRecord.severity 用)
SEV_FATAL = "FATAL"     # 触发闩锁停车
SEV_WARN = "WARN"       # 记录但不停车(仅用于诊断漏斗提示)


@dataclass
class ModuleResult(object):
    """§15:所有可能"无法继续"的模块统一返回它,而不是 None/[]/异常吞掉。"""
    ok: bool
    value: object = None
    code: str = OK
    reason: str = ""
    details: dict = field(default_factory=dict)

    def __bool__(self):
        return self.ok


def ok(value=None, code=OK, reason="", **details):
    """构造成功结果。空但合法用 code=OK_EMPTY。"""
    return ModuleResult(True, value, code, reason, dict(details))


def ok_empty(reason="", **details):
    return ModuleResult(True, None, OK_EMPTY, reason, dict(details))


def fail(code, reason="", value=None, **details):
    """构造失败结果。code 必须来自本文件的 E_* 常量。"""
    return ModuleResult(False, value, code, reason, dict(details))
