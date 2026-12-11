"""reachability_certificate —— 目标"合法共享骨架路线"认证(route-admit)。

等价迁移旧版 `_goal_connected_via_skeleton` / `_skeleton_route_traversable`(回退恢复任务§5.1/§5.2):
  admit_normal = goal_attached ∧ robot_goal_connected ∧ route_traversable
其中:
  - goal_attached:目标落在其最近骨架节点的【自由盘】内 —— attach_r = max(clr_node+margin, min_radius)。
    这是【clearance 相关、非固定半径】:开阔已扫描区 clr 大 -> 离中轴较远的目标也算挂上(修复旧
    固定 team_goal_observed_radius 漏掉离轴目标);窄通道 clr 小 -> 收紧。距离无关。
  - robot_goal_connected:机器人挂接节点与目标节点在合并骨架【同一连通分量】。
  - route_traversable:合并骨架路线【逐跳自由盘重叠】(dist(a,b) <= clr_a+clr_b+margin),
    否决 grid-snap/漂移造成"很近但隔着墙"的假连通。替代旧 v2 的"路径 min-clearance≥0.12"硬门
    (那会在窄迷宫里 0.10↔0.12 抖动 -> NORMAL↔EXPAND 横跳)。

注:route-admit 只是进 NORMAL 的一半条件;另一半"目标已被可靠观测"(本车直视 OR 队友经骨架)
的 latch 在 decision_node(§5.2 两条件分离)。本模块纯 Python。
"""
import math


class ReachabilityCertificate(object):
    __slots__ = ("goal_attached", "robot_goal_connected", "route_traversable",
                 "admit_normal", "goal_node", "attach_disk", "reason")

    def __init__(self, goal_attached, robot_goal_connected, route_traversable,
                 goal_node=None, reason="", attach_disk=0.0):
        self.goal_attached = goal_attached
        self.robot_goal_connected = robot_goal_connected
        self.route_traversable = route_traversable
        self.admit_normal = bool(goal_attached and robot_goal_connected and route_traversable)
        self.goal_node = goal_node
        self.attach_disk = attach_disk
        self.reason = reason

    def __repr__(self):
        return "Cert(admit=%s attach=%s conn=%s trav=%s | %s)" % (
            self.admit_normal, self.goal_attached, self.robot_goal_connected,
            self.route_traversable, self.reason)


class GoalReachabilityCertifier(object):
    def __init__(self, attach_radius_m=1.5, goal_attach_min_radius_m=0.8,
                 goal_attach_margin_m=0.25, disk_overlap_margin_m=0.20):
        self.attach_radius_m = float(attach_radius_m)              # 机器人挂接骨架半径
        self.goal_attach_min_radius_m = float(goal_attach_min_radius_m)  # 目标自由盘半径下限
        self.goal_attach_margin_m = float(goal_attach_margin_m)    # 目标自由盘余量
        self.disk_overlap_margin_m = float(disk_overlap_margin_m)  # 逐跳自由盘重叠余量

    def check(self, graph, robot_node, goal_xy):
        if robot_node is None or goal_xy is None:
            return ReachabilityCertificate(False, False, False, None, "no robot_node/goal")
        gnode, gd = graph.nearest_node(goal_xy, max_r=1e9)          # 取真实最近节点(不预先卡半径)
        if gnode is None:
            return ReachabilityCertificate(False, False, False, None, "empty graph")
        clr_g = graph.node_clearance(gnode)
        attach_r = max(clr_g + self.goal_attach_margin_m, self.goal_attach_min_radius_m)
        if gd > attach_r:
            return ReachabilityCertificate(
                False, False, False, None,
                "goal off-skeleton (gd=%.2f>disk=%.2f clr=%.2f)" % (gd, attach_r, clr_g),
                attach_disk=attach_r)
        if not graph.connected(robot_node, gnode):
            return ReachabilityCertificate(True, False, False, gnode,
                                           "goal node not in robot component", attach_disk=attach_r)
        path = graph.shortest_path(robot_node, gnode)
        trav = self._route_traversable(graph, path)
        reason = ("admit(disk-attach %.2f + route traversable)" % attach_r) if trav else \
                 "route disks not overlapping (near-but-wall-between?)"
        return ReachabilityCertificate(True, True, trav, gnode, reason, attach_disk=attach_r)

    def _route_traversable(self, graph, path):
        """逐跳自由盘重叠(旧版 _skeleton_route_traversable);0-clearance 视作无数据(合并/桥接
        节点常编码为 0),此时信任 merger 建边不据此否决,避免误杀。"""
        m = self.disk_overlap_margin_m
        for i in range(1, len(path)):
            a, b = path[i - 1], path[i]
            xa, xb = graph.node_xy(a), graph.node_xy(b)
            d = math.hypot(xa[0] - xb[0], xa[1] - xb[1])
            ca, cb = graph.node_clearance(a), graph.node_clearance(b)
            if ca > 0.0 and cb > 0.0 and d > ca + cb + m:
                return False       # 两端都有 clearance 数据且明显不重叠 = 假连通(隔墙)
        return True
