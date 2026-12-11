"""route_builder —— 三态参考路线构造(BOUNDARY/EXPAND/NORMAL 共用一套骨架路线来源)。

设计对应:阶段2 §2 `route_builder.RouteBuilder` + §十(三态路线来源)。纯 Python。
  - BOUNDARY:本车已知空间到前沿安全点(此处给直线 route,执行器夹取到可达;
              前沿在检测层已保证 4-连通可达)。
  - EXPAND  :共享骨架 从机器人挂接节点 -> 端口锚节点 的路径 + 端口安全点末端。
  - NORMAL  :共享骨架 从机器人挂接节点 -> 目标锚节点 的路径 + 目标段。
三态输出统一 Route,交由同一个 RouteConstrainedSubgoalExecutor 执行(补订 C8)。
"""
import math


class Route(object):
    __slots__ = ("pts", "source", "promise_uid", "goal_node")

    def __init__(self, pts, source, promise_uid=None, goal_node=None):
        self.pts = pts              # world 折线 [(x,y),...]
        self.source = source        # "boundary" | "expand" | "normal"
        self.promise_uid = promise_uid
        self.goal_node = goal_node

    def __repr__(self):
        return "Route(%s pts=%d promise=%s)" % (self.source, len(self.pts), self.promise_uid)


class NormalRouteCommitment(object):
    """保存进入 NORMAL 时已经通过连通性证书的完整骨架路线。

    融合骨架会随各车局部图更新而短暂拆分。此时新一帧可能构造出空路线，
    但不能用它覆盖上一帧已经验证并正在执行的路线，否则机器人会在 NORMAL
    中失去子目标并停车。承诺只在任务变化、到达或明确重规划成功时替换/清除。
    """
    def __init__(self):
        self._route = None
        # A failure may be an edge (for example no reachable safe subgoal
        # after a timeout) while the merged topology is temporarily
        # disconnected.  Keep the replan request latched so a valid route that
        # appears on a later tick can still replace the old commitment.
        self._replan_required = False

    @staticmethod
    def _valid(route):
        return route is not None and route.source == "normal" and len(route.pts) >= 2

    def acquire(self, route):
        """仅在尚无承诺时接收有效路线；空路线永远不能覆盖已有承诺。"""
        if self._route is None and self._valid(route):
            self._route = route
            self._replan_required = False
        return self._route

    def replace(self, route, robot_xy=None, max_reverse_deg=120.0,
                min_improvement_m=0.5, parallel_m=0.5):
        """明确重规划成功后替换；失败时保留旧路线。

        A refreshed merged skeleton can offer a path that leaves the robot in
        the opposite direction to the committed one (observed as a back-and-
        forth patrol in office/tb08).  Reject such a replacement: the old
        route stays committed until a forward-consistent path appears.

        It can also offer a *parallel duplicate branch* of the same corridor
        (different robots' skeletons are 0.2--0.5 m apart).  Switching to such
        a branch does not make progress but resets the executor's look-ahead
        projection, which was the other half of the office patrol.  Therefore
        a geometrically near-identical route is accepted only when it is at
        least ``min_improvement_m`` shorter; real detours around a blocked wall
        diverge by more than ``parallel_m`` and are still accepted.
        """
        if not self._valid(route):
            return False
        if robot_xy is not None and self._valid(self._route):
            old_dir = self._direction_near(self._route, robot_xy)
            new_dir = self._direction_near(route, robot_xy)
            if old_dir is not None and new_dir is not None:
                dot = (old_dir[0] * new_dir[0] + old_dir[1] * new_dir[1])
                if dot < math.cos(math.radians(max_reverse_deg)):
                    return False
            old_len = self._remaining_length(self._route, robot_xy)
            new_len = self._remaining_length(route, robot_xy)
            lateral = max(
                self._mean_lateral_distance(self._route, route),
                self._mean_lateral_distance(route, self._route))
            if (math.isfinite(old_len) and math.isfinite(new_len) and
                    lateral <= parallel_m and
                    new_len >= old_len - min_improvement_m):
                return False
        self._route = route
        self._replan_required = False
        return True

    @staticmethod
    def _remaining_length(route, robot_xy):
        """Polyline length from the point nearest to the robot to the end."""
        pts = route.pts if route is not None else None
        if not pts or len(pts) < 2:
            return float("inf")
        i = min(range(len(pts)),
                key=lambda k: math.hypot(pts[k][0] - robot_xy[0],
                                         pts[k][1] - robot_xy[1]))
        total = 0.0
        for k in range(i, len(pts) - 1):
            total += math.hypot(pts[k + 1][0] - pts[k][0],
                                pts[k + 1][1] - pts[k][1])
        return total

    @staticmethod
    def _mean_lateral_distance(route_a, route_b):
        """Mean nearest-point distance from route_a samples to route_b."""
        a = route_a.pts if route_a is not None else None
        b = route_b.pts if route_b is not None else None
        if not a or not b:
            return float("inf")
        stride = max(1, len(a) // 60)
        samples = a[::stride]
        total = 0.0
        for p in samples:
            total += min(math.hypot(p[0] - q[0], p[1] - q[1]) for q in b)
        return total / float(len(samples))

    @staticmethod
    def _direction_near(route, robot_xy):
        """Unit direction of the route at the point nearest to the robot."""
        pts = route.pts if route is not None else None
        if not pts or len(pts) < 2:
            return None
        i = min(range(len(pts)),
                key=lambda k: math.hypot(pts[k][0] - robot_xy[0],
                                         pts[k][1] - robot_xy[1]))
        j = min(i + 1, len(pts) - 1)
        if j == i:
            i = max(0, j - 1)
        dx = pts[j][0] - pts[i][0]
        dy = pts[j][1] - pts[i][1]
        n = math.hypot(dx, dy)
        if n <= 1e-6:
            return None
        return (dx / n, dy / n)

    def mark_failed(self):
        self._replan_required = True

    def needs_replan(self):
        return self._replan_required

    def current(self):
        return self._route

    def clear(self):
        self._route = None
        self._replan_required = False


class RouteBuilder(object):
    def __init__(self, resample_step_m=0.25):
        self.step = float(resample_step_m)

    # ---------- 三态来源 ----------
    def boundary_route(self, robot_xy, frontier_safe_xy):
        return Route([tuple(robot_xy), tuple(frontier_safe_xy)], "boundary")

    def expand_route(self, graph, robot_node, port):
        pts = self._skeleton_xy(graph, robot_node, port.anchor_node_id)
        safe = port.safe_position or port.position
        if not pts:
            pts = [graph.node_xy(robot_node)] if graph.node_exists(robot_node) else []
        pts = pts + [tuple(safe)]
        return Route(pts, "expand", promise_uid=port.canonical_uid)

    def normal_route(self, graph, robot_node, goal_node, goal_xy):
        pts = self._skeleton_xy(graph, robot_node, goal_node)
        if not pts:
            # 不连通时绝不能伪造“机器人挂接点 -> 目标”的直线并冒充骨架路线。
            return Route([], "normal", goal_node=goal_node)
        return Route(pts + [tuple(goal_xy)], "normal", goal_node=goal_node)

    def normal_topology_route(self, graph, robot_node, goal_xy):
        """以融合骨架拓扑引导到目标，不要求目标本身落在骨架自由盘内。

        队友已明确扫描到目标时，目标可能位于走廊中轴骨架侧方。此处选择目标最近的
        且与机器人连通的拓扑节点，沿骨架取得分支序列，最后追加真实目标点；实际
        move_base 子目标由执行器在拓扑走廊附近的已知可达自由空间中选择。
        """
        if robot_node is None or goal_xy is None:
            return Route([], "normal")
        goal_node, _ = graph.nearest_node(goal_xy, max_r=1e9)
        if goal_node is None or not graph.connected(robot_node, goal_node):
            return Route([], "normal", goal_node=goal_node)
        pts = self._skeleton_xy(graph, robot_node, goal_node)
        if not pts:
            return Route([], "normal", goal_node=goal_node)
        return Route(pts + [tuple(goal_xy)], "normal", goal_node=goal_node)

    # ---------- 骨架节点路径 -> xy ----------
    def _skeleton_xy(self, graph, src_node, dst_node):
        if src_node is None or dst_node is None:
            return []
        path = graph.shortest_path(src_node, dst_node)
        return [graph.node_xy(n) for n in path]

    # ---------- 重采样(供执行器进度/前视) ----------
    def resample(self, pts):
        if not pts:
            return []
        out = [tuple(pts[0])]
        for i in range(1, len(pts)):
            a, b = out[-1], pts[i]
            seg = math.hypot(b[0] - a[0], b[1] - a[1])
            if seg < 1e-9:
                continue
            n = max(1, int(math.ceil(seg / self.step)))
            for k in range(1, n + 1):
                t = float(k) / n
                out.append((a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t))
        return out
