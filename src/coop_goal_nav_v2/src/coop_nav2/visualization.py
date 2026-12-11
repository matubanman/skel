"""visualization —— RViz marker 规格构造(纯 Python;decision_node 转成 visualization_msgs)。

设计对应:阶段2 §2 + §十六。产出与 ROS 解耦的 marker 规格(dict),便于单测。
展示:全部前沿、全局端口(OPEN/CLOSED/DEAD 三色)、当前候选、选中端口、参考路线、
move_base 子目标、机器人->骨架挂接连线。
"""
from .port_descriptor import PortState

# 端口三态配色(RGBA)——本车一手观测过的口
PORT_COLOR = {
    PortState.OPEN:   (0.15, 0.85, 0.20, 0.95),   # 绿
    PortState.CLOSED: (0.85, 0.75, 0.10, 0.85),   # 黄
    PortState.DEAD:   (0.80, 0.15, 0.15, 0.85),   # 红
    PortState.UNOBSERVED: (0.5, 0.5, 0.5, 0.5),   # 灰
}

# 队友来源口(本车无一手观测)配色——蓝紫色系,和本车口一眼分开;仍按状态编码
TEAM_PORT_COLOR = {
    PortState.OPEN:   (0.05, 0.70, 0.95, 0.95),   # 青蓝(队友 OPEN)
    PortState.CLOSED: (0.10, 0.45, 0.75, 0.85),   # 暗蓝
    PortState.DEAD:   (0.45, 0.10, 0.60, 0.85),   # 紫
    PortState.UNOBSERVED: (0.4, 0.4, 0.6, 0.5),   # 蓝灰
}


def _m(ns, mid, mtype, color, scale, points=None, pose=None, text=None, frame="world"):
    return dict(ns=ns, id=mid, type=mtype, color=color, scale=scale,
                points=points, pose=pose, text=text, frame=frame)


class Visualizer(object):
    def __init__(self, frame="world", robot_name=None, show_port_labels=False):
        self.frame = frame
        self.robot_name = robot_name   # 用于区分"队友来源口"(本车不在其 observations 里)
        # 端口状态已经由方块颜色表达。历史端口较多时逐口文字会让四车每帧产生数千个
        # TEXT_VIEW_FACING，显著拖慢决策和 RViz；默认关闭，诊断时可用参数临时打开。
        self.show_port_labels = bool(show_port_labels)

    def build(self, frontiers, registry, candidates, selected_port,
              route, subgoal, robot_xy, robot_attach_xy):
        """返回 marker 规格 dict 列表(边界/前沿层;mission_and_target 由 decision_node 照搬原版单独构造)。"""
        specs = []
        # 前沿(全部)—— 蓝点
        for i, f in enumerate(frontiers):
            specs.append(_m("frontiers", i, "sphere", (0.1, 0.4, 0.95, 0.9),
                            0.18, pose=f.position, frame=self.frame))

        # 全局端口三态(本车口=绿黄红;队友来源口=蓝紫系,一眼分开)
        for i, p in enumerate(registry.all_ports()):
            teammate = (self.robot_name is not None and self.robot_name not in p.observations)
            palette = TEAM_PORT_COLOR if teammate else PORT_COLOR
            col = palette.get(p.global_state, (0.5, 0.5, 0.5, 0.6))
            specs.append(_m("ports", i, "cube", col, 0.22, pose=p.position, frame=self.frame))
            if self.show_port_labels:
                label = "%s%s/%s" % ("T " if teammate else "", p.canonical_uid,
                                     PortState.NAMES[p.global_state])
                if teammate:
                    label += " src=%s" % p.source_robot
                specs.append(_m("port_label", i, "text", (1, 1, 1, 0.9), 0.18,
                                pose=(p.position[0], p.position[1] + 0.25),
                                text=label, frame=self.frame))

        # 候选(OPEN∧ATTACHED∧连通)—— 高亮青色圆柱。
        # 比底层 0.22m 端口方块明显，但仍小于 0.44m 粉色选中端口，避免遮挡地图。
        for i, p in enumerate(candidates):
            specs.append(_m("candidates", i, "cylinder", (0.0, 1.0, 1.0, 0.92),
                            0.36, pose=p.position, frame=self.frame))

        # 选中端口 —— 高饱和亮粉柱；比 0.36m 候选柱稍大，但控制在半米内避免遮挡地图。
        if selected_port is not None:
            specs.append(_m("selected", 0, "cylinder", (1.0, 0.05, 0.65, 1.0),
                            0.44, pose=selected_port.position, frame=self.frame))

        # 参考路线
        if route is not None and route.pts:
            specs.append(_m("route", 0, "line_strip", (1.0, 0.9, 0.2, 0.9),
                            0.06, points=list(route.pts), frame=self.frame))

        # move_base 子目标
        if subgoal is not None and subgoal.xy is not None:
            specs.append(_m("subgoal", 0, "sphere", (1.0, 0.2, 0.2, 1.0),
                            0.22, pose=subgoal.xy, frame=self.frame))

        # 机器人 -> 骨架挂接连线
        if robot_xy is not None and robot_attach_xy is not None:
            specs.append(_m("attach", 0, "line_strip", (0.6, 0.6, 0.6, 0.8),
                            0.04, points=[tuple(robot_xy), tuple(robot_attach_xy)],
                            frame=self.frame))
        return specs
