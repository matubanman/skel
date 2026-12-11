#!/usr/bin/env python3
"""decision_node —— v2 主决策节点(薄 ROS 壳)。

设计对应:阶段2 §2 `decision_node.DecisionNode` + §7 数据流。
职责:建 pub/sub、每 tick 取位姿 -> 喂各纯算法库 -> 发 move_base 子目标 / 端口 / 意图 / viz。
算法全在 coop_goal_nav_v2.* 库里(可脱 ROS 单测);本文件只做编排与 ROS 类型转换。

move_base 反馈(补订#8):优先 actionlib ActionClient(MoveBaseAction)独立 goal handle;
不可用则订阅 move_base/status。库层 subgoal_executor 只消费 Feedback 枚举。

注意:本文件依赖 catkin 生成的 coop_goal_nav_v2.msg(Port/PortArray/RobotIntent),
需先 catkin_make 再 roslaunch;py_compile 仅检查语法。
"""
import math
import os
import queue
import sys
import threading
import collections
# 纯算法库 coop_nav2 未经 catkin_python_setup 安装 -> 运行时自加本包 src 路径。
sys.path.insert(0, os.path.join(os.path.dirname(os.path.realpath(__file__)), "..", "src"))

import numpy as np
import rospy
import tf2_ros
from std_msgs.msg import Header, Empty
from geometry_msgs.msg import PoseStamped, PoseArray, Pose, Point, Quaternion, Twist
from nav_msgs.msg import OccupancyGrid, Odometry
from actionlib_msgs.msg import GoalID, GoalStatusArray
from visualization_msgs.msg import Marker, MarkerArray

# 消息包(catkin 生成,名为 coop_goal_nav_v2)
from coop_goal_nav_v2.msg import (CompactGraph, Port as PortMsg, PortArray,
                                  PortScoreArray, RobotIntent)

# 纯算法库(独立包名 coop_nav2)
from coop_nav2.map_utils import MapView, RigidTransform2D, WorldMapView
from coop_nav2.graph_model import GraphModel
from coop_nav2.frontier_detector import FrontierDetector
from coop_nav2.port_registry import PortRegistry
from coop_nav2.boundary_controller import BoundaryController, BoundaryConfig
from coop_nav2.bellman_selector import BellmanSelector, BellmanConfig
from coop_nav2.joint_port_assignment import ScoreRow, SnapshotUnavailable
from coop_nav2.joint_assignment_coordinator import JointAssignmentCoordinator
from coop_nav2.reachability_certificate import GoalReachabilityCertifier
from coop_nav2.route_builder import RouteBuilder, Route, NormalRouteCommitment
from coop_nav2.expand_controller import ExpandController, ExpandConfig, ExpandPhase
from coop_nav2.subgoal_executor import (RouteConstrainedSubgoalExecutor,
                                        ExecutorConfig, Feedback, Subgoal,
                                        subgoal_dispatchable)
from coop_nav2.action_goal_tracker import (ActionGoalTracker, ManualGoalOverride,
                                           MotionStallWatchdog,
                                           RecoveryGraceWindow,
                                           apply_goal_transition_snapshot,
                                           release_current_goal_handle,
                                           snapshot_goal_handle_transition,
                                           should_hold_stalled_route)
from coop_nav2.cooperation_manager import CooperationManager
from coop_nav2.assist_controller import AssistController, AssistConfig
from coop_nav2.expand_candidate_gate import ExpandCandidateGate, ExpandCandidateGateConfig
from coop_nav2.state_machine import StateMachine, State
from coop_nav2.visualization import Visualizer
from coop_nav2.port_descriptor import PortState, AttachmentState
from coop_nav2.arrival_monitor import (reached_by_point_or_segment,
                                       select_arrival_pose)
from coop_nav2.compact_codec import (CompactCodecError, decode_global_raw,
                                     decode_local_raw, decompress_payload)

_MARKER_TYPE = {"sphere": Marker.SPHERE, "cube": Marker.CUBE, "cylinder": Marker.CYLINDER,
                "line_strip": Marker.LINE_STRIP, "text": Marker.TEXT_VIEW_FACING}


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _quaternion_yaw(q):
    """Return planar yaw from an object exposing ROS quaternion fields."""
    return math.atan2(
        2.0 * (q.w * q.z + q.x * q.y),
        1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class DecisionNode(object):
    def __init__(self):
        rospy.init_node("decision_node_v2")
        self.robot = rospy.get_param("~robot_name", "tb06")
        self.robots = rospy.get_param("~robots", "tb06 tb08 tb10 tb12").split()
        self._goal_bit = (1 << self.robots.index(self.robot)) if self.robot in self.robots else 0
        self.frame = rospy.get_param("~world_frame", "world")
        self.compact_comm_enable = _as_bool(
            rospy.get_param("~compact_comm_enable", True))
        self.rate_hz = rospy.get_param(
            "~visualization/publish_rate_hz", rospy.get_param("~publish_rate", 5.0))

        # ---- 库模块(参数按 8 组读取)----
        self.detector = FrontierDetector(
            min_area_cells=rospy.get_param("~frontier/min_area_cells", 4),
            min_length_m=rospy.get_param("~frontier/min_length_m", 0.40),
            min_unknown_contact_cells=rospy.get_param("~frontier/min_unknown_contact_cells", 2),
            min_obstacle_dist_m=rospy.get_param("~frontier/min_obstacle_dist_m", 0.35),
            inset_m=rospy.get_param("~frontier/inset_m", 0.35))
        self.registry = PortRegistry(
            self.robot,
            assoc_radius_m=rospy.get_param("~port_registry/assoc_radius_m", 0.6),
            match_dir_tol_deg=rospy.get_param("~port_registry/match_dir_tol_deg", 45.0),
            reopen_on_firsthand_open=rospy.get_param("~port_registry/reopen_on_firsthand_open", False))
        # BOUNDARY 分侧顺时针扫描:照搬 v1 _boundary_filter_and_score_frontiers 软评分选点(不遇死胡同不折返)
        _side = self.robots.index(self.robot) if self.robot in self.robots else 0
        self.bctl = BoundaryController(BoundaryConfig(
            w_progress=rospy.get_param("~boundary/w_progress", 3.0),
            w_alignment=rospy.get_param("~boundary/w_alignment", 2.0),
            w_band=rospy.get_param("~boundary/w_band", 1.2),
            band_excess_penalty=rospy.get_param("~boundary/band_excess_penalty", 0.8),
            w_distance=rospy.get_param("~boundary/w_distance", 0.25),
            w_area=rospy.get_param("~boundary/w_area", 0.05),
            boundary_band_m=rospy.get_param("~boundary/boundary_band_m", 1.6),
            turnback_enable=rospy.get_param("~boundary/turnback_enable", True),
            turnback_angle_deg=rospy.get_param("~boundary/turnback_angle_deg", 120.0),
            turnback_min_dist_m=rospy.get_param("~boundary/turnback_min_dist_m", 0.8),
            waypoint_step_m=rospy.get_param("~boundary/waypoint_step_m", 1.4)),
            side_id=_side,                       # tb06=0下 tb08=1右 tb10=2上 tb12=3左(顺时针)
            arena=(rospy.get_param("~boundary/arena_x_min", -13.5),
                   rospy.get_param("~boundary/arena_x_max", 12.45),
                   rospy.get_param("~boundary/arena_y_min", -13.0),
                   rospy.get_param("~boundary/arena_y_max", 13.15)))
        self.selector = BellmanSelector(BellmanConfig(
            select_mode=rospy.get_param("~bellman/select_mode", "greedy"),
            joint_reward_model=rospy.get_param("~bellman/joint_reward_model", "legacy"),
            route_unknown_penalty=rospy.get_param("~bellman/route_unknown_penalty", 0.30),
            route_cell_size_m=rospy.get_param("~bellman/route_cell_size_m", 0.20),
            route_cache_sec=rospy.get_param("~bellman/route_cache_sec", 1.0),
            route_probe_distance_m=rospy.get_param("~bellman/route_probe_distance_m", 0.50),
            route_reference_min_m=rospy.get_param("~bellman/route_reference_min_m", 1.0),
            route_temperature=rospy.get_param("~bellman/route_temperature", 0.50),
            route_info_depth_floor=rospy.get_param("~bellman/route_info_depth_floor", 0.30),
            route_goal_coupling_floor=rospy.get_param(
                "~bellman/route_goal_coupling_floor", 0.30),
            route_w_target=rospy.get_param("~bellman/route_w_target", 0.65),
            route_w_explore=rospy.get_param("~bellman/route_w_explore", 0.25),
            route_w_blockage=rospy.get_param("~bellman/route_w_blockage", 0.10),
            length_L_m=rospy.get_param("~bellman/length_L_m", 8.0),
            goal_scale_m=rospy.get_param("~bellman/goal_scale_m", 8.0),
            w_goal=rospy.get_param("~bellman/w_goal", 5.0),
            w_goaldir=rospy.get_param("~bellman/w_goaldir", 1.0),
            w_goal_progress=rospy.get_param("~bellman/w_goal_progress", 1.0),
            goal_progress_scale_m=rospy.get_param("~bellman/goal_progress_scale_m", 1.0),
            w_info=rospy.get_param("~bellman/w_info", 1.5),
            adaptive_enable=rospy.get_param("~bellman/adaptive_enable", True),
            adaptive_beta=rospy.get_param("~bellman/adaptive_beta", 0.55),
            adaptive_path_scale_m=rospy.get_param(
                "~bellman/adaptive_path_scale_m", 120.0),
            w_goal_min=rospy.get_param("~bellman/w_goal_min", 2.0),
            w_goal_max=rospy.get_param("~bellman/w_goal_max", 5.0),
            w_info_min=rospy.get_param("~bellman/w_info_min", 0.8),
            w_info_max=rospy.get_param("~bellman/w_info_max", 2.5),
            w_depth=rospy.get_param("~bellman/w_depth", 1.0),
            w_risk=rospy.get_param("~bellman/w_risk", 4.0),
            w_conf=rospy.get_param("~bellman/w_conf", 1.0),
            w_geo=rospy.get_param("~bellman/w_geo", 1.0),
            geo_scale_m=rospy.get_param("~bellman/geo_scale_m", 15.0),
            goc_plus_probe_distance_m=rospy.get_param(
                "~bellman/goc_plus_probe_distance_m", 1.0),
            goc_plus_max_topology_detour_m=rospy.get_param(
                "~bellman/goc_plus_max_topology_detour_m", 15.0),
            goc_plus_goal_tie_margin_m=rospy.get_param(
                "~bellman/goc_plus_goal_tie_margin_m", 0.5),
            maxdepth=rospy.get_param("~bellman/maxdepth", 60),
            hysteresis=rospy.get_param("~bellman/hysteresis", 0.15),
            switch_ticks=rospy.get_param("~bellman/switch_ticks", 3)))
        # 论文 |\Omega|：任务区域物理面积。覆盖率用本车 OccupancyGrid 中
        # 已知栅格面积 / 该先验面积计算，不读取环境真值占据状态。
        self.adaptive_task_area_m2 = max(
            1e-6, float(rospy.get_param("~bellman/adaptive_task_area_m2", 678.5925)))
        self.certifier = GoalReachabilityCertifier(
            attach_radius_m=rospy.get_param("~reachability/attach_radius_m", 1.5),
            goal_attach_min_radius_m=rospy.get_param("~reachability/goal_attach_min_radius_m", 0.8),
            goal_attach_margin_m=rospy.get_param("~reachability/goal_attach_margin_m", 0.25),
            disk_overlap_margin_m=rospy.get_param("~reachability/disk_overlap_margin_m", 0.20))
        self.builder = RouteBuilder(rospy.get_param("~route_follow/resample_step_m", 0.25))
        # Ablation switch.  When disabled, the topology route is still built
        # and used by the state machine/port selector, but its final strategic
        # endpoint is sent to move_base in one shot.  The default preserves
        # the guide--execute decoupled rolling-subgoal controller.
        self.guide_execute_enable = bool(rospy.get_param(
            "~route_follow/guide_execute_enable", True))
        # Decision-only bring-up switch.  Keep every perception, topology and
        # cooperation callback alive, but never hand a target to move_base.
        # This is intentionally independent of use_actionlib so a stale
        # latched mission_goal cannot make a real robot move during bring-up.
        self.dispatch_enable = bool(rospy.get_param(
            "~route_follow/dispatch_enable", True))
        self.exec_stall_sec = rospy.get_param("~route_follow/stall_sec", 5.0)
        self.exec_stall_move_m = rospy.get_param("~route_follow/stall_move_m", 0.5)
        self.route_geometry_update_min_m = max(
            0.0, float(rospy.get_param(
                "~route_follow/geometry_update_min_m", 0.10)))
        configured_move_base_frame = str(rospy.get_param(
            "~route_follow/move_base_global_frame", "")).strip().lstrip("/")
        self.move_base_global_frame = (
            configured_move_base_frame or "%s/map" % self.robot)
        self.goal_tf_timeout_sec = max(
            0.0, float(rospy.get_param(
                "~route_follow/goal_tf_timeout_sec", 0.10)))
        self.map_tf_timeout_sec = max(
            0.0, float(rospy.get_param(
                "~map_view/tf_timeout_sec", self.goal_tf_timeout_sec)))
        self.executor = RouteConstrainedSubgoalExecutor(self.builder, ExecutorConfig(
            lookahead_m=rospy.get_param("~route_follow/lookahead_m", 4.0),
            lookahead_min_m=rospy.get_param("~route_follow/lookahead_min_m", 1.0),
            subgoal_require_los=rospy.get_param("~route_follow/subgoal_require_los", True),
            stall_sec=self.exec_stall_sec,
            stall_move_m=self.exec_stall_move_m,
            no_reachable_sec=rospy.get_param(
                "~route_follow/no_reachable_sec", self.exec_stall_sec),
            normal_corridor_radius_m=rospy.get_param(
                "~route_follow/normal_corridor_radius_m", 1.50),
            min_clearance_m=rospy.get_param(
                "~route_follow/min_clearance_m", 0.0),
            clearance_escape_min_m=rospy.get_param(
                "~route_follow/clearance_escape_min_m", 0.25),
            clearance_escape_max_m=rospy.get_param(
                "~route_follow/clearance_escape_max_m", 0.60),
            stall_escalate_count=rospy.get_param(
                "~route_follow/stall_escalate_count", 2),
            stall_escalate_radius_m=rospy.get_param(
                "~route_follow/stall_escalate_radius_m", 1.0),
            clearance_step_m=rospy.get_param(
                "~route_follow/clearance_step_m", 0.10),
            clearance_max_m=rospy.get_param(
                "~route_follow/clearance_max_m", 0.45),
            clearance_preference_m=rospy.get_param(
                "~route_follow/clearance_preference_m", 0.10),
            route_wall_min_run_m=rospy.get_param(
                "~route_follow/route_wall_min_run_m", 0.075)))
        # EXPAND 内部三子阶段(§10:SELECT/APPROACH/PROBE);顶层 admit->NORMAL 仍在顶层抢占
        self.expand = ExpandController(self.selector, self.builder, ExpandConfig(
            approach_reached_tol_m=rospy.get_param("~expand/approach_reached_tol_m", 0.30),
            approach_reselect=rospy.get_param("~expand/approach_reselect", True),
            probe_distance_m=rospy.get_param("~expand/probe_distance_m", 1.0),
            probe_reached_tol_m=rospy.get_param("~expand/probe_reached_tol_m", 0.25),
            commitment_timeout_sec=rospy.get_param("~expand/commitment_timeout_sec", 60.0),
            joint_assignment_enable=_as_bool(rospy.get_param(
                "~expand/joint_assignment_enable", False))))
        self.joint_assignment_enable = self.expand.cfg.joint_assignment_enable
        self.joint_coordinator = (JointAssignmentCoordinator(
            self.robots,
            epoch_sec=rospy.get_param("~expand/joint_epoch_sec", 2.0),
            max_age_sec=rospy.get_param("~expand/joint_max_age_sec", 5.0))
            if self.joint_assignment_enable else None)
        if self.joint_assignment_enable and self.selector.cfg.select_mode != "greedy":
            raise ValueError("joint port assignment currently requires select_mode=greedy")
        if self.selector.cfg.joint_reward_model not in ("legacy", "route_information"):
            raise ValueError("unknown joint reward model")
        self._joint_published_epoch = None
        self.expand_gate = ExpandCandidateGate(ExpandCandidateGateConfig(
            min_unknown_ratio=rospy.get_param("~expand/min_unknown_ratio", 0.20),
            unknown_forward_min_m=rospy.get_param("~expand/unknown_forward_min_m", 0.05),
            unknown_depth_m=rospy.get_param("~expand/unknown_depth_m", 1.20),
            unknown_half_width_m=rospy.get_param("~expand/unknown_half_width_m", 0.60),
            dead_end_center_half_width_m=rospy.get_param(
                "~expand/dead_end_center_half_width_m", 0.30),
            dead_end_slice_m=rospy.get_param("~expand/dead_end_slice_m", 0.20),
            dead_end_w_shallow=rospy.get_param("~expand/dead_end_w_shallow", 0.50),
            dead_end_w_low_info=rospy.get_param("~expand/dead_end_w_low_info", 0.30),
            dead_end_w_blocked=rospy.get_param("~expand/dead_end_w_blocked", 0.20),
            min_goal_progress_m=rospy.get_param("~expand/min_goal_progress_m", 0.50),
            goal_probe_distance_m=rospy.get_param("~expand/probe_distance_m", 1.0),
            goal_port_radius_m=rospy.get_param("~expand/goal_port_radius_m", 2.00),
            goal_port_priority_enable=rospy.get_param(
                "~expand/goal_port_priority_enable", True)))
        self.remote_evidence_max_age_sec = rospy.get_param(
            "~expand/remote_evidence_max_age_sec", 30.0)
        self.team_cover_forward_m = rospy.get_param("~expand/team_cover_forward_m", 0.25)
        self.team_cover_lateral_m = rospy.get_param("~expand/team_cover_lateral_m", 1.00)
        self.team_cover_distance_m = rospy.get_param("~expand/team_cover_distance_m", 2.00)
        self._expand_phase = ExpandPhase.SELECT
        self.coop = CooperationManager(
            self.robot,
            active_radius_m=rospy.get_param("~cooperation/active_radius_m", 1.5),
            intent_timeout_sec=rospy.get_param("~cooperation/intent_timeout_sec", 3.0),
            evidence_timeout_sec=self.remote_evidence_max_age_sec)
        self.assist = AssistController(self.robot, self.robots, AssistConfig(
            enable=rospy.get_param("~cooperation/assist_enable", True),
            confirm_radius_m=rospy.get_param("~cooperation/assist_confirm_radius_m", 4.8),
            trigger_radius_m=rospy.get_param("~cooperation/assist_trigger_radius_m", 7.0),
            max_detour_m=rospy.get_param("~cooperation/assist_max_detour_m", 3.0),
            max_duration_sec=rospy.get_param("~cooperation/assist_max_duration_sec", 8.0),
            cooldown_sec=rospy.get_param("~cooperation/assist_cooldown_sec", 30.0),
            min_progress_m=rospy.get_param("~cooperation/assist_min_progress_m", 0.30),
            reached_tol_m=rospy.get_param("~cooperation/assist_reached_tol_m", 0.35),
            confirm_wait_sec=rospy.get_param("~cooperation/assist_confirm_wait_sec", 1.0),
            min_clearance_m=rospy.get_param("~cooperation/assist_min_clearance_m", 0.35)))
        self.sm = StateMachine()
        self.viz = Visualizer(
            self.frame, robot_name=self.robot,
            show_port_labels=rospy.get_param("~visualization/show_port_labels", False))
        # 旧值固定 0.5s，而实测重负载下相邻帧可达 1.5s，Marker 会在下一帧前
        # 自动过期并周期性消失。给足跨帧余量；仍保留有限寿命以自动清掉已消失的候选。
        self.marker_lifetime_sec = max(
            0.0, float(rospy.get_param("~visualization/marker_lifetime_sec", 3.0)))
        self.reached_tol = rospy.get_param("~reachability/reached_tol_m", 0.35)
        # Gazebo 专用评测开关。默认仍以 TF 后的 SLAM/planning pose 判到达；
        # 只有确认差速插件 odometrySource=world 时，才可用 odom 数值真值做终止判定。
        # 该真值绝不写入 self._pose，因而不参与地图、骨架、端口评分或目标派发。
        self.use_world_source_odom_for_arrival = bool(rospy.get_param(
            "~reachability/use_world_source_odom_for_arrival", False))
        self.meet_radius = rospy.get_param("~boundary/meet_radius_m", 1.2)
        self.require_all = rospy.get_param("~cooperation/require_all_missions", True)
        self.attach_max_r = rospy.get_param("~reachability/attach_radius_m", 1.5)
        self.skeleton_wall_min_run_m = rospy.get_param(
            "~route_follow/skeleton_wall_min_run_m", 0.075)
        self.goal_update_min_m = max(
            0.0, float(rospy.get_param("~route_follow/goal_update_min_m", 0.30)))
        self.goal_republish_sec = max(
            0.0, float(rospy.get_param("~route_follow/goal_republish_sec", 2.0)))
        self.cancel_ack_timeout_sec = max(
            0.0, float(rospy.get_param(
                "~route_follow/cancel_ack_timeout_sec", 2.0)))
        self.cancel_quiet_sec = max(
            0.0, float(rospy.get_param(
                "~route_follow/cancel_quiet_sec", 0.25)))
        self.recovery_grace_sec = max(
            0.0, float(rospy.get_param(
                "~route_follow/recovery_grace_sec", 8.0)))
        self.manual_override_enable = bool(rospy.get_param(
            "~manual_override/enable", True))
        self.manual_override_reached_tol_m = max(
            0.0, float(rospy.get_param("~manual_override/reached_tol_m", 0.30)))
        self.manual_override_timeout_sec = max(
            0.0, float(rospy.get_param("~manual_override/timeout_sec", 0.0)))
        self.manual_override_status_slop_sec = max(
            0.0, float(rospy.get_param(
                "~manual_override/status_stamp_slop_sec", 0.25)))
        # 行为②:目标观测 latch(sticky,旧版 _team_observed_own_goal)。一旦"本车直视 OR 队友
        # 经骨架合法路线观测到目标"成立即置位,不因单帧丢失清除;仅任务变化 / REACHED 清(§5.2)。
        self._goal_obs_latched = False
        self._goal_obs_by = None            # 观测者(self=本车直视 / skeleton=队友经骨架)
        # 行为③:全局到达 —— 轨迹段防漏(§6.3)+ 进入 REACHED 一次性真正停车(§6.4)
        self._arrival_pose = None
        self._prev_arrival_pose = None
        self._reached_stopped = False

        # ---- 运行态 ----
        # actionlib 回调也会进入这把锁；RLock 同时允许测试替身/极快服务端在
        # send_goal 调用栈内同步触发回调，避免普通 Lock 自锁。
        self._lock = threading.RLock()  # tick 线程 与 订阅/action 回调线程互斥
        # Native OccupancyGrid plus its frame.  It must never be queried with
        # world points directly; _map_view_in_world() installs the live TF
        # adapter before any decision module sees it.
        self._map = None        # (grid, res, ox, oy, origin_yaw, map_frame)
        self._pose = None       # (x,y),始终为 self.frame(world) 坐标
        # odom 消息中的 pose 属于 msg.header.frame_id(真机/Gazebo 通常是 <robot>/odom)，
        # 不能直接和 world 下的任务、合并骨架以及 map 栅格混用。TF 暂不可用时宁可保留
        # 上一次合法 world 位姿，也绝不把 odom 数值误当成 world 坐标。
        self._tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(10.0))
        self._tf_listener = tf2_ros.TransformListener(self._tf_buffer)
        # 卡死恢复：同一位置连续执行失败时做一次短倒车，帮助 TEB 脱出局部极小值。
        self._cmd_pub = rospy.Publisher("cmd_vel", Twist, queue_size=5)
        self._stuck_fail_times = []
        self._stuck_recover_thread = None
        self._missions = {}     # robot -> (x,y)
        self._skel_nodes = []
        self._team_skel = {}    # rid -> [(x,y),...] 队友局部骨架点(照搬 v1 _own_skeleton_met_teammate 的 meet 判定)
        self._skel_edges = []
        self._route = None
        self._normal_route = NormalRouteCommitment()
        # Boundary exploration re-scores every frontier each tick.  In a long
        # office corridor that makes the selected safe point jump between
        # 11.6 -> 6.7 -> 5.4 -> 4.9 m, so the robot keeps re-planning and can
        # never finish the turn at the dead end.  Hold one boundary target for
        # a short window unless it is reached or becomes line-blocked.
        self._boundary_target = None
        self._boundary_target_time = -1e9
        self._boundary_target_pose = None
        self._boundary_commit_sec = max(
            0.0, float(rospy.get_param("~boundary/commit_sec", 6.0)))
        # 2026-10-22: EXPAND 在“本车图无任何候选端口 + 无拓扑节点”时会一直
        # 空转(office 场景 R4 停在房间尽头, base=0 持续数百秒)。超过该阈值
        # 就退回边界推进/直奔任务目标, 保证机器人继续移动和建图。
        self._expand_idle_since = -1.0
        self.expand_idle_fallback_sec = max(
            0.0, float(rospy.get_param("~expand/idle_fallback_sec", 15.0)))
        self._last_spin_time = -1e9
        # 2026-10-22: 记录最近走过的位姿, 用于“死胡同/无前沿”时的原路回退。
        self._pose_hist = collections.deque(maxlen=400)
        # 目标长期不可附着时的归航探针(解决 TrapMaze 凹兜目标的探索漏检)。
        self._goal_unseen_since = -1.0
        self.goal_homing_radius_m = max(0.0, float(rospy.get_param("~goal_homing_radius_m", 10.0)))
        self.goal_homing_delay_sec = max(5.0, float(rospy.get_param("~goal_homing_delay_sec", 120.0)))
        self.goal_homing_probe_m = max(0.5, float(rospy.get_param("~goal_homing_probe_m", 2.0)))
        # 看门狗重复触发时升级为更长距离的原路回退(摆脱拥堵)。
        self._no_motion_hits = collections.deque(maxlen=32)
        self.escape_backtrack_m = max(2.0, float(rospy.get_param("~escape_backtrack_m", 8.0)))
        # 无位移看门狗: BOUNDARY/EXPAND 里出现“一直有子目标但底盘不动”
        # (move_base 反复规划失败/目标被反复重发)时强制进入空闲兜底。
        self._last_move_pose = None
        self._last_move_time = 0.0
        self.no_motion_fallback_sec = max(
            5.0, float(rospy.get_param("~no_motion_fallback_sec", 25.0)))
        self._action_goal = ActionGoalTracker(
            cancel_ack_timeout_sec=self.cancel_ack_timeout_sec,
            cancel_quiet_sec=self.cancel_quiet_sec)
        self._manual_override = ManualGoalOverride(
            self.robot,
            timeout_sec=self.manual_override_timeout_sec,
            status_stamp_slop_sec=self.manual_override_status_slop_sec)
        self._action_motion_watchdog = MotionStallWatchdog(
            self.exec_stall_sec, self.exec_stall_move_m)
        self._recovery_grace = RecoveryGraceWindow(self.recovery_grace_sec)
        self._action_goal_via_executor = False
        self._route_executor_used_this_tick = False
        self._goal_handle = None
        # actionlib calls transition_cb while holding its per-goal mutex.  The
        # callback must never acquire self._lock: a decision tick may hold
        # self._lock while ClientGoalHandle.cancel() waits on that mutex.
        self._action_transition_events = queue.Queue()
        self._promise_uid = None
        self._traj_xy = []      # 本车已行驶轨迹(世界坐标),供 mission_and_target 按车色画线(照搬原版)
        self._traj_min_step_m = rospy.get_param("~visualization/traj_min_step_m", 0.15)
        self._traj_max_points = rospy.get_param("~visualization/traj_max_points", 400)
        # 自适应 Bellman 的 L_i^t 必须独立累计，不能使用会截断到 max_points 的 RViz 轨迹。
        self._adaptive_path_m = 0.0
        self._adaptive_last_pose = None

        # ---- pub/sub ----
        self.goal_pub = rospy.Publisher("move_base_simple/goal", PoseStamped, queue_size=1)
        self.manual_cancel_pub = rospy.Publisher(
            "move_base/cancel", GoalID, queue_size=1)
        self.ports_pub = rospy.Publisher("ports", PortArray, queue_size=1, latch=True)
        self.intent_pub = rospy.Publisher("intent", RobotIntent, queue_size=1)
        self.port_scores_pub = (rospy.Publisher("port_scores", PortScoreArray, queue_size=1)
                                if self.joint_assignment_enable else None)
        self.viz_pub = rospy.Publisher("findgoal_v2/markers", MarkerArray, queue_size=1)
        # 照搬 coop_goal_nav 显示:v2 直接发老话题名 -> 原版 coop_goal_nav.rviz 可原封不动使用
        self.frontier_pub = rospy.Publisher("findgoal/frontier_markers", MarkerArray, queue_size=1)
        self.boundary_pub = rospy.Publisher("findgoal_boundary/boundary_markers", MarkerArray, queue_size=1)
        self.mt_pub = rospy.Publisher("/decision_viz/%s/mission_and_target" % self.robot,
                                      MarkerArray, queue_size=1)

        rospy.Subscriber("map", OccupancyGrid, self._cb_map, queue_size=1)
        rospy.Subscriber("odom", Odometry, self._cb_odom, queue_size=1)
        if self.compact_comm_enable:
            rospy.Subscriber(
                "/global_skeleton/graph_compact", CompactGraph,
                self._cb_global_compact, queue_size=1)
        else:
            gnodes = rospy.get_param(
                "~global_skeleton_nodes_topic", "/global_skeleton/nodes")
            gedges = rospy.get_param(
                "~global_skeleton_edges_topic", "/global_skeleton/edges")
            rospy.Subscriber(gnodes, PoseArray, self._cb_nodes, queue_size=1)
            rospy.Subscriber(gedges, PoseArray, self._cb_edges, queue_size=1)
        for r in self.robots:
            rospy.Subscriber("/%s/mission_goal" % r, PoseStamped,
                             lambda m, rr=r: self._cb_mission(rr, m), queue_size=1)
            if r != self.robot:
                rospy.Subscriber("/%s/ports" % r, PortArray, self._cb_ports, queue_size=1)
                rospy.Subscriber("/%s/intent" % r, RobotIntent, self._cb_intent, queue_size=1)
                if self.joint_assignment_enable:
                    rospy.Subscriber("/%s/port_scores" % r, PortScoreArray,
                                     self._cb_port_scores, queue_size=1)
                if self.compact_comm_enable:
                    rospy.Subscriber(
                        "/%s/skeleton_compact" % r, CompactGraph,
                        lambda m, rr=r: self._cb_team_compact(rr, m),
                        queue_size=1)
                else:
                    # 旧 MarkerArray 回退路径；紧凑模式下同一几何由编解码器恢复。
                    rospy.Subscriber("/%s_akm_local_skeleton" % r, MarkerArray,
                                     lambda m, rr=r: self._cb_team_skel(rr, m), queue_size=1)

        # actionlib(可选,补订#8)。使用底层 ActionClient，让每个目标保留
        # 独立 ClientGoalHandle。滚动子目标抢占时，旧目标的晚到状态不会
        # 污染/破坏新目标的通信状态机。
        self._ac = None
        self._CommState = None
        if rospy.get_param("~route_follow/use_actionlib", True):
            try:
                import actionlib
                from actionlib.action_client import CommState
                from move_base_msgs.msg import MoveBaseAction
                self._MoveBaseAction = MoveBaseAction
                self._CommState = CommState
                self._ac = actionlib.ActionClient("move_base", MoveBaseAction)
                rospy.loginfo("[v2 %s] waiting for move_base action...", self.robot)
                if not self._ac.wait_for_server(rospy.Duration(5.0)):
                    rospy.logwarn("[v2 %s] move_base action absent -> fallback topic+status", self.robot)
                    self._ac = None
                    self._CommState = None
            except Exception as e:  # noqa
                rospy.logwarn("[v2 %s] actionlib unavailable (%s) -> topic+status", self.robot, e)
                self._ac = None
                self._CommState = None
        if self._ac is None:
            rospy.Subscriber(
                "move_base/status", GoalStatusArray, self._cb_status, queue_size=1)
        # RViz / operator simple goals are an explicit highest-priority
        # execution channel.  Observe the same topic that move_base consumes;
        # algorithm goals published by this node in fallback mode are ignored
        # by caller-id in the callback.
        rospy.Subscriber(
            "move_base_simple/goal", PoseStamped,
            self._cb_manual_goal, queue_size=10)
        rospy.Subscriber(
            "move_base/status", GoalStatusArray,
            self._cb_manual_status, queue_size=10)
        rospy.Subscriber(
            "manual_override/cancel", Empty,
            self._cb_manual_cancel, queue_size=1)
        # move_base 清代价地图/旋转恢复期间会有意短停；在宽限内禁止
        # decision 层再叠加 stall cancel。该话题在每车命名空间内。
        try:
            from move_base_msgs.msg import RecoveryStatus
            rospy.Subscriber("move_base/recovery_status", RecoveryStatus,
                             self._cb_recovery_status, queue_size=10)
        except Exception as exc:  # noqa
            rospy.logwarn("[v2 %s] recovery_status unavailable: %s", self.robot, exc)

        rospy.Timer(rospy.Duration(1.0 / max(0.5, self.rate_hz)), self._tick)
        rospy.loginfo(
            "[v2 %s] decision_node up (mode=%s adaptive=%s area=%.3fm2 L0=%.1fm beta=%.2f)",
            self.robot, self.selector.cfg.select_mode,
            self.selector.cfg.adaptive_enable, self.adaptive_task_area_m2,
            self.selector.cfg.adaptive_path_scale_m,
            self.selector.cfg.adaptive_beta)

    # ================= 回调 =================
    def _cb_map(self, msg):
        g = np.asarray(msg.data, np.int16).reshape((msg.info.height, msg.info.width))
        q = msg.info.origin.orientation
        map_frame = (msg.header.frame_id or "%s/map" % self.robot).lstrip("/")
        if not msg.header.frame_id:
            rospy.logwarn_throttle(
                5.0, "[v2 %s] map frame_id empty; assume %s",
                self.robot, map_frame)
        self._map = (
            g, msg.info.resolution,
            msg.info.origin.position.x, msg.info.origin.position.y,
            _quaternion_yaw(q), map_frame)

    def _map_view_in_world(self):
        """Build a world-coordinate view over the latest native robot map.

        Port/frontier/skeleton/robot coordinates are shared-world values.  The
        OccupancyGrid remains in ``<robot>/map``.  If the live transform is
        unavailable, this tick must stop instead of silently mixing frames.
        """
        if self._map is None:
            return None
        g, res, ox, oy, origin_yaw, map_frame = self._map
        native = MapView(g, res, origin=(ox, oy, origin_yaw))
        source = (map_frame or "%s/map" % self.robot).lstrip("/")
        target = (self.frame or "world").lstrip("/")
        if source == target:
            return native
        try:
            tfm = self._tf_buffer.lookup_transform(
                target, source, rospy.Time(0),
                rospy.Duration(self.map_tf_timeout_sec))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(
                5.0,
                "[v2 %s] map TF unavailable %s <- %s; hold decision/action (%s)",
                self.robot, target, source, exc)
            return None
        tr = tfm.transform.translation
        yaw = _quaternion_yaw(tfm.transform.rotation)
        return WorldMapView(
            native, RigidTransform2D(tr.x, tr.y, yaw))

    def _cb_odom(self, msg):
        source = (msg.header.frame_id or "").lstrip("/")
        target = (self.frame or "world").lstrip("/")
        p = msg.pose.pose.position
        raw_odom_pose = (p.x, p.y)

        # tianbot Gazebo 插件 odometrySource=world 时，frame_id 虽写 robot/odom，
        # 数值却是 world 真值。可选地仅将它送入到达监视器；规划 self._pose
        # 仍严格走下方原有 TF 路径。
        if self.use_world_source_odom_for_arrival:
            self._arrival_pose = select_arrival_pose(
                self._pose, raw_odom_pose, True)

        # 网格模拟器可直接发布 world 位姿；这种情况无需 TF，也不改变原有行为。
        if source == target:
            self._pose = (p.x, p.y)
            if not self.use_world_source_odom_for_arrival:
                self._arrival_pose = select_arrival_pose(
                    self._pose, raw_odom_pose, False)
            return
        if not source:
            rospy.logwarn_throttle(
                5.0, "[v2 %s] odom frame_id empty; ignore pose (need %s coordinates)",
                self.robot, target)
            return

        try:
            # 使用最新的 target<-source 变换。odom 与 TF 都高频更新，Time(0) 可避免
            # 回调到达顺序造成的短暂 extrapolation，同时不在高频 odom 回调中阻塞等待。
            tfm = self._tf_buffer.lookup_transform(
                target, source, rospy.Time(0), rospy.Duration(0.0))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(
                5.0, "[v2 %s] pose TF unavailable %s <- %s; keep last valid pose (%s)",
                self.robot, target, source, exc)
            return

        # 将 odom 坐标中的点按 target<-source 刚体变换到统一 world 坐标。
        tr = tfm.transform.translation
        q = tfm.transform.rotation
        x, y, z = p.x, p.y, p.z
        wx = (tr.x + (1.0 - 2.0 * (q.y * q.y + q.z * q.z)) * x
              + 2.0 * (q.x * q.y - q.z * q.w) * y
              + 2.0 * (q.x * q.z + q.y * q.w) * z)
        wy = (tr.y + 2.0 * (q.x * q.y + q.z * q.w) * x
              + (1.0 - 2.0 * (q.x * q.x + q.z * q.z)) * y
              + 2.0 * (q.y * q.z - q.x * q.w) * z)
        self._pose = (wx, wy)
        self._record_pose_history(wx, wy)
        if not self.use_world_source_odom_for_arrival:
            self._arrival_pose = select_arrival_pose(
                self._pose, raw_odom_pose, False)

    def _cb_mission(self, robot, msg):
        xy = (msg.pose.position.x, msg.pose.position.y)
        with self._lock:
            changed = self._missions.get(robot) != xy
            self._missions[robot] = xy
            if changed:
                # 任一任务坐标变化都会改变 observed_goal_mask 的位语义和协助目标，
                # 因此清除机会式协助的声明、冷却和团队观测锁存。
                self.assist.reset()
            if robot == self.robot and changed:   # 仅任务【变化】才重置承诺(latched 反复发不清)
                self.expand.reset()                # 连带 selector.reset():回 SELECT、清端口承诺
                self.bctl.reset()                  # 清 BOUNDARY 前沿承诺
                self._goal_obs_latched = False     # 清目标观测 latch(§5.2:仅任务变化/REACHED 清)
                self._goal_obs_by = None
                self._reached_stopped = False
                self._normal_route.clear()          # 新任务必须重新取得合法骨架路线承诺
                # 旧任务 action 的晚到回调不得污染新任务；下一拍的新目标会正常
                # 抢占 move_base 中尚未结束的旧 action。
                self._action_goal.invalidate(clear_target=True)
                self._action_motion_watchdog.reset()
                self._recovery_grace.reset()
                self._action_goal_via_executor = False
                self._adaptive_path_m = 0.0         # 新任务的 L_i^t 从零累计
                self._adaptive_last_pose = self._pose
                self._prev_arrival_pose = None       # 新任务不得复用旧目标的轨迹段

    def _cb_nodes(self, msg):
        self._skel_nodes = [(p.position.x, p.position.y, p.position.z) for p in msg.poses]

    def _cb_edges(self, msg):
        ps = msg.poses
        self._skel_edges = [((ps[i].position.x, ps[i].position.y),
                             (ps[i + 1].position.x, ps[i + 1].position.y))
                            for i in range(0, len(ps) - 1, 2)]

    def _cb_global_compact(self, msg):
        if msg.payload_type != CompactGraph.GLOBAL_GRAPH:
            return
        try:
            raw = decompress_payload(
                msg.data, msg.uncompressed_size, msg.crc32)
            nodes, edges = decode_global_raw(raw)
        except CompactCodecError as exc:
            rospy.logerr_throttle(
                5.0, "[v2 %s] bad compact global graph: %s", self.robot, exc)
            return
        # One message updates nodes and edges atomically from the same merger
        # revision. Values are the same float64 coordinates consumed before.
        self._skel_nodes = [(n[0], n[1], n[2]) for n in nodes]
        self._skel_edges = edges

    def _cb_ports(self, msg):
        evidence_at = msg.header.stamp.to_sec()
        ms = [dict(source_robot=p.source_robot, local_port_id=p.local_port_id,
                   observer_robot=p.observer_robot, x=p.x, y=p.y, safe_x=p.safe_x, safe_y=p.safe_y,
                   outward_x=p.outward_x, outward_y=p.outward_y,
                   evidence_q=p.evidence_q, evidence_at=evidence_at,
                   state=p.state, observed_at=p.observed_at) for p in msg.ports]
        with self._lock:
            self.coop.ingest_port_msgs(self.registry, ms)

    def _cb_intent(self, msg):
        with self._lock:
            self.coop.update_intent(msg.robot, (msg.pose_x, msg.pose_y),
                                    (msg.goal_x, msg.goal_y), msg.state,
                                    msg.header.stamp.to_sec(),
                                    getattr(msg, "observed_goal_mask", 0),
                                    getattr(msg, "assist_goal_index", -1),
                                    getattr(msg, "assist_cost", 0.0))

    def _cb_port_scores(self, msg):
        if not self.joint_assignment_enable or len(msg.port_ids) != len(msg.scores):
            return
        if len(set(msg.port_ids)) != len(msg.port_ids):
            return
        try:
            row = ScoreRow(
                msg.robot, int(msg.epoch), msg.registry_version,
                msg.header.stamp.to_sec(),
                dict(zip(msg.port_ids, msg.scores)), int(msg.state),
                msg.committed_port)
            with self._lock:
                self.joint_coordinator.ingest(row, rospy.get_time())
        except (ValueError, TypeError) as exc:
            rospy.logwarn_throttle(5.0, "[v2 %s] bad port score row: %s", self.robot, exc)

    def _cb_status(self, msg):
        # 仅 topic 兼容路径消费无 goal-id 的最新状态。低层
        # ActionClient 有每个 goal 的 handle/token，不能再用 status_list[-1]
        # 覆盖 tracker，否则其他/旧 goal 状态可伪造 cancel ACK。
        if self._ac is not None:
            return
        if not msg.status_list:
            return
        st = msg.status_list[-1].status
        with self._lock:
            self._action_goal.mark_current_status(st, now=rospy.get_time())

    def _cb_manual_goal(self, msg):
        """Give an external RViz/simple goal exclusive control of move_base."""
        if not self.manual_override_enable:
            return
        header = getattr(msg, "_connection_header", None) or {}
        caller = str(header.get("callerid", "")).rstrip("/")
        # In non-actionlib compatibility mode this node publishes algorithmic
        # goals on the same topic.  They must never be mistaken for operator
        # commands.
        if caller and caller == rospy.get_name().rstrip("/"):
            return
        target = (msg.pose.position.x, msg.pose.position.y)
        target_frame = msg.header.frame_id or self.frame
        now = rospy.get_time()
        with self._lock:
            old_handle = self._goal_handle
            self._manual_override.activate(target, target_frame, now)
            # Make every decision-owned callback stale before touching its
            # specific handle.  Cancelling that old handle cannot cancel the
            # separate goal created by move_base's simple-goal callback.
            self._action_goal.invalidate(clear_target=True)
            self._goal_handle = None
            self._action_goal_via_executor = False
            self._action_motion_watchdog.reset()
            self._recovery_grace.reset()
            self.executor.set_route(Route([], "none"))
            self._route = None
            self._normal_route.clear()
            self._promise_uid = None
            self.expand.reset()
            self.bctl.reset()
            self._adaptive_last_pose = self._pose
            if old_handle is not None:
                try:
                    old_handle.cancel()
                except Exception as exc:  # noqa
                    rospy.logwarn(
                        "[v2 %s] manual override could not cancel old decision goal: %s",
                        self.robot, exc)
        rospy.logwarn(
            "[v2 %s] MANUAL OVERRIDE acquire from %s target=(%.2f,%.2f) frame=%s; algorithm dispatch blocked",
            self.robot, caller or "external-simple-goal",
            target[0], target[1], target_frame)

    def _cb_manual_status(self, msg):
        if not self.manual_override_enable or not msg.status_list:
            return
        statuses = [
            (st.goal_id.id, st.status, st.goal_id.stamp.to_sec())
            for st in msg.status_list]
        with self._lock:
            reason = self._manual_override.observe_statuses(
                statuses, rospy.get_time())
            if reason is not None:
                self._finish_manual_override_locked(reason)

    def _cb_manual_cancel(self, _msg):
        """Explicit operator release: cancel move_base, then resume algorithm."""
        if not self.manual_override_enable:
            return
        with self._lock:
            if not self._manual_override.active:
                return
            # Empty GoalID is the standard actionlib cancel-all request.  No
            # decision-owned action exists while manual override is active.
            self.manual_cancel_pub.publish(GoalID())
            reason = self._manual_override.release("operator-cancel")
            self._finish_manual_override_locked(reason)

    def _finish_manual_override_locked(self, reason):
        """Re-arm algorithm execution at the robot's current pose."""
        self._action_goal.invalidate(clear_target=True)
        self._goal_handle = None
        self._action_goal_via_executor = False
        self._action_motion_watchdog.reset()
        self._recovery_grace.reset()
        self.executor.set_route(Route([], "none"))
        self._route = None
        self._normal_route.clear()
        self._promise_uid = None
        self.expand.reset()
        self.bctl.reset()
        self._adaptive_last_pose = self._pose
        rospy.logwarn(
            "[v2 %s] MANUAL OVERRIDE release (%s); algorithm dispatch resumed",
            self.robot, reason or "unknown")

    def _cb_action_transition(self, token, goal_handle):
        """Capture actionlib state without acquiring the decision lock.

        actionlib invokes this callback under CommStateMachine.mutex.  Applying
        the event here would invert the lock order against the stall-cancel
        path.  The next decision tick drains this immutable snapshot after
        actionlib has released its mutex.
        """
        event = snapshot_goal_handle_transition(
            token, goal_handle,
            self._CommState.ACTIVE, self._CommState.DONE,
            rospy.get_time())
        self._action_transition_events.put(event)

    def _drain_action_transitions(self):
        """Apply queued action events; caller already owns ``self._lock``."""
        while True:
            try:
                event = self._action_transition_events.get_nowait()
            except queue.Empty:
                return
            kind, accepted, comm_state, _status, goal_handle = \
                apply_goal_transition_snapshot(
                    self._action_goal, event,
                    self._CommState.ACTIVE, self._CommState.DONE)
            self._goal_handle = release_current_goal_handle(
                self._goal_handle, goal_handle, kind, accepted)
            if kind != "intermediate" and not accepted:
                rospy.logdebug(
                    "[v2 %s] ignore stale move_base transition token=%d comm=%d",
                    self.robot, event[0], comm_state)

    def _cb_recovery_status(self, msg):
        """Record move_base recovery activity for local stall grace."""
        name = getattr(msg, "recovery_behavior_name", "")
        with self._lock:
            self._recovery_grace.note(rospy.get_time(), name)
        rospy.logwarn_throttle(
            5.0, "[v2 %s] move_base recovery=%s -> local stall grace %.1fs",
            self.robot, name or "unknown", self.recovery_grace_sec)

    def _cb_team_skel(self, rid, msg):
        pts = []
        for m in msg.markers:
            if m.type == Marker.POINTS:
                pts.extend([(p.x, p.y) for p in m.points])
        self._team_skel[rid] = pts

    def _cb_team_compact(self, rid, msg):
        if msg.payload_type != CompactGraph.LOCAL_SKELETON:
            return
        try:
            raw = decompress_payload(
                msg.data, msg.uncompressed_size, msg.crc32)
            points, _segments, _meta = decode_local_raw(raw)
        except CompactCodecError as exc:
            rospy.logerr_throttle(
                5.0, "[v2 %s] bad compact teammate skeleton %s: %s",
                self.robot, rid, exc)
            return
        self._team_skel[rid] = [(p[0], p[1]) for p in points]

    def _met_teammate_skeleton(self, mv):
        """照搬 v1 _own_skeleton_met_teammate:某队友骨架点在本车 meet_radius 内 且 本车图 LOS 无已知墙。
        锚定本车位置(队友长到我身后不算);LOS 拒隔墙假连。返回 (met, teammate)。"""
        if self._pose is None:
            return False, None
        px, py = self._pose
        r2 = self.meet_radius ** 2
        for rid, pts in list(self._team_skel.items()):
            for (x, y) in pts:
                if (px - x) ** 2 + (py - y) ** 2 <= r2:
                    if mv is None or mv.line_known_free((px, py), (x, y)):
                        return True, rid
        return False, None

    # ================= 主 tick =================
    def _tick(self, _evt):
        with self._lock:               # 与订阅回调线程互斥,防端口/意图字典并发修改
            self._tick_locked(_evt)

    def _tick_locked(self, _evt):
        self._drain_action_transitions()
        if self._map is None or self._pose is None:
            return
        now = rospy.get_time()
        if not self._traj_xy or math.hypot(self._pose[0] - self._traj_xy[-1][0],
                                           self._pose[1] - self._traj_xy[-1][1]) >= self._traj_min_step_m:
            self._traj_xy.append((self._pose[0], self._pose[1]))
            if len(self._traj_xy) > self._traj_max_points:
                self._traj_xy = self._traj_xy[-self._traj_max_points:]
        g, res = self._map[0], self._map[1]
        mv = self._map_view_in_world()
        if mv is None:
            # Keep the current move_base action alive.  Cancelling or selecting
            # a substitute point during a temporary TF gap would reintroduce
            # exactly the cross-frame execution failure this adapter prevents.
            return
        manual_end = self._manual_override.update(
            now, self._pose, self.frame,
            reached_tol_m=self.manual_override_reached_tol_m)
        if manual_end is not None:
            self._finish_manual_override_locked(manual_end)
        if self._manual_override.active:
            # Highest priority means more than suppressing send_goal: no
            # algorithmic stall detector, recovery cancel, REACHED stop or
            # assist action may touch move_base during operator ownership.
            self._action_motion_watchdog.reset()
            self._recovery_grace.reset()
            rospy.logwarn_throttle(
                2.0,
                "[v2 %s] MANUAL OVERRIDE active target=(%.2f,%.2f); algorithm paused",
                self.robot, self._manual_override.target[0],
                self._manual_override.target[1])
            return
        # 论文式 rho=|K|/|Omega|：K 为本车地图中当前已知(自由或占据)栅格。
        # 论文式 ell 使用任务开始后累计的实际位姿弧长；小于轨迹采样阈值的
        # 高频抖动不累计，但随位移积累超过阈值后会在后续 tick 一次计入。
        if self.robot in self._missions:
            if self._adaptive_last_pose is None:
                self._adaptive_last_pose = self._pose
            else:
                step_m = math.hypot(
                    self._pose[0] - self._adaptive_last_pose[0],
                    self._pose[1] - self._adaptive_last_pose[1])
                if step_m >= self._traj_min_step_m:
                    self._adaptive_path_m += step_m
                    self._adaptive_last_pose = self._pose
        else:
            self._adaptive_last_pose = self._pose
        known_area_m2 = float(np.count_nonzero(g >= 0)) * float(res) * float(res)
        coverage_ratio = max(
            0.0, min(1.0, known_area_m2 / self.adaptive_task_area_m2))
        self.selector.set_progress(coverage_ratio, self._adaptive_path_m)
        graph = GraphModel(attach_max_r=self.attach_max_r).build(
            self._skel_nodes, self._skel_edges, own_map=mv,
            wall_prune_min_run_m=self.skeleton_wall_min_run_m)

        # 机器人只挂到本车已知自由 LOS 内的近邻骨架。同时存在瞬时小碎片与
        # 主走廊时优先较大连通分量，避免 rnode 被孤岛劫持、令全部端口瞬间
        # disconnected。找不到安全挂接则保持，不伪造跨未知或超半径路线。
        rnode, _ = graph.robot_attach_node(
            self._pose, own_map=mv, max_r=self.attach_max_r)

        # 前沿检测 -> 端口注册(补订#11 每前沿必进表)
        frontiers = self.detector.detect(mv, self._pose, self.robot, now)
        refreshed = set()
        for f in frontiers:
            p = self.registry.ingest_frontier(f, robot_name=self.robot, stamp=now)
            refreshed.add(p.canonical_uid)
        # 端口生命周期:任意 OPEN Port 若不再匹配本周期真实前沿、且已进入本车已知区,
        # 本车即有一手地图证据将其 CLOSED。队友来源口也必须关闭,不能继续作为内部候选。
        self.registry.close_known_nonfrontiers(refreshed, mv, self.robot, now)
        # 端口挂接刷新(补订#5/#15)
        self.registry.reattach_all(graph)

        # 状态守卫
        has_own = self.robot in self._missions
        has_all = (len(self._missions) >= len(self.robots)) if self.require_all else has_own
        # BOUNDARY 退出:本车骨架【连上队友骨架】(合并骨架同一连通分量,真自由空间)立刻进 EXPAND
        # ——旧版 met 语义(§2.2),不是"物理近距会合"。
        met, met_who = self._met_teammate_skeleton(mv)   # 照搬 v1:队友骨架点 1.2m 内 + 本车图 LOS
        goal = self._missions.get(self.robot)
        cert = self.certifier.check(graph, rnode, goal) if (goal and rnode is not None) else None
        # 目标观测与拓扑路线分离：本车或任一队友明确把任务目标格扫描为自由即
        # 置 sticky latch；目标不必刚好落在骨架自由盘内。
        own_sight = bool(goal is not None and mv.is_free(goal))     # 本车直视:目标格本车图已知自由
        route_admit = bool(cert and cert.admit_normal)
        team_goal_observer = self.coop.teammate_observed_goal(self._goal_bit, now)
        team_sight = team_goal_observer is not None
        topology_route = self.builder.normal_topology_route(graph, rnode, goal)
        topology_ready = bool(topology_route and len(topology_route.pts) >= 2)
        if topology_ready and self._route_crosses_known_wall(mv, topology_route):
            # A merged/estimated skeleton edge may still cross a wall that this
            # robot has already observed (office dead-end corridors are the
            # typical case).  Do not latch NORMAL on an infeasible route: stay
            # in the exploration state and keep looking for another branch.
            rospy.logwarn_throttle(
                2.0, "[v2 %s] skeleton route crosses known wall; keep exploring",
                self.robot)
            topology_ready = False
        if goal is not None and (own_sight or team_sight or route_admit) and not self._goal_obs_latched:
            self._goal_obs_latched = True                          # 旧版 _team_observed_own_goal(sticky)
            self._goal_obs_by = (self.robot if own_sight else
                                 team_goal_observer if team_sight else "skeleton")
            rospy.loginfo("[v2 %s] GOAL OBSERVED by %s -> latch NORMAL preempt", self.robot, self._goal_obs_by)
        # 只要观测已锁存且当前或历史上取得过完整拓扑路线，就立即/持续 NORMAL。
        # 当前图断连时空路线不能覆盖承诺；目标本车可见时则直接交给 move_base。
        if self._goal_obs_latched and topology_ready:
            self._normal_route.acquire(topology_route)
        admit_latched = bool(
            own_sight or (self._goal_obs_latched and self._normal_route.current() is not None))
        # 行为③全局到达:当前点 或 上一帧->当前帧轨迹段 距目标<=容差(防高速采样漏过,§6.3)
        reached = self._reached_check(goal)
        state, changed, why = self.sm.advance(has_all, has_own, met, admit_latched, reached)
        if state != State.BOUNDARY:
            self._boundary_target = None
        if changed:
            rospy.loginfo("[v2 %s] STATE %s (%s)", self.robot, State.NAMES[state], why)
        # 行为③(§6.4)进入 REACHED 一次性真正停车:撤 move_base action + 清执行器/控制器;之后不再发目标
        if state == State.REACHED:
            if not self._reached_stopped:
                self._reached_stopped = True
                self._stop_all("REACHED")
        else:
            self._reached_stopped = False
        # —— NORMAL 不触发诊断(临时):每 2s 打印证书三条件 + 机器人/目标所在分量,定位卡点 ——
        if goal is not None:
            gd = math.hypot(self._pose[0] - goal[0], self._pose[1] - goal[1])
            rcomp = graph._comp.get(rnode) if rnode is not None else None
            gcomp = graph._comp.get(cert.goal_node) if (cert and cert.goal_node is not None) else None
            phn = ExpandPhase.NAMES.get(self._expand_phase, "?") if state == State.EXPAND else "-"
            rospy.loginfo_throttle(2.0,
                "[v2 %s] DIAG st=%s/%s met=%s d=%.2f latch=%s own_sight=%s team_sight=%s topo=%s rnode=%s(c%s) attach=%s conn=%s trav=%s gnode=%s(c%s) | %s",
                self.robot, State.NAMES[state], phn, met, gd, self._goal_obs_latched,
                own_sight, team_goal_observer or "-", topology_ready, rnode, rcomp,
                cert.goal_attached if cert else None,
                cert.robot_goal_connected if cert else None,
                cert.route_traversable if cert else None,
                cert.goal_node if cert else None, gcomp,
                cert.reason if cert else "no-cert")

        selected_port, candidates, subgoal, route = None, [], None, None
        joint_scores = {}
        self._route_executor_used_this_tick = False
        if state == State.WAIT_MISSION:
            pass  # 只发感知/viz,不发目标
        elif state == State.BOUNDARY:
            # 照搬 v1 _boundary_filter_and_score_frontiers:每 tick 对全部可达前沿软评分 + (rear,-score) 排序,
            # 前向优先(一探到底不折返)、死胡同才回头。选中 safe 点直发 move_base(网格 A* 规划已知空间路径)。
            res = self.bctl.step(frontiers, self._pose, now)
            if res is not None:
                safe_xy, f = res
                now_sec = now.to_sec() if hasattr(now, "to_sec") else float(now)
                held = self._boundary_target
                # 2026-10-22: 去掉 held_moved 前置条件。原实现在机器人起步慢时
                # (2.5s 内位移 <0.15m) 永远不满足承诺,导致 forward/rear 两个
                # 相距 3.5m 的候选每 tick 交替,机器人原地打转(office R2)。
                # 现在只要目标仍可达、未到达且在承诺窗口内就保持,窗口外再重评分。
                keep_held = bool(
                    held is not None and
                    now_sec - self._boundary_target_time <= self._boundary_commit_sec and
                    math.hypot(self._pose[0] - held[0],
                               self._pose[1] - held[1]) > 0.45 and
                    mv.line_known_free(self._pose, held))
                if keep_held:
                    safe_xy, f = held, None
                else:
                    self._boundary_target = safe_xy
                    self._boundary_target_time = now_sec
                    self._boundary_target_pose = tuple(self._pose)
                selected_port = None
                # 2026-10-22: n_front=0 时边界控制器沿场地边界"步进", 室内该点
                # 常常在墙里(R2 在 office_center 选到 (15.9,-8.9) 后原地不动)。
                # 只对 step 模式做已知自由校验; 前沿候选不做(前沿本来就在未知边上)。
                if (self.bctl.last_mode == "step"
                        and not mv.line_known_free(self._pose, tuple(safe_xy))):
                    rospy.loginfo_throttle(
                        3.0,
                        "[v2 %s] BND step target (%.1f,%.1f) not line-reachable -> idle",
                        self.robot, safe_xy[0], safe_xy[1])
                    self._boundary_target = None
                else:
                    subgoal = Subgoal(safe_xy, True, "boundary-v1score")
                    route = Route([tuple(self._pose), tuple(safe_xy)], "boundary")  # 仅供 viz
                self._route = None   # 边界不占执行器承诺,清掉以免影响后续 EXPAND/NORMAL 换路
                rospy.loginfo_throttle(1.5,
                    "[v2 %s] BND side=%d mode=%s n_front=%d pick=(%.1f,%.1f)",
                    self.robot, self.bctl.side_id, self.bctl.last_mode,
                    self.bctl.n_frontiers, safe_xy[0], safe_xy[1])
        elif state == State.EXPAND:
            active = self.coop.active_uids(self.registry, now)
            # 队友骨架覆盖仅作为冲突软惩罚/诊断；它不是一手地图状态，不能硬删除
            # 仍被持续确认的 OPEN 全局前沿。
            explored = self.coop.skeleton_explored_uids(
                self.registry, self._team_skel,
                forward_m=self.team_cover_forward_m,
                lateral_m=self.team_cover_lateral_m,
                max_distance_m=self.team_cover_distance_m)
            if explored:
                rospy.loginfo_throttle(2.0, "[v2 %s] soft-penalty team-covered ports=%d",
                                       self.robot, len(explored))
            base_candidates = self.registry.candidates(graph, rnode) if rnode is not None else []
            remote_evidence = {}
            for port in base_candidates:
                shared = port.latest_observation_evidence(
                    now=now, max_age_sec=self.remote_evidence_max_age_sec,
                    exclude_observer=self.robot)
                if shared is not None:
                    remote_evidence[port.canonical_uid] = shared[:3]
            candidate_uids, gate_evidence = self.expand_gate.evaluate(
                base_candidates, mv, self._pose, goal,
                team_explored_uids=explored,
                fallback_evidence_by_uid=remote_evidence,
                local_firsthand_uids={
                    p.canonical_uid for p in base_candidates
                    if self.robot in p.observations})
            priority_uids = self.expand_gate.priority_uids(gate_evidence)
            if (self.joint_assignment_enable and
                    self.selector.cfg.joint_reward_model == "route_information"):
                # Goal proximity is a soft route benefit in the new model.
                # Do not hide a remote but topologically useful port here.
                priority_uids = set()
            # Bellman 使用本拍的完整前向证据，不再沿用来源车旧 info 快照。
            evidence_by_uid = {ev.uid: ev for ev in gate_evidence}
            for port in base_candidates:
                ev = evidence_by_uid.get(port.canonical_uid)
                if ev is not None:
                    port.info_gain = ev.unknown_ratio
                    # Only the robot that directly observed this port may
                    # publish its I/D/B tuple; received ports are never relayed.
                    if (self.robot in port.observations and
                            not ev.used_remote_evidence):
                        port.set_observation_evidence(
                            self.robot, ev.unknown_ratio, ev.unknown_depth,
                            ev.blockage_ratio, now)
            self._log_expand_gate(gate_evidence)
            assigned_uid, assignment_ready = None, False
            if self.joint_assignment_enable:
                # Fail closed in SELECT until a common snapshot is available.
                # An independent fallback could let two robots acquire the
                # same port before the first team epoch arrives.  APPROACH
                # continues its existing valid commitment in the meantime.
                assignment_ready = True
                allowed = set(candidate_uids)
                priority = set(priority_uids)
                scored_candidates = [p for p in base_candidates
                                     if p.canonical_uid in allowed and
                                     (not priority or p.canonical_uid in priority)]
                joint_scores = self.selector.score_candidates_for_joint_assignment(
                    scored_candidates, graph, rnode, self._pose, goal,
                    active_uids=active | explored,
                    evidence_by_uid=evidence_by_uid,
                    map_view=mv, now_sec=now)
                try:
                    epoch, assignment, _ = self.joint_coordinator.solve(now)
                    if self.robot in assignment:
                        proposed = assignment[self.robot]
                        if proposed is None or proposed in joint_scores:
                            assigned_uid = proposed
                            rospy.loginfo_throttle(
                                3.0, "[v2 %s] joint epoch=%d port=%s",
                                self.robot, epoch, proposed or "IDLE")
                except SnapshotUnavailable as exc:
                    rospy.logwarn_throttle(
                        5.0, "[v2 %s] joint snapshot unavailable; SELECT holds: %s",
                        self.robot, exc)
            # 委托三子阶段控制器(SELECT/APPROACH/PROBE);它只定 phase/参考路线/承诺,子目标仍由统一执行器产
            plan = self.expand.step(self.registry, graph, rnode, self._pose, goal, now,
                                    active | explored, allowed_uids=candidate_uids,
                                    priority_uids=priority_uids,
                                    evidence_by_uid=evidence_by_uid,
                                    assigned_uid=assigned_uid,
                                    assignment_ready=assignment_ready)
            candidates, selected_port, route = plan.candidates, plan.port, plan.route
            self._expand_phase = plan.phase
            if plan.sel_res is not None:
                self._log_expand(plan.sel_res)
            if route is not None:
                if self.guide_execute_enable:
                    subgoal = self._run_exec(route, mv, now, promise=plan.promise)
                else:
                    subgoal = self._direct_strategic_endpoint(route, "expand")
                if subgoal and subgoal.route_fail and selected_port is not None:
                    # Execution trouble on the way to a port does not prove
                    # that the strategic port itself is wrong.  Keep the
                    # commitment and let the same-port route geometry/local
                    # subgoal recover instead of poisoning the port registry.
                    rospy.logwarn_throttle(
                        2.0,
                        "[v2 %s] committed port %s retained during %s",
                        self.robot, selected_port.canonical_uid,
                        subgoal.reason)
            # else: no_fallback / hold -> 不发目标,绝不退回 MOS
            # 无候选时的空闲兜底在状态分支之后统一处理(见 “空闲兜底”)。
        elif state == State.NORMAL:
            if own_sight:
                # 本车已扫到目标(已知自由)-> 直奔:直接发目标,网格 A* 走本车已知空间(旧版 own-sight 直达语义)
                subgoal = Subgoal(goal, True, "normal-direct(own-sight)")
                route = Route([tuple(self._pose), tuple(goal)], "normal")   # 仅供 viz
                self._route = None
            else:
                # NORMAL 使用骨架分支序列作拓扑走廊引导；实际子目标由执行器在
                # 走廊附近选已知可达自由点，不要求精确落在骨架采样点。
                route = self._normal_route.current()
                current_route = topology_route if topology_ready else None
                if current_route is not None:
                    route = self._normal_route.acquire(current_route)
                if route is not None:
                    if self.guide_execute_enable:
                        subgoal = self._run_exec(route, mv, now)
                    else:
                        subgoal = self._direct_strategic_endpoint(route, "normal")
                    if subgoal is not None and subgoal.route_fail:
                        self._normal_route.mark_failed()
                    # 旧承诺被本车地图确认阻塞时，只有当前融合图给出另一条完整合法
                    # 骨架路线才替换；重规划失败或空路径都不能清掉旧承诺。故障请求是
                    # sticky 的：故障边沿发生时当前拓扑可能正好断连，后续帧一旦出现
                    # 新的完整路线仍须能替换，不要求 route_fail 与新路线在同一拍出现。
                    if (self._normal_route.needs_replan()
                            and current_route is not None
                            and not self._routes_same(route, current_route)
                            and not self._route_crosses_known_wall(
                                mv, current_route)
                            and self._normal_route.replace(
                                current_route, self._pose)):
                        self._route = None
                        route = current_route
                        if self.guide_execute_enable:
                            subgoal = self._run_exec(route, mv, now)
                        else:
                            subgoal = self._direct_strategic_endpoint(route, "normal")
                        if subgoal is not None and subgoal.route_fail:
                            self._normal_route.mark_failed()
                        rospy.loginfo("[v2 %s] NORMAL committed route replanned (%d pts)",
                                      self.robot, len(route.pts))
                else:
                    # 按状态机不变量，NORMAL 必由 route_admit 进入，因此正常运行不会到此。
                    # 保持 NORMAL 且明确报错，不伪造穿未知/穿墙直线，也绝不退回 EXPAND。
                    rospy.logerr_throttle(
                        2.0, "[v2 %s] NORMAL invariant violated: no committed skeleton route",
                        self.robot)
        elif state == State.REACHED:
            pass

        # —— 目标归航探针 (2026-10-23) ——
        # TrapMaze 的目标常落在骨架外 1.75 m 的小凹兜：既 attach 不了，也从未
        # own_sight；靠全局探索碰运气会跑到 1000 s 上限。这里在“目标近在眼前但
        # 长期看不见”时强制朝目标方向探 2 m，进入 6 m 激光范围后即可 own_sight。
        if goal is not None and state in (State.EXPAND, State.BOUNDARY):
            now_gh = now.to_sec() if hasattr(now, "to_sec") else float(now)
            attached_now = bool(cert is not None and cert.goal_attached)
            gd_now = math.hypot(self._pose[0] - float(goal[0]),
                                self._pose[1] - float(goal[1]))
            if own_sight or attached_now or gd_now > self.goal_homing_radius_m:
                self._goal_unseen_since = -1.0
            elif self._goal_unseen_since < 0.0:
                self._goal_unseen_since = now_gh
            elif now_gh - self._goal_unseen_since >= self.goal_homing_delay_sec:
                px, py = float(self._pose[0]), float(self._pose[1])
                gx, gy = float(goal[0]), float(goal[1])
                if gd_now > 0.4:
                    k = min(self.goal_homing_probe_m, gd_now) / gd_now
                    probe = (px + (gx - px) * k, py + (gy - py) * k)
                    if mv.is_free(probe) and mv.line_known_free(self._pose, probe):
                        subgoal = Subgoal(probe, True, "goal-homing")
                        route = Route([tuple(self._pose), probe], "expand")  # 仅供 viz
                        self._route = None
                        rospy.logwarn(
                            "[v2 %s] goal unseen %.0fs at %.1fm -> homing probe (%.1f,%.1f)",
                            self.robot, now_gh - self._goal_unseen_since, gd_now,
                            probe[0], probe[1])
                self._goal_unseen_since = now_gh

        # —— BOUNDARY/EXPAND/NORMAL 无位移看门狗 (2026-10-22) ——
        if state in (State.BOUNDARY, State.EXPAND, State.NORMAL) and self._pose is not None:
            now_wd = now.to_sec() if hasattr(now, "to_sec") else float(now)
            if self._last_move_pose is None:
                self._last_move_pose = (float(self._pose[0]), float(self._pose[1]))
                self._last_move_time = now_wd
            elif math.hypot(self._pose[0] - self._last_move_pose[0],
                            self._pose[1] - self._last_move_pose[1]) > 0.15:
                self._last_move_pose = (float(self._pose[0]), float(self._pose[1]))
                self._last_move_time = now_wd
            elif now_wd - self._last_move_time >= self.no_motion_fallback_sec:
                self._last_move_time = now_wd
                self._last_move_pose = (float(self._pose[0]), float(self._pose[1]))
                rospy.logwarn(
                    "[v2 %s] no motion for %.0fs in %s -> force idle fallback",
                    self.robot, self.no_motion_fallback_sec, State.NAMES[state])
                if state == State.NORMAL:
                    # NORMAL 下执行器可能因为私有地图认为路由被堵而返回空目标,
                    # 此时没有任何 action 在飞, stall 看门狗不会触发。标记路由
                    # 失败以允许重新准入, 并立即进入空闲兜底。
                    self._normal_route.mark_failed()
                self._no_motion_hits.append(now_wd)
                self._no_motion_hits = collections.deque(
                    (t for t in self._no_motion_hits if now_wd - t <= 120.0), maxlen=32)
                if subgoal is not None:
                    self._cancel_goal_for_execution_failure("no-motion-watchdog")
                    subgoal = None
                self._expand_idle_since = now_wd - self.expand_idle_fallback_sec

        # —— BOUNDARY/EXPAND/NORMAL 空闲兜底 (2026-10-22) ——
        # 两类探索状态都可能出现“无前沿 / 无候选端口”的空转: 机器人原地不动、
        # 不报错, 团队看板一直 no_progress 直到被判死。超过阈值后按顺序尝试:
        # 边界推进点(需已知自由) -> 朝目标探 2 m -> 直奔目标 -> 原地旋转扫描。
        if state not in (State.BOUNDARY, State.EXPAND, State.NORMAL):
            self._expand_idle_since = -1.0
        elif subgoal is not None:
            self._expand_idle_since = -1.0
        else:
            now_idle = now.to_sec() if hasattr(now, "to_sec") else float(now)
            if self._expand_idle_since < 0.0:
                self._expand_idle_since = now_idle
            elif now_idle - self._expand_idle_since >= self.expand_idle_fallback_sec:
                fallback_xy = None
                if frontiers:
                    res_b = self.bctl.step(frontiers, self._pose, now)
                    if res_b is not None:
                        cand_b = tuple(res_b[0])
                        if mv.line_known_free(self._pose, cand_b):
                            fallback_xy = cand_b
                if fallback_xy is None and goal is not None:
                    gx, gy = float(goal[0]), float(goal[1])
                    px, py = float(self._pose[0]), float(self._pose[1])
                    dist = math.hypot(gx - px, gy - py)
                    if dist > 0.5:
                        k = min(2.0, dist) / dist
                        probe = (px + (gx - px) * k, py + (gy - py) * k)
                        if mv.is_free(probe) and mv.line_known_free(self._pose, probe):
                            fallback_xy = probe
                    if (fallback_xy is None and dist > 0.0
                            and mv.line_known_free(self._pose, goal)):
                        fallback_xy = (gx, gy)
                if fallback_xy is None:
                    # 贴边/边界步进不可达时向场地中心探 2.5 m，避免沿边界
                    # 反复回退（office_center R2 贴 x_max 卡死的场景）。
                    bx = self.bctl
                    cx = 0.5 * (float(bx.x_min) + float(bx.x_max))
                    cy = 0.5 * (float(bx.y_min) + float(bx.y_max))
                    px, py = float(self._pose[0]), float(self._pose[1])
                    dc = math.hypot(cx - px, cy - py)
                    if dc > 0.8:
                        k = min(2.5, dc) / dc
                        inward = (px + (cx - px) * k, py + (cy - py) * k)
                        if mv.is_free(inward) and mv.line_known_free(self._pose, inward):
                            fallback_xy = inward
                if fallback_xy is None:
                    recent = [t for t in self._no_motion_hits if now_idle - t <= 120.0]
                    fallback_xy = self._backtrack_target(
                        mv, max_m=(self.escape_backtrack_m if len(recent) >= 3 else 6.0))
                if fallback_xy is not None:
                    subgoal = Subgoal(fallback_xy, True, "idle-fallback")
                    route = Route([tuple(self._pose), fallback_xy], "expand")  # 仅供 viz
                    self._route = None
                    rospy.logwarn_throttle(
                        5.0,
                        "[v2 %s] idle %.0fs in %s without target -> fallback (%.1f,%.1f)",
                        self.robot, now_idle - self._expand_idle_since,
                        State.NAMES[state], fallback_xy[0], fallback_xy[1])
                elif now_idle - self._last_spin_time >= 10.0:
                    # 目标方向也没有已知自由通道: 原地旋转刷新激光视野,
                    # 让前沿重新出现(办公室门洞在视野外时常见)。
                    self._last_spin_time = now_idle
                    if not (self._stuck_recover_thread is not None
                            and self._stuck_recover_thread.is_alive()):
                        self._stuck_recover_thread = threading.Thread(
                            target=self._spin_recovery, daemon=True)
                        self._stuck_recover_thread.start()
                self._expand_idle_since = now_idle

        # 所有 route-fail 子目标本拍都禁止发送。stall 与墙/规划失败
        # 分开处理：stall 不打断 move_base 恢复；明确穿墙则安全撤销，
        # 并等待终态 ACK 后才允许后续目标。
        route_exec_failure = bool(subgoal is not None and subgoal.route_fail)
        route_exec_stall = bool(
            route_exec_failure
            and subgoal.reason.startswith("route-fail:stall"))
        direct_action_stall = False
        if not route_exec_stall:
            direct_watch_active = bool(
                self._action_goal.in_flight
                and not self._action_goal_via_executor
                and not self._recovery_grace.active(now))
            direct_action_stall = self._action_motion_watchdog.update(
                direct_watch_active, self._pose, now)
        recovery_grace_active = self._recovery_grace.active(now)
        if (route_exec_stall
                and should_hold_stalled_route(recovery_grace_active)):
            # 路线执行器的 action 交由 move_base 自身的 recovery ->
            # ABORTED/SUCCEEDED 生命周期收敛。这里不在 12s 时强制 cancel，
            # 也禁止滚动子目标在终态前抢占，避免反复打断清图/旋转恢复。
            if self._action_goal.hold_until_terminal():
                rospy.logwarn(
                    "[v2 %s] route stall while move_base active -> hold goal until terminal",
                    self.robot)
        elif route_exec_failure:
            # TEB 的内部振荡模式不会发布 move_base/RecoveryStatus。若本车不在
            # recovery 宽限内，继续 hold 会让 ACTIVE 旧目标无限占有执行器；
            # 改走既有的按 handle cancel -> 匹配终态 ACK -> quiet -> 重发流程。
            self._cancel_goal_for_execution_failure(subgoal.reason)
            self._maybe_recover_stuck(now)
        elif direct_action_stall:
            self._cancel_goal_for_execution_failure("direct-goal-stall")
            self._maybe_recover_stuck(now)

        # 机会式队友目标确认：主状态/主路线先照常计算，再由协助器在严格路程和
        # 时间预算内临时覆盖本拍执行点。它不重置 Bellman 承诺；本车一旦进入
        # NORMAL/REACHED，allow_assist=False 会立即结束协助并恢复主任务子目标。
        local_goal_mask = self._local_observed_goal_mask(mv)
        observed_goal_mask = local_goal_mask | self.coop.observed_goal_mask(now)
        main_target = subgoal.xy if (subgoal is not None and subgoal.valid) else None
        assist_decision = self.assist.step(
            mv, self._pose, self._missions, now,
            allow_assist=state in (State.BOUNDARY, State.EXPAND),
            observed_mask=observed_goal_mask,
            owner_states=self.coop.teammate_states(now),
            claims=self.coop.assist_claims(now),
            main_target=main_target)
        if assist_decision.started:
            rospy.loginfo(
                "[v2 %s] ASSIST acquire teammate=%s goal_index=%d target=(%.2f,%.2f) detour<=%.2fm",
                self.robot, assist_decision.owner, assist_decision.goal_index,
                assist_decision.target[0], assist_decision.target[1],
                assist_decision.estimated_detour_m)
        if assist_decision.ended:
            rospy.loginfo(
                "[v2 %s] ASSIST end teammate=%s goal_index=%d success=%s reason=%s",
                self.robot, assist_decision.owner, assist_decision.goal_index,
                assist_decision.success, assist_decision.reason)
        if assist_decision.active and assist_decision.target is not None:
            subgoal = Subgoal(
                assist_decision.target, True,
                "assist:%s goal[%d] detour<=%.2fm" % (
                    assist_decision.owner, assist_decision.goal_index,
                    assist_decision.estimated_detour_m))
            # 协助点是绕过 RouteConstrainedSubgoalExecutor 的直发目标。
            self._route_executor_used_this_tick = False

        # —— 诊断(§本次):EXPAND 时统计【队友来源口】(本车无一手观测)在候选管线各门的通过情况,
        # 定位"与本车骨架连通但落在本车未知区的队友口"到底在不在候选、能否被选中。纯只读,不改控制流。
        if state == State.EXPAND:
            self._diag_teamports(graph, rnode, mv, candidates, selected_port)

        if subgoal_dispatchable(
                subgoal, route_failure_seen=route_exec_failure,
                direct_action_stall=direct_action_stall):
            self._send_goal(
                subgoal.xy,
                via_route_executor=self._route_executor_used_this_tick)
        if self.joint_assignment_enable:
            self._publish_port_score_row(state, joint_scores, now)
        self._publish_ports(now)
        self._publish_intent(state, goal, cert, mv)
        self._publish_viz(frontiers, candidates, selected_port, route, subgoal, graph, rnode, goal, state)
        if self._arrival_pose is not None:
            # 行为③:仅供下一 tick 的全局到达轨迹段判定；不反馈给规划。
            self._prev_arrival_pose = tuple(self._arrival_pose)

    # ================= 执行/发布 =================
    def _direct_strategic_endpoint(self, route, phase):
        """Bypass local skeleton following for the guide ablation.

        The route remains available to visualization and strategic logic; only
        the execution interface changes from reachable rolling subgoals to its
        long-range final endpoint.
        """
        if route is None or not route.pts:
            return None
        self._route_executor_used_this_tick = False
        self._route = None
        xy = tuple(route.pts[-1])
        return Subgoal(xy, True, "direct-strategic(%s)" % phase)

    def _run_exec(self, route, mv, now, promise=None):
        if route is None:
            return None
        self._route_executor_used_this_tick = True
        commitment_changed = bool(
            self._route is None
            or route.source != getattr(self._route, "source", None)
            or promise != self._promise_uid)
        if commitment_changed:
            self.executor.set_route(route)
            self._route = route
            self._promise_uid = promise
        elif self._route_pts_changed(route):
            # The selected port/promise is unchanged.  Refresh only the
            # geometry produced by the live merged skeleton; preserve stall
            # timing, move_base failure history and shortened lookahead.
            self.executor.update_route_geometry(route, self._pose)
            self._route = route
        return self.executor.step(
            mv, self._pose, now, self._action_goal.feedback,
            stall_suppressed=self._recovery_grace.active(now))

    def _route_pts_changed(self, route):
        old = getattr(self._route, "pts", None)
        if old is None or len(old) != len(route.pts):
            return True
        return any(math.hypot(a[0] - b[0], a[1] - b[1])
                   > self.route_geometry_update_min_m
                   for a, b in zip(old, route.pts))

    @staticmethod
    def _routes_same(a, b):
        if a is None or b is None or len(a.pts) != len(b.pts):
            return False
        return all(math.hypot(pa[0] - pb[0], pa[1] - pb[1]) <= 1e-6
                   for pa, pb in zip(a.pts, b.pts))

    @staticmethod
    def _route_crosses_known_wall(mv, route, min_run_m=0.075):
        """Reject a skeleton route that provably crosses a known wall.

        Skeleton fusion can join two branches across a thin wall when the two
        robots' maps disagree.  The executor has its own look-ahead check, but
        that is too late: NORMAL is already latched and the robot may sit in a
        dead-end corridor with no alternative route.  This admission check only
        uses this robot's private map, so it cannot block a route that is merely
        unknown to the team.
        """
        if mv is None or route is None or len(route.pts) < 2:
            return False
        for a, b in zip(route.pts[:-1], route.pts[1:]):
            if mv.line_crosses_known_obstacle(a, b, min_run_m=min_run_m):
                return True
        return False

    def _send_goal(self, xy, via_route_executor=False):
        if not self.dispatch_enable:
            rospy.loginfo_throttle(
                5.0,
                "[v2 %s] decision-only: suppress move_base goal (%.2f, %.2f)",
                self.robot, xy[0], xy[1])
            return False
        if self._manual_override.active:
            return False
        now = rospy.get_time()
        if self._ac is not None:
            timeout_count = self._action_goal.cancel_timeout_count
            if not self._action_goal.should_send(
                    xy, now, self.goal_update_min_m, self.goal_republish_sec):
                return False
            if self._action_goal.cancel_timeout_count != timeout_count:
                rospy.logwarn(
                    "[v2 %s] move_base cancel ACK timeout after %.1fs; allow clean retry",
                    self.robot, self.cancel_ack_timeout_sec)
        elif self._action_goal.target is not None and self._action_goal.sent_at is not None:
            # 非 actionlib 的 topic 兼容路径没有可靠的 goal-id 回调，保留周期重发；
            # 真实 Gazebo actionlib 路径不走这里。
            same = math.hypot(xy[0] - self._action_goal.target[0],
                              xy[1] - self._action_goal.target[1]) < self.goal_update_min_m
            fresh = (now - self._action_goal.sent_at) < self.goal_republish_sec
            failed = self._action_goal.feedback in (
                Feedback.ABORTED, Feedback.REJECTED, Feedback.LOST)
            if same and fresh and not failed:
                return False
        ps = self._move_base_goal_pose(xy)
        if ps is None:
            # Keep the current action and retry on a later decision tick.  A
            # world-frame pose must never be passed through to a map-frame
            # Navfn instance after a transient TF failure.
            return False
        if self._ac is not None:
            from move_base_msgs.msg import MoveBaseGoal
            goal = MoveBaseGoal(target_pose=ps)
            token = self._action_goal.begin(xy, now)
            try:
                handle = self._ac.send_goal(
                    goal,
                    transition_cb=lambda gh, tok=token:
                        self._cb_action_transition(tok, gh),
                    feedback_cb=None)
                self._goal_handle = handle
                self._action_goal_via_executor = bool(via_route_executor)
            except Exception as exc:  # noqa
                self._action_goal.mark_send_failed(token)
                rospy.logwarn("[v2 %s] move_base send_goal failed: %s", self.robot, exc)
                return False
        else:
            self._action_goal.begin(xy, now)
            self._action_goal_via_executor = bool(via_route_executor)
            self.goal_pub.publish(ps)
        return True

    def _move_base_goal_pose(self, xy):
        """Return a goal guaranteed to be in move_base's global frame.

        Algorithmic targets live in ``world``.  Stamping them with ``now`` can
        put the request a few milliseconds ahead of the latest SLAM map TF.
        move_base then retains the untransformed pose after the TF exception,
        and Navfn rejects it because its global frame is ``<robot>/map``.

        Actionlib/Gazebo goals are therefore transformed explicitly using the
        latest available TF (Time(0)).  The topic-only grid simulator keeps its
        existing world-frame contract.
        """
        ps = PoseStamped()
        ps.header = Header(stamp=rospy.Time(0), frame_id=self.frame)
        ps.pose.position = Point(xy[0], xy[1], 0.0)
        ps.pose.orientation = Quaternion(0, 0, 0, 1)
        if self._ac is None:
            return ps

        source = (self.frame or "world").lstrip("/")
        target = (self.move_base_global_frame or "%s/map" % self.robot).lstrip("/")
        if source == target:
            ps.header.frame_id = target
            return ps
        try:
            tfm = self._tf_buffer.lookup_transform(
                target, source, rospy.Time(0),
                rospy.Duration(self.goal_tf_timeout_sec))
        except (tf2_ros.LookupException, tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(
                2.0,
                "[v2 %s] move_base goal TF unavailable %s <- %s; hold current action (%s)",
                self.robot, target, source, exc)
            return None

        tr = tfm.transform.translation
        q = tfm.transform.rotation
        x, y = float(xy[0]), float(xy[1])
        ps.header.frame_id = target
        ps.pose.position.x = (
            tr.x + (1.0 - 2.0 * (q.y * q.y + q.z * q.z)) * x
            + 2.0 * (q.x * q.y - q.z * q.w) * y)
        ps.pose.position.y = (
            tr.y + 2.0 * (q.x * q.y + q.z * q.w) * x
            + (1.0 - 2.0 * (q.x * q.x + q.z * q.z)) * y)
        ps.pose.position.z = (
            tr.z + 2.0 * (q.x * q.z - q.y * q.w) * x
            + 2.0 * (q.y * q.z + q.x * q.w) * y)
        # The world-frame target has identity orientation, so its map-frame
        # orientation is exactly the target<-world transform rotation.
        ps.pose.orientation = Quaternion(q.x, q.y, q.z, q.w)
        return ps

    def _maybe_recover_stuck(self, now):
        """连续执行失败时触发一次短倒车（不改变任务/路由选择）。"""
        if not bool(rospy.get_param("~stuck_recovery_enable", True)):
            return
        window = float(rospy.get_param("~stuck_recovery_window_sec", 30.0))
        need = int(rospy.get_param("~stuck_recovery_failures", 3))
        self._stuck_fail_times = [t for t in self._stuck_fail_times
                                  if now - t <= window]
        self._stuck_fail_times.append(now)
        if len(self._stuck_fail_times) < need:
            return
        if (self._stuck_recover_thread is not None
                and self._stuck_recover_thread.is_alive()):
            return
        self._stuck_fail_times = []
        self._stuck_recover_thread = threading.Thread(
            target=self._reverse_recovery, daemon=True)
        self._stuck_recover_thread.start()

    def _record_pose_history(self, x, y):
        """每移动 >=0.25 m 记录一次位姿, 供原路回退使用。"""
        try:
            hist = self._pose_hist
        except AttributeError:
            return
        if hist:
            lx, ly = hist[-1]
            if math.hypot(x - lx, y - ly) < 0.25:
                return
        hist.append((float(x), float(y)))

    def _backtrack_target(self, mv, max_m=6.0):
        """沿最近走过的路径回退约 2~max_m 米, 返回已知自由的回退点。

        死胡同里没有前沿、目标方向又被墙挡住时, 唯一稳妥的动作是原路退出;
        走过的点必然已知自由, 且回退线在最新地图上通常仍可通行。
        """
        hist = list(getattr(self, "_pose_hist", ()))
        if len(hist) < 3:
            return None
        px, py = float(self._pose[0]), float(self._pose[1])
        acc, cands = 0.0, []
        prev = (px, py)
        for xy in reversed(hist):
            acc += math.hypot(xy[0] - prev[0], xy[1] - prev[1])
            prev = xy
            if acc >= 1.5:
                cands.append((acc, xy))
            if acc >= max_m:
                break
        # 优先回退远一点(4~5 m), 但必须直线已知自由, 否则退而求其次。
        cands.sort(key=lambda c: abs(c[0] - 4.5))
        for _, xy in cands:
            if mv.line_known_free((px, py), xy):
                return tuple(xy)
        return None

    def _spin_recovery(self):
        """原地旋转约 110°，刷新激光视野以重新生成前沿(EXPAND 空闲兜底)。"""
        speed = float(rospy.get_param("~expand/spin_speed_radps", 0.8))
        duration = float(rospy.get_param("~expand/spin_duration_sec", 2.4))
        turn = 1.0 if (hash(self.robot) % 2 == 0) else -1.0
        rospy.logwarn("[v2 %s] EXPAND spin-scan %.2f rad/s for %.1fs",
                      self.robot, speed, duration)
        try:
            rospy.sleep(0.3)
        except rospy.ROSInterruptException:
            return
        rate = rospy.Rate(10)
        twist = Twist()
        twist.angular.z = turn * abs(speed)
        for _ in range(max(1, int(duration * 10))):
            self._cmd_pub.publish(twist)
            try:
                rate.sleep()
            except rospy.ROSInterruptException:
                break
        self._cmd_pub.publish(Twist())

    def _reverse_recovery(self):
        """倒车 0.12 m/s、并小幅转向，持续 1.5 s，然后释放控制。"""
        speed = float(rospy.get_param("~stuck_recovery_speed_mps", 0.12))
        duration = float(rospy.get_param("~stuck_recovery_duration_sec", 1.5))
        turn = 0.5 if (hash(self.robot) % 2 == 0) else -0.5
        rospy.logwarn("[v2 %s] RECOVER reverse nudge %.2f m/s for %.1fs",
                      self.robot, speed, duration)
        try:
            rospy.sleep(0.6)  # 等待 cancel 生效，避免与 move_base 抢 cmd_vel
        except rospy.ROSInterruptException:
            return
        rate = rospy.Rate(10)
        twist = Twist()
        twist.linear.x = -abs(speed)
        twist.angular.z = turn
        steps = max(1, int(duration * 10))
        for _ in range(steps):
            self._cmd_pub.publish(twist)
            try:
                rate.sleep()
            except rospy.ROSInterruptException:
                break
        self._cmd_pub.publish(Twist())

    def _cancel_goal_for_execution_failure(self, reason):
        """Cancel once, then wait for terminal acknowledgement before retry."""
        self._action_motion_watchdog.reset()
        now = rospy.get_time()
        if (self._ac is not None and self._goal_handle is not None
                and self._action_goal.in_flight):
            if self._action_goal.cancel_pending:
                return
            self._action_goal.request_cancel(now)
            try:
                # 底层 ClientGoalHandle 只撤当前 token 对应目标；不会误撤
                # 已经由新 token 接管的滚动子目标。
                self._goal_handle.cancel()
            except Exception as exc:  # noqa
                self._action_goal.mark_cancel_failed(now)
                rospy.logwarn("[v2 %s] stall recovery cancel_goal failed: %s",
                              self.robot, exc)
        else:
            # 没有可跟踪 action 时无 ACK 可等；清理本地目标以便下拍重试。
            self._action_goal.invalidate(clear_target=True)
            self._action_goal_via_executor = False
        rospy.logwarn(
            "[v2 %s] EXEC %s -> cancel current move_base goal; wait terminal ACK",
            self.robot, reason)

    def _reached_check(self, goal):
        """行为③全局到达(§6.3):当前点 或 上一帧->当前帧轨迹段 距目标 <= 容差(防高速采样漏过)。"""
        return reached_by_point_or_segment(
            goal, self._arrival_pose, self._prev_arrival_pose, self.reached_tol)

    def _stop_all(self, why):
        """行为③进入 REACHED 一次性真正停车(§6.4):撤 move_base action + 清执行器/控制器;之后不再发目标。"""
        # 先使 token 失效，再 cancel；由 cancel 产生的 PREEMPTED 回调属于旧 goal。
        self._action_goal.invalidate(clear_target=True)
        self._action_motion_watchdog.reset()
        self._recovery_grace.reset()
        self._action_goal_via_executor = False
        if self.dispatch_enable and self._ac is not None:
            try:
                self._ac.cancel_all_goals()
            except Exception as e:   # noqa
                rospy.logwarn("[v2 %s] cancel_all_goals failed: %s", self.robot, e)
        self._goal_handle = None
        self.executor.set_route(Route([], "none"))   # 清执行器路线/进度
        self._route = None
        self._normal_route.clear()
        self._promise_uid = None
        self.expand.reset()                          # 清 EXPAND 三阶段承诺
        self.bctl.reset()                            # 清 BOUNDARY 前沿承诺
        rospy.loginfo("[v2 %s] STOP(%s): move_base action canceled, executor+controllers cleared", self.robot, why)

    def _publish_ports(self, now):
        arr = PortArray()
        arr.header = Header(stamp=rospy.Time.now(), frame_id=self.frame)
        for m in self.coop.own_port_msgs(self.registry, now):
            p = PortMsg()
            for k, v in m.items():
                setattr(p, k, v)
            arr.ports.append(p)
        self.ports_pub.publish(arr)

    def _publish_port_score_row(self, state, scores, now):
        """Send one immutable score row per epoch, including non-EXPAND state."""
        epoch = self.joint_coordinator.epoch(now)
        if epoch == self._joint_published_epoch:
            return
        # Private maps need not contain identical OPEN-port sets.  They do
        # need the same canonical ID convention so equal IDs denote equal
        # shared records.  Eligibility stays row-local and is sent explicitly.
        version = "canonical_uid_min_lex_v1"
        if self.selector.cfg.joint_reward_model != "legacy":
            # Never combine score rows generated with different utility scales.
            version += ":" + self.selector.cfg.joint_reward_model + ":idbq8_v1"
        # Quantize once before storing locally, so every receiver solves the
        # same float32 score matrix (including this robot's own row).
        score_row = {uid: float(np.float32(value)) for uid, value in scores.items()
                     if math.isfinite(value)} if state == State.EXPAND else {}
        commitment = (self.expand.commit_uid or "") if state == State.EXPAND else ""
        if commitment not in score_row:
            commitment = ""
        row = ScoreRow(self.robot, epoch, version, now, score_row,
                       int(state), commitment)
        if not self.joint_coordinator.ingest(row, now):
            return
        msg = PortScoreArray()
        msg.header = Header(stamp=rospy.Time.from_sec(now), frame_id=self.frame)
        msg.robot = self.robot
        msg.epoch = epoch
        msg.registry_version = version
        msg.state = int(state)
        msg.committed_port = commitment
        msg.port_ids = sorted(score_row)
        msg.scores = [score_row[uid] for uid in msg.port_ids]
        self.port_scores_pub.publish(msg)
        self._joint_published_epoch = epoch

    def _publish_intent(self, state, goal, cert, mv):
        it = RobotIntent()
        it.header = Header(stamp=rospy.Time.now(), frame_id=self.frame)
        it.robot = self.robot
        it.pose_x, it.pose_y = (self._pose or (0.0, 0.0))
        it.goal_x, it.goal_y = (goal or (0.0, 0.0))
        it.mission_id = 0
        it.target_node = cert.goal_node if (cert and cert.goal_node is not None) else -1
        it.state = state
        it.observed_goal_mask = self._local_observed_goal_mask(mv)
        it.assist_goal_index, it.assist_cost = self.assist.claim()
        self.intent_pub.publish(it)

    def _local_observed_goal_mask(self, mv):
        """只编码本车地图的一手目标观测；队友观测不二次转发。"""
        mask = 0
        for idx, rid in enumerate(self.robots):
            mission = self._missions.get(rid)
            if mission is not None and mv is not None and mv.is_free(mission):
                mask |= (1 << idx)
        return mask

    def _diag_teamports(self, graph, rnode, mv, candidates, selected_port):
        """只读诊断:遍历【队友来源口】(本车无一手观测),打各门通过情况(throttle 2s)。
        conn=graph.connected(rnode,anchor);inmap=mv.is_known(pos);cand=在候选集;sel=被选中。
        判读:open>0 且 conn=0 -> merger 没桥接(补订#15 正确排除);conn=1 且 cand=1 -> 连通的未知区队友口确进候选。"""
        counts = dict(total=0, open=0, att=0, conn=0, unk=0, cand=0, sel=0)
        lines = []
        for p in self.registry.all_ports():
            if self.robot in p.observations:
                continue  # 本车一手观测过 -> 非"队友来源" -> 跳过
            counts["total"] += 1
            is_open = (p.global_state == PortState.OPEN)
            att = (p.attachment == AttachmentState.ATTACHED)
            conn = bool(rnode is not None and p.anchor_node_id is not None
                        and graph.connected(rnode, p.anchor_node_id))
            unk = not mv.is_known(p.position)
            in_cand = p in candidates
            sel = (selected_port is p)
            if is_open:
                counts["open"] += 1
            if att:
                counts["att"] += 1
            if conn:
                counts["conn"] += 1
            if unk:
                counts["unk"] += 1
            if in_cand:
                counts["cand"] += 1
            if sel:
                counts["sel"] += 1
            if is_open and len(lines) < 8:
                d = math.hypot(self._pose[0] - p.position[0], self._pose[1] - p.position[1])
                lines.append(
                    "    teamport uid=%s src=%s inmap=%d att=%d conn=%d cand=%d sel=%d d=%.1f"
                    % (p.canonical_uid, p.source_robot, int(not unk),
                       int(att), int(conn), int(in_cand), int(sel), d))
        if counts["total"] > 0:
            rospy.loginfo_throttle(
                2.0,
                "[v2 %s] EXPAND-TEAMPORT total=%d open=%d attached=%d connected=%d "
                "in_unknown=%d cand=%d selected=%d%s",
                self.robot, counts["total"], counts["open"], counts["att"], counts["conn"],
                counts["unk"], counts["cand"], counts["sel"],
                ("\n" + "\n".join(lines)) if lines else "")

    def _publish_viz(self, frontiers, candidates, selected, route, subgoal, graph, rnode, goal, state):
        specs = self.viz.build(frontiers, self.registry, candidates, selected, route, subgoal,
                               self._pose, graph.node_xy(rnode) if rnode is not None else None)
        fr, bd, allm = MarkerArray(), MarkerArray(), MarkerArray()
        for s in specs:
            m = self._to_marker(s)
            allm.markers.append(m)
            if s["ns"] == "frontiers":
                fr.markers.append(m)
            else:                       # ports/port_label/candidates/selected/route/subgoal/attach
                bd.markers.append(m)
        # mission_and_target:完全照搬原版 coop_goal_nav 的显示形式与风格
        sub_xy = subgoal.xy if (subgoal is not None and subgoal.valid) else None
        mt = self._build_mission_target(goal, sub_xy, state)
        allm.markers.extend(mt.markers)
        self.frontier_pub.publish(fr)   # -> /{rid}/findgoal/frontier_markers
        self.boundary_pub.publish(bd)   # -> /{rid}/findgoal_boundary/boundary_markers
        self.mt_pub.publish(mt)         # -> /decision_viz/{rid}/mission_and_target(照搬原版)
        self.viz_pub.publish(allm)      # -> /{rid}/findgoal_v2/markers(合并版,备用)

    # ---- mission_and_target:照搬 src/coop_goal_nav 的 _publish_decision_viz 显示形式与风格 ----
    _ROBOT_COLORS = {
        "tb06": (1.0, 0.25, 0.10),   # 红橙
        "tb08": (0.10, 0.75, 1.0),   # 青蓝
        "tb10": (0.25, 1.0, 0.25),   # 绿
        "tb12": (1.0, 0.85, 0.10),   # 黄
    }

    def _robot_viz_color(self):
        return self._ROBOT_COLORS.get(self.robot, (1.0, 1.0, 0.20))

    def _viz_marker(self, ns, mid, mtype, x=0.0, y=0.0, z=0.0,
                    sx=0.08, sy=0.08, sz=0.08, r=1.0, g=1.0, b=1.0, a=1.0, text=""):
        m = Marker()
        m.header = Header(stamp=rospy.Time.now(), frame_id=self.frame)
        m.ns, m.id, m.type, m.action = ns, mid, mtype, Marker.ADD
        m.pose.position.x, m.pose.position.y, m.pose.position.z = x, y, z
        m.pose.orientation.w = 1.0
        m.scale.x, m.scale.y, m.scale.z = sx, sy, sz
        m.color.r, m.color.g, m.color.b, m.color.a = r, g, b, a
        m.text = text
        m.lifetime = rospy.Duration(self.marker_lifetime_sec)
        return m

    def _build_mission_target(self, goal, sub_xy, state):
        """构造 /decision_viz/{rid}/mission_and_target:目标点(车色柱)+ 执行点(绿方块)+ 车点 + 轨迹。"""
        arr = MarkerArray()
        clear = Marker()
        clear.header = Header(stamp=rospy.Time.now(), frame_id=self.frame)
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        r, g, b = self._robot_viz_color()
        state_name = State.NAMES.get(state, "?")

        if goal is not None:                      # 任务目标点(本车 mission)= 原版 own_mission
            gx, gy = goal
            arr.markers.append(self._viz_marker(
                "own_mission", 1, Marker.CYLINDER, gx, gy, 0.42,
                0.85, 0.85, 0.28, r, g, b, 0.92))
            arr.markers.append(self._viz_marker(
                "own_mission_text", 2, Marker.TEXT_VIEW_FACING, gx, gy, 1.30,
                0.0, 0.0, 0.34, 1.0, 1.0, 1.0, 1.0, "%s OWN MISSION" % self.robot))
            arr.markers.append(self._viz_marker(
                "selected_mission", 10, Marker.SPHERE, gx, gy, 0.72,
                0.78, 0.78, 0.78, r, g, b, 1.0))
            arr.markers.append(self._viz_marker(
                "selected_mission_text", 11, Marker.TEXT_VIEW_FACING, gx, gy, 1.65,
                0.0, 0.0, 0.38, 1.0, 1.0, 1.0, 1.0, "%s SELECTED %s" % (self.robot, self.robot)))

        if sub_xy is not None:                    # 当前 move_base 执行点 = 原版 local_target(绿方块)
            sx, sy = sub_xy
            arr.markers.append(self._viz_marker(
                "local_target", 20, Marker.CUBE, sx, sy, 0.62,
                0.62, 0.62, 0.62, 0.0, 1.0, 0.10, 1.0))
            arr.markers.append(self._viz_marker(
                "local_target_text", 21, Marker.TEXT_VIEW_FACING, sx, sy, 1.42,
                0.0, 0.0, 0.30, 1.0, 1.0, 1.0, 1.0,
                "%s LOCAL TARGET\n%s" % (self.robot, state_name)))

        if self._pose is not None:                # 本车彩色圆点 + 已行驶轨迹(车色)
            arr.markers.append(self._viz_marker(
                "robot_dot", 30, Marker.SPHERE, self._pose[0], self._pose[1], 0.30,
                0.34, 0.34, 0.34, r, g, b, 1.0))
            if len(self._traj_xy) >= 2:
                traj = self._viz_marker("trajectory", 31, Marker.LINE_STRIP,
                                        sx=0.12, sy=0.12, sz=0.12, r=r, g=g, b=b, a=0.9)
                for tx, ty in self._traj_xy:
                    traj.points.append(Point(tx, ty, 0.12))
                arr.markers.append(traj)
        return arr

    def _to_marker(self, s):
        m = Marker()
        m.header = Header(stamp=rospy.Time.now(), frame_id=s["frame"])
        m.ns = s["ns"]
        m.id = s["id"]
        m.type = _MARKER_TYPE.get(s["type"], Marker.SPHERE)
        m.action = Marker.ADD
        m.color.r, m.color.g, m.color.b, m.color.a = s["color"]
        sc = s["scale"]
        m.scale.x = m.scale.y = m.scale.z = sc
        if s["type"] == "line_strip":
            m.scale.x = sc
            m.points = [Point(p[0], p[1], 0.0) for p in (s["points"] or [])]
        elif s["pose"] is not None:
            m.pose.position = Point(s["pose"][0], s["pose"][1], 0.1)
            m.pose.orientation = Quaternion(0, 0, 0, 1)
        if s["text"]:
            m.text = s["text"]
        m.lifetime = rospy.Duration(self.marker_lifetime_sec)
        return m

    # ================= 结构化日志(§十六) =================
    def _log_expand_gate(self, evidence):
        counts = {"eligible": 0, "unknown": 0, "goal": 0, "near": 0,
                  "team": 0, "inside": 0, "useless": 0}
        useful = []
        for ev in evidence:
            if ev.eligible:
                counts["eligible"] += 1
            if ev.leads_unknown:
                counts["unknown"] += 1
            if ev.toward_goal:
                counts["goal"] += 1
            if ev.near_goal:
                counts["near"] += 1
            if ev.team_explored:
                counts["team"] += 1
            if ev.inside_local_map:
                counts["inside"] += 1
            if not ev.leads_unknown and not ev.toward_goal and not ev.near_goal:
                counts["useless"] += 1
            if ev.eligible and len(useful) < 5:
                useful.append("%s[%s,u=%.2f,dep=%.2f,risk=%.2f,dir=%.2f,dp=%.2f,dg=%.2f]" % (
                    ev.uid, ev.reason, ev.unknown_ratio, ev.unknown_depth,
                    ev.dead_end_risk, ev.goal_alignment, ev.goal_progress, ev.goal_distance))
        rospy.loginfo_throttle(
            2.0,
            "[v2 %s] EXPAND-GATE base=%d eligible=%d near=%d unknown=%d goal=%d "
            "team_soft=%d inside=%d local_no_value=%d | %s",
            self.robot, len(evidence), counts["eligible"], counts["near"],
            counts["unknown"], counts["goal"],
            counts["team"], counts["inside"], counts["useless"], " ".join(useful))

    def _log_expand(self, res):
        a = getattr(res, "adaptive", None)
        adapt = ("adaptive=off" if a is None or not a.enabled else
                 "adaptive rho=%.3f ell=%.3f eta=%.3f wg=%.2f wi=%.2f L=%.1f"
                 % (a.coverage, a.path_progress, a.eta,
                    a.w_goal, a.w_info, a.path_length_m))
        if res.failure:
            rospy.logwarn_throttle(
                2.0, "[v2 %s] EXPAND candidate-failure: %s | %s",
                self.robot, res.reason, adapt)
            return
        if res.mode in ("goc", "gog"):
            top = sorted(
                res.breakdowns,
                key=lambda b: (b.goal_distance, b.uid))[:5]
            detail = " ".join(
                "%s:Dgoal=%.2f" % (b.uid, b.goal_distance) for b in top)
        elif res.mode == "goc_plus":
            top = sorted(
                res.breakdowns,
                key=lambda b: (b.goal_probe_distance,
                               b.skel_dist + b.terminal_cost, b.uid))[:5]
            detail = " ".join(
                "%s:Dprobe=%.2f,Dtop=%.2f" % (
                    b.uid, b.goal_probe_distance,
                    b.skel_dist + b.terminal_cost) for b in top)
        elif res.mode == "nearest":
            top = sorted(
                res.breakdowns,
                key=lambda b: (b.skel_dist + b.terminal_cost, b.uid))[:5]
            detail = " ".join(
                "%s:D=%.2f(skel=%.2f+term=%.2f)" % (
                    b.uid, b.skel_dist + b.terminal_cost,
                    b.skel_dist, b.terminal_cost) for b in top)
        else:
            top = sorted(res.breakdowns, key=lambda b: b.bellman, reverse=True)[:5]
            detail = " ".join(
                "%s:V=%.2f(r=%.2f dir=%.2f prog=%.2f dep=%.2f risk=%.2f d=%.1f)" % (
                    b.uid, b.bellman, b.reward, b.goal_dir, b.goal_progress,
                    b.unknown_depth, b.dead_end_risk, b.skel_dist) for b in top)
        rospy.loginfo_throttle(
            1.0, "[v2 %s] EXPAND mode=%s cand=%d pick=%s(%s) | %s | %s",
            self.robot, res.mode, len(res.breakdowns),
            res.port.canonical_uid if res.port else None, res.reason,
            adapt, detail)


def main():
    DecisionNode()
    rospy.spin()


if __name__ == "__main__":
    main()
