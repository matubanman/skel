"""cooperation_manager —— 端口/意图/死端的收发缓存 + 新鲜度 + 防回声。

设计对应:阶段2 §2 + §10 补订#12/#13。纯 Python(操作普通结构,ROS 转换在 decision_node)。
硬约束:
  - 补订#13:每车只播【自身一手】观测;接收端订所有车话题直接融合(无二手转发、无回声)。
  - 只共享端口【描述】,【不共享 Bellman 值】(各车目标不同)。
  - 队友活动(active)只用于评分避让,【不删候选】。
"""
import math

from .port_descriptor import (PortState, pack_port_evidence,
                              unpack_port_evidence)


class TeammateIntent(object):
    __slots__ = ("robot", "pose", "goal", "state", "stamp", "observed_goal_mask",
                 "assist_goal_index", "assist_cost")

    def __init__(self, robot, pose, goal, state, stamp, observed_goal_mask=0,
                 assist_goal_index=-1, assist_cost=0.0):
        self.robot = robot
        self.pose = pose      # (x,y) 广播车位姿
        self.goal = goal      # (x,y)
        self.state = state
        self.stamp = float(stamp)
        self.observed_goal_mask = int(observed_goal_mask)
        self.assist_goal_index = int(assist_goal_index)
        self.assist_cost = float(assist_cost)


class CooperationManager(object):
    def __init__(self, robot_name, active_radius_m=1.5, intent_timeout_sec=3.0,
                 evidence_timeout_sec=30.0):
        self.robot_name = robot_name
        self.active_radius_m = float(active_radius_m)
        self.intent_timeout_sec = float(intent_timeout_sec)
        self.evidence_timeout_sec = float(evidence_timeout_sec)
        self._intents = {}    # robot -> TeammateIntent

    # ---------- 意图 ----------
    def update_intent(self, robot, pose, goal, state, stamp, observed_goal_mask=0,
                      assist_goal_index=-1, assist_cost=0.0):
        if robot == self.robot_name:
            return
        self._intents[robot] = TeammateIntent(
            robot, pose, goal, state, stamp, observed_goal_mask,
            assist_goal_index, assist_cost)

    def fresh_intents(self, now):
        return [it for it in self._intents.values()
                if (now - it.stamp) <= self.intent_timeout_sec]

    def teammate_observed_goal(self, goal_bit, now):
        """返回最近明确扫描到指定任务目标的队友；没有则返回 None。"""
        bit = int(goal_bit)
        for it in self.fresh_intents(now):
            if it.observed_goal_mask & bit:
                return it.robot
        return None

    def observed_goal_mask(self, now):
        """新鲜队友一手观测掩码的并集；接收端可自行做 sticky latch。"""
        mask = 0
        for it in self.fresh_intents(now):
            mask |= it.observed_goal_mask
        return mask

    def teammate_states(self, now):
        return {it.robot: it.state for it in self.fresh_intents(now)}

    def assist_claims(self, now):
        """goal_index -> (cost, robot)，同一目标只保留确定性最优声明。"""
        claims = {}
        for it in self.fresh_intents(now):
            idx = it.assist_goal_index
            if idx < 0:
                continue
            value = (it.assist_cost, it.robot)
            if idx not in claims or value < claims[idx]:
                claims[idx] = value
        return claims

    def met_teammate(self, robot_xy, own_map, now, meet_radius_m, require_los=True):
        """局部遇队友:某队友位姿在 meet_radius 内,且本车图内直线无已知墙(补订 C13)。"""
        for it in self.fresh_intents(now):
            if it.pose is None:
                continue
            d = ((robot_xy[0] - it.pose[0]) ** 2 + (robot_xy[1] - it.pose[1]) ** 2) ** 0.5
            if d > meet_radius_m:
                continue
            if require_los and own_map is not None and \
                    not own_map.line_known_free(robot_xy, it.pose):
                continue
            return True
        return False

    def skeleton_connected_to_teammate(self, graph, robot_node, now, attach_r=1.5):
        """本车骨架【连上队友骨架】= BOUNDARY 退出条件(旧版 met_teammate 语义;任务书§2.2)。
        本车挂接节点 与【某队友位姿最近的合并骨架节点】在同一连通分量。连通判定基于本车图
        剔跨已知墙边后的合并骨架 -> 真自由空间接触(非"隔墙假接触")。返回 (connected, teammate)。"""
        if robot_node is None:
            return False, None
        for it in self.fresh_intents(now):
            if it.pose is None:
                continue
            tnode, _td = graph.nearest_node(it.pose, max_r=attach_r)
            if tnode is not None and graph.connected(robot_node, tnode):
                return True, it.robot
        return False, None

    def active_uids(self, registry, now):
        """队友正在探(EXPAND 且目标落在某端口邻域)的端口 canonical_uid 集合 -> 评分避让。"""
        out = set()
        from .state_machine import State
        for it in self.fresh_intents(now):
            if it.state != State.EXPAND or it.goal is None:
                continue
            for p in registry.all_ports():
                pxy = p.safe_position or p.position
                d = ((pxy[0] - it.goal[0]) ** 2 + (pxy[1] - it.goal[1]) ** 2) ** 0.5
                if d <= self.active_radius_m:
                    out.add(p.canonical_uid)
        return out

    def reached_robots(self, now):
        from .state_machine import State
        return set(it.robot for it in self.fresh_intents(now) if it.state == State.REACHED)

    def skeleton_explored_uids(self, registry, team_skeletons,
                               forward_m=0.35, lateral_m=0.60, max_distance_m=1.20):
        """找出队友骨架沿未知方向穿过的 Port，供冲突软惩罚和诊断。

        只在骨架点位于 Port outward 前方且横向偏差很小时成立；队友骨架仅靠近
        或停在入口已知侧不会触发。限制局部距离可避免隔墙的远处平行骨架误判。
        这里只返回启发式集合，不伪造 CLOSED，也不能硬删除仍为 OPEN 的候选。
        """
        covered = set()
        fmin = max(0.0, float(forward_m))
        latmax = max(0.0, float(lateral_m))
        dmax = max(fmin, float(max_distance_m))
        for p in registry.open_ports():
            ux, uy = p.outward_dir or (0.0, 0.0)
            un = math.hypot(ux, uy)
            if un < 1e-9:
                continue
            ux, uy = ux / un, uy / un
            px, py = p.position
            hit = False
            for rid, points in team_skeletons.items():
                if rid == self.robot_name:
                    continue
                for x, y in points:
                    dx, dy = x - px, y - py
                    if dx * dx + dy * dy > dmax * dmax:
                        continue
                    forward = dx * ux + dy * uy
                    lateral = abs(dx * uy - dy * ux)
                    if forward >= fmin and lateral <= latmax:
                        covered.add(p.canonical_uid)
                        hit = True
                        break
                if hit:
                    break
        return covered

    # ---------- 端口收发(补订#13:只一手,无二手转发) ----------
    def own_port_msgs(self, registry, now):
        """本车对哪些端口有【一手】观测,就播哪些(observer=本车)。返回 msg-dict 列表。"""
        out = []
        for p in registry.all_ports():
            obs = p.observations.get(self.robot_name)
            if obs is None:
                continue  # 本车没一手观测的端口不播(防回声,补订#13)
            evidence_q = 0
            if (obs.evidence_valid and
                    float(now) - obs.evidence_stamp <= self.evidence_timeout_sec):
                evidence_q = pack_port_evidence(
                    obs.unknown_ratio, obs.unknown_depth, obs.blockage_ratio)
            pxy = p.position
            sxy = p.safe_position or p.position
            out.append(dict(
                source_robot=p.source_robot, local_port_id=p.local_port_id,
                observer_robot=self.robot_name,
                x=pxy[0], y=pxy[1], safe_x=sxy[0], safe_y=sxy[1],
                outward_x=p.outward_dir[0], outward_y=p.outward_dir[1],
                evidence_q=evidence_q, state=obs.state, observed_at=obs.stamp))
        return out

    def ingest_port_msgs(self, registry, msgs):
        """摄入队友一手观测(跳过 observer==本车 的回声,防御性)。"""
        n = 0
        for m in msgs:
            if m.get("observer_robot") == self.robot_name:
                continue
            evidence = unpack_port_evidence(m.get("evidence_q", 0))
            registry.ingest_port_msg(
                m["source_robot"], m["local_port_id"], m["observer_robot"],
                position=(m["x"], m["y"]), safe_position=(m["safe_x"], m["safe_y"]),
                outward_dir=(m["outward_x"], m["outward_y"]),
                state=m["state"], observed_at=m["observed_at"],
                info_gain=evidence[0] if evidence is not None else 0.0,
                evidence=evidence,
                evidence_stamp=m.get("evidence_at", m["observed_at"]))
            n += 1
        return n
