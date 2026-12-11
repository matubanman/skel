"""port_registry —— 显式持久端口注册表(v2 全新核心)。

设计对应:阶段2 §2/§3 + §10 补订#1~#15。取代旧"每 tick 枚举骨架 degree-1 再回判"
与"位置键死端"。核心不变式:
  - 补订#11:每个输入前沿必 match 或 create 一个端口,后续任何环节不得静默丢。
  - 补订#2:端口身份 = 稳定 uid,anchor 只是当前挂接点,不作身份。
  - 补订#14:同一物理端口跨车多 uid -> alias 合并到确定性 canonical_uid(min_lex)。
  - 补订#3:全局状态按各车最新一手观测融合。
  - 补订#4:DEAD/CLOSED 只绑 canonical_uid;空间半径仅用于数据关联,绝不用于删除候选。
  - 运行基础候选 = OPEN ∧ ATTACHED ∧ 骨架与机器人连通；非一手启发式不得硬删除。

图接口(duck-typed;阶段4 由 graph_model.GraphModel 实现,单测用 mock):
  graph.node_exists(nid) -> bool
  graph.node_xy(nid) -> (x, y)
  graph.nearest_node(xy) -> (nid_or_None, dist)
  graph.connected(a, b) -> bool
"""
import math

from .port_descriptor import (Port, PortState, AttachmentState, alias_uid)


def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _cos(u, v):
    nu = math.hypot(u[0], u[1])
    nv = math.hypot(v[0], v[1])
    if nu < 1e-9 or nv < 1e-9:
        return 1.0  # 朝向缺失时不以方向否决关联
    return (u[0] * v[0] + u[1] * v[1]) / (nu * nv)


class PortRegistry(object):
    def __init__(self, robot_name, assoc_radius_m=0.6, match_dir_tol_deg=45.0,
                 reopen_on_firsthand_open=True):
        self.robot_name = robot_name
        self.assoc_radius_m = float(assoc_radius_m)
        self.dir_cos_tol = math.cos(math.radians(float(match_dir_tol_deg)))
        self.reopen = bool(reopen_on_firsthand_open)
        self.ports = {}       # canonical_uid -> Port
        self.alias_map = {}    # alias_uid -> canonical_uid(补订#14)
        self._next_local = 0

    # ================= 数据关联 =================
    def _associate(self, position, outward_dir):
        """补订#4/#14:空间半径 + 朝向夹角 找同一物理端口。返回 Port 或 None。不做任何删除。"""
        best = None
        best_d = None
        for p in self.ports.values():
            d = _dist(position, p.position)
            if d > self.assoc_radius_m:
                continue
            if _cos(outward_dir, p.outward_dir) < self.dir_cos_tol:
                continue  # 朝向不同 -> 不同物理端口(防两相邻异向前沿误并)
            if best_d is None or d < best_d:
                best_d, best = d, p
        return best

    # ================= 建/合并端口 =================
    def _create_port(self, source_robot, local_port_id, position, safe_position,
                     outward_dir, info_gain, stamp):
        canon = alias_uid(source_robot, local_port_id)
        p = Port(canon, source_robot, local_port_id, position, safe_position,
                 outward_dir, info_gain=info_gain, created_at=stamp)
        self.ports[canon] = p
        self.alias_map[canon] = canon
        return p

    def _recanonicalize(self, p):
        """补订#14:canonical = alias 集字典序最小;若变则重键,并修 alias_map。"""
        new_canon = min(p.alias_uids)
        if new_canon == p.canonical_uid:
            for a in p.alias_uids:
                self.alias_map[a] = p.canonical_uid
            return
        # 目标键已被别的端口占用 -> 合并
        if new_canon in self.ports and self.ports[new_canon] is not p:
            self._merge_ports(self.ports[new_canon], p)
            return
        self.ports.pop(p.canonical_uid, None)
        p.canonical_uid = new_canon
        self.ports[new_canon] = p
        for a in p.alias_uids:
            self.alias_map[a] = new_canon

    def _merge_ports(self, keep, drop):
        """把 drop 并入 keep(alias/观测),删除 drop,重算 canonical。"""
        if keep is drop:
            return keep
        keep.alias_uids |= drop.alias_uids
        for obs in drop.observations.values():
            keep.add_observation(obs.observer_robot, obs.state, obs.stamp, self.reopen)
            if obs.evidence_valid:
                keep.set_observation_evidence(
                    obs.observer_robot, obs.unknown_ratio, obs.unknown_depth,
                    obs.blockage_ratio, obs.evidence_stamp)
        keep.update_geometry(drop.position, drop.safe_position, drop.outward_dir,
                             drop.info_gain, drop.geometry_updated_at)
        self.ports.pop(drop.canonical_uid, None)
        self._recanonicalize(keep)
        return keep

    # ================= 摄入:本车一手前沿 =================
    def ingest_frontier(self, fobs, robot_name=None, stamp=None):
        """补订#11:一个前沿必 match 或 create。robot 亲测 -> 一手 OPEN 观测。返回 Port。"""
        robot = robot_name or getattr(fobs, "source_robot", None) or self.robot_name
        st = fobs.stamp if stamp is None else stamp
        p = self._associate(fobs.position, fobs.outward_dir)
        if p is not None:
            p.update_geometry(fobs.position, fobs.safe_position, fobs.outward_dir,
                              getattr(fobs, "info_gain", 0.0), st)
            p.add_observation(robot, PortState.OPEN, st, self.reopen)
            return p
        # 无匹配 -> 由本车铸造新 uid
        lid = self._next_local
        self._next_local += 1
        p = self._create_port(robot, lid, fobs.position, fobs.safe_position,
                              fobs.outward_dir, getattr(fobs, "info_gain", 0.0), st)
        p.add_observation(robot, PortState.OPEN, st, self.reopen)
        return p

    # ================= 摄入:队友一手 Port.msg =================
    def ingest_port_msg(self, source_robot, local_port_id, observer_robot,
                        position, safe_position, outward_dir, state, observed_at,
                        info_gain=0.0, evidence=None, evidence_stamp=None):
        """补订#12/#13/#14:队友广播的一手观测。alias 已知则直接更新,否则空间合并或新建。"""
        a_uid = alias_uid(source_robot, local_port_id)
        if a_uid in self.alias_map:
            p = self.ports[self.alias_map[a_uid]]
            p.update_geometry(position, safe_position, outward_dir, info_gain, observed_at)
            p.add_observation(observer_robot, state, observed_at, self.reopen)
            self._apply_remote_evidence(
                p, observer_robot, evidence, evidence_stamp, observed_at)
            return p
        p = self._associate(position, outward_dir)
        if p is not None:
            p.alias_uids.add(a_uid)
            self._recanonicalize(p)
            p = self.ports[self.alias_map[a_uid]]
            p.update_geometry(position, safe_position, outward_dir, info_gain, observed_at)
            p.add_observation(observer_robot, state, observed_at, self.reopen)
            self._apply_remote_evidence(
                p, observer_robot, evidence, evidence_stamp, observed_at)
            return p
        p = self._create_port(source_robot, local_port_id, position, safe_position,
                              outward_dir, info_gain, observed_at)
        p.add_observation(observer_robot, state, observed_at, self.reopen)
        self._apply_remote_evidence(
            p, observer_robot, evidence, evidence_stamp, observed_at)
        return p

    @staticmethod
    def _apply_remote_evidence(port, observer_robot, evidence,
                               evidence_stamp, observed_at):
        stamp = observed_at if evidence_stamp is None else evidence_stamp
        if evidence is None:
            port.clear_observation_evidence(observer_robot, stamp)
        else:
            port.set_observation_evidence(
                observer_robot, evidence[0], evidence[1], evidence[2], stamp)

    # ================= 状态变更(绑 uid,无空间删除) =================
    def mark_dead(self, canonical_uid, robot_name, stamp):
        """补订#4:端口探到死胡同 -> 绑 uid 记 DEAD 一手,绝不空间删除。"""
        p = self.ports.get(canonical_uid)
        if p is not None:
            p.add_observation(robot_name, PortState.DEAD, stamp, self.reopen)
        return p

    def mark_closed(self, canonical_uid, robot_name, stamp):
        p = self.ports.get(canonical_uid)
        if p is not None:
            p.add_observation(robot_name, PortState.CLOSED, stamp, self.reopen)
        return p

    def close_known_nonfrontiers(self, refreshed_uids, map_view, robot_name, stamp):
        """关闭已被本车地图覆盖、且本周期不再匹配真实前沿的 OPEN Port。

        队友来源 Port 只要进入本车已知区,本车就拥有一手地图证据可将其判 CLOSED；
        不再要求 ``robot_name`` 过去已经观测过该 Port。当前真实前沿由
        ``refreshed_uids`` 保护,因为前沿代表格本身也是已知自由格。
        """
        refreshed = set(refreshed_uids or ())
        closed = []
        for p in list(self.ports.values()):
            if p.global_state != PortState.OPEN or p.canonical_uid in refreshed:
                continue
            # 代表格本身必然是已知自由格；只有它不再接触未知区时才算进入地图内部。
            if map_view.is_known(p.position) and not map_view.is_frontier(p.position):
                self.mark_closed(p.canonical_uid, robot_name, stamp)
                closed.append(p.canonical_uid)
        return closed

    # ================= 挂接(每次骨架重建调用) =================
    def reattach_all(self, graph):
        """补订#5/#15:对每个 OPEN 端口重求锚节点+末端代价;挂上=ATTACHED,否则 DETACHED(不改 state)。"""
        for p in list(self.ports.values()):   # 快照:防并发摄入改字典
            if p.global_state != PortState.OPEN:
                p.attachment = AttachmentState.DETACHED
                continue
            anchor_xy = p.safe_position or p.position
            nid, _ = graph.nearest_node(anchor_xy)
            if nid is not None and graph.node_exists(nid):
                p.anchor_node_id = nid
                p.terminal_cost = _dist(graph.node_xy(nid), anchor_xy)
                p.attachment = AttachmentState.ATTACHED
            else:
                p.anchor_node_id = None
                p.attachment = AttachmentState.DETACHED

    def refresh_states(self):
        for p in list(self.ports.values()):
            p.refresh_state(self.reopen)

    # ================= 候选(唯一入选条件) =================
    def candidates(self, graph, robot_attach_node, excluded_uids=None):
        """候选 = OPEN ∧ ATTACHED ∧ 连通。

        ``excluded_uids`` 仅保留给明确 UID 级故障/人工排除；队友骨架覆盖不能再
        传入这里硬删除仍被一手观测持续确认的 OPEN 前沿。
        """
        excluded = set(excluded_uids or ())
        out = []
        for p in list(self.ports.values()):
            if p.canonical_uid in excluded:
                continue
            if p.global_state != PortState.OPEN:
                continue
            if p.attachment != AttachmentState.ATTACHED:
                continue
            if p.anchor_node_id is None:
                continue
            if not graph.connected(robot_attach_node, p.anchor_node_id):
                continue
            out.append(p)
        return out

    # ================= 查询 =================
    def get(self, canonical_uid):
        return self.ports.get(canonical_uid)

    def resolve(self, any_uid):
        """按 alias 或 canonical 取端口。"""
        if any_uid in self.ports:
            return self.ports[any_uid]
        c = self.alias_map.get(any_uid)
        return self.ports.get(c) if c else None

    def all_ports(self):
        return list(self.ports.values())

    def open_ports(self):
        return [p for p in self.ports.values() if p.global_state == PortState.OPEN]

    def __len__(self):
        return len(self.ports)
