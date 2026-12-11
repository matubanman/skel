"""port_descriptor —— Port / PortObservation 数据类 + 状态融合规则。

设计对应:阶段2 §3 数据类型 + §10 补订#3(状态融合)/#12(observer)/#13(一手 only)。
纯 Python,无 rospy 依赖。
"""


class PortState(object):
    UNOBSERVED = 0
    OPEN = 1
    CLOSED = 2
    DEAD = 3
    NAMES = {0: "UNOBSERVED", 1: "OPEN", 2: "CLOSED", 3: "DEAD"}


class AttachmentState(object):
    DETACHED = 0
    ATTACHED = 1
    NAMES = {0: "DETACHED", 1: "ATTACHED"}


EVIDENCE_VALID_BIT = 1 << 24
EVIDENCE_VALUE_MASK = 0xff


def _q8(value):
    return int(round(255.0 * max(0.0, min(1.0, float(value)))))


def pack_port_evidence(unknown_ratio, unknown_depth, blockage_ratio):
    """Pack one normalized I/D/B tuple into the four-byte wire format."""
    return (EVIDENCE_VALID_BIT |
            _q8(unknown_ratio) |
            (_q8(unknown_depth) << 8) |
            (_q8(blockage_ratio) << 16))


def unpack_port_evidence(value):
    """Return ``(I,D,B)`` or ``None`` when the packed tuple is invalid."""
    value = int(value)
    if not value & EVIDENCE_VALID_BIT:
        return None
    return ((value & EVIDENCE_VALUE_MASK) / 255.0,
            ((value >> 8) & EVIDENCE_VALUE_MASK) / 255.0,
            ((value >> 16) & EVIDENCE_VALUE_MASK) / 255.0)


def alias_uid(source_robot, local_port_id):
    """补订#2:alias uid = "source_robot:local_port_id"。"""
    return "%s:%d" % (source_robot, int(local_port_id))


class PortObservation(object):
    """补订#3/#12/#13:一台车对某端口的一次【一手】直接观测(v1 只有一手)。"""
    __slots__ = ("observer_robot", "state", "stamp", "unknown_ratio",
                 "unknown_depth", "blockage_ratio", "evidence_stamp",
                 "evidence_valid")

    def __init__(self, observer_robot, state, stamp):
        self.observer_robot = observer_robot  # 补订#12:本次直接观测者
        self.state = state
        self.stamp = float(stamp)
        self.unknown_ratio = 0.0
        self.unknown_depth = 0.0
        self.blockage_ratio = 0.0
        self.evidence_stamp = float("-inf")
        self.evidence_valid = False

    def set_evidence(self, unknown_ratio, unknown_depth, blockage_ratio, stamp):
        stamp = float(stamp)
        if stamp < self.evidence_stamp:
            return False
        self.unknown_ratio = max(0.0, min(1.0, float(unknown_ratio)))
        self.unknown_depth = max(0.0, min(1.0, float(unknown_depth)))
        self.blockage_ratio = max(0.0, min(1.0, float(blockage_ratio)))
        self.evidence_stamp = stamp
        self.evidence_valid = True
        return True

    def clear_evidence(self, stamp):
        stamp = float(stamp)
        if stamp < self.evidence_stamp:
            return False
        self.evidence_stamp = stamp
        self.evidence_valid = False
        return True

    def __repr__(self):
        return "Obs(%s,%s,t=%.1f)" % (self.observer_robot, PortState.NAMES[self.state], self.stamp)


def fuse_state(observations, reopen_on_firsthand_open=True):
    """补订#3:按各车【最新一手】归约全局观测态。

    observations: {observer_robot: PortObservation}(每车已只留最新一手)。
    规则:DEAD/CLOSED 除非有【更晚】的一手 OPEN 否则保持;空 -> UNOBSERVED。
    reopen=False 时 DEAD/CLOSED 一旦出现即永久(不被更晚 OPEN 复活)。
    """
    if not observations:
        return PortState.UNOBSERVED
    NEG = float("-inf")
    to = tc = td = NEG
    for o in observations.values():
        if o.state == PortState.OPEN:
            to = max(to, o.stamp)
        elif o.state == PortState.CLOSED:
            tc = max(tc, o.stamp)
        elif o.state == PortState.DEAD:
            td = max(td, o.stamp)

    if not reopen_on_firsthand_open:
        if td > NEG:
            return PortState.DEAD
        if tc > NEG:
            return PortState.CLOSED
        if to > NEG:
            return PortState.OPEN
        return PortState.UNOBSERVED

    # reopen 允许:负态仅被【严格更晚】的 OPEN 推翻(同时刻判负,偏保守)
    if td > NEG and td >= to:
        return PortState.DEAD
    if tc > NEG and tc >= to:
        return PortState.CLOSED
    if to > NEG:
        return PortState.OPEN
    return PortState.UNOBSERVED


class Port(object):
    """显式持久端口(阶段2 §3)。身份 = canonical_uid(补订#2/#14),永不用 anchor 作身份。"""

    def __init__(self, canonical_uid, source_robot, local_port_id,
                 position, safe_position, outward_dir, info_gain=0.0, created_at=0.0):
        self.canonical_uid = canonical_uid          # 补订#14:规范身份
        self.alias_uids = set([alias_uid(source_robot, local_port_id)])  # 补订#14
        self.source_robot = source_robot
        self.local_port_id = int(local_port_id)
        self.position = position
        self.safe_position = safe_position
        self.outward_dir = outward_dir
        self.info_gain = float(info_gain)
        self.observations = {}                       # 补订#3:{observer_robot: PortObservation}
        self.global_state = PortState.UNOBSERVED
        self.attachment = AttachmentState.DETACHED   # 补订#15:与 global_state 正交
        self.anchor_node_id = None                   # 当前挂接真实节点(ATTACHED 时有效)
        self.terminal_cost = 0.0                     # 补订#5:锚->安全点末端代价
        self.created_at = float(created_at)
        self.updated_at = float(created_at)
        # 端口身份稳定,但几何位置必须随最新一手前沿推进。单独记录几何时间,
        # 避免较旧的队友消息把新前沿坐标覆盖回地图内部。
        self.geometry_updated_at = float(created_at)

    # ---- 观测 ----
    def add_observation(self, observer_robot, state, stamp, reopen=True):
        """补订#3:写入一条一手观测,只保留该 observer 的最新;刷新 global_state。"""
        prev = self.observations.get(observer_robot)
        if prev is None or stamp >= prev.stamp:
            self.observations[observer_robot] = PortObservation(observer_robot, state, stamp)
        self.updated_at = max(self.updated_at, float(stamp))
        self.refresh_state(reopen)
        return self.global_state

    def set_observation_evidence(self, observer_robot, unknown_ratio,
                                 unknown_depth, blockage_ratio, stamp):
        """Attach a same-observer I/D/B tuple without changing port state."""
        obs = self.observations.get(observer_robot)
        if obs is None:
            return False
        return obs.set_evidence(
            unknown_ratio, unknown_depth, blockage_ratio, stamp)

    def clear_observation_evidence(self, observer_robot, stamp):
        obs = self.observations.get(observer_robot)
        return obs.clear_evidence(stamp) if obs is not None else False

    def latest_observation_evidence(self, now=None, max_age_sec=None,
                                    exclude_observer=None):
        """Return the freshest intact first-hand tuple; never mix observers."""
        best = None
        for obs in self.observations.values():
            if obs.observer_robot == exclude_observer or not obs.evidence_valid:
                continue
            if obs.state != PortState.OPEN:
                continue
            if (now is not None and max_age_sec is not None and
                    float(now) - obs.evidence_stamp > float(max_age_sec)):
                continue
            if best is None or obs.evidence_stamp > best.evidence_stamp:
                best = obs
        if best is None:
            return None
        return (best.unknown_ratio, best.unknown_depth,
                best.blockage_ratio, best.evidence_stamp,
                best.observer_robot)

    def refresh_state(self, reopen=True):
        self.global_state = fuse_state(self.observations, reopen)
        return self.global_state

    def update_geometry(self, position, safe_position, outward_dir, info_gain, stamp):
        """用不早于当前几何的一手观测刷新动态位置,稳定 UID 不变。"""
        stamp = float(stamp)
        if stamp < self.geometry_updated_at:
            return False
        self.position = tuple(position)
        self.safe_position = tuple(safe_position) if safe_position is not None else tuple(position)
        self.outward_dir = tuple(outward_dir)
        self.info_gain = float(info_gain)
        self.geometry_updated_at = stamp
        self.updated_at = max(self.updated_at, stamp)
        return True

    def is_open(self):
        return self.global_state == PortState.OPEN

    def is_candidate_eligible_local(self):
        """补订#15:候选局部条件 = OPEN ∧ ATTACHED(骨架连通性由 registry 再查)。"""
        return self.global_state == PortState.OPEN and self.attachment == AttachmentState.ATTACHED

    def __repr__(self):
        return "Port(%s state=%s attach=%s aliases=%s)" % (
            self.canonical_uid, PortState.NAMES[self.global_state],
            AttachmentState.NAMES[self.attachment], sorted(self.alias_uids))
