# 单端口一手观测(替代旧 /port_desc 的 PoseArray 隐式编码)
# 补订#13:每台车只广播自身【直接产生的一手】观测;接收车订阅所有车话题直接融合(禁二手转发)。
string   source_robot     # 补订#2:uid 铸造者(端口首次被谁创建)
uint32   local_port_id    # 补订#2:铸造车内部序号;alias uid = source_robot + ":" + local_port_id
string   observer_robot   # 补订#12:本次直接观测者(可 != source_robot,支持他车对已有端口发一手更新)
float64  x                # 端口代表点(world)
float64  y
float64  safe_x           # 已知自由区内的安全导航点(world)
float64  safe_y
float64  outward_x        # 朝向单位向量(已知->未知)
float64  outward_y
# Compact first-hand forward-profile evidence.  Bits 0..7 encode I (unknown
# ratio), 8..15 encode D (unknown depth), 16..23 encode B (blockage), bit 24
# marks the tuple valid, and bits 25..31 are reserved for the codec version.
# Each scalar is round(255*x), so one complete I/D/B tuple costs four bytes.
uint32   evidence_q
uint8    state            # 0 UNOBSERVED / 1 OPEN / 2 CLOSED / 3 DEAD(补订#3)
float64  observed_at      # 该一手观测时间戳(最新一手优先)
# 注:不传 anchor_node_id —— 锚节点是各车本地骨架的量,重建即变,不跨车共享。
