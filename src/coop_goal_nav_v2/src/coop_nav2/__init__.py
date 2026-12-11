"""coop_goal_nav_v2 纯算法库(不依赖 rospy,可脱 Gazebo 单测)。

模块:
- map_utils           : 本车 OccupancyGrid 只读视图(掩膜/间隙/可达/视线)
- frontier_detector   : 本车可达前沿检测(不截断/不打分/不融合/不丢弃)
- port_descriptor     : Port / PortObservation 数据类 + 状态融合规则
- port_registry       : 显式持久端口注册表(稳定 uid + 四态 + 挂接态 + 跨 uid 合并)
"""
