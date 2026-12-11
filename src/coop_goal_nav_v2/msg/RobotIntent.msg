# 机器人意图(替代旧 /skeleton_intent 的 PoseStamped 隐式编码)
std_msgs/Header header
string   robot
float64  pose_x           # 广播车当前位姿(供"局部遇队友"判定,补订 C13)
float64  pose_y
float64  goal_x
float64  goal_y
uint32   mission_id
int32    target_node      # 目标挂接骨架节点(<0 表示未挂接)
uint8    state            # 与 state_machine 一致:0 WAIT / 1 BOUNDARY / 2 EXPAND / 3 NORMAL / 4 REACHED
uint32   observed_goal_mask # 本车局部地图已扫描到的任务目标位掩码(bit顺序与~robots一致)
int32    assist_goal_index  # 正在机会式确认的队友目标下标；-1 表示无协助
float64  assist_cost        # 协助最坏额外路径估计(m)，供多车确定性仲裁
