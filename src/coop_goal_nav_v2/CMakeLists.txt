cmake_minimum_required(VERSION 3.0.2)
project(coop_goal_nav_v2)

find_package(catkin REQUIRED COMPONENTS
  rospy
  std_msgs
  geometry_msgs
  nav_msgs
  tf2_ros
  visualization_msgs
  message_generation
)

add_message_files(
  FILES
  Port.msg
  PortArray.msg
  RobotIntent.msg
  PortScoreArray.msg
  CompactGraph.msg
)

generate_messages(
  DEPENDENCIES
  std_msgs
)

catkin_package(
  CATKIN_DEPENDS rospy std_msgs geometry_msgs nav_msgs tf2_ros visualization_msgs message_runtime
)

include_directories(${catkin_INCLUDE_DIRS})

if(CATKIN_ENABLE_TESTING)
  catkin_add_nosetests(tests/test_compact_codec.py)
endif()

catkin_install_python(PROGRAMS
  scripts/decision_node.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY src/coop_nav2
  DESTINATION ${CATKIN_GLOBAL_PYTHON_DESTINATION}
  FILES_MATCHING PATTERN "*.py"
)

install(DIRECTORY launch config rviz
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
