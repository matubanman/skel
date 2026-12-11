cmake_minimum_required(VERSION 3.0.2)
project(coop_goal_nav)

find_package(catkin REQUIRED)

catkin_package()

catkin_install_python(PROGRAMS
  scripts/baseline_history_viz.py
  scripts/dynamic_world_map_tf.py
  scripts/odom_tf_broadcaster.py
  scripts/official_then_go_supervisor.py
  scripts/scan_inf_to_max.py
  scripts/send_missions.py
  scripts/skeleton_extractor.py
  scripts/skeleton_merger.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

# Keep the map nodes together so the ideal-map publisher imports the source
# module directly in both source and install spaces.
install(PROGRAMS
  scripts/ideal_partial_map_publisher.py
  scripts/reference_map_publisher.py
  DESTINATION ${CATKIN_PACKAGE_BIN_DESTINATION}
)

install(DIRECTORY launch config urdf meshes worlds rviz
  DESTINATION ${CATKIN_PACKAGE_SHARE_DESTINATION}
)
