/*********************************************************************
 *
 * Software License Agreement (BSD License)
 *
 *  Copyright (c) 2008, Robert Bosch LLC.
 *  Copyright (c) 2015-2016, Jiri Horner.
 *  All rights reserved.
 *
 *  Redistribution and use in source and binary forms, with or without
 *  modification, are permitted provided that the following conditions
 *  are met:
 *
 *   * Redistributions of source code must retain the above copyright
 *     notice, this list of conditions and the following disclaimer.
 *   * Redistributions in binary form must reproduce the above
 *     copyright notice, this list of conditions and the following
 *     disclaimer in the documentation and/or other materials provided
 *     with the distribution.
 *   * Neither the name of the Jiri Horner nor the names of its
 *     contributors may be used to endorse or promote products derived
 *     from this software without specific prior written permission.
 *
 *  THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 *  "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 *  LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
 *  FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
 *  COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
 *  INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING,
 *  BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
 *  LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER
 *  CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT
 *  LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN
 *  ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
 *  POSSIBILITY OF SUCH DAMAGE.
 *
 *********************************************************************/

#include <explore/explore.h>

#include <algorithm>
#include <cmath>
#include <thread>

#include <geometry_msgs/PointStamped.h>

inline static bool operator==(const geometry_msgs::Point& one,
                              const geometry_msgs::Point& two)
{
  double dx = one.x - two.x;
  double dy = one.y - two.y;
  double dist = sqrt(dx * dx + dy * dy);
  return dist < 0.01;
}

namespace explore
{
Explore::Explore()
  : private_nh_("~")
  , tf_listener_(ros::Duration(10.0))
  , costmap_client_(private_nh_, relative_nh_, &tf_listener_)
  , move_base_client_("move_base")
  , has_prev_goal_(false)
  , prev_distance_(0)
  , last_markers_count_(0)
{
  double timeout;
  double min_frontier_size;
  double blacklist_ttl;
  private_nh_.param("planner_frequency", planner_frequency_, 1.0);
  private_nh_.param("progress_timeout", timeout, 30.0);
  progress_timeout_ = ros::Duration(timeout);
  private_nh_.param("visualize", visualize_, false);
  private_nh_.param("potential_scale", potential_scale_, 1e-3);
  private_nh_.param("orientation_scale", orientation_scale_, 0.0);
  private_nh_.param("gain_scale", gain_scale_, 1.0);
  private_nh_.param("min_frontier_size", min_frontier_size, 0.5);
  private_nh_.param("goal_bias_scale", goal_bias_scale_, 0.0);
  private_nh_.param("goal_greedy", goal_greedy_, false);
  private_nh_.param("persistent_exploration", persistent_exploration_, false);
  private_nh_.param("blacklist_ttl", blacklist_ttl, 60.0);
  blacklist_ttl_ = ros::Duration(std::max(0.0, blacklist_ttl));
  private_nh_.param("mission_goal_frame", mission_goal_frame_,
                    std::string("world"));
  goal_aware_ = (goal_greedy_ || goal_bias_scale_ > 0.0) &&
                private_nh_.getParam("mission_goal_x", mission_goal_x_) &&
                private_nh_.getParam("mission_goal_y", mission_goal_y_) &&
                std::isfinite(mission_goal_x_) && std::isfinite(mission_goal_y_);
  if ((goal_greedy_ || goal_bias_scale_ > 0.0) && !goal_aware_) {
    ROS_WARN("Goal bias requested without a finite mission goal; using original frontier score");
  }

  search_ = frontier_exploration::FrontierSearch(costmap_client_.getCostmap(),
                                                 potential_scale_, gain_scale_,
                                                 min_frontier_size);

  if (visualize_) {
    marker_array_publisher_ =
        private_nh_.advertise<visualization_msgs::MarkerArray>("frontiers", 10);
  }

  ROS_INFO("Waiting to connect to move_base server");
  move_base_client_.waitForServer();
  ROS_INFO("Connected to move_base server");

  exploring_timer_ =
      relative_nh_.createTimer(ros::Duration(1. / planner_frequency_),
                               [this](const ros::TimerEvent&) { makePlan(); });
}

Explore::~Explore()
{
  stop();
}

void Explore::visualizeFrontiers(
    const std::vector<frontier_exploration::Frontier>& frontiers)
{
  std_msgs::ColorRGBA blue;
  blue.r = 0;
  blue.g = 0;
  blue.b = 1.0;
  blue.a = 1.0;
  std_msgs::ColorRGBA red;
  red.r = 1.0;
  red.g = 0;
  red.b = 0;
  red.a = 1.0;
  std_msgs::ColorRGBA green;
  green.r = 0;
  green.g = 1.0;
  green.b = 0;
  green.a = 1.0;

  ROS_DEBUG("visualising %lu frontiers", frontiers.size());
  visualization_msgs::MarkerArray markers_msg;
  std::vector<visualization_msgs::Marker>& markers = markers_msg.markers;
  visualization_msgs::Marker m;

  m.header.frame_id = costmap_client_.getGlobalFrameID();
  m.header.stamp = ros::Time::now();
  m.ns = "frontiers";
  m.scale.x = 1.0;
  m.scale.y = 1.0;
  m.scale.z = 1.0;
  m.color.r = 0;
  m.color.g = 0;
  m.color.b = 255;
  m.color.a = 255;
  // lives forever
  m.lifetime = ros::Duration(0);
  m.frame_locked = true;

  // weighted frontiers are always sorted
  double min_cost = frontiers.empty() ? 0. : frontiers.front().cost;

  m.action = visualization_msgs::Marker::ADD;
  size_t id = 0;
  for (auto& frontier : frontiers) {
    m.type = visualization_msgs::Marker::POINTS;
    m.id = int(id);
    m.pose.position = {};
    m.scale.x = 0.1;
    m.scale.y = 0.1;
    m.scale.z = 0.1;
    m.points = frontier.points;
    const geometry_msgs::Point& executable_goal =
        goal_greedy_ ? frontier.travel_point : frontier.centroid;
    if (goalOnBlacklist(executable_goal)) {
      m.color = red;
    } else {
      m.color = blue;
    }
    markers.push_back(m);
    ++id;
    m.type = visualization_msgs::Marker::SPHERE;
    m.id = int(id);
    m.pose.position = frontier.initial;
    // scale frontier according to its cost (costier frontiers will be smaller)
    double scale = std::min(std::abs(min_cost * 0.4 / frontier.cost), 0.5);
    m.scale.x = scale;
    m.scale.y = scale;
    m.scale.z = scale;
    m.points = {};
    m.color = green;
    markers.push_back(m);
    ++id;
  }
  size_t current_markers_count = markers.size();

  // delete previous markers, which are now unused
  m.action = visualization_msgs::Marker::DELETE;
  for (; id < last_markers_count_; ++id) {
    m.id = int(id);
    markers.push_back(m);
  }

  last_markers_count_ = current_markers_count;
  marker_array_publisher_.publish(markers_msg);
}

void Explore::makePlan()
{
  pruneBlacklist();

  // find frontiers
  auto pose = costmap_client_.getRobotPose();
  if (goal_greedy_ && has_prev_goal_) {
    const auto state = move_base_client_.getState();
    if (state == actionlib::SimpleClientGoalState::ACTIVE ||
        state == actionlib::SimpleClientGoalState::PENDING) {
      // A slightly moving frontier must not preempt an executable goal every
      // planning tick.  Keep the action until it finishes or genuinely stalls.
      const double remaining = std::hypot(
          pose.position.x - prev_goal_.x, pose.position.y - prev_goal_.y);
      if (remaining < prev_distance_ - 0.10) {
        prev_distance_ = remaining;
        last_progress_ = ros::Time::now();
      }
      if (ros::Time::now() - last_progress_ <= progress_timeout_) {
        return;
      }
      ROS_WARN("Goal-greedy frontier stalled; blacklisting (%.2f, %.2f)",
               prev_goal_.x, prev_goal_.y);
      addToBlacklist(prev_goal_);
      move_base_client_.cancelAllGoals();
      has_prev_goal_ = false;
    }
  }
  // get frontiers sorted according to cost
  auto frontiers = search_.searchFrom(pose.position);
  if (goal_aware_ && !frontiers.empty()) {
    geometry_msgs::PointStamped mission_world;
    geometry_msgs::PointStamped mission_map;
    mission_world.header.frame_id = mission_goal_frame_;
    mission_world.header.stamp = ros::Time(0);
    mission_world.point.x = mission_goal_x_;
    mission_world.point.y = mission_goal_y_;
    try {
      tf_listener_.transformPoint(costmap_client_.getGlobalFrameID(),
                                  mission_world, mission_map);
      if (goal_greedy_) {
        // Strict target-greedy baseline: all candidates already belong to the
        // robot-reachable free-space component.  Rank their executable known-
        // free points only by distance to the assigned final target.  The
        // original frontier cost is used solely as a deterministic tie-break.
        std::stable_sort(
            frontiers.begin(), frontiers.end(),
            [&mission_map](const frontier_exploration::Frontier& a,
                           const frontier_exploration::Frontier& b) {
              const double da =
                  std::hypot(a.travel_point.x - mission_map.point.x,
                             a.travel_point.y - mission_map.point.y);
              const double db =
                  std::hypot(b.travel_point.x - mission_map.point.x,
                             b.travel_point.y - mission_map.point.y);
              if (std::abs(da - db) > 1e-6) {
                return da < db;
              }
              return a.cost < b.cost;
            });
        ROS_DEBUG("goal-greedy frontier ranking active, target=(%.2f, %.2f)",
                  mission_map.point.x, mission_map.point.y);
      } else {
        const double robot_goal_distance =
            std::hypot(pose.position.x - mission_map.point.x,
                       pose.position.y - mission_map.point.y);
        for (auto& frontier : frontiers) {
          const double frontier_goal_distance =
              std::hypot(frontier.middle.x - mission_map.point.x,
                         frontier.middle.y - mission_map.point.y);
          frontier.cost += goal_bias_scale_ *
                           (frontier_goal_distance - robot_goal_distance);
        }
        std::sort(frontiers.begin(), frontiers.end(),
                  [](const frontier_exploration::Frontier& a,
                     const frontier_exploration::Frontier& b) {
                    return a.cost < b.cost;
                  });
        ROS_DEBUG("goal-aware frontier ranking active, target=(%.2f, %.2f), bias=%.3f",
                  mission_map.point.x, mission_map.point.y, goal_bias_scale_);
      }
    } catch (const tf::TransformException& exc) {
      ROS_WARN_THROTTLE(5.0, "Goal transform unavailable; retaining original frontier score: %s",
                        exc.what());
    }
  }
  ROS_DEBUG("found %lu frontiers", frontiers.size());
  for (size_t i = 0; i < frontiers.size(); ++i) {
    ROS_DEBUG("frontier %zd cost: %f", i, frontiers[i].cost);
  }

  if (frontiers.empty()) {
    if (persistent_exploration_) {
      move_base_client_.cancelAllGoals();
      has_prev_goal_ = false;
      ROS_WARN_THROTTLE(5.0, "No reachable frontier is currently available; waiting for map updates");
    } else {
      stop();
    }
    return;
  }

  // publish frontiers as visualization markers
  if (visualize_) {
    visualizeFrontiers(frontiers);
  }

  // find non blacklisted frontier
  auto frontier =
      std::find_if_not(frontiers.begin(), frontiers.end(),
                       [this](const frontier_exploration::Frontier& f) {
                         return goalOnBlacklist(
                             goal_greedy_ ? f.travel_point : f.centroid);
                       });
  if (frontier == frontiers.end()) {
    if (persistent_exploration_) {
      move_base_client_.cancelAllGoals();
      has_prev_goal_ = false;
      ROS_WARN_THROTTLE(5.0, "All reachable frontiers are temporarily blacklisted; waiting for retry");
    } else {
      stop();
    }
    return;
  }
  geometry_msgs::Point target_position =
      goal_greedy_ ? frontier->travel_point : frontier->centroid;

  // time out if we are not making any progress
  bool same_goal = has_prev_goal_ && prev_goal_ == target_position;
  prev_goal_ = target_position;
  has_prev_goal_ = true;
  if (!goal_greedy_ && (!same_goal || prev_distance_ > frontier->min_distance)) {
    // we have different goal or we made some progress
    last_progress_ = ros::Time::now();
    prev_distance_ = frontier->min_distance;
  }
  // black list if we've made no progress for a long time
  if (!goal_greedy_ &&
      ros::Time::now() - last_progress_ > progress_timeout_) {
    addToBlacklist(target_position);
    ROS_DEBUG("Adding current goal to black list");
    has_prev_goal_ = false;
    makePlan();
    return;
  }

  // we don't need to do anything if we still pursuing the same goal
  if (same_goal) {
    return;
  }

  if (goal_greedy_) {
    prev_distance_ = std::hypot(pose.position.x - target_position.x,
                                pose.position.y - target_position.y);
    last_progress_ = ros::Time::now();
  }

  // send goal to move_base if we have something new to pursue
  move_base_msgs::MoveBaseGoal goal;
  goal.target_pose.pose.position = target_position;
  goal.target_pose.pose.orientation.w = 1.;
  goal.target_pose.header.frame_id = costmap_client_.getGlobalFrameID();
  goal.target_pose.header.stamp = ros::Time::now();
  move_base_client_.sendGoal(
      goal, [this, target_position](
                const actionlib::SimpleClientGoalState& status,
                const move_base_msgs::MoveBaseResultConstPtr& result) {
        reachedGoal(status, result, target_position);
      });
}

bool Explore::goalOnBlacklist(const geometry_msgs::Point& goal)
{
  constexpr static size_t tolerace = 5;
  costmap_2d::Costmap2D* costmap2d = costmap_client_.getCostmap();

  // check if a goal is on the blacklist for goals that we're pursuing
  for (auto& frontier_goal : frontier_blacklist_) {
    double x_diff = fabs(goal.x - frontier_goal.point.x);
    double y_diff = fabs(goal.y - frontier_goal.point.y);

    if (x_diff < tolerace * costmap2d->getResolution() &&
        y_diff < tolerace * costmap2d->getResolution())
      return true;
  }
  return false;
}

void Explore::addToBlacklist(const geometry_msgs::Point& goal)
{
  constexpr static size_t tolerance = 5;
  costmap_2d::Costmap2D* costmap2d = costmap_client_.getCostmap();
  const double spatial_tolerance = tolerance * costmap2d->getResolution();
  for (auto& entry : frontier_blacklist_) {
    if (fabs(goal.x - entry.point.x) < spatial_tolerance &&
        fabs(goal.y - entry.point.y) < spatial_tolerance) {
      entry.point = goal;
      entry.stamp = ros::Time::now();
      return;
    }
  }
  frontier_blacklist_.push_back({goal, ros::Time::now()});
}

void Explore::pruneBlacklist()
{
  if (blacklist_ttl_.isZero()) {
    return;
  }
  const ros::Time now = ros::Time::now();
  frontier_blacklist_.erase(
      std::remove_if(frontier_blacklist_.begin(), frontier_blacklist_.end(),
                     [&now, this](const BlacklistedGoal& entry) {
                       return now - entry.stamp >= blacklist_ttl_;
                     }),
      frontier_blacklist_.end());
}

void Explore::reachedGoal(const actionlib::SimpleClientGoalState& status,
                          const move_base_msgs::MoveBaseResultConstPtr&,
                          const geometry_msgs::Point& frontier_goal)
{
  ROS_DEBUG("Reached goal with status: %s", status.toString().c_str());
  if (status == actionlib::SimpleClientGoalState::ABORTED) {
    addToBlacklist(frontier_goal);
    has_prev_goal_ = false;
    ROS_DEBUG("Adding current goal to black list");
  }
  if (goal_greedy_ && status == actionlib::SimpleClientGoalState::SUCCEEDED) {
    // Reaching an inward safe point does not guarantee the entire unknown
    // frontier became visible.  Avoid sending the identical goal in a loop.
    addToBlacklist(frontier_goal);
    has_prev_goal_ = false;
  }

  // find new goal immediatelly regardless of planning frequency.
  // execute via timer to prevent dead lock in move_base_client (this is
  // callback for sendGoal, which is called in makePlan). the timer must live
  // until callback is executed.
  oneshot_ = relative_nh_.createTimer(
      ros::Duration(0, 0), [this](const ros::TimerEvent&) { makePlan(); },
      true);
}

void Explore::start()
{
  exploring_timer_.start();
}

void Explore::stop()
{
  move_base_client_.cancelAllGoals();
  exploring_timer_.stop();
  ROS_INFO("Exploration stopped.");
}

}  // namespace explore

int main(int argc, char** argv)
{
  ros::init(argc, argv, "explore");
  if (ros::console::set_logger_level(ROSCONSOLE_DEFAULT_NAME,
                                     ros::console::levels::Debug)) {
    ros::console::notifyLoggerLevelsChanged();
  }
  explore::Explore explore;
  ros::spin();

  return 0;
}
