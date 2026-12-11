#include <explore/frontier_search.h>

#include <mutex>
#include <cmath>
#include <limits>
#include <unordered_set>

#include <costmap_2d/cost_values.h>
#include <costmap_2d/costmap_2d.h>
#include <geometry_msgs/Point.h>

#include <explore/costmap_tools.h>

namespace frontier_exploration
{
using costmap_2d::LETHAL_OBSTACLE;
using costmap_2d::NO_INFORMATION;
using costmap_2d::FREE_SPACE;

FrontierSearch::FrontierSearch(costmap_2d::Costmap2D* costmap,
                               double potential_scale, double gain_scale,
                               double min_frontier_size)
  : costmap_(costmap)
  , potential_scale_(potential_scale)
  , gain_scale_(gain_scale)
  , min_frontier_size_(min_frontier_size)
{
}

std::vector<Frontier> FrontierSearch::searchFrom(geometry_msgs::Point position)
{
  std::vector<Frontier> frontier_list;

  // Sanity check that robot is inside costmap bounds before searching
  unsigned int mx, my;
  if (!costmap_->worldToMap(position.x, position.y, mx, my)) {
    ROS_ERROR("Robot out of costmap bounds, cannot search for frontiers");
    return frontier_list;
  }

  // make sure map is consistent and locked for duration of search
  std::lock_guard<costmap_2d::Costmap2D::mutex_t> lock(*(costmap_->getMutex()));

  map_ = costmap_->getCharMap();
  size_x_ = costmap_->getSizeInCellsX();
  size_y_ = costmap_->getSizeInCellsY();

  // initialize flag arrays to keep track of visited and frontier cells
  std::vector<bool> frontier_flag(size_x_ * size_y_, false);
  std::vector<bool> visited_flag(size_x_ * size_y_, false);

  // initialize breadth first search
  std::queue<unsigned int> bfs;

  // find closest clear cell to start search
  unsigned int clear, pos = costmap_->getIndex(mx, my);
  if (nearestCell(clear, pos, FREE_SPACE, *costmap_)) {
    bfs.push(clear);
  } else {
    bfs.push(pos);
    ROS_WARN("Could not find nearby clear cell to start search");
  }
  visited_flag[bfs.front()] = true;

  while (!bfs.empty()) {
    unsigned int idx = bfs.front();
    bfs.pop();

    // iterate over 4-connected neighbourhood
    for (unsigned nbr : nhood4(idx, *costmap_)) {
      // add to queue all free, unvisited cells, use descending search in case
      // initialized on non-free cell
      if (map_[nbr] <= map_[idx] && !visited_flag[nbr]) {
        visited_flag[nbr] = true;
        bfs.push(nbr);
        // check if cell is new frontier cell (unvisited, NO_INFORMATION, free
        // neighbour)
      } else if (isNewFrontierCell(nbr, frontier_flag)) {
        frontier_flag[nbr] = true;
        Frontier new_frontier = buildNewFrontier(nbr, pos, frontier_flag);
        if (new_frontier.size * costmap_->getResolution() >=
            min_frontier_size_) {
          frontier_list.push_back(new_frontier);
        }
      }
    }
  }

  // The frontier itself is unknown.  An arbitrary immediately adjacent free
  // cell may still be inside the inflated wall band or at the edge of unknown
  // space, where Navfn/TEB repeatedly aborts.  Choose a short, robot-reachable
  // inward point using this robot's costmap; the frontier ranking is unchanged.
  for (auto& frontier : frontier_list) {
    frontier.travel_point = chooseTravelPoint(frontier, visited_flag);
  }

  // set costs of frontiers
  for (auto& frontier : frontier_list) {
    frontier.cost = frontierCost(frontier);
  }
  std::sort(
      frontier_list.begin(), frontier_list.end(),
      [](const Frontier& f1, const Frontier& f2) { return f1.cost < f2.cost; });

  return frontier_list;
}

geometry_msgs::Point FrontierSearch::chooseTravelPoint(
    const Frontier& frontier, const std::vector<bool>& reachable_free)
{
  unsigned int mx, my;
  if (!costmap_->worldToMap(frontier.middle.x, frontier.middle.y, mx, my)) {
    return frontier.travel_point;
  }
  const unsigned int frontier_idx = costmap_->getIndex(mx, my);
  const double res = costmap_->getResolution();
  const int max_steps = std::max(1, static_cast<int>(std::ceil(0.60 / res)));
  const int check_steps = std::max(1, static_cast<int>(std::ceil(0.35 / res)));
  const double preferred_clearance = 0.25;
  std::queue<std::pair<unsigned int, int>> queue;
  std::unordered_set<unsigned int> seen;
  for (unsigned int idx : nhood4(frontier_idx, *costmap_)) {
    if (reachable_free[idx] && map_[idx] == FREE_SPACE) {
      queue.push({idx, 0});
      seen.insert(idx);
    }
  }

  bool found = false;
  bool found_preferred = false;
  double best_clearance = -1.0;
  double best_distance = std::numeric_limits<double>::infinity();
  geometry_msgs::Point best = frontier.travel_point;
  while (!queue.empty()) {
    const auto item = queue.front();
    queue.pop();
    const unsigned int idx = item.first;
    const int depth = item.second;
    unsigned int cx, cy;
    costmap_->indexToCells(idx, cx, cy);
    double clearance = 0.35;
    for (int dy = -check_steps; dy <= check_steps; ++dy) {
      for (int dx = -check_steps; dx <= check_steps; ++dx) {
        const double distance = std::hypot(dx, dy) * res;
        if (distance >= clearance) {
          continue;
        }
        const int x = static_cast<int>(cx) + dx;
        const int y = static_cast<int>(cy) + dy;
        if (x < 0 || y < 0 || x >= static_cast<int>(size_x_) ||
            y >= static_cast<int>(size_y_) ||
            map_[costmap_->getIndex(x, y)] != FREE_SPACE) {
          clearance = distance;
        }
      }
    }
    double wx, wy;
    costmap_->mapToWorld(cx, cy, wx, wy);
    const double goal_distance = std::hypot(
        wx - frontier.middle.x, wy - frontier.middle.y);
    const bool preferred = clearance + 1e-6 >= preferred_clearance;
    if (!found || (preferred && !found_preferred) ||
        (preferred == found_preferred &&
         ((preferred && goal_distance < best_distance - 1e-6) ||
          (!preferred && clearance > best_clearance + 1e-6) ||
          (std::abs(clearance - best_clearance) <= 1e-6 &&
           goal_distance < best_distance)))) {
      best.x = wx;
      best.y = wy;
      best_clearance = clearance;
      best_distance = goal_distance;
      found_preferred = preferred;
      found = true;
    }
    if (depth >= max_steps) {
      continue;
    }
    for (unsigned int nbr : nhood4(idx, *costmap_)) {
      if (reachable_free[nbr] && map_[nbr] == FREE_SPACE &&
          seen.insert(nbr).second) {
        queue.push({nbr, depth + 1});
      }
    }
  }
  return best;
}

Frontier FrontierSearch::buildNewFrontier(unsigned int initial_cell,
                                          unsigned int reference,
                                          std::vector<bool>& frontier_flag)
{
  // initialize frontier structure
  Frontier output;
  output.centroid.x = 0;
  output.centroid.y = 0;
  output.size = 1;
  output.min_distance = std::numeric_limits<double>::infinity();

  // record initial contact point for frontier
  unsigned int ix, iy;
  costmap_->indexToCells(initial_cell, ix, iy);
  costmap_->mapToWorld(ix, iy, output.initial.x, output.initial.y);
  output.middle = output.initial;
  output.travel_point = output.initial;

  // push initial gridcell onto queue
  std::queue<unsigned int> bfs;
  bfs.push(initial_cell);

  // cache reference position in world coords
  unsigned int rx, ry;
  double reference_x, reference_y;
  costmap_->indexToCells(reference, rx, ry);
  costmap_->mapToWorld(rx, ry, reference_x, reference_y);

  while (!bfs.empty()) {
    unsigned int idx = bfs.front();
    bfs.pop();

    // try adding cells in 8-connected neighborhood to frontier
    for (unsigned int nbr : nhood8(idx, *costmap_)) {
      // check if neighbour is a potential frontier cell
      if (isNewFrontierCell(nbr, frontier_flag)) {
        // mark cell as frontier
        frontier_flag[nbr] = true;
        unsigned int mx, my;
        double wx, wy;
        costmap_->indexToCells(nbr, mx, my);
        costmap_->mapToWorld(mx, my, wx, wy);

        geometry_msgs::Point point;
        point.x = wx;
        point.y = wy;
        output.points.push_back(point);

        // update frontier size
        output.size++;

        // update centroid of frontier
        output.centroid.x += wx;
        output.centroid.y += wy;

        // determine frontier's distance from robot, going by closest gridcell
        // to robot
        double distance = sqrt(pow((double(reference_x) - double(wx)), 2.0) +
                               pow((double(reference_y) - double(wy)), 2.0));
        if (distance < output.min_distance) {
          output.min_distance = distance;
          output.middle.x = wx;
          output.middle.y = wy;
          // A frontier cell is unknown by definition.  Use an adjacent known
          // free cell as the executable navigation target so the baseline is
          // not penalized by dispatching an unknown/occupied centroid.
          output.travel_point = output.middle;
          for (unsigned int free_nbr : nhood4(nbr, *costmap_)) {
            if (map_[free_nbr] != FREE_SPACE) {
              continue;
            }
            unsigned int fx, fy;
            costmap_->indexToCells(free_nbr, fx, fy);
            costmap_->mapToWorld(fx, fy, output.travel_point.x,
                                 output.travel_point.y);
            break;
          }
        }

        // add to queue for breadth first search
        bfs.push(nbr);
      }
    }
  }

  // average out frontier centroid
  output.centroid.x /= output.size;
  output.centroid.y /= output.size;
  return output;
}

bool FrontierSearch::isNewFrontierCell(unsigned int idx,
                                       const std::vector<bool>& frontier_flag)
{
  // check that cell is unknown and not already marked as frontier
  if (map_[idx] != NO_INFORMATION || frontier_flag[idx]) {
    return false;
  }

  // frontier cells should have at least one cell in 4-connected neighbourhood
  // that is free
  for (unsigned int nbr : nhood4(idx, *costmap_)) {
    if (map_[nbr] == FREE_SPACE) {
      return true;
    }
  }

  return false;
}

double FrontierSearch::frontierCost(const Frontier& frontier)
{
  return (potential_scale_ * frontier.min_distance *
          costmap_->getResolution()) -
         (gain_scale_ * frontier.size * costmap_->getResolution());
}
}
