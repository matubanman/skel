#!/usr/bin/env python3
"""skeleton_extractor.py — Tianbot Mini adapted skeleton extractor.

Drop-in replacement for the simulation's akm_local_skeleton_classical.py.
Uses ONLY classical image processing — no torch, no GPU.

Key differences from simulation version:
  - Uses Tianbot TF naming:  /<robot_name>/map  →  /<robot_name>/base_link
    (instead of simulation's  car_X_map → car_X_base_link without namespace slash).
  - ~robot_name param instead of ~car_id.

Pipeline:
  1. subscribe to /<robot_name>/map  (gmapping output, OccupancyGrid)
  2. crop a local_size_meters window centered on the robot
  3. morphological closing on the free-space mask (heal gmapping seams)
  4. backend = 'thinning'   -> cv2.ximgproc.thinning
     backend = 'dt_ridge'   -> distance-transform ridge extraction
  5. 8-conn adjacency on the 1-pixel skeleton
  6. prune branch spurs shorter than prune_branch_length_m
  7. emit MarkerArray (POINTS + LINE_LIST)

Topics (one set per instance, picked via ~robot_name param, e.g. "tb06"):
  subscribe   /<robot_name>/map
  publish     <robot_name>_akm_local_skeleton  (MarkerArray, frame=<robot_name>/map)
              <robot_name>_akm_local_corridor_grid (OccupancyGrid, debug)
"""

import math
import os
import sys

import cv2
import numpy as np
import rospy
import tf
from geometry_msgs.msg import Point
from nav_msgs.msg import OccupancyGrid
from std_msgs.msg import Header, UInt32
from visualization_msgs.msg import Marker, MarkerArray

# coop_nav2 is intentionally not installed through catkin_python_setup in this
# workspace.  Add its source directory exactly as decision_node.py does.
sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "..", "..",
    "coop_goal_nav_v2", "src"))
from coop_goal_nav_v2.msg import CompactGraph
from coop_nav2.compact_codec import (compress_payload, encode_local_raw,
                                     payload_digest)


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


class ClassicalSkeletonGenerator:
    def __init__(self):
        rospy.init_node('akm_local_skeleton_classical', anonymous=True)

        # --- Per-robot ID drives topic + frame naming ---
        self.robot_name = rospy.get_param('~robot_name', 'tb06')
        # Tianbot TF: /<robot_name>/base_link (with namespace slash)
        self.base_frame = '/' + rospy.get_param(
            '~base_frame', self.robot_name + '/base_link')

        # --- Scale / window ---
        self.local_size_m = float(rospy.get_param('~local_size_meters', 16.0))
        self.update_rate  = float(rospy.get_param('~update_rate', 5.0))
        # ACCUMULATION FIX: extract the skeleton from THIS robot's FULL known map
        # (bounding box of observed cells) instead of a moving window centred on the
        # robot. gmapping's /<robot>/map already accumulates, and using one's OWN map
        # is allowed (only skeletons are shared, never maps). The moving window made
        # each robot publish only a ~local_size_meters snapshot, so regions it drove
        # away from vanished from its skeleton and the merged graph lost previously
        # connected middle segments. full_map_extract=True keeps the skeleton
        # persistent as the robot explores. max_window_meters caps the crop so a huge
        # map cannot blow up CPU/memory; when the known bbox exceeds it, the crop
        # falls back to a max_window_meters box centred on the robot.
        self.full_map_extract = bool(rospy.get_param('~full_map_extract', True))
        self.max_window_m = float(rospy.get_param('~max_window_meters', 60.0))
        self.bbox_padding_m = float(rospy.get_param('~bbox_padding_meters', 1.0))

        # --- Algorithm ---
        self.backend = rospy.get_param('~backend', 'thinning')
        self.unknown_policy = rospy.get_param('~unknown_policy', 'occupied')
        self.close_radius_m = float(rospy.get_param('~close_radius_m', 0.20))
        # Occupancy value at/above which a cell is treated as a KNOWN wall in this
        # robot's OWN map. Used to forbid the morphological close from bridging a
        # real wall (keeps the extracted skeleton wall-respecting by construction).
        self.occ_threshold = int(rospy.get_param('~occ_threshold', 65))
        self.min_passage_width_m = float(rospy.get_param('~min_passage_width_m', 0.28))
        self.prune_branch_length_m = float(
            rospy.get_param('~prune_branch_length_m', 0.6))
        self.min_component_length_m = float(
            rospy.get_param('~min_component_length_m', 0.9))
        self.min_edge_length_m = float(
            rospy.get_param('~min_edge_length_m', 0.20))

        # Debug visualization. The original POINTS marker only contains
        # topological nodes (endpoints and junctions).  These options publish
        # dense skeleton pixels so RViz can be used to check whether the
        # lidar-frontier end actually produced skeleton pixels.
        self.publish_all_skeleton_points = as_bool(
            rospy.get_param('~publish_all_skeleton_points', False))
        self.publish_raw_thin_points = as_bool(
            rospy.get_param('~publish_raw_thin_points', False))
        self.all_skeleton_points_max = int(
            rospy.get_param('~all_skeleton_points_max', 12000))

        # Compact transport is the algorithm data path. MarkerArray remains a
        # local RViz/debug product and can be disabled independently without
        # changing what the merger/decision layer receives.
        self.compact_comm_enable = as_bool(
            rospy.get_param('~compact_comm_enable', True))
        self.compact_compression_level = int(
            rospy.get_param('~compact_compression_level', 6))
        self.compact_heartbeat_hz = float(
            rospy.get_param('~compact_heartbeat_hz', 1.0))
        self.publish_legacy_markers = as_bool(
            rospy.get_param('~publish_legacy_markers', True))
        if not self.compact_comm_enable and not self.publish_legacy_markers:
            rospy.logwarn("compact transport and legacy markers cannot both be disabled; "
                          "forcing legacy markers on")
            self.publish_legacy_markers = True
        self._compact_revision = 0
        self._compact_digest = None
        self._last_compact_heartbeat_sec = -1.0

        # --- ROS plumbing ---
        self.tf_listener = tf.TransformListener()
        self.latest_map = None

        sub_topic = '/{}/map'.format(self.robot_name)
        rospy.Subscriber(sub_topic, OccupancyGrid, self._map_cb, queue_size=1)

        skel_topic = '{}_akm_local_skeleton'.format(self.robot_name)
        grid_topic = '{}_akm_local_corridor_grid'.format(self.robot_name)
        self.skel_pub = (rospy.Publisher(skel_topic, MarkerArray, queue_size=1)
                         if self.publish_legacy_markers else None)
        self.grid_pub = rospy.Publisher(grid_topic, OccupancyGrid, queue_size=1)
        self.compact_pub = None
        self.compact_heartbeat_pub = None
        if self.compact_comm_enable:
            compact_topic = '/{}/skeleton_compact'.format(self.robot_name)
            heartbeat_topic = compact_topic + '/heartbeat'
            self.compact_pub = rospy.Publisher(
                compact_topic, CompactGraph, queue_size=1, latch=True)
            self.compact_heartbeat_pub = rospy.Publisher(
                heartbeat_topic, UInt32, queue_size=1)

        rospy.Timer(rospy.Duration(1.0 / self.update_rate), self._tick)
        rospy.loginfo("classical skeleton ready: robot=%s, base=%s, "
                      "backend=%s, sub=%s, pub=%s",
                      self.robot_name, self.base_frame, self.backend,
                      sub_topic, skel_topic)

    # --------------------------------------------------------------
    def _map_cb(self, msg):
        self.latest_map = msg

    def _tick(self, _evt):
        msg = self.latest_map
        if msg is None:
            return
        self._extract_and_publish(msg)

    # --------------------------------------------------------------
    def _extract_and_publish(self, msg):
        res = msg.info.resolution
        if res <= 0.0:
            return
        ox = msg.info.origin.position.x
        oy = msg.info.origin.position.y
        W = msg.info.width
        H = msg.info.height
        map_frame = msg.header.frame_id.lstrip('/')
        if not map_frame:
            return

        # ---- robot pose in map frame ----
        try:
            self.tf_listener.waitForTransform(
                map_frame, self.base_frame.strip('/'),
                rospy.Time(0), rospy.Duration(0.1))
            (trans, _rot) = self.tf_listener.lookupTransform(
                map_frame, self.base_frame.strip('/'), rospy.Time(0))
        except Exception as e:
            rospy.logwarn_throttle(5.0,
                "[classical_skel %s] TF %s -> %s failed: %s",
                self.robot_name, map_frame, self.base_frame, e)
            return
        rx, ry = trans[0], trans[1]

        # ---- crop local window ----
        grid = np.asarray(msg.data, dtype=np.int16).reshape((H, W))
        if self.unknown_policy == 'free':
            free_full = ((grid == 0) | (grid == -1)).astype(np.uint8)
        else:
            free_full = (grid == 0).astype(np.uint8)
        # Known-occupied (walls) in THIS robot's own map. Cropped alongside free
        # so we can stop the morphological close from bridging real walls below.
        occ_full = (grid >= self.occ_threshold).astype(np.uint8)

        px = int((rx - ox) / res)
        py = int((ry - oy) / res)
        # Crop rectangle in GLOBAL pixel coords: [cx0, cx1) x [cy0, cy1).
        if self.full_map_extract:
            # Bounding box of this robot's KNOWN cells (grid != -1), so the skeleton
            # covers everything it has mapped and PERSISTS as it drives on. Padded a
            # little, and capped to max_window_meters (centred on the robot) so a
            # very large map cannot explode CPU/memory.
            known = (grid != -1)
            if not known.any():
                self._publish_empty(map_frame)
                return
            ys, xs = np.where(known)
            pad = int(round(self.bbox_padding_m / res)) + 3
            cx0 = max(0, int(xs.min()) - pad); cx1 = min(W, int(xs.max()) + 1 + pad)
            cy0 = max(0, int(ys.min()) - pad); cy1 = min(H, int(ys.max()) + 1 + pad)
            cap = int(self.max_window_m / res) if self.max_window_m > 0 else 0
            if cap > 0 and (cx1 - cx0) > cap:
                cx0 = min(max(0, px - cap // 2), max(0, W - cap)); cx1 = min(W, cx0 + cap)
            if cap > 0 and (cy1 - cy0) > cap:
                cy0 = min(max(0, py - cap // 2), max(0, H - cap)); cy1 = min(H, cy0 + cap)
        else:
            # Legacy moving window centred on the robot (non-accumulating).
            half = int((self.local_size_m / res) / 2)
            if half < 4:
                return
            cx0 = max(0, px - half); cx1 = min(W, px + half)
            cy0 = max(0, py - half); cy1 = min(H, py + half)
        if cx1 - cx0 < 8 or cy1 - cy0 < 8:
            self._publish_empty(map_frame)
            return
        local = free_full[cy0:cy1, cx0:cx1].copy()
        occ_local = occ_full[cy0:cy1, cx0:cx1].copy()

        if local.sum() < 20:
            self._publish_empty(map_frame)
            return

        # ---- pre-process: close small gmapping seams ----
        k = max(3, int(round(self.close_radius_m / res)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        closed = cv2.morphologyEx(local * 255, cv2.MORPH_CLOSE, kernel)

        # Forbid the close from bridging a KNOWN wall: subtract this robot's own
        # occupied cells (dilated 1 px for safety) from the closed free mask. The
        # close still heals unknown/noise seams, but any bridge that lands on a real
        # wall is removed here, so the skeleton stays wall-respecting on the robot's
        # OWN map by construction. Uses only this robot's map -- distributed-safe.
        occ_dil = cv2.dilate(occ_local * 255, np.ones((3, 3), np.uint8))
        closed = cv2.bitwise_and(closed, cv2.bitwise_not(occ_dil))

        # The close heals gmapping seams, but it can also bridge an
        # UNOBSERVED (unknown) wall section: unknown cells are not in
        # ``occ_local``, so the wall subtraction above does not remove such a
        # bridge.  In office this made the skeleton pass through the double
        # wall at the west end of the tb08 corridor, so the route guided the
        # robot into a dead end and TEB stalled at the wall.
        # Unknown cells immediately next to a known wall are almost certainly
        # that wall's unobserved continuation: forbid the close from treating
        # them as traversable.  Seams in open space (far from any wall) are
        # still healed.
        unknown_local = (grid[cy0:cy1, cx0:cx1] == -1).astype(np.uint8) * 255
        wall_halo = cv2.dilate(occ_local * 255, np.ones((7, 7), np.uint8))
        blocked = cv2.bitwise_and(unknown_local, wall_halo)
        closed = cv2.bitwise_and(closed, cv2.bitwise_not(blocked))

        # Keep only space wide enough for the robot. A thin laser-cleared slit
        # otherwise becomes a valid skeleton line after thinning.
        min_clearance_m = max(0.0, self.min_passage_width_m * 0.5)
        if min_clearance_m > 0.0:
            free_dist = cv2.distanceTransform((closed > 0).astype(np.uint8),
                                              cv2.DIST_L2, 5)
            min_clearance_px = min_clearance_m / res
            passable = (free_dist >= min_clearance_px).astype(np.uint8) * 255
            closed = cv2.bitwise_and(closed, passable)

        # Clearance = medial-axis radius (distance to nearest wall) of the final
        # traversable free space, in metres.  Computed here from THIS robot's own
        # local map only; it is stamped onto every published skeleton point's z so
        # teammates/merger can reason about goal reachability WITHOUT any shared or
        # fused map (the goal lies in a free tube iff dist(goal,P) <= clearance(P)).
        clr_px = cv2.distanceTransform((closed > 0).astype(np.uint8), cv2.DIST_L2, 5)

        # ---- backend ----
        if self.backend == 'dt_ridge':
            thin = self._dt_ridge(closed)
        else:
            if hasattr(cv2, 'ximgproc'):
                thin = cv2.ximgproc.thinning(closed)
            else:
                rospy.logwarn_throttle(10.0,
                    "[classical_skel %s] cv2.ximgproc missing", self.robot_name)
                thin = closed

        thin = (thin > 0).astype(np.uint8)
        margin = 2
        thin[:margin, :] = 0
        thin[-margin:, :] = 0
        thin[:, :margin] = 0
        thin[:, -margin:] = 0

        # Raw thinning pixels before spur pruning.  Useful for checking
        # whether a potential frontier failed to generate skeleton pixels at
        # all, or whether it was generated and later removed by pruning.
        raw_thin_pixels = []
        if self.publish_raw_thin_points:
            nz_raw = np.argwhere(thin > 0)
            max_n = max(0, int(self.all_skeleton_points_max))
            step = 1
            if max_n > 0 and len(nz_raw) > max_n:
                step = int(math.ceil(float(len(nz_raw)) / float(max_n)))
            for vv, uu in nz_raw[::step]:
                raw_thin_pixels.append((int(uu), int(vv)))

        # ---- adjacency, spur pruning, vectorization ----
        nodes, edges_polyline = self._vectorize(thin)
        if not edges_polyline and not nodes:
            self._publish_empty(map_frame)
            return
        rospy.loginfo_throttle(
            10.0,
            "[classical_skel %s] raw_px=%d topo_nodes=%d edges=%d",
            self.robot_name, int(np.count_nonzero(thin)), len(nodes),
            len(edges_polyline))

        final_skel_pixels = []
        if self.publish_all_skeleton_points:
            seen = set()
            for poly in edges_polyline:
                for pp in poly:
                    if pp not in seen:
                        seen.add(pp)
                        final_skel_pixels.append(pp)
            max_n = max(0, int(self.all_skeleton_points_max))
            if max_n > 0 and len(final_skel_pixels) > max_n:
                step = int(math.ceil(float(len(final_skel_pixels)) / float(max_n)))
                final_skel_pixels = final_skel_pixels[::step]

        def p2w(u, v):
            global_px = cx0 + u
            global_py = cy0 + v
            return (ox + (global_px + 0.5) * res,
                    oy + (global_py + 0.5) * res)

        ch, cw = clr_px.shape[:2]

        def clearance_at(u, v):
            if 0 <= v < ch and 0 <= u < cw:
                return float(clr_px[v, u]) * res
            return 0.0

        self._publish_markers(nodes, edges_polyline, p2w, map_frame,
                              raw_thin_pixels=raw_thin_pixels,
                              final_skel_pixels=final_skel_pixels,
                              clearance_at=clearance_at)
        self._publish_compact(
            nodes, edges_polyline, cx0, cy0, ox, oy, res, map_frame,
            raw_thin_pixels=raw_thin_pixels,
            final_skel_pixels=final_skel_pixels,
            clearance_at=clearance_at)
        self._publish_corridor_grid((closed > 0).astype(np.uint8), ox + cx0 * res,
                                    oy + cy0 * res, res, map_frame)

    # --------------------------------------------------------------
    def _dt_ridge(self, closed_u8):
        dt = cv2.distanceTransform((closed_u8 > 0).astype(np.uint8),
                                   cv2.DIST_L2, 5)
        dilated = cv2.dilate(dt, np.ones((3, 3), np.uint8))
        ridge = ((dt == dilated) & (dt > 0.5)).astype(np.uint8)
        if hasattr(cv2, 'ximgproc'):
            ridge = cv2.ximgproc.thinning(ridge * 255)
            ridge = (ridge > 0).astype(np.uint8)
        return ridge

    # --------------------------------------------------------------
    def _vectorize(self, thin):
        nz = np.argwhere(thin > 0)
        if len(nz) == 0:
            return set(), []

        coord_set = set()
        for v, u in nz:
            coord_set.add((int(u), int(v)))

        OFFSETS = ((-1, -1), (0, -1), (1, -1),
                   (-1,  0),         (1,  0),
                   (-1,  1), (0,  1), (1,  1))
        adj = {p: [] for p in coord_set}
        for (u, v) in coord_set:
            for du, dv in OFFSETS:
                q = (u + du, v + dv)
                if q in coord_set:
                    adj[(u, v)].append(q)

        def edge_key(a, b):
            return (a, b) if a < b else (b, a)

        def px_dist(a, b):
            return math.hypot(a[0] - b[0], a[1] - b[1])

        def poly_len_px(poly):
            return sum(px_dist(poly[i], poly[i + 1])
                       for i in range(len(poly) - 1))

        def remove_nodes(nodes_to_remove):
            for node in list(nodes_to_remove):
                if node not in adj:
                    continue
                for n in list(adj[node]):
                    if n in adj:
                        try:
                            adj[n].remove(node)
                        except ValueError:
                            pass
                adj.pop(node, None)
            for node in list(adj.keys()):
                adj[node] = [n for n in adj[node] if n in adj]
                if not adj[node]:
                    adj.pop(node, None)

        def connected_components():
            comps = []
            unseen = set(adj.keys())
            while unseen:
                seed = unseen.pop()
                comp = {seed}
                stack = [seed]
                while stack:
                    p = stack.pop()
                    for n in adj.get(p, ()):
                        if n in unseen:
                            unseen.remove(n)
                            comp.add(n)
                            stack.append(n)
                comps.append(comp)
            return comps

        def component_length_px(comp):
            total = 0.0
            for p in comp:
                for n in adj.get(p, ()):
                    if n in comp and p < n:
                        total += px_dist(p, n)
            return total

        cell = self._cell_for_prune()
        spur_px = max(1.0, self.prune_branch_length_m / max(cell, 1e-6))
        min_component_px = max(1.0, self.min_component_length_m / max(cell, 1e-6))
        min_edge_px = max(1.0, self.min_edge_length_m / max(cell, 1e-6))

        # Drop isolated short skeleton fragments. These usually come from
        # thinning speckles or partially observed slivers and create false
        # endpoint pairs in an otherwise regular maze.
        for comp in connected_components():
            if component_length_px(comp) < min_component_px:
                remove_nodes(comp)

        changed = True
        while changed:
            changed = False
            endpoints = [p for p, ns in adj.items() if len(ns) == 1]
            for ep in endpoints:
                if ep not in adj:
                    continue
                path = [ep]
                prev = None
                cur = ep
                hit_junction = False
                while True:
                    nbrs = [n for n in adj.get(cur, ()) if n != prev]
                    if len(nbrs) != 1:
                        hit_junction = len(nbrs) >= 2
                        break
                    nxt = nbrs[0]
                    if len(adj[nxt]) >= 3:
                        hit_junction = True
                        break
                    path.append(nxt)
                    prev, cur = cur, nxt
                    if poly_len_px(path) > spur_px:
                        break
                if hit_junction and poly_len_px(path) <= spur_px:
                    for node in path:
                        for n in adj.get(node, ()):
                            if n in adj:
                                try:
                                    adj[n].remove(node)
                                except ValueError:
                                    pass
                        adj.pop(node, None)
                    changed = True

        if not adj:
            return set(), []

        raw_graph_nodes = set(p for p, ns in adj.items() if len(ns) != 2)

        # Collapse connected endpoint/junction pixel clusters into one
        # topological node. Thinning often makes a small blob at corners and
        # intersections; treating every pixel in that blob as a node creates
        # many artificial short edges and false endpoints downstream.
        node_cluster = {}
        clusters = []
        unseen_nodes = set(raw_graph_nodes)
        while unseen_nodes:
            seed = unseen_nodes.pop()
            cluster = {seed}
            stack = [seed]
            while stack:
                p = stack.pop()
                for n in adj.get(p, ()):
                    if n in unseen_nodes:
                        unseen_nodes.remove(n)
                        cluster.add(n)
                        stack.append(n)
            cid = len(clusters)
            for p in cluster:
                node_cluster[p] = cid
            clusters.append(cluster)

        reps = []
        for cluster in clusters:
            cx = sum(p[0] for p in cluster) / float(len(cluster))
            cy = sum(p[1] for p in cluster) / float(len(cluster))
            reps.append(min(cluster, key=lambda p: (p[0] - cx) ** 2 + (p[1] - cy) ** 2))

        edges_poly = []
        visited = set()

        for cid, cluster in enumerate(clusters):
            start_rep = reps[cid]
            for p in cluster:
                for nbr in adj.get(p, ()):
                    ek = edge_key(p, nbr)
                    if ek in visited:
                        continue
                    if nbr in cluster:
                        visited.add(ek)
                        continue
                    visited.add(ek)
                    poly = [start_rep]
                    prev, cur = p, nbr
                    while True:
                        if cur in node_cluster:
                            poly.append(reps[node_cluster[cur]])
                            break
                        poly.append(cur)
                        candidates = [n for n in adj.get(cur, ()) if n != prev]
                        if len(candidates) != 1:
                            break
                        nxt = candidates[0]
                        ek2 = edge_key(cur, nxt)
                        if ek2 in visited:
                            break
                        visited.add(ek2)
                        prev, cur = cur, nxt
                    if len(poly) >= 2 and poly_len_px(poly) >= min_edge_px:
                        edges_poly.append(poly)

        loop_seeds = set(adj.keys()) - raw_graph_nodes
        while loop_seeds:
            seed = next(iter(loop_seeds))
            if all(edge_key(seed, n) in visited for n in adj.get(seed, ())):
                loop_seeds.discard(seed)
                continue
            poly = [seed]
            prev, cur = None, seed
            while True:
                nbrs = [n for n in adj[cur] if n != prev]
                if not nbrs:
                    break
                nxt = nbrs[0]
                ek = edge_key(cur, nxt)
                if ek in visited:
                    break
                visited.add(ek)
                if nxt == seed:
                    poly.append(seed)
                    break
                poly.append(nxt)
                prev, cur = cur, nxt
                if len(poly) > len(adj):
                    break
            for p in poly:
                loop_seeds.discard(p)
            if len(poly) >= 2 and poly_len_px(poly) >= min_edge_px:
                edges_poly.append(poly)

        used_nodes = set()
        rep_set = set(reps)
        for poly in edges_poly:
            if poly[0] in rep_set:
                used_nodes.add(poly[0])
            if poly[-1] in rep_set:
                used_nodes.add(poly[-1])
        return used_nodes, edges_poly

    def _cell_for_prune(self):
        m = self.latest_map
        if m and m.info.resolution > 0:
            return m.info.resolution
        return 0.05

    # --------------------------------------------------------------
    def _publish_markers(self, nodes, edges_poly, p2w, map_frame,
                         raw_thin_pixels=None, final_skel_pixels=None,
                         clearance_at=None):
        now = rospy.Time.now()
        ns_local = '{}_akm_local_skeleton'.format(self.robot_name)
        # z on every skeleton POINT carries that point's clearance (metres), so the
        # merger/teammates get per-point free-tube radius purely from the skeleton.
        if clearance_at is None:
            clearance_at = lambda u, v: 0.0

        clear = Marker()
        clear.header = Header(stamp=now, frame_id=map_frame)
        clear.ns = ns_local
        clear.action = Marker.DELETEALL

        pm = Marker()
        pm.header = Header(stamp=now, frame_id=map_frame)
        pm.ns = ns_local
        pm.id = 0
        pm.type = Marker.POINTS
        pm.action = Marker.ADD
        pm.scale.x = 0.06
        pm.scale.y = 0.06
        pm.color.r = 1.0
        pm.color.a = 1.0
        for (u, v) in nodes:
            x, y = p2w(u, v)
            pm.points.append(Point(x=x, y=y, z=clearance_at(u, v)))

        lm = Marker()
        lm.header = Header(stamp=now, frame_id=map_frame)
        lm.ns = ns_local
        lm.id = 1
        lm.type = Marker.LINE_LIST
        lm.action = Marker.ADD
        lm.scale.x = 0.025
        lm.color.g = 1.0
        lm.color.a = 1.0
        for poly in edges_poly:
            for i in range(len(poly) - 1):
                ax, ay = p2w(*poly[i])
                bx, by = p2w(*poly[i + 1])
                lm.points.append(Point(x=ax, y=ay, z=0.0))
                lm.points.append(Point(x=bx, y=by, z=0.0))

        markers = [clear, pm, lm]

        # id=2: all raw thinning pixels before spur pruning.
        # Blue dots mean the skeletonizer did produce a pixel there, even if it
        # later disappeared from the pruned/vectorized skeleton.
        if raw_thin_pixels:
            raw = Marker()
            raw.header = Header(stamp=now, frame_id=map_frame)
            raw.ns = ns_local
            raw.id = 2
            raw.type = Marker.POINTS
            raw.action = Marker.ADD
            raw.scale.x = 0.025
            raw.scale.y = 0.025
            raw.color.r = 0.1
            raw.color.g = 0.6
            raw.color.b = 1.0
            raw.color.a = 0.85
            for (u, v) in raw_thin_pixels:
                x, y = p2w(u, v)
                raw.points.append(Point(x=x, y=y, z=0.035))
            markers.append(raw)

        # id=3: all final skeleton pixels after pruning/vectorization.
        # Yellow dots are exactly the dense skeleton points represented by the
        # green LINE_LIST and used by goal_selector to compute degree-1 endpoints.
        if final_skel_pixels:
            fin = Marker()
            fin.header = Header(stamp=now, frame_id=map_frame)
            fin.ns = ns_local
            fin.id = 3
            fin.type = Marker.POINTS
            fin.action = Marker.ADD
            fin.scale.x = 0.035
            fin.scale.y = 0.035
            fin.color.r = 1.0
            fin.color.g = 0.95
            fin.color.b = 0.05
            fin.color.a = 0.95
            for (u, v) in final_skel_pixels:
                x, y = p2w(u, v)
                fin.points.append(Point(x=x, y=y, z=clearance_at(u, v)))
            markers.append(fin)

        if self.skel_pub is not None:
            self.skel_pub.publish(MarkerArray(markers=markers))

    def _publish_compact(self, nodes, edges_poly, cx0, cy0, ox, oy, res,
                         map_frame, raw_thin_pixels=None,
                         final_skel_pixels=None, clearance_at=None):
        """Publish a changed-only compact snapshot equivalent to MarkerArray.

        Point records mirror every POINTS marker consumed by the old merger and
        teammate callbacks. Edge paths mirror the old LINE_LIST exactly, but use
        integer OccupancyGrid cells and delta coding on the wire.
        """
        if self.compact_pub is None:
            return
        if clearance_at is None:
            clearance_at = lambda _u, _v: 0.0

        point_cells = []
        for u, v in nodes:
            point_cells.append((cx0 + u, cy0 + v, clearance_at(u, v)))
        if raw_thin_pixels:
            point_cells.extend((cx0 + u, cy0 + v, 0.035)
                               for u, v in raw_thin_pixels)
        if final_skel_pixels:
            point_cells.extend((cx0 + u, cy0 + v, clearance_at(u, v))
                               for u, v in final_skel_pixels)
        paths = [[(cx0 + u, cy0 + v) for u, v in poly]
                 for poly in edges_poly]
        raw = encode_local_raw(ox, oy, res, point_cells, paths)
        digest = payload_digest(raw)
        now = rospy.Time.now()
        if digest != self._compact_digest:
            compressed, raw_size, crc = compress_payload(
                raw, self.compact_compression_level)
            self._compact_revision = (self._compact_revision + 1) & 0xFFFFFFFF
            msg = CompactGraph()
            msg.header = Header(stamp=now, frame_id=map_frame)
            msg.payload_type = CompactGraph.LOCAL_SKELETON
            msg.revision = self._compact_revision
            msg.uncompressed_size = raw_size
            msg.crc32 = crc
            msg.data = compressed
            self.compact_pub.publish(msg)
            self._compact_digest = digest
            rospy.loginfo_throttle(
                10.0,
                "[classical_skel %s] compact rev=%d raw=%dB wire=%dB ratio=%.1fx",
                self.robot_name, self._compact_revision, raw_size,
                len(compressed), float(raw_size) / max(1, len(compressed)))
        self._publish_compact_heartbeat(now)

    def _publish_compact_heartbeat(self, now):
        if self.compact_heartbeat_pub is None or self.compact_heartbeat_hz <= 0.0:
            return
        now_sec = now.to_sec()
        interval = 1.0 / self.compact_heartbeat_hz
        if (self._last_compact_heartbeat_sec < 0.0 or
                now_sec < self._last_compact_heartbeat_sec or
                now_sec - self._last_compact_heartbeat_sec >= interval):
            self.compact_heartbeat_pub.publish(UInt32(data=self._compact_revision))
            self._last_compact_heartbeat_sec = now_sec

    def _publish_empty(self, map_frame):
        now = rospy.Time.now()
        clear = Marker()
        clear.header = Header(stamp=now, frame_id=map_frame)
        clear.ns = '{}_akm_local_skeleton'.format(self.robot_name)
        clear.action = Marker.DELETEALL
        if self.skel_pub is not None:
            self.skel_pub.publish(MarkerArray(markers=[clear]))
        if self.compact_pub is not None:
            raw = encode_local_raw(0.0, 0.0, 1.0, [], [])
            digest = payload_digest(raw)
            if digest != self._compact_digest:
                compressed, raw_size, crc = compress_payload(
                    raw, self.compact_compression_level)
                self._compact_revision = (self._compact_revision + 1) & 0xFFFFFFFF
                msg = CompactGraph()
                msg.header = Header(stamp=now, frame_id=map_frame)
                msg.payload_type = CompactGraph.LOCAL_SKELETON
                msg.revision = self._compact_revision
                msg.uncompressed_size = raw_size
                msg.crc32 = crc
                msg.data = compressed
                self.compact_pub.publish(msg)
                self._compact_digest = digest
            self._publish_compact_heartbeat(now)

    def _publish_corridor_grid(self, local_mask, gx0, gy0, res, map_frame):
        og = OccupancyGrid()
        og.header = Header(stamp=rospy.Time.now(), frame_id=map_frame)
        og.info.resolution = res
        og.info.width  = local_mask.shape[1]
        og.info.height = local_mask.shape[0]
        og.info.origin.position.x = gx0
        og.info.origin.position.y = gy0
        og.info.origin.orientation.w = 1.0
        og.data = [0 if v else 100 for v in local_mask.flatten().tolist()]
        self.grid_pub.publish(og)


if __name__ == '__main__':
    ClassicalSkeletonGenerator()
    rospy.spin()
