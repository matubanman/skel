#!/usr/bin/env python3
"""skeleton_merger.py — Tianbot Mini adapted version.

Subscribes to per-robot local skeleton MarkerArrays, TF-transforms every
point/segment into the shared `world` frame, merges them via rasterize →
close → thin → classify, and republishes:

  /global_skeleton/nodes   : PoseArray  (enhanced: W, type, degree encoded)
  /global_skeleton/edges   : PoseArray  (edge endpoint pairs)
  /global_skeleton/markers : MarkerArray (per-robot, for RViz)
  /global_skeleton/merged  : MarkerArray (unified cleaned skeleton)

Configurable via ~robot_ids param (default: ['tb06', 'tb08', 'tb10']).
"""

import math
import os
import sys

import cv2
import numpy as np
import rospy
import tf2_ros
from geometry_msgs.msg import Point, PoseArray, Pose
from std_msgs.msg import ColorRGBA, Header, UInt32
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "..", "..",
    "coop_goal_nav_v2", "src"))
from coop_goal_nav_v2.msg import CompactGraph
from coop_nav2.compact_codec import (CompactCodecError, compress_payload,
                                     decode_local_raw, decompress_payload,
                                     encode_global_raw, payload_digest)


def _yaw_from_quat(q):
    siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
    cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
    return math.atan2(siny_cosp, cosy_cosp)


def _apply_2d(tx, ty, cos_y, sin_y, px, py):
    return (cos_y * px - sin_y * py + tx,
            sin_y * px + cos_y * py + ty)


# Color palette cycles for any number of robots.
_PALETTE = [
    (1.0, 0.20, 0.20),  # red
    (0.20, 0.90, 0.20),  # green
    (0.20, 0.40, 1.00),  # blue
    (1.0, 0.65, 0.00),  # orange
    (0.80, 0.20, 0.80),  # purple
    (0.00, 0.80, 0.80),  # cyan
]


def as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    return str(value).strip().lower() in ('1', 'true', 'yes', 'on')


class SkeletonMerger:
    def __init__(self):
        rospy.init_node('skeleton_merger', anonymous=False)

        self.world_frame = rospy.get_param('~world_frame', 'world')
        self.publish_rate = rospy.get_param('~publish_rate', 2.0)
        self.point_size = rospy.get_param('~point_size', 0.07)
        self.line_width = rospy.get_param('~line_width', 0.025)
        self.tf_wait = rospy.get_param('~tf_wait_sec', 0.2)

        self.tf_buffer = tf2_ros.Buffer(cache_time=rospy.Duration(20.0))
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer)

        # Latest skeleton per robot, already transformed to world frame.
        self._cache = {}

        # ---- Configurable robot ids (Tianbot: tb06, tb08, tb10) ----
        self.robot_ids = rospy.get_param(
            '~robot_ids', ['tb06', 'tb08', 'tb10'])

        self.compact_comm_enable = as_bool(
            rospy.get_param('~compact_comm_enable', True))
        self.compact_compression_level = int(
            rospy.get_param('~compact_compression_level', 6))

        for rid in self.robot_ids:
            if self.compact_comm_enable:
                topic = '/{}/skeleton_compact'.format(rid)
                rospy.Subscriber(topic, CompactGraph,
                                 lambda msg, r=rid: self._compact_skel_cb(r, msg),
                                 queue_size=1)
                rospy.Subscriber(topic + '/heartbeat', UInt32,
                                 lambda msg, r=rid: self._compact_heartbeat_cb(r, msg),
                                 queue_size=1)
            else:
                topic = '/{}_akm_local_skeleton'.format(rid)
                rospy.Subscriber(topic, MarkerArray,
                                 lambda msg, r=rid: self._skel_cb(r, msg),
                                 queue_size=1)

        # NO map subscriptions: the robots are distributed and never exchange or
        # fuse occupancy maps -- ONLY skeletons. Everything the merger used maps
        # for (free-space masking, clearance, frontier grafting) is now derived
        # from the per-point CLEARANCE carried on the incoming skeleton points'
        # z field (medial-axis radius each robot computed from its OWN local map).

        # ---- Merged-skeleton pipeline params ----
        self.merged_rgb = rospy.get_param('~merged_color', [1.0, 0.85, 0.0])
        self.pixel_size_m = float(rospy.get_param('~pixel_size_m', 0.05))
        self.close_radius_m = float(rospy.get_param('~close_radius_m', 0.4))
        self.prune_spur_m = float(rospy.get_param('~prune_spur_m', 0.6))
        self.bbox_padding_m = float(rospy.get_param('~bbox_padding_m', 1.0))
        self.max_pixels = int(rospy.get_param('~max_pixels', 4_000_000))
        self.min_passage_width_m = float(rospy.get_param('~min_passage_width_m', 0.28))
        self.edge_sample_step_m = float(rospy.get_param('~edge_sample_step_m', 0.75))
        # ROOT-FIX: grid-snap resolution for the map-free graph-union merge. Must be
        # smaller than a corridor half-width (medial-axis clearance) so two medial
        # points on opposite sides of a thin wall never collapse into one node, yet
        # large enough that two robots tracing the same corridor share cells and
        # connect. ~0.20 m sits below the min passage half-width and above skeleton
        # point spacing.
        self.merge_snap_m = float(rospy.get_param('~merge_snap_m', 0.20))
        # Cross-component endpoint bridging: two robots tracing the same corridor
        # often land in ADJACENT snap cells (0.2-0.7 m apart) rather than the same
        # cell, so grid-snap alone leaves a sub-metre gap and the merged graph splits
        # into separate components. That makes a robot "meet" a teammate (body within
        # 1.2 m of its skeleton -> EXPAND) while the fused graph stays disconnected,
        # so NORMAL's same-component test never fires. We close such gaps by adding an
        # edge between two near cells that are in DIFFERENT components when their free
        # disks touch: dist <= clr_a + clr_b (medial-axis radii carried on each point).
        # A wall between them would sit inside one disk, contradicting the clearance,
        # so this bridge never crosses a known wall -- map-free and distributed-safe.
        self.merge_bridge_enable = bool(rospy.get_param('~merge_bridge_enable', True))
        self.merge_bridge_m = float(rospy.get_param('~merge_bridge_m', 0.60))
        self.frontier_graft_enable = bool(rospy.get_param('~frontier_graft_enable', True))
        self.frontier_min_area_m2 = float(rospy.get_param('~frontier_min_area_m2', 0.04))
        self.frontier_sample_spacing_m = float(rospy.get_param('~frontier_sample_spacing_m', 1.5))
        self.frontier_connect_radius_m = float(rospy.get_param('~frontier_connect_radius_m', 6.0))
        self.frontier_max_nodes = int(rospy.get_param('~frontier_max_nodes', 80))
        # Drop stale per-robot skeletons to avoid old branches polluting the fused graph.
        self.cache_timeout_sec = float(rospy.get_param('~cache_timeout_sec', 8.0))
        self.map_timeout_sec = float(rospy.get_param('~map_timeout_sec', 12.0))

        self.marker_pub = rospy.Publisher('/global_skeleton/markers',
                                          MarkerArray, queue_size=1, latch=True)
        self.merged_pub = rospy.Publisher('/global_skeleton/merged',
                                          MarkerArray, queue_size=1, latch=True)
        self.nodes_pub  = rospy.Publisher('/global_skeleton/nodes',
                                          PoseArray, queue_size=1, latch=True)
        self.edges_pub  = rospy.Publisher('/global_skeleton/edges',
                                          PoseArray, queue_size=1, latch=True)
        self.compact_pub = None
        self._compact_revision = 0
        self._compact_digest = None
        if self.compact_comm_enable:
            self.compact_pub = rospy.Publisher(
                '/global_skeleton/graph_compact', CompactGraph,
                queue_size=1, latch=True)

        self._last_merged_nodes = []
        self._last_merged_edges = []

        # ---- Temporal persistence / stabilization of the merged graph ----
        # The merge above is recomputed from scratch every cycle, so node
        # positions jitter by ~1-2 px and node identities (ids) change every
        # publish. Downstream that makes /global_skeleton/{nodes,edges} a brand
        # new graph each tick, which oscillates the decision layer's skeleton
        # follow target (robot drives forward/back). We keep a PERSISTENT stable
        # graph: fresh nodes are matched to stored ones (nearest within snap),
        # positions are EMA-smoothed, ids persist, new structure is added, and
        # structure that disappears for several cycles is dropped with hysteresis.
        # DISABLED by default: this node-only persistence fragmented the graph
        # (persisted nodes but regenerated edges each cycle -> lagged nodes lost
        # their edges -> hundreds of disconnected components -> areas with "no
        # skeleton"). Oscillation is handled at the decision layer (guidance-lock)
        # instead. Needs a redesign that persists EDGES too before re-enabling.
        self._stabilize_enable = bool(rospy.get_param('~stabilize_enable', False))
        self._stab_snap = float(rospy.get_param('~stabilize_snap_m', 0.20))
        self._stab_alpha = float(rospy.get_param('~stabilize_alpha', 0.35))
        self._stab_max_miss = int(rospy.get_param('~stabilize_max_miss', 4))
        self._stable_nodes = []       # persistent: [{id,x,y,w,ntype,deg,misses,seen}]
        self._stable_nodes_out = []   # published: [(x,y,w,ntype,deg,id)]
        self._stable_edges_out = []   # published: [((ax,ay),(bx,by))]
        self._next_stable_id = 0

        # ---- 窄版:仅开口端(deg==1)spur 稳定器 ----
        # 被剪枝短暂消失的开口端在 persist_frames 内继续发布(节点 + 它唯一那条 spur 边一起),
        # 让下游候选/路线不再因开口端 flicker("时有时无")抖动;连续出现 appear_frames 帧才采信。
        # 只补开口端 spur、绝不动其它边,规避旧全量稳定器"只持久化节点致裂图"的问题。默认关。
        self._endpoint_stabilize_enable = bool(
            rospy.get_param('~endpoint_stabilize_enable', False))
        self._endpoint_appear_frames = int(rospy.get_param('~endpoint_appear_frames', 2))
        self._endpoint_persist_frames = int(rospy.get_param('~endpoint_persist_frames', 3))
        self._endpoint_grid_m = float(rospy.get_param('~endpoint_grid_m', 0.3))
        self._endpoint_mem = {}       # {cellkey: {node,spur,neigh,count,last}}
        self._endpoint_frame = 0

        rospy.Timer(rospy.Duration(1.0 / self.publish_rate), self._publish_cb)
        rospy.loginfo("skeleton_merger ready, world_frame=%s, robots=%s",
                      self.world_frame, self.robot_ids)

    # ------------------------------------------------------------------
    def _skel_cb(self, robot_id, msg):
        """Cache one robot's latest skeleton, transformed into world."""
        points_world = []
        segments_world = []

        # If the message is *only* a DELETEALL, clear cache for this robot.
        if len(msg.markers) == 1 and msg.markers[0].action == Marker.DELETEALL:
            self._cache.pop(robot_id, None)
            return

        for m in msg.markers:
            if m.action == Marker.DELETEALL:
                continue  # skip the clear marker, process data markers
            src_frame = m.header.frame_id.strip('/')
            if not src_frame:
                continue
            try:
                tf_msg = self.tf_buffer.lookup_transform(
                    self.world_frame, src_frame, rospy.Time(0),
                    rospy.Duration(self.tf_wait))
            except (tf2_ros.LookupException,
                    tf2_ros.ConnectivityException,
                    tf2_ros.ExtrapolationException) as e:
                rospy.logwarn_throttle(5.0,
                    "[skeleton_merger] no TF %s -> %s yet (%s)",
                    src_frame, self.world_frame, e)
                continue

            tx = tf_msg.transform.translation.x
            ty = tf_msg.transform.translation.y
            yaw = _yaw_from_quat(tf_msg.transform.rotation)
            cos_y, sin_y = math.cos(yaw), math.sin(yaw)

            # Preserve each point's z (= clearance in metres, medial-axis radius
            # from the source robot's own map).  TF only rotates/translates x,y;
            # clearance is a scalar attribute carried through unchanged.
            transformed_pts = [
                _apply_2d(tx, ty, cos_y, sin_y, p.x, p.y) + (float(p.z),)
                for p in m.points
            ]

            if m.type == Marker.POINTS:
                points_world.extend(transformed_pts)
            elif m.type == Marker.LINE_LIST:
                for i in range(0, len(transformed_pts) - 1, 2):
                    segments_world.append(
                        (transformed_pts[i][:2], transformed_pts[i + 1][:2]))

        self._cache[robot_id] = (rospy.Time.now(), points_world, segments_world)

    def _compact_skel_cb(self, robot_id, msg):
        """Decode a compact local skeleton and cache old-equivalent geometry."""
        if msg.payload_type != CompactGraph.LOCAL_SKELETON:
            rospy.logwarn_throttle(
                5.0, "[skeleton_merger] ignore wrong compact type=%d from %s",
                msg.payload_type, robot_id)
            return
        try:
            raw = decompress_payload(
                msg.data, msg.uncompressed_size, msg.crc32)
            points, segments, _meta = decode_local_raw(raw)
        except CompactCodecError as exc:
            rospy.logerr_throttle(
                5.0, "[skeleton_merger] bad compact skeleton from %s: %s",
                robot_id, exc)
            return

        src_frame = msg.header.frame_id.strip('/')
        if not src_frame:
            return
        try:
            tf_msg = self.tf_buffer.lookup_transform(
                self.world_frame, src_frame, rospy.Time(0),
                rospy.Duration(self.tf_wait))
        except (tf2_ros.LookupException,
                tf2_ros.ConnectivityException,
                tf2_ros.ExtrapolationException) as exc:
            rospy.logwarn_throttle(
                5.0, "[skeleton_merger] no TF %s -> %s yet (%s)",
                src_frame, self.world_frame, exc)
            return

        tx = tf_msg.transform.translation.x
        ty = tf_msg.transform.translation.y
        yaw = _yaw_from_quat(tf_msg.transform.rotation)
        cos_y, sin_y = math.cos(yaw), math.sin(yaw)
        points_world = [
            _apply_2d(tx, ty, cos_y, sin_y, p[0], p[1]) + (float(p[2]),)
            for p in points]
        segments_world = [
            (_apply_2d(tx, ty, cos_y, sin_y, a[0], a[1]),
             _apply_2d(tx, ty, cos_y, sin_y, b[0], b[1]))
            for a, b in segments]
        self._cache[robot_id] = (
            rospy.Time.now(), points_world, segments_world)

    def _compact_heartbeat_cb(self, robot_id, _msg):
        """Refresh liveness without retransmitting an unchanged full skeleton."""
        entry = self._cache.get(robot_id)
        if entry is None:
            return
        if len(entry) == 2:
            points, segments = entry
        else:
            _stamp, points, segments = entry
        self._cache[robot_id] = (rospy.Time.now(), points, segments)

    # ------------------------------------------------------------------
    def _fresh_cache_items(self):
        now = rospy.Time.now()
        items = []
        stale = []
        for rid, entry in list(self._cache.items()):
            if len(entry) == 2:
                stamp, pts, segs = now, entry[0], entry[1]
            else:
                stamp, pts, segs = entry
            if self.cache_timeout_sec > 0 and (now - stamp).to_sec() > self.cache_timeout_sec:
                stale.append(rid)
                continue
            items.append((rid, pts, segs))
        for rid in stale:
            self._cache.pop(rid, None)
        return items

    # ------------------------------------------------------------------
    def _stabilize_graph(self):
        """Persist the merged graph across cycles so /global_skeleton/{nodes,edges}
        stops churning. Reads self._last_merged_nodes/_edges (fresh this cycle),
        writes self._stable_nodes_out / self._stable_edges_out (smoothed, stable id).
        """
        fresh = self._last_merged_nodes
        if not self._stabilize_enable:
            self._stable_nodes_out = [(x, y, w, nt, dg, i)
                                      for i, (x, y, w, nt, dg) in enumerate(fresh)]
            self._stable_edges_out = list(self._last_merged_edges)
            return

        snap = self._stab_snap if self._stab_snap > 1e-6 else 0.2
        snap2 = snap * snap
        inv = 1.0 / snap
        a = self._stab_alpha

        def build_grid(nodes):
            g = {}
            for i, sn in enumerate(nodes):
                key = (int(math.floor(sn['x'] * inv)), int(math.floor(sn['y'] * inv)))
                g.setdefault(key, []).append(i)
            return g

        def nearest(grid, nodes, x, y, skip_claimed=None):
            gx = int(math.floor(x * inv))
            gy = int(math.floor(y * inv))
            best, bd = -1, snap2
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for i in grid.get((gx + dx, gy + dy), ()):
                        if skip_claimed is not None and skip_claimed[i]:
                            continue
                        sn = nodes[i]
                        d = (sn['x'] - x) ** 2 + (sn['y'] - y) ** 2
                        if d < bd:
                            bd, best = d, i
            return best

        grid = build_grid(self._stable_nodes)
        claimed = [False] * len(self._stable_nodes)
        for sn in self._stable_nodes:
            sn['seen'] = False

        # Match each fresh node to a stored stable node (EMA update) or add new.
        for (x, y, w, nt, dg) in fresh:
            idx = nearest(grid, self._stable_nodes, x, y, claimed)
            if idx >= 0:
                sn = self._stable_nodes[idx]
                sn['x'] += a * (x - sn['x'])
                sn['y'] += a * (y - sn['y'])
                sn['w'], sn['ntype'], sn['deg'] = w, nt, dg
                sn['misses'] = 0
                sn['seen'] = True
                claimed[idx] = True
            else:
                self._stable_nodes.append({
                    'id': self._next_stable_id, 'x': x, 'y': y, 'w': w,
                    'ntype': nt, 'deg': dg, 'misses': 0, 'seen': True})
                self._next_stable_id += 1

        # Age unmatched stable nodes; drop after max_miss consecutive misses.
        kept = []
        for sn in self._stable_nodes:
            if not sn['seen']:
                sn['misses'] += 1
            if sn['misses'] <= self._stab_max_miss:
                kept.append(sn)
        self._stable_nodes = kept

        self._stable_nodes_out = [(sn['x'], sn['y'], sn['w'], sn['ntype'],
                                   sn['deg'], sn['id']) for sn in self._stable_nodes]

        # Remap fresh edge endpoints onto the stable node set (exact stable
        # coords, so the decision layer's coord->node match still forms adjacency).
        grid2 = build_grid(self._stable_nodes)
        seen_e = set()
        out_edges = []
        for (ax, ay), (bx, by) in self._last_merged_edges:
            ia = nearest(grid2, self._stable_nodes, ax, ay)
            ib = nearest(grid2, self._stable_nodes, bx, by)
            if ia < 0 or ib < 0 or ia == ib:
                continue
            k = (ia, ib) if ia < ib else (ib, ia)
            if k in seen_e:
                continue
            seen_e.add(k)
            sa = self._stable_nodes[ia]
            sb = self._stable_nodes[ib]
            out_edges.append(((sa['x'], sa['y']), (sb['x'], sb['y'])))
        self._stable_edges_out = out_edges

    def _stabilize_endpoints(self):
        """开口端(deg==1)spur 稳定器:被剪枝短暂消失的开口端在 persist_frames 内继续发布——
        节点 + 它唯一那条 spur 边一起补回,让下游候选/路线不再因开口端 flicker 抖动;连续出现
        appear_frames 帧才采信。只补开口端 spur、不动其它边(规避裂图)。改 _stable_nodes_out /
        _stable_edges_out。默认关(endpoint_stabilize_enable=False)时空操作。"""
        if not self._endpoint_stabilize_enable:
            return
        self._endpoint_frame += 1
        fr = self._endpoint_frame
        g = max(0.05, self._endpoint_grid_m)
        nodes = self._stable_nodes_out       # [(x,y,w,nt,dg,id)]
        edges = self._stable_edges_out       # [((ax,ay),(bx,by))]

        def ckey(px, py):
            return (int(round(px / g)), int(round(py / g)))

        node_cells = set(ckey(x, y) for (x, y, w, nt, dg, i) in nodes)
        # 本帧开口端(deg==1)及其唯一 spur 边 -> 刷新记忆。
        seen_keys = set()
        for (x, y, w, nt, dg, i) in list(nodes):
            if int(dg) != 1:
                continue
            ck = ckey(x, y)
            spur = None
            neigh = None
            for (a, b) in edges:
                if ckey(a[0], a[1]) == ck:
                    spur = (a, b); neigh = b; break
                if ckey(b[0], b[1]) == ck:
                    spur = (b, a); neigh = a; break
            prev = self._endpoint_mem.get(ck)
            self._endpoint_mem[ck] = {
                "node": (x, y, w, nt, dg),
                "spur": spur, "neigh": neigh,
                "count": min((prev["count"] if prev else 0) + 1, 9999),
                "last": fr}
            seen_keys.add(ck)
        # 缺失但可信(count>=appear)且未超 persist 的:补回 node + spur 边(邻居节点仍在时)。
        add_nodes = []
        add_edges = []
        vid = 800000
        for ck in list(self._endpoint_mem.keys()):
            if ck in seen_keys:
                continue
            m = self._endpoint_mem[ck]
            miss = fr - m["last"]
            if miss > self._endpoint_persist_frames:
                del self._endpoint_mem[ck]
                continue
            if m["count"] < self._endpoint_appear_frames:
                continue
            if ck in node_cells:
                continue                       # 该 cell 现已有节点,不重复补
            x, y, w, nt, dg = m["node"]
            add_nodes.append((x, y, w, nt, dg, vid)); vid += 1
            node_cells.add(ck)
            if m["spur"] is not None and m["neigh"] is not None:
                nk = ckey(m["neigh"][0], m["neigh"][1])
                if nk in node_cells:           # 邻居节点仍在 -> spur 边有效,补回
                    add_edges.append((m["spur"][0], m["spur"][1]))
        if add_nodes:
            self._stable_nodes_out = nodes + add_nodes
            self._stable_edges_out = edges + add_edges
            rospy.loginfo_throttle(
                5.0, "[skeleton_merger] endpoint-stab: re-emitted %d vanished open-ends (+%d spur edges)",
                len(add_nodes), len(add_edges))

    def _publish_cb(self, _evt):
        now = rospy.Time.now()
        marker_array = MarkerArray()

        for i, rid in enumerate(self.robot_ids):
            entry = self._cache.get(rid)
            if entry is None:
                continue
            if len(entry) == 2:
                pts, segs = entry
            else:
                _stamp, pts, segs = entry
            r, g, b = _PALETTE[i % len(_PALETTE)]
            color = ColorRGBA(r=r, g=g, b=b, a=1.0)

            pm = Marker()
            pm.header = Header(stamp=now, frame_id=self.world_frame)
            pm.ns = 'global_skel_points'
            pm.id = i
            pm.type = Marker.POINTS
            pm.action = Marker.ADD
            pm.scale.x = self.point_size
            pm.scale.y = self.point_size
            pm.color = color
            pm.points = [Point(x=p[0], y=p[1],
                                z=(float(p[2]) if len(p) > 2 else 0.0))
                         for p in pts]
            marker_array.markers.append(pm)

            lm = Marker()
            lm.header = Header(stamp=now, frame_id=self.world_frame)
            lm.ns = 'global_skel_edges'
            lm.id = i
            lm.type = Marker.LINE_LIST
            lm.action = Marker.ADD
            lm.scale.x = self.line_width
            lm.color = color
            for (a, b_) in segs:
                lm.points.append(Point(x=a[0], y=a[1], z=0.0))
                lm.points.append(Point(x=b_[0], y=b_[1], z=0.0))
            marker_array.markers.append(lm)

        self.marker_pub.publish(marker_array)

        # ---- Rebuild unified merged marker first, so nodes/edges are in the same cycle. ----
        merged = self._build_merged_marker(now)
        self.merged_pub.publish(merged)

        # ---- Stabilize the fresh merged graph against the persistent one ----
        self._stabilize_graph()

        # ---- 窄版开口端 spur 稳定器:补回被剪枝短暂消失的开口端(节点+spur边),治 flicker ----
        self._stabilize_endpoints()

        # ---- Enhanced /global_skeleton/nodes from the STABLE merged graph ----
        nodes = PoseArray()
        nodes.header = Header(stamp=now, frame_id=self.world_frame)
        for (x, y, w_val, ntype, deg, sid) in self._stable_nodes_out:
            p = Pose()
            p.position.x = x
            p.position.y = y
            p.position.z = w_val
            p.orientation.x = float(ntype)
            p.orientation.y = float(deg)
            p.orientation.z = float(sid)
            p.orientation.w = 1.0
            nodes.poses.append(p)
        self.nodes_pub.publish(nodes)

        # ---- /global_skeleton/edges (stable) ----
        edges = PoseArray()
        edges.header = Header(stamp=now, frame_id=self.world_frame)
        for (ax, ay), (bx, by) in self._stable_edges_out:
            pa = Pose()
            pa.position.x = ax
            pa.position.y = ay
            pa.position.z = 0.0
            pa.orientation.w = 1.0
            edges.poses.append(pa)
            pb = Pose()
            pb.position.x = bx
            pb.position.y = by
            pb.position.z = 0.0
            pb.orientation.w = 1.0
            edges.poses.append(pb)
        self.edges_pub.publish(edges)
        self._publish_compact_global(now)

    def _publish_compact_global(self, now):
        """Publish a full global graph only when its canonical content changes."""
        if self.compact_pub is None:
            return
        try:
            raw = encode_global_raw(
                self._stable_nodes_out, self._stable_edges_out)
        except CompactCodecError as exc:
            rospy.logerr_throttle(
                5.0, "[skeleton_merger] cannot encode compact global graph: %s",
                exc)
            return
        digest = payload_digest(raw)
        if digest == self._compact_digest:
            return
        compressed, raw_size, crc = compress_payload(
            raw, self.compact_compression_level)
        self._compact_revision = (self._compact_revision + 1) & 0xFFFFFFFF
        msg = CompactGraph()
        msg.header = Header(stamp=now, frame_id=self.world_frame)
        msg.payload_type = CompactGraph.GLOBAL_GRAPH
        msg.revision = self._compact_revision
        msg.uncompressed_size = raw_size
        msg.crc32 = crc
        msg.data = compressed
        self.compact_pub.publish(msg)
        self._compact_digest = digest
        rospy.loginfo_throttle(
            10.0,
            "[skeleton_merger] compact global rev=%d raw=%dB wire=%dB ratio=%.1fx",
            self._compact_revision, raw_size, len(compressed),
            float(raw_size) / max(1, len(compressed)))


    # ------------------------------------------------------------------
    def _build_merged_marker(self, now):
        # ROOT-FIX (map-free graph union). The old pipeline rasterised every
        # robot's clearance DISKS, morphologically closed the union, and re-thinned
        # it. Wherever two robots' disks met across a thin wall the close() bridged
        # it and the re-thin invented a through-wall centreline (measured ~18% of
        # merged edges crossed known-occupied cells vs ~5% in the per-robot inputs).
        #
        # Instead we build the merged graph DIRECTLY from each robot's own skeleton
        # geometry. Every per-robot edge already respects that robot's OWN map's
        # walls, so an edge exists ONLY where some robot actually observed a free
        # corridor -- no edge is ever synthesised across a wall. Cross-robot
        # connectivity is recovered purely by snapping coordinates to a shared grid:
        # where two robots traced the same corridor their medial-axis points land in
        # the same cell and become one node. No maps, no disk union, no bridging.
        empty = self._empty_marker_array(now)

        pts_all = []          # (x, y, clearance)
        segs_all = []         # ((ax, ay), (bx, by))
        for _rid, pts, segs in self._fresh_cache_items():
            for p in pts:
                clr = float(p[2]) if len(p) > 2 else 0.0
                pts_all.append((float(p[0]), float(p[1]), clr))
            for (a, b_) in segs:
                segs_all.append((a, b_))
        if not pts_all and not segs_all:
            return empty

        snap = self.merge_snap_m if self.merge_snap_m > 1e-6 else 0.20
        inv = 1.0 / snap

        def ckey(x, y):
            return (int(math.floor(x * inv)), int(math.floor(y * inv)))

        def ccenter(ck):
            return ((ck[0] + 0.5) * snap, (ck[1] + 0.5) * snap)

        # 1) One node per occupied grid cell; node clearance = max clearance of the
        #    medial-axis points that fell in it (0 for a cell seen only via an edge
        #    endpoint -- decision then falls back to its min goal-attach radius).
        cell_clr = {}

        def touch(x, y, clr):
            ck = ckey(x, y)
            cur = cell_clr.get(ck)
            if cur is None or clr > cur:
                cell_clr[ck] = clr

        for (x, y, clr) in pts_all:
            touch(x, y, clr)
        for (a, b_) in segs_all:
            touch(a[0], a[1], 0.0)
            touch(b_[0], b_[1], 0.0)

        # 2) Adjacency ONLY from per-robot segments (each is wall-respecting). A
        #    segment whose endpoints fall in different cells links those two cells;
        #    shared cells are where different robots' skeletons fuse.
        adj = {ck: set() for ck in cell_clr}
        for (a, b_) in segs_all:
            ca = ckey(a[0], a[1])
            cb = ckey(b_[0], b_[1])
            if ca == cb:
                continue
            if ca in adj and cb in adj:
                adj[ca].add(cb)
                adj[cb].add(ca)

        # 3) Prune short dead-end spurs (topological, no map needed).
        spur_cells = max(1, int(round(self.prune_spur_m / snap)))
        changed = True
        while changed and adj:
            changed = False
            endpoints = [c for c, ns in adj.items() if len(ns) == 1]
            for ep in endpoints:
                if ep not in adj:
                    continue
                path = [ep]
                prev = None
                cur = ep
                stopped_at_junction = False
                while True:
                    nbrs = [n for n in adj.get(cur, ()) if n != prev]
                    if len(nbrs) != 1:
                        stopped_at_junction = len(nbrs) >= 2
                        break
                    nxt = nbrs[0]
                    if len(adj.get(nxt, ())) >= 3:
                        stopped_at_junction = True
                        break
                    path.append(nxt)
                    prev, cur = cur, nxt
                    if len(path) > spur_cells:
                        break
                if stopped_at_junction and len(path) <= spur_cells:
                    for node in path:
                        for n in adj.get(node, ()):
                            if n in adj:
                                adj[n].discard(node)
                        adj.pop(node, None)
                    changed = True

        if not adj:
            return empty

        # 3b) Clearance-gated cross-component bridging. Close sub-metre gaps where two
        #     robots traced the same corridor into ADJACENT (not identical) snap cells,
        #     which grid-snap leaves disconnected. Only bridge cells in DIFFERENT
        #     components whose free disks touch (dist <= clr_a + clr_b), capped at
        #     merge_bridge_m; the clearance gate guarantees the straight bridge lies in
        #     free space (a wall would fall inside a disk, contradicting its radius),
        #     so no through-wall edge is ever synthesised. One bridge per component
        #     pair (union-find) -- closes the gap without densifying parallel traces.
        if self.merge_bridge_enable and self.merge_bridge_m > 0.0 and len(adj) > 1:
            parent = {c: c for c in adj}

            def _find(a):
                while parent[a] != a:
                    parent[a] = parent[parent[a]]
                    a = parent[a]
                return a

            def _union(a, b):
                ra, rb = _find(a), _find(b)
                if ra != rb:
                    parent[ra] = rb

            for c, ns in adj.items():
                for n in ns:
                    if n in parent:
                        _union(c, n)

            reach = max(1, int(math.ceil(self.merge_bridge_m / snap)))
            bridges = []
            for c in list(adj.keys()):
                clr_c = cell_clr.get(c, 0.0)
                if clr_c <= 0.0:
                    continue
                cxw, cyw = ccenter(c)
                cx, cy = c
                for dx in range(-reach, reach + 1):
                    for dy in range(-reach, reach + 1):
                        if dx == 0 and dy == 0:
                            continue
                        nc = (cx + dx, cy + dy)
                        if nc not in adj or nc in adj[c]:
                            continue
                        if _find(c) == _find(nc):
                            continue  # already connected -- don't densify
                        clr_n = cell_clr.get(nc, 0.0)
                        if clr_n <= 0.0:
                            continue
                        nxw, nyw = ccenter(nc)
                        dist = math.hypot(cxw - nxw, cyw - nyw)
                        if dist > self.merge_bridge_m or dist > (clr_c + clr_n):
                            continue  # too far, or a wall lies between (disks don't touch)
                        bridges.append((c, nc))
                        _union(c, nc)
            for (a, b_) in bridges:
                adj[a].add(b_)
                adj[b_].add(a)
            if bridges:
                rospy.loginfo_throttle(
                    5.0,
                    "[skeleton_merger] bridged %d cross-component gaps (<=%.2fm, clearance-gated)",
                    len(bridges), self.merge_bridge_m)

        # 4) Classify by degree (codes decision expects: 1=junction, 2=corridor,
        #    3=endpoint/dead-end). Without shared maps a degree-1 node is just a
        #    corridor endpoint; frontiers stay a per-robot decision-layer concept.
        node_info = {}
        for ck, ns in adj.items():
            deg = len(ns)
            if deg == 1:
                ntype = 3
            elif deg >= 3:
                ntype = 1
            else:
                ntype = 2
            node_info[ck] = (ntype, deg, max(0.0, cell_clr.get(ck, 0.0)))

        # 5) Cache merged graph. Node coords are cell CENTRES, so an edge endpoint
        #    and its node share EXACTLY the same (x,y) and the decision layer's
        #    round(x,3) coord->node lookup forms adjacency correctly.
        self._last_merged_nodes = []
        for ck, (ntype, deg, w_m) in node_info.items():
            x, y = ccenter(ck)
            self._last_merged_nodes.append((x, y, w_m, ntype, deg))

        self._last_merged_edges = []
        seen_edges = set()
        for ca, ns in adj.items():
            for cb in ns:
                ek = (ca, cb) if ca <= cb else (cb, ca)
                if ek in seen_edges:
                    continue
                seen_edges.add(ek)
                ax, ay = ccenter(ca)
                bx, by = ccenter(cb)
                self._last_merged_edges.append(((ax, ay), (bx, by)))

        # 6) RViz MarkerArray。POINTS/LINE_LIST 使用固定 ns+id，RViz 会原位替换；
        # 非空骨架无需每帧先 DELETEALL，否则渲染线程可能在清空与重建之间画到空帧而闪烁。
        # 真正无骨架时仍由 _empty_marker_array() 发布 DELETEALL。
        mr, mg, mb = (float(c) for c in self.merged_rgb)
        color = ColorRGBA(r=mr, g=mg, b=mb, a=1.0)

        merged = MarkerArray()

        pm = Marker()
        pm.header = Header(stamp=now, frame_id=self.world_frame)
        pm.ns = 'global_skel_merged_points'
        pm.id = 0
        pm.type = Marker.POINTS
        pm.action = Marker.ADD
        pm.scale.x = self.point_size
        pm.scale.y = self.point_size
        pm.color = color
        z_offsets = {0: 0.15, 1: -0.10, 2: -0.05, 3: -0.15}
        for ck, (ntype, deg, w_m) in node_info.items():
            x, y = ccenter(ck)
            pm.points.append(Point(x=x, y=y, z=z_offsets.get(ntype, 0.0)))
        merged.markers.append(pm)

        lm = Marker()
        lm.header = Header(stamp=now, frame_id=self.world_frame)
        lm.ns = 'global_skel_merged_edges'
        lm.id = 0
        lm.type = Marker.LINE_LIST
        lm.action = Marker.ADD
        lm.scale.x = self.line_width
        lm.color = color
        for (ax, ay), (bx, by) in self._last_merged_edges:
            lm.points.append(Point(x=ax, y=ay, z=0.0))
            lm.points.append(Point(x=bx, y=by, z=0.0))
        merged.markers.append(lm)

        return merged

    def _empty_marker_array(self, now):
        ma = MarkerArray()
        clear = Marker()
        clear.header = Header(stamp=now, frame_id=self.world_frame)
        clear.action = Marker.DELETEALL
        ma.markers.append(clear)
        return ma


if __name__ == '__main__':
    SkeletonMerger()
    rospy.spin()
