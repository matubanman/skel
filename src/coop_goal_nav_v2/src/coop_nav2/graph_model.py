"""graph_model —— 合并骨架图。

设计对应:阶段2 §2 `graph_model.GraphModel`(复用旧 _rebuild_graph_from_lists / _make_wall_crosser
/ _compute_components / _nearest_node / _dijkstra;边补 clearance)。纯 Python,不 import rospy。

实现 PortRegistry / ReachabilityCertificate / RouteBuilder 所需的统一图接口:
  node_exists(nid) / node_xy(nid) / node_clearance(nid) / neighbors(nid)
  nearest_node(xy, max_r=None) -> (nid_or_None, dist)
  connected(a, b) / dijkstra(src) / skeleton_dist(a, b) / shortest_path(a, b)
坐标统一在 world 系(由 skeleton_merger 保证)。
"""
import heapq
import math


def _d(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


class GraphModel(object):
    def __init__(self, attach_max_r=1.5):
        self.attach_max_r = float(attach_max_r)
        self._xy = {}          # nid -> (x,y)
        self._clear = {}       # nid -> clearance(米)
        self._adj = {}         # nid -> {nb: edge_len}
        self._edge_clear = {}  # (min,max) -> clearance
        self._comp = {}        # nid -> component id
        self._comp_size = {}   # component id -> node count
        self._dijkstra_cache = {}

    # ================= 建图 =================
    def build(self, nodes, edges, own_map=None, snap_tol_m=0.35, wall_prune=True,
              wall_prune_min_run_m=0.0):
        """nodes: [(x,y[,clearance]), ...];edges: [((x1,y1),(x2,y2)), ...]。
        own_map(MapView) 提供本车图 -> 剔除连续穿过足够厚【已知墙】的边。
        wall_prune_min_run_m=0 保持单格即裁；决策层可设小正值容忍 SLAM 孤立噪点。"""
        self._xy, self._clear, self._adj, self._edge_clear = {}, {}, {}, {}
        self._dijkstra_cache = {}
        for i, nd in enumerate(nodes):
            self._xy[i] = (float(nd[0]), float(nd[1]))
            self._clear[i] = float(nd[2]) if len(nd) > 2 else 0.0
            self._adj[i] = {}
        for (a_xy, b_xy) in edges:
            na = self._snap(a_xy, snap_tol_m)
            nb = self._snap(b_xy, snap_tol_m)
            if na is None or nb is None or na == nb:
                continue
            if wall_prune and own_map is not None and \
                    own_map.line_crosses_known_obstacle(
                        self._xy[na], self._xy[nb], min_run_m=wall_prune_min_run_m):
                continue  # 剔跨已知墙边
            w = _d(self._xy[na], self._xy[nb])
            self._adj[na][nb] = w
            self._adj[nb][na] = w
            ec = min(self._clear.get(na, 0.0), self._clear.get(nb, 0.0))
            self._edge_clear[(min(na, nb), max(na, nb))] = ec
        self._recompute_components()
        return self

    def _snap(self, xy, tol):
        nid, d = self.nearest_node(xy, max_r=tol)
        return nid

    def _recompute_components(self):
        self._comp = {}
        self._comp_size = {}
        cid = 0
        for start in self._xy:
            if start in self._comp:
                continue
            cid += 1
            stack = [start]
            self._comp[start] = cid
            size = 0
            while stack:
                u = stack.pop()
                size += 1
                for v in self._adj.get(u, {}):
                    if v not in self._comp:
                        self._comp[v] = cid
                        stack.append(v)
            self._comp_size[cid] = size

    # ================= 接口(PortRegistry / 证书 / 路线) =================
    def node_exists(self, nid):
        return nid in self._xy

    def node_xy(self, nid):
        return self._xy[nid]

    def node_clearance(self, nid):
        return self._clear.get(nid, 0.0)

    def neighbors(self, nid):
        return self._adj.get(nid, {})

    def nearest_node(self, xy, max_r=None):
        if not self._xy:
            return None, float("inf")
        r = self.attach_max_r if max_r is None else max_r
        best, bd = None, None
        for nid, p in self._xy.items():
            dd = _d(xy, p)
            if bd is None or dd < bd:
                bd, best = dd, nid
        if best is None or bd > r:
            return None, float("inf")
        return best, bd

    def robot_attach_node(self, xy, own_map, max_r=None):
        """Safely attach a robot pose to a stable local skeleton component.

        A merged skeleton can momentarily contain a tiny fragment closer to the
        robot than the corridor component on which it is actually travelling.
        Blind nearest-node attachment then moves ``rnode`` to that fragment and
        makes every otherwise valid port appear disconnected.  This resolver
        considers only nodes within the normal attachment radius and only when
        the robot-to-node segment is known/free in the robot's own map.  Among
        those safe attachments it prefers the larger connected component, then
        the nearest node within that component.

        No fallback line or out-of-radius attachment is fabricated.  Returning
        ``(None, inf)`` asks the caller to hold until a safe skeleton attachment
        exists.
        """
        radius = self.attach_max_r if max_r is None else max(0.0, float(max_r))
        candidates = []
        for nid, node_xy in self._xy.items():
            dist = _d(xy, node_xy)
            if dist > radius:
                continue
            if own_map is not None and not own_map.line_known_free(xy, node_xy):
                continue
            cid = self._comp.get(nid)
            size = self._comp_size.get(cid, 1)
            candidates.append((-size, dist, nid))
        if not candidates:
            return None, float("inf")
        _neg_size, dist, nid = min(candidates)
        return nid, dist

    def connected(self, a, b):
        if a not in self._comp or b not in self._comp:
            return False
        return self._comp[a] == self._comp[b]

    # ================= 最短路 =================
    def dijkstra(self, src):
        if src in self._dijkstra_cache:
            return self._dijkstra_cache[src]
        dist = {src: 0.0}
        prev = {}
        pq = [(0.0, src)]
        while pq:
            d, u = heapq.heappop(pq)
            if d > dist.get(u, float("inf")):
                continue
            for v, w in self._adj.get(u, {}).items():
                nd = d + w
                if nd < dist.get(v, float("inf")):
                    dist[v] = nd
                    prev[v] = u
                    heapq.heappush(pq, (nd, v))
        self._dijkstra_cache[src] = (dist, prev)
        return dist, prev

    def skeleton_dist(self, a, b):
        dist, _ = self.dijkstra(a)
        return dist.get(b, float("inf"))

    def shortest_path(self, a, b):
        """返回 a->b 的节点 id 序列(含端点);不连通返回 []。"""
        dist, prev = self.dijkstra(a)
        if b not in dist:
            return []
        path = [b]
        while path[-1] != a:
            path.append(prev[path[-1]])
        path.reverse()
        return path

    def path_min_clearance(self, node_path):
        """路径上节点间隙最小值(供可达证书的间隔约束)。
        注:融合骨架里边端点/桥接节点 clearance 常编码为 0(未测量,非"贴墙",见审计 C17)。
        把 0 视作"无数据"只取有效正值;全无有效值则不以此否决(路径已由 build 剔跨墙边,
        真安全交执行器逐段本车图验证,补订#7)。"""
        if not node_path:
            return 0.0
        vals = [c for c in (self._clear.get(n, 0.0) for n in node_path) if c > 0.0]
        return min(vals) if vals else float("inf")

    def node_ids(self):
        return list(self._xy.keys())

    def __len__(self):
        return len(self._xy)
