"""Deterministic compact codecs for skeleton communication.

The local codec preserves the extractor's exact map-cell geometry.  Instead of
serializing repeated ``geometry_msgs/Point`` objects, it sends integer map-cell
coordinates, one clearance value per communicated point, and delta-coded edge
polylines.  Decoding applies the same cell-centre expression used by the
extractor, so the merger and decision layer receive the same coordinates.

The global codec stores every node value losslessly as float64, but represents
edges by node indices instead of two complete ``geometry_msgs/Pose`` objects.
Both raw formats are canonical and may therefore also be used for change
detection before zlib compression.
"""

import hashlib
import struct
import zlib


LOCAL_MAGIC = b"CSL1"
GLOBAL_MAGIC = b"CSG1"
CODEC_VERSION = 1

_LOCAL_HEADER = struct.Struct("<4sBdddII")
_LOCAL_POINT = struct.Struct("<iid")
_PATH_HEADER = struct.Struct("<Iii")
_PATH_DELTA = struct.Struct("<hh")
_PATH_ABSOLUTE = struct.Struct("<ii")
_GLOBAL_HEADER = struct.Struct("<4sBII")
_GLOBAL_NODE = struct.Struct("<dddBBI")
_GLOBAL_EDGE = struct.Struct("<II")

_ESCAPE_DELTA = -32768


class CompactCodecError(ValueError):
    """Raised when a compact payload is malformed or fails validation."""


def payload_digest(raw):
    """Return a stable digest used to suppress unchanged full snapshots."""
    return hashlib.sha256(raw).digest()


def compress_payload(raw, level=6):
    """Return ``(compressed, raw_size, crc32)`` for a canonical raw payload."""
    level = max(0, min(9, int(level)))
    return zlib.compress(raw, level), len(raw), zlib.crc32(raw) & 0xFFFFFFFF


def decompress_payload(data, raw_size, crc32):
    """Inflate and validate a payload received from ROS."""
    try:
        raw = zlib.decompress(bytes(data))
    except zlib.error as exc:
        raise CompactCodecError("zlib decompression failed: %s" % exc)
    if len(raw) != int(raw_size):
        raise CompactCodecError(
            "raw size mismatch: expected %d, got %d" % (int(raw_size), len(raw)))
    actual_crc = zlib.crc32(raw) & 0xFFFFFFFF
    if actual_crc != int(crc32):
        raise CompactCodecError(
            "CRC mismatch: expected %08x, got %08x" %
            (int(crc32), actual_crc))
    return raw


def encode_local_raw(origin_x, origin_y, resolution, points, polylines):
    """Encode one extractor snapshot into a deterministic raw byte string.

    Args:
        origin_x/origin_y/resolution: source OccupancyGrid geometry.
        points: iterable of ``(global_cell_x, global_cell_y, z)``. Duplicate
            cells are collapsed using maximum z, matching the merger's
            clearance aggregation; the decision layer only consumes x/y.
        polylines: iterable of map-cell paths. Consecutive cells reproduce the
            exact old LINE_LIST segments.
    """
    if float(resolution) <= 0.0:
        raise CompactCodecError("resolution must be positive")

    point_map = {}
    for gx, gy, z_value in points:
        key = (int(gx), int(gy))
        z_value = float(z_value)
        if key not in point_map or z_value > point_map[key]:
            point_map[key] = z_value
    point_rows = [(gx, gy, point_map[(gx, gy)])
                  for gx, gy in sorted(point_map)]

    path_rows = []
    for path in polylines:
        row = [(int(gx), int(gy)) for gx, gy in path]
        if len(row) >= 2:
            path_rows.append(row)
    path_rows.sort(key=lambda row: (row[0], row[-1], len(row), row))

    out = bytearray(_LOCAL_HEADER.pack(
        LOCAL_MAGIC, CODEC_VERSION, float(origin_x), float(origin_y),
        float(resolution), len(point_rows), len(path_rows)))
    for gx, gy, z_value in point_rows:
        out.extend(_LOCAL_POINT.pack(gx, gy, z_value))

    for path in path_rows:
        first_x, first_y = path[0]
        out.extend(_PATH_HEADER.pack(len(path), first_x, first_y))
        prev_x, prev_y = first_x, first_y
        for gx, gy in path[1:]:
            dx, dy = gx - prev_x, gy - prev_y
            if (-32767 <= dx <= 32767 and -32767 <= dy <= 32767 and
                    not (dx == _ESCAPE_DELTA and dy == _ESCAPE_DELTA)):
                out.extend(_PATH_DELTA.pack(dx, dy))
            else:
                out.extend(_PATH_DELTA.pack(_ESCAPE_DELTA, _ESCAPE_DELTA))
                out.extend(_PATH_ABSOLUTE.pack(gx, gy))
            prev_x, prev_y = gx, gy
    return bytes(out)


def decode_local_raw(raw):
    """Decode a local snapshot to ``(points, segments, metadata)``."""
    view = memoryview(raw)
    if len(view) < _LOCAL_HEADER.size:
        raise CompactCodecError("truncated local header")
    magic, version, ox, oy, resolution, point_count, path_count = \
        _LOCAL_HEADER.unpack_from(view, 0)
    if magic != LOCAL_MAGIC or version != CODEC_VERSION:
        raise CompactCodecError("unsupported local payload")
    if resolution <= 0.0:
        raise CompactCodecError("invalid local resolution")
    offset = _LOCAL_HEADER.size

    points = []
    for _ in range(point_count):
        if offset + _LOCAL_POINT.size > len(view):
            raise CompactCodecError("truncated local point table")
        gx, gy, z_value = _LOCAL_POINT.unpack_from(view, offset)
        offset += _LOCAL_POINT.size
        points.append((
            ox + (gx + 0.5) * resolution,
            oy + (gy + 0.5) * resolution,
            z_value))

    segments = []
    paths = []
    for _ in range(path_count):
        if offset + _PATH_HEADER.size > len(view):
            raise CompactCodecError("truncated local path header")
        path_len, gx, gy = _PATH_HEADER.unpack_from(view, offset)
        offset += _PATH_HEADER.size
        if path_len < 2:
            raise CompactCodecError("local path must contain at least two cells")
        cells = [(gx, gy)]
        for _step in range(path_len - 1):
            if offset + _PATH_DELTA.size > len(view):
                raise CompactCodecError("truncated local path delta")
            dx, dy = _PATH_DELTA.unpack_from(view, offset)
            offset += _PATH_DELTA.size
            if dx == _ESCAPE_DELTA and dy == _ESCAPE_DELTA:
                if offset + _PATH_ABSOLUTE.size > len(view):
                    raise CompactCodecError("truncated absolute path cell")
                gx, gy = _PATH_ABSOLUTE.unpack_from(view, offset)
                offset += _PATH_ABSOLUTE.size
            else:
                gx += dx
                gy += dy
            cells.append((gx, gy))
        paths.append(cells)
        world = [(ox + (cx + 0.5) * resolution,
                  oy + (cy + 0.5) * resolution) for cx, cy in cells]
        segments.extend((world[i], world[i + 1])
                        for i in range(len(world) - 1))

    if offset != len(view):
        raise CompactCodecError("unexpected trailing local payload bytes")
    return points, segments, {
        "origin_x": ox,
        "origin_y": oy,
        "resolution": resolution,
        "point_count": point_count,
        "path_count": path_count,
        "paths": paths,
    }


def encode_global_raw(nodes, edges):
    """Encode merged nodes and coordinate-pair edges losslessly.

    ``nodes`` entries are ``(x, y, clearance, type, degree, stable_id)``.
    Edges are encoded as node-index pairs, eliminating duplicate coordinates.
    """
    node_rows = [
        (float(x), float(y), float(w), int(node_type), int(degree), int(node_id))
        for x, y, w, node_type, degree, node_id in nodes]
    coord_index = {(x, y): i for i, (x, y, _w, _nt, _dg, _sid)
                   in enumerate(node_rows)}
    edge_rows = []
    for a, b in edges:
        ia = coord_index.get((float(a[0]), float(a[1])))
        ib = coord_index.get((float(b[0]), float(b[1])))
        if ia is None or ib is None:
            raise CompactCodecError(
                "global edge endpoint is absent from node table: %r -> %r" % (a, b))
        edge_rows.append((ia, ib))

    out = bytearray(_GLOBAL_HEADER.pack(
        GLOBAL_MAGIC, CODEC_VERSION, len(node_rows), len(edge_rows)))
    for row in node_rows:
        x, y, w, node_type, degree, node_id = row
        if not (0 <= node_type <= 255 and 0 <= degree <= 255 and
                0 <= node_id <= 0xFFFFFFFF):
            raise CompactCodecError("global node metadata out of range: %r" % (row,))
        out.extend(_GLOBAL_NODE.pack(x, y, w, node_type, degree, node_id))
    for ia, ib in edge_rows:
        out.extend(_GLOBAL_EDGE.pack(ia, ib))
    return bytes(out)


def decode_global_raw(raw):
    """Decode a global snapshot to node rows and coordinate-pair edges."""
    view = memoryview(raw)
    if len(view) < _GLOBAL_HEADER.size:
        raise CompactCodecError("truncated global header")
    magic, version, node_count, edge_count = _GLOBAL_HEADER.unpack_from(view, 0)
    if magic != GLOBAL_MAGIC or version != CODEC_VERSION:
        raise CompactCodecError("unsupported global payload")
    offset = _GLOBAL_HEADER.size
    nodes = []
    for _ in range(node_count):
        if offset + _GLOBAL_NODE.size > len(view):
            raise CompactCodecError("truncated global node table")
        nodes.append(_GLOBAL_NODE.unpack_from(view, offset))
        offset += _GLOBAL_NODE.size
    edges = []
    for _ in range(edge_count):
        if offset + _GLOBAL_EDGE.size > len(view):
            raise CompactCodecError("truncated global edge table")
        ia, ib = _GLOBAL_EDGE.unpack_from(view, offset)
        offset += _GLOBAL_EDGE.size
        if ia >= len(nodes) or ib >= len(nodes):
            raise CompactCodecError("global edge node index out of range")
        edges.append(((nodes[ia][0], nodes[ia][1]),
                      (nodes[ib][0], nodes[ib][1])))
    if offset != len(view):
        raise CompactCodecError("unexpected trailing global payload bytes")
    return nodes, edges
