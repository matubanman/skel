#!/usr/bin/env python3
"""Append offline A* reference lengths to a recorded metrics CSV."""

import argparse
import csv
import math
import heapq
import xml.etree.ElementTree as ET

import numpy as np
import cv2


ROBOT_CLEARANCE_HEIGHT_M = 0.30


def pose(element):
    fields = element.findtext("./{*}pose", default="").split()
    if len(fields) >= 6:
        return tuple(float(fields[index]) for index in (0, 1, 2, 5))
    return 0.0, 0.0, 0.0, 0.0


def compose(parent, child):
    px, py, pz, heading = parent
    x, y, z, yaw = child
    cosine = math.cos(heading)
    sine = math.sin(heading)
    return px + cosine * x - sine * y, py + sine * x + cosine * y, pz + z, heading + yaw


def parse_walls(path):
    walls = []
    for model in ET.parse(path).iterfind(".//{*}model"):
        model_pose = pose(model)
        for link in model.findall("./{*}link"):
            link_pose = compose(model_pose, pose(link))
            for collision in link.findall("./{*}collision"):
                box = collision.find(".//{*}box/{*}size")
                if box is None or not box.text:
                    continue
                size = [float(value) for value in box.text.split()]
                if len(size) < 3:
                    continue
                length, width, height = size[:3]
                if length > 40 or width > 40 or height < 0.2:
                    continue
                x, y, z, yaw = compose(link_pose, pose(collision))
                if z - 0.5 * height < ROBOT_CLEARANCE_HEIGHT_M:
                    walls.append((x, y, yaw, length, width))
    return walls


def world_bounds(walls):
    if not walls:
        return -12.5, 12.5, -12.5, 12.5
    boxes = [(x, y, 0.5 * max(length, width)) for x, y, _, length, width in walls]
    return (min(x - half for x, _, half in boxes) - 1.0,
            max(x + half for x, _, half in boxes) + 1.0,
            min(y - half for _, y, half in boxes) - 1.0,
            max(y + half for _, y, half in boxes) + 1.0)


def build_grid(walls, xmin, xmax, ymin, ymax, res=0.05):
    W = int((xmax - xmin) / res)
    H = int((ymax - ymin) / res)
    occ = np.zeros((H, W), dtype=np.uint8)
    for cx, cy, yaw, Lx, Ly in walls:
        hx = Lx / 2.0 + 0.02
        hy = Ly / 2.0 + 0.02
        cs, sn = math.cos(yaw), math.sin(yaw)
        pts = []
        for dx, dy in ((-hx, -hy), (hx, -hy), (hx, hy), (-hx, hy)):
            rx = cx + cs * dx - sn * dy
            ry = cy + sn * dx + cs * dy
            pts.append((int((rx - xmin) / res), int((ry - ymin) / res)))
        cv2.fillConvexPoly(occ, np.array(pts, dtype=np.int32), 255)
    return occ, W, H, res, xmin, ymin


def astar(occ, sx, sy, gx, gy, res, xmin, ymin):
    H, W = occ.shape
    su = int((sx - xmin) / res)
    sv = int((sy - ymin) / res)
    gu = int((gx - xmin) / res)
    gv = int((gy - ymin) / res)
    if not (0 <= su < W and 0 <= sv < H and 0 <= gu < W and 0 <= gv < H):
        return None
    if occ[sv, su] or occ[gv, gu]:
        return None

    D = [(1, 0, 1.0), (0, 1, 1.0), (-1, 0, 1.0), (0, -1, 1.0),
         (1, 1, 1.414), (-1, 1, 1.414), (1, -1, 1.414), (-1, -1, 1.414)]

    def h(u, v):
        return math.hypot(gu - u, gv - v)

    pq = [(h(su, sv), 0, su, sv)]
    gs = {(su, sv): 0.0}
    seen = set()
    while pq:
        _, g, u, v = heapq.heappop(pq)
        if (u, v) in seen:
            continue
        if u == gu and v == gv:
            return g * res
        seen.add((u, v))
        for du, dv, cost in D:
            nu, nv = u + du, v + dv
            if not (0 <= nu < W and 0 <= nv < H):
                continue
            if occ[nv, nu]:
                continue
            if abs(du) == 1 and abs(dv) == 1:
                if occ[v, nu] or occ[nv, u]:
                    continue
            ng = g + cost
            if ng < gs.get((nu, nv), float("inf")):
                gs[(nu, nv)] = ng
                heapq.heappush(pq, (ng + h(nu, nv), ng, nu, nv))
    return None


def main():
    parser = argparse.ArgumentParser(description="Append offline A* reference paths to run metrics.")
    parser.add_argument("world")
    parser.add_argument("metrics", nargs="+")
    parser.add_argument("--bounds", nargs=4, metavar=("X_MIN", "X_MAX", "Y_MIN", "Y_MAX"),
                        type=float)
    args = parser.parse_args()

    walls = parse_walls(args.world)
    occ, W, H, res, xmin, ymin = build_grid(walls, *(args.bounds or world_bounds(walls)))

    for csv_path in args.metrics:
        with open(csv_path, "r") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fieldnames = reader.fieldnames

        # Add new columns if not present
        new_fieldnames = list(fieldnames)
        if "optimal_m" not in new_fieldnames:
            new_fieldnames.append("optimal_m")
        if "r_optimal" not in new_fieldnames:
            new_fieldnames.append("r_optimal")

        for row in rows:
            try:
                sx = float(row["start_x"])
                sy = float(row["start_y"])
                gx = float(row["goal_x"])
                gy = float(row["goal_y"])
            except (ValueError, KeyError):
                row["optimal_m"] = ""
                row["r_optimal"] = ""
                continue

            opt = astar(occ, sx, sy, gx, gy, res, xmin, ymin)
            if opt is not None:
                row["optimal_m"] = f"{opt:.1f}"
                try:
                    actual = float(row["path_m"])
                    row["r_optimal"] = f"{actual / opt:.2f}"
                except (ValueError, KeyError, ZeroDivisionError):
                    row["r_optimal"] = ""
            else:
                row["optimal_m"] = ""
                row["r_optimal"] = ""

        with open(csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=new_fieldnames)
            writer.writeheader()
            writer.writerows(rows)

        print(f"Updated: {csv_path} ({len(rows)} rows)")


if __name__ == "__main__":
    main()
