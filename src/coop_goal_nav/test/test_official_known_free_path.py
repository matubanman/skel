#!/usr/bin/env python3
"""Small-map regression checks for baseline direct-goal handoff."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace


SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "official_then_go_supervisor.py"
spec = importlib.util.spec_from_file_location("official_then_go_supervisor", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def make_supervisor(cells):
    width = len(cells[0])
    msg = SimpleNamespace(
        info=SimpleNamespace(
            width=width, height=len(cells), resolution=1.0,
            origin=SimpleNamespace(position=SimpleNamespace(x=0.0, y=0.0))),
        data=[cell for row in cells for cell in row])
    sup = module.OfficialThenGoSupervisor.__new__(
        module.OfficialThenGoSupervisor)
    sup.robot = "tb06"
    sup.pose = (1.5, 1.5)
    sup.missions = {"tb06": (8.5, 8.5)}
    sup.map_msg = msg
    return sup


def test_known_free_handoff():
    grid = [[0] * 10 for _ in range(10)]
    for row in grid:
        row[5] = 100
    sup = make_supervisor(grid)
    assert not sup._mission_known_free_path(), "wall must block direct handoff"
    grid[5][5] = -1
    sup = make_supervisor(grid)
    assert not sup._mission_known_free_path(), "unknown gap is not a known path"
    grid[5][5] = 0
    sup = make_supervisor(grid)
    assert sup._mission_known_free_path(), "observed gap connects the mission"
    grid[8][8] = -1
    sup = make_supervisor(grid)
    assert not sup._mission_known_free_path(), "unknown mission is not ready"


if __name__ == "__main__":
    test_known_free_handoff()
    print("known-free handoff checks passed")
