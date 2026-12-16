"""Dimensions go with the corners they measure when a building changes shape (dims_follow.py)."""
import numpy as np
import shapely

from postterra_sketchmapper import dimensions as dims
from postterra_sketchmapper.project import Project


def _house(height=6.0):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(shapely.box(0, 0, 10, 8), height)
    prj._rebuild()
    return prj, getattr(b, "id", b)


def _add(prj, a, b, offset=(0, -1, 0)):
    i = prj.add_dimension(a, b, offset, dims.owner_of(prj, a, b))
    assert prj.dimensions[i]["owner"], "on the building"
    return i


def _ends(prj, i):
    d = prj.dimensions[i]
    return np.round(d["a"], 6).tolist(), np.round(d["b"], 6).tolist()


def test_the_height_changes_up_and_down_and_back_with_undo():
    prj, bid = _house()
    i = _add(prj, (0, 0, 0), (0, 0, 6))
    for h in (12.0, 3.0, 4.5):  # 12: the old top is the new edge's middle
        prj.set_building_height(bid, h)
        assert abs(dims.length(prj.dimensions[i]) - h) < 1e-9
    prj.undo()
    assert abs(dims.length(prj.dimensions[i]) - 3.0) < 1e-9
    prj.set_building_height(bid, 9.0)
    assert abs(dims.length(prj.dimensions[i]) - 9.0) < 1e-9


def test_a_wall_made_longer_takes_its_dimension_and_leaves_the_others():
    prj, bid = _house()
    i, j = _add(prj, (0, 0, 0), (10, 0, 0)), _add(prj, (0, 0, 0), (0, 8, 0), (-1, 0, 0))
    b = prj.building(bid)
    c = np.asarray(b.polygon.exterior.coords)[:-1]
    side = next(k for k in range(4) if np.allclose(c[k], (0, 0)) and np.allclose(c[(k + 1) % 4], (10, 0)))
    prj.set_wall_length(bid, side, 14.0)
    assert abs(dims.length(prj.dimensions[i]) - 14.0) < 1e-9
    assert _ends(prj, j) == ([0, 0, 0], [0, 8, 0])
    assert prj.dimensions[i]["offset"] == [0, -1, 0]


def test_an_end_that_is_not_on_a_corner_stays():
    prj, bid = _house()
    i = _add(prj, (3, 0, 0), (3, 0, 1.2))
    prj.set_building_height(bid, 9.0)
    assert _ends(prj, i) == ([3, 0, 0], [3, 0, 1.2])


def test_moving_the_whole_building_moves_it_once():
    prj, bid = _house()
    i = _add(prj, (0, 0, 0), (0, 0, 6))
    base = prj.item_pose([bid], [])
    prj.checkpoint()
    for step in (1.0, 2.0, 5.0):  # a drag
        prj.move_items([bid], [], step, 0.0, checkpoint=False, base=base)
    assert _ends(prj, i) == ([5, 0, 0], [5, 0, 6])
    prj.set_building_height(bid, 7.0)
    assert _ends(prj, i) == ([5, 0, 0], [5, 0, 7])

