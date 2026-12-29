"""Dimensions on a house stay on their corners at every step while Move drags one of its corners or edges, with doors and
windows in the walls that go along (edge_things.Stretch tells dims_follow.py where every corner went); and no other edit
takes one opening's corners for another's."""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import dimensions as dims, round_dims
from postterra_sketchmapper.project import _solid_of
from test_pushed_wall_takes_its_doors import (  # noqa: F401
    DOOR, E, S, W, WINDOW, at, build, house, put, shared, whole, win)

H = 4.0
EDGES = {"corner": ((0, 0, 0), (0, 0, H)), "top": ((0, 0, H), (12, 0, H)), "foot": ((0, 0, 0), (12, 0, 0)),
         "point": ((0, 0, H), (0, 0, H))}
AT = [((0, 0, 0), (12, 0, 0), (0, -1.5, 0)), ((0, 0, H), (0, 8, H), (-1, 0, 0)), ((12, 0, 0), (12, 8, 0), (1, 0, 0)),
      ((0, 0, 0), (0, 0, H), (-1, 0, 0))]
STEPS = {"a wobble": [(-.3, -.5, 0), (0, -1, 0), (.2, -1.2, 0), (0, -1.5, 0)], "and back": [(-.2, -.1, 0), (0, -.3, 0),
                                                                                          (0, 0, 0), (0, .4, 0)],
         "all ways": [(1.2, -.7, 0), (-1.4, -1.0, 0), (0, -1.5, 0), (-.6, .9, 0)]}


def furnished(roof=None, how="", lock=None):
    prj = house(roof, h=H, locked=how != "free roof")
    doors = {"door": put(prj, DOOR, (4, 0, 1.6)), "window": put(prj, WINDOW, (8, 0, 1.6)),
             "west": put(prj, WINDOW, (0, 5, 1.6), W), "east": put(prj, WINDOW, (12, 4, 1.6), E)}
    if lock:
        prj.group(doors[lock]).locked = True
    b = prj.buildings[0].id
    if how == "one piece":
        prj.explode_buildings([b])
    for p, q, off in AT:
        prj.add_dimension(p, q, off, dims.owner_of(prj, p, q))
    assert all(d["owner"] == ["b", b] for d in prj.dimensions)
    prj._rebuild()
    return prj, doors


def ends(prj) -> np.ndarray:
    return np.array([[d["a"], d["b"]] for d in prj.dimensions], float)


def moved(P, line, d) -> np.ndarray:
    """The points *P* where those on the ends of *line* go by *d*."""
    on = np.any([np.linalg.norm(P - p, axis=-1) < 1e-9 for p in line], axis=0)
    return P + on[..., None] * np.asarray(d, float)


@pytest.mark.parametrize("steps", STEPS)
@pytest.mark.parametrize("line", EDGES)
@pytest.mark.parametrize("roof, how, lock", [(None, "", None), (None, "", "door"), ("gable", "", "west"),
                                             ("hip", "free roof", None), ("gable", "one piece", None)])
def test_they_stay_on_their_corners_at_every_step(roof, how, lock, line, steps):
    prj, _doors = furnished(roof, how, lock)
    b, was = prj.buildings[0].id, ends(prj)
    base = prj.building_pose([b])
    gone = 0
    for d in np.array(STEPS[steps]) * (.3 if how == "one piece" else 1):  # (the eaves are in the way there)
        try:
            prj.move_edge(b, *EDGES[line], d, base=base, checkpoint=False)
        except ValueError:  # (this shape can't go there: it stays as the step before made it)
            gone += 1
            continue
        assert np.allclose(ends(prj), moved(was, EDGES[line], d), atol=1e-6), d
    assert gone < len(STEPS[steps])


def test_a_corner_that_lands_on_another_edge():
    """The eaves of a house in one piece get a corner in them there."""
    prj, _doors = furnished("gable", "one piece")
    b, was, d = prj.buildings[0].id, ends(prj), (0, -.4, 0)
    prj.move_edge(b, *EDGES["corner"], d)
    assert np.allclose(ends(prj), moved(was, EDGES["corner"], d))


def test_one_drag_after_another_and_undone():
    prj, _doors = furnished()
    b, was = prj.buildings[0].id, ends(prj)
    prj.move_edge(b, (0, 0, 0), (0, 0, H), (0, -1, 0))
    prj.move_edge(b, (0, -1, 0), (0, -1, H), (-2, 0, 0))
    prj.move_edge(b, (12, 0, H), (12, 0, H), (0, -.5, 0))  # (the south wall folds)
    want = moved(moved(was, EDGES["corner"], (-2, -1, 0)), [(12, 0, H)], (0, -.5, 0))
    assert np.allclose(ends(prj), want)
    for _ in range(3):
        prj.undo()
    assert np.array_equal(ends(prj), was)


def test_one_on_a_window_goes_with_it():
    prj, doors = furnished()
    b, m = prj.buildings[0].id, prj.group(doors["window"]).matrix.copy()
    P = _solid_of(prj.buildings[0]).vertices
    near = P[(np.abs(P[:, 1]) < 1e-9) & (np.abs(P[:, 0] - 8) < 1) & (P[:, 2] > .1) & (P[:, 2] < 1.6)]
    assert len(near) == 2
    prj.add_dimension(*near, (0, -.5, 0), ["b", b])
    prj._rebuild()
    base = prj.building_pose([b])
    for d in STEPS["a wobble"]:
        prj.move_edge(b, *EDGES["corner"], d, base=base, checkpoint=False)
        a = prj.group(doors["window"]).matrix @ np.linalg.inv(m)
        assert np.allclose(ends(prj)[-1], near @ a[:3, :3].T + a[:3, 3])


def test_an_angle_and_the_width_of_a_round_window():
    prj = house(h=H)
    b = prj.buildings[0].id
    window = put(prj, "window_round", (6, 0, 1.6))
    put(prj, WINDOW, (0, 5, 1.6), W)
    prj.dimensions.append(round_dims.make_angle((0, 0, 0), (12, 0, 0), (0, 8, 0), ["b", b]))
    s, m = _solid_of(prj.buildings[0]), prj.group(window).matrix[:3, 3]
    ring = next(s.vertices[r] for f in s.faces for r in f[1:] if np.ptp(s.vertices[r][:, 1]) < 1e-9)
    c = ring.mean(axis=0)
    r = float(np.linalg.norm(ring - c, axis=1).mean())
    prj.dimensions.append(round_dims.make_diameter({"centre": c, "radius": r, "normal": np.array(S, float),
                                                    "points": ring}, ring[0], ["b", b]))
    prj._rebuild()
    base = prj.building_pose([b])
    for d in STEPS["a wobble"]:
        prj.move_edge(b, *EDGES["corner"], d, base=base, checkpoint=False)
    angle, wide = prj.dimensions
    assert np.allclose(angle["c"], STEPS["a wobble"][-1])
    went = prj.group(window).matrix[:3, 3] - m
    assert np.linalg.norm(went) > .3
    mid = (np.asarray(wide["a"], float) + wide["b"]) / 2
    n = np.array((1.5, -12, 0)) / np.hypot(1.5, 12)
    assert abs(float((mid - (12, 0, 0)) @ n)) < 1e-3, "in the plane of the wall that turned"


@pytest.mark.parametrize("factor", [1.2, .8])
@pytest.mark.parametrize("other", [WINDOW, DOOR, None])
def test_a_window_made_bigger_does_not_send_its_dimension_to_another(other, factor):
    prj = house()
    window = put(prj, WINDOW, (3, 0, 1.6))
    if other:
        put(prj, other, (8, 0, 1.6))
    b, line = prj.buildings[0].id, [(2.4, 0, .9), (3.6, 0, .9)]
    assert dims.owner_of(prj, *line) == ["b", b]
    prj.add_dimension(*line, (0, -.5, 0), ["b", b])
    prj.add_dimension((0, 0, .9), line[0], (0, -.8, 0), ["b", b])
    was = ends(prj)
    prj.scale_items(*prj.group_items(window), factor)
    assert np.allclose(ends(prj), was)


def test_a_wall_pushed_after_a_corner_was_dragged():
    prj, _doors = furnished()
    b, was = prj.buildings[0].id, ends(prj)
    prj.move_edge(b, *EDGES["corner"], (-1, 0, 0))
    prj.push_pull_face(b, (6, 0, 3.5), S, .5)
    want = moved(moved(was, EDGES["corner"], (-1, 0, 0)), [(12, 0, 0)], (0, -.5, 0))
    assert np.allclose(ends(prj), want), "at the slanted end of the wall there is a new side, and the corner stays"
