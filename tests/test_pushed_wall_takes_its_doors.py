"""Push/Pull on a wall takes the doors, windows and other things on it along (wall_things.py): in the project, with the
mouse, while it is drawn, and back again with one Undo."""
from __future__ import annotations

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import box

from postterra_sketchmapper import designs as ds, roofs
from postterra_sketchmapper.project import Project, _solid_of
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.solid import FaceError
from test_door_holes import hole_of, holes, put

S, E = (0.0, -1.0, 0.0), (1.0, 0.0, 0.0)
AT = (6.0, 0.0, 2.9)  # on the south wall, clear of its doors


def house(roof=None, h=3.2, **spec):
    p = Project()
    p.new_scene()
    b = p.add_building(box(0, 0, 12, 8), h, base_z=0.0)
    if roof is not None:
        p.set_roof(b.id, RoofSpec(roof, **spec))
    return p


def at(prj, gid):
    return tuple(np.round(prj.group(gid).matrix[:3, 3], 6) + 0.0)


def moved(prj, gid, was, dx=0.0, dy=0.0, dz=0.0):
    return np.allclose(at(prj, gid), np.add(was, (dx, dy, dz)), rtol=0, atol=1e-6)


def push(prj, d, point=AT, n=S, **kw):
    return prj.push_pull_face(prj.buildings[0].id, point, n, d, **kw)


@pytest.mark.parametrize("d", [1.5, -1.0])
def test_the_doors_of_a_pushed_wall_go_with_it(d):
    prj = house()
    door, window = put(prj, "door_panel", 2.0), put(prj, "window_casement", 9.0)
    side = ds.place_in_wall(prj, "window_casement", prj.buildings[0].id, (12.0, 4.0, 1.6), E)[1].id
    was = {g: at(prj, g) for g in (door, window, side)}
    b, steps = prj.buildings[0], len(prj._undo)
    push(prj, d)
    s = prj.buildings[0].solid
    assert moved(prj, door, was[door], 0, -d) and moved(prj, window, was[window], 0, -d)
    assert moved(prj, side, was[side]), "the window in the next wall stays"
    assert holes(prj) == sorted([hole_of(prj, door), hole_of(prj, window)]), "each in a hole as deep as before"
    assert np.allclose(s.normals(), b.solid.normals()), "the faces keep their numbers"
    assert s.volume() == pytest.approx(b.solid.volume() + 12 * 3.2 * d)
    assert len(prj._undo) == steps + 1
    prj.undo()
    assert at(prj, door) == was[door] and np.array_equal(prj.buildings[0].solid.vertices, b.solid.vertices)
    prj.redo()
    assert moved(prj, door, was[door], 0, -d) and np.array_equal(prj.buildings[0].solid.vertices, s.vertices)
