"""Push/Pull with no limit (SketchUp-style): a face goes as far as it is dragged or typed. Where it would pass
through other faces, the part it sweeps is cut away (pushing in) or added (pulling out): a block pushed flush
merges into the roof, pushed further makes a recess, and through the far side a hole."""
import math

import numpy as np
import pytest
from shapely import affinity
from shapely.geometry import Polygon, box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid import FaceError, Solid

UP = (0, 0, 1)


def _roof_block():
    """A 9 x 5 x 6 m building with a 7 x 2 m block 1 m high on its roof (the owner's screenshot)."""
    s = Solid.from_prism(box(0, 0, 9, 5), 0, 6)
    s = s.draw_on_face(s.face_at((4.5, 2.5, 6), UP), [(1, 1, 6), (8, 1, 6), (8, 3, 6), (1, 3, 6)])
    s = s.push_pull(s.face_at((4, 2, 6), UP), 1.0)
    return s, s.face_at((4, 2, 7), UP)


def _ell():
    return Solid.from_prism(Polygon([(0, 0), (10, 0), (10, 4), (4, 4), (4, 10), (0, 10)]), 0, 3)


def _ok(s, volume):
    assert s.is_closed()
    assert s.volume() == pytest.approx(volume, abs=1e-6)


def test_roof_block_pushed_flush_merges_into_the_roof():
    s, f = _roof_block()
    out = s.push_pull(f, -1.0)
    _ok(out, 270.0)
    assert len(out.faces) == 6  # one flat roof again: no block left, no seam


@pytest.mark.parametrize("d, volume", [(-1.5, 263.0), (-4.0, 228.0)])
def test_roof_block_pushed_past_the_roof_makes_a_recess(d, volume):
    s, f = _roof_block()
    _ok(s.push_pull(f, d), volume)


@pytest.mark.parametrize("d", [-7.0, -9.0, -50.0])
def test_roof_block_pushed_through_the_floor_makes_a_hole_and_stops_there(d):
    s, f = _roof_block()
    out = s.push_pull(f, d)
    _ok(out, 270.0 - 14.0 * 6.0)
    assert len(out.footprint().interiors) == 1  # a courtyard right through


@pytest.mark.parametrize("d, volume", [(8.0, 192.0 + 144.0), (100.0, 192.0 + 1800.0)])
def test_wall_pulled_past_the_other_wing_has_no_limit(d, volume):
    s = _ell()
    _ok(s.push_pull(s.face_at((7, 4, 1), (0, 1, 0)), d), volume)


@pytest.mark.parametrize("d, volume", [(-8.0, 96.0), (-12.0, 72.0)])
def test_wall_pushed_through_the_wing_cuts_it_away(d, volume):
    s = _ell()
    _ok(s.push_pull(s.face_at((10, 2, 1), (1, 0, 0)), d), volume)


def test_pushing_the_whole_building_away_says_so():
    s = Solid.from_prism(box(0, 0, 4, 4), 0, 3)
    with pytest.raises(FaceError, match="whole"):
        s.push_pull(s.face_at((2, 2, 3), UP), -5.0)


def test_project_push_through_is_one_undo_step():
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 9, 5), 6.0, base_z=0.0)
    prj.draw_on_face(1, (4.5, 2.5, 6), UP, [(1, 1, 6), (8, 1, 6), (8, 3, 6), (1, 3, 6)])
    prj.push_pull_face(1, (4, 2, 6), UP, 1.0)
    before = prj.building(1).solid.volume()
    b = prj.push_pull_face(1, (4, 2, 7), UP, -20.0)
    assert b.solid.is_closed() and b.solid.volume() == pytest.approx(186.0)
    prj.undo()
    assert prj.building(1).solid.volume() == pytest.approx(before)


# ---------------------------------------------------------------------------------------------- walls that are turned
def _turned(ground, angle, z=3.0):
    """(the walls on *ground* turned by *angle* round 0,0, a function that turns a point or a direction along)."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    return (Solid.from_prism(affinity.rotate(ground, angle, origin=(0, 0)), 0, z),
            lambda x, y, h=0.0: np.array([c * x - s * y, s * x + c * y, h]))


def _recess(s, at, x0, x1, y, n, depth):
    f = s.face_at(at((x0 + x1) / 2, y, 1.0) if n[1] else at(y, (x0 + x1) / 2, 1.0), at(*n))
    ends = [at(x, y, h) if n[1] else at(y, x, h) for x, h in ((x0, .5), (x1, .5), (x1, 2.0), (x0, 2.0))]
    s = s.draw_on_face(f, ends)
    return s.push_pull(s.face_at((ends[0] + ends[2]) / 2, at(*n)), -depth)


@pytest.mark.parametrize("angle", [0, 17, 45, 80])
def test_a_recess_in_a_turned_wall_needs_no_boolean(angle, monkeypatch):
    """Is anything in its way? Looked at along x and y, the wall's own other end was: the boolean it then took leaves
    slivers round it, a few km from 0,0."""
    s, at = _turned(box(0, 0, 14, 7), angle)
    monkeypatch.setattr(Solid, "_swept_push", lambda *_a, **_k: pytest.fail("cut with a boolean"))
    s = _recess(s, at, 1.0, 2.0, 0.0, (0, -1), 2.0)
    s = _recess(s, at, 4.0, 6.0, 0.0, (0, -1), 5.0)
    s = _recess(s, at, 5.0, 6.5, 0.0, (-1, 0), 0.9)
    assert len(s.faces) == 6 + 3 * 5
    _ok(s, 14 * 7 * 3 - 1.5 * (1 * 2 + 2 * 5 + 1.5 * .9))


@pytest.mark.parametrize("angle", [0, 17, 45, 80])
def test_recesses_that_meet_in_a_turned_wall_still_open_into_each_other(angle):
    s, at = _turned(box(0, 0, 14, 7), angle)
    s = _recess(s, at, 1.0, 3.0, 0.0, (0, -1), 2.0)
    s = _recess(s, at, 1.0, 3.0, 0.0, (-1, 0), 2.0)
    _ok(s, 14 * 7 * 3 - 1.5 * (2 * 2 + 2 * 2 - 1 * 1))
