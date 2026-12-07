"""Cut zones: what a Cut leaves on a building's solid, so the faces it made look like the face it was cut from (a
round hole's lower half is wall, not roof) and the eave stays where it was."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import wallcut as wc
from postterra_sketchmapper.outlines import Building
from postterra_sketchmapper.project import _with_solid
from postterra_sketchmapper.solid import CutZone, Solid

SOUTH = np.array([0.0, -1.0, 0.0])


def block():
    return Solid.from_prism(box(0, 0, 10, 8), 0.0, 6.0)


def ring(centre, r):
    """A circle on the south wall (y = 0), counter-clockwise seen from outside (u = +x, v = +z)."""
    c = wc.circle_outline(centre, r)
    return np.column_stack([c[:, 0], np.zeros(len(c)), c[:, 1]])


def recess(s, depth, centre=(5.0, 3.0), r=1.0):
    """A circle drawn on the south wall and pushed by hand (negative: in)."""
    f = s.face_at((centre[0], 0, centre[1]), SOUTH)
    s2 = s.draw_on_face(f, ring(centre, r))
    g = s2.face_at((centre[0], 0, centre[1]), SOUTH, tol=0.01)
    return s2.push_pull(g, depth)


def zone(depth=-0.3, centre=(5.0, 3.0), r=1.0, kind="wall"):
    return CutZone(ring(centre, r), SOUTH.copy(), depth, False, kind)


def test_round_hole_sides_are_wall_and_the_eave_stays():
    s = recess(block(), -0.3)
    up = [f for f in range(len(s.faces)) if s.normal(f)[2] > 0.3 and 0.001 < s.centroid(f)[1] < 0.31]
    assert up and all(s.roof_faces()[up])  # the rule without zones: the lower half of the hole is roof
    z = s.with_zones((zone(),))
    assert not any(z.roof_faces()[up])
    assert z.heights()[1] == pytest.approx(6.0)
    assert z.roof_faces()[z.face_at((5, 4, 6), (0, 0, 1))]  # the real roof is still roof


def test_a_pulled_out_bump_keeps_the_eave():
    s = recess(block(), 0.4)
    assert s.heights()[1] < 5.0  # without a zone the bump's top would be taken for the eave
    z = s.with_zones((zone(0.4),))
    assert z.heights() == pytest.approx((0.0, 6.0, 6.0))


def test_a_cut_in_a_roof_stays_roof():
    s = block()
    f = s.face_at((5, 4, 6), (0, 0, 1))
    sq = np.array([[4, 3, 6], [6, 3, 6], [6, 5, 6], [4, 5, 6]], float)
    s2 = s.draw_on_face(f, sq)
    s2 = s2.push_pull(s2.face_at((5, 4, 6), (0, 0, 1), tol=0.01), -0.5)
    walls = [g for g in range(len(s2.faces)) if abs(s2.normal(g)[2]) < 0.1 and 5.5 < s2.centroid(g)[2] < 6.0]
    z = s2.with_zones((CutZone(sq, np.array([0, 0, 1.0]), -0.5, False, "roof"),))
    assert walls and all(z.roof_faces()[walls])


def test_zones_are_saved_and_old_files_have_none():
    s = block().with_zones((zone(),))
    back = Solid.from_dict(s.to_dict())
    assert len(back.zones) == 1 and np.allclose(back.zones[0].outline, s.zones[0].outline)
    assert back.zones[0].kind == "wall" and back.zones[0].depth == pytest.approx(-0.3) and not back.zones[0].through
    assert Solid.from_dict({"v": s.to_dict()["v"], "f": s.faces}).zones is None
    assert block().zones is None and block().copy().zones is None
    assert s.copy().zones == s.zones


def test_zones_follow_move_turn_mirror_and_height():
    s = recess(block(), -0.3).with_zones((zone(),))
    a = np.eye(4)
    a[:3, 3] = (5, 1, 0)
    moved = s.transformed(a)
    assert np.allclose(moved.zones[0].outline, s.zones[0].outline + [5, 1, 0])
    up = [f for f in range(len(moved.faces)) if moved.normal(f)[2] > 0.3 and 1.001 < moved.centroid(f)[1] < 1.31]
    assert up and not any(moved.roof_faces()[up])  # the moved hole is still wall
    mirrored = s.transformed(np.diag([-1.0, 1.0, 1.0, 1.0]))
    mz = mirrored.zones[0]
    assert np.allclose(mz.normal, SOUTH) and Polygon(mz.outline[:, [0, 2]]).exterior.is_ccw
    assert sorted(np.round(-mz.outline[:, 0], 6)) == sorted(np.round(s.zones[0].outline[:, 0], 6))
    up = [f for f in range(len(mirrored.faces)) if mirrored.normal(f)[2] > 0.3
          and 0.001 < mirrored.centroid(f)[1] < 0.31]
    assert up and not any(mirrored.roof_faces()[up])
    tall = s.scaled_z(0.0, 1.5)
    assert tall.zones[0].outline[:, 2].max() == pytest.approx(s.zones[0].outline[:, 2].max() * 1.5)
    assert tall.zones[0].depth == pytest.approx(-0.3)


def test_with_solid_carries_zones_into_a_later_edit_but_not_over_an_explicit_set():
    b = _with_solid(Building(box(0, 0, 10, 8), 0.0, 6.0, id=1), recess(block(), -0.3).with_zones((zone(),)))
    assert len(b.solid.zones) == 1
    assert len(_with_solid(b, block()).solid.zones) == 1  # a later edit: the zones go on
    assert _with_solid(b, block().with_zones(())).solid.zones == ()  # set on purpose: kept as given
