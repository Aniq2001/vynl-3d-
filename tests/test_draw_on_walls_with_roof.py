"""Owner, 14 Dec: "After applying roof model, cannot draw shape on the sides anymore". A shape drawn on a wall of a
building with a roof piece was made in its walls, but the walls-and-roof solid the 3D view draws lines from and the
face tools pick on (roofs.whole) joined it back into the wall: no lines, nothing to Push/Pull. Drawing on a wall works
the same with or without a roof, free or locked."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.ui.facetools import solid_edge_lines

FRONT = np.array([0.0, -1.0, 0.0])
SIDE = np.array([1.0, 0.0, 0.0])


def _house(kind, locked):
    prj = Project()
    b = prj.add_building(box(0, 0, 5, 5), 6.0, base_z=0.0)
    if kind is not None:
        prj.set_roof(b.id, RoofSpec(kind))
        if locked:
            prj.set_roof_locked(b.id, True)
    return prj, b.id


def _rect(normal, centre, w=1.0, h=1.5):
    n = np.asarray(normal, float)
    u = np.cross((0.0, 0.0, 1.0), n)
    v = np.array([0.0, 0.0, 1.0])
    c = np.asarray(centre, float)
    return [c + a * w / 2 * u + b * h / 2 * v for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))]


def _has_line(lines, a, b):
    for poly in lines:
        P = np.asarray(poly)
        for p, q in zip(P[:-1], P[1:]):
            for x, y in ((a, b), (b, a)):
                d = q - p
                t = np.clip(np.dot(x - p, d) / max(np.dot(d, d), 1e-12), 0, 1)
                if np.linalg.norm(p + t * d - x) < 1e-6:
                    t2 = np.clip(np.dot(y - p, d) / max(np.dot(d, d), 1e-12), 0, 1)
                    if np.linalg.norm(p + t2 * d - y) < 1e-6:
                        return True
    return False


@pytest.mark.parametrize("kind", [None, "flat", "gable", "hip"])
@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("normal,centre", [(FRONT, (2.5, 0.0, 2.0)), (SIDE, (5.0, 2.5, 2.0))])
def test_a_shape_drawn_on_a_wall_is_its_own_face_in_the_view(kind, locked, normal, centre):
    if kind is None and locked:
        pytest.skip("no roof to lock")
    prj, bid = _house(kind, locked)
    before = len(prj.view_solid(bid).faces)
    pts = _rect(normal, centre)
    prj.draw_on_face(bid, centre, normal, pts)
    s = prj.view_solid(bid)
    assert len(s.faces) == before + 1
    inside = s.face_at(centre, normal, tol=0.01)
    beside = s.face_at(np.asarray(centre) + (0, 0, 2.5), normal, tol=0.01)  # the wall above the shape
    assert inside is not None and beside is not None and inside != beside
    lines = solid_edge_lines(s)
    for k in range(4):  # the shape's four sides are drawn
        assert _has_line(lines, pts[k], pts[(k + 1) % 4])


@pytest.mark.parametrize("locked", [False, True])
def test_the_shape_on_a_wall_pushes_in_with_a_roof(locked):
    prj, bid = _house("hip", locked)
    pts = _rect(FRONT, (2.5, 0.0, 2.0))
    prj.draw_on_face(bid, (2.5, 0.0, 2.0), FRONT, pts)
    prj.push_pull_face(bid, (2.5, 0.0, 2.0), FRONT, 1.0)
    s = prj.view_solid(bid)
    assert s.face_at((2.5, -1.0, 2.0), FRONT, tol=0.01) is not None  # the shape came out 1 m
    assert s.face_at((2.5, 0.0, 4.5), FRONT, tol=0.01) is not None  # the wall stayed
