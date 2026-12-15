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
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b - a
    L = float(np.linalg.norm(d))
    if L < 1e-12:
        return True
    u = d / L
    spans = []
    for poly in lines:
        P = np.asarray(poly, float)
        for p, q in zip(P[:-1], P[1:]):
            # segment [p, q] lies on line (a, u)
            tp, tq = float(np.dot(p - a, u)), float(np.dot(q - a, u))
            if (np.linalg.norm(p - (a + tp * u)) < 1e-6 and np.linalg.norm(q - (a + tq * u)) < 1e-6):
                lo, hi = max(0.0, min(tp, tq)), min(L, max(tp, tq))
                if hi - lo > 1e-9:
                    spans.append((lo, hi))
    spans.sort()
    cov = 0.0
    for lo, hi in spans:
        if lo > cov + 1e-6:
            return False
        cov = max(cov, hi)
    return cov >= L - 1e-6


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


@pytest.mark.parametrize("kind,overhang", [
    ("gable", 0.4), ("gable", 0.0),
    ("flat", 0.0), ("hip", 0.0), ("pyramid", 0.0),
    ("shed", 0.4), ("shed", 0.0),
    ("mansard", 0.0), ("gambrel", 0.4), ("butterfly", 0.4), ("sawtooth", 0.4),
])
def test_shape_touching_eave_on_flush_roof_wall_stays_its_own_face(kind, overhang):
    """Drawing a rectangle whose top edge meets a flush roof seam must not merge back into the wall."""
    prj = Project()
    b = prj.add_building(box(0, 0, 5, 5), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec(kind, overhang=overhang))
    pts = _rect(FRONT, (2.5, 0.0, 5.25), w=1.5, h=1.5)  # top edge right on eave z=6.0
    prj.draw_on_face(b.id, (2.5, 0.0, 5.25), FRONT, pts)
    s = prj.view_solid(b.id)
    inside = s.face_at((2.5, 0.0, 5.25), FRONT, tol=0.01)
    beside = s.face_at((0.5, 0.0, 5.25), FRONT, tol=0.01)
    assert inside is not None and beside is not None and inside != beside
    lines = solid_edge_lines(s)
    for k in range(4):
        assert _has_line(lines, pts[k], pts[(k + 1) % 4])
    # And Push/Pull pulls only the drawn rectangle out
    prj.push_pull_face(b.id, (2.5, 0.0, 5.25), FRONT, 0.8)
    s2 = prj.view_solid(b.id)
    assert s2.face_at((2.5, -0.8, 5.25), FRONT, tol=0.01) is not None
    assert s2.face_at((0.5, 0.0, 5.25), FRONT, tol=0.01) is not None


@pytest.mark.parametrize("design_key", [
    "roof_gable", "roof_hip", "roof_shed", "roof_pyramid", "roof_parapet", "roof_mansard",
])
def test_design_roof_model_allows_drawing_on_side_walls_including_at_eave(design_key):
    """Designs roof models default to flush eaves (overhang=0): both mid-wall and eave-touching shapes stay distinct."""
    from postterra_sketchmapper import designs

    prj = Project()
    b = prj.add_building(box(0, 0, 6, 6), 6.0, base_z=0.0)
    designs.apply_roof(prj, design_key, b.id)

    mid_pts = _rect(SIDE, (6.0, 2.0, 2.0), w=1.2, h=1.5)
    prj.draw_on_face(b.id, (6.0, 2.0, 2.0), SIDE, mid_pts)
    top_pts = _rect(SIDE, (6.0, 4.5, 5.25), w=1.2, h=1.5)  # top edge on eave z=6.0
    prj.draw_on_face(b.id, (6.0, 4.5, 5.25), SIDE, top_pts)

    s = prj.view_solid(b.id)
    f_mid = s.face_at((6.0, 2.0, 2.0), SIDE, tol=0.01)
    f_top = s.face_at((6.0, 4.5, 5.25), SIDE, tol=0.01)
    f_wall = s.face_at((6.0, 0.5, 2.0), SIDE, tol=0.01)
    assert len({f_mid, f_top, f_wall}) == 3 and None not in (f_mid, f_top, f_wall)


@pytest.mark.parametrize("kind,overhang", [
    ("gable", 0.4), ("flat", 0.0), ("hip", 0.0), ("shed", 0.4), ("butterfly", 0.4),
])
def test_vertical_line_splitting_wall_under_flush_roof_is_preserved(kind, overhang):
    """A vertical Line from floor to eave splits the wall into two distinct faces even under a flush roof."""
    prj = Project()
    b = prj.add_building(box(0, 0, 5, 5), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec(kind, overhang=overhang))
    prj.split_face(b.id, (2.5, 0.0, 3.0), FRONT, (2.5, 0.0, 0.0), (2.5, 0.0, 6.0))
    s = prj.view_solid(b.id)
    left = s.face_at((1.0, 0.0, 3.0), FRONT, tol=0.01)
    right = s.face_at((4.0, 0.0, 3.0), FRONT, tol=0.01)
    assert left is not None and right is not None and left != right
    assert _has_line(solid_edge_lines(s), np.array([2.5, 0.0, 0.0]), np.array([2.5, 0.0, 6.0]))


def test_matching_vertical_splits_on_wall_and_gable_stay_split():
    """Splitting both the wall and the gable above it at x=2.5 must not transitively merge left and right halves."""
    prj = Project()
    b = prj.add_building(box(0, 0, 5, 5), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec("gable", overhang=0.0))
    prj.split_face(b.id, (2.5, 0.0, 3.0), FRONT, (2.5, 0.0, 0.0), (2.5, 0.0, 6.0))
    ridge_z = float(prj.building(b.id).roof.solid.vertices[:, 2].max())
    prj.split_face(b.id, (2.5, 0.0, 6.5), FRONT, (2.5, 0.0, 6.0), (2.5, 0.0, ridge_z))
    s = prj.view_solid(b.id)
    left = s.face_at((1.0, 0.0, 3.0), FRONT, tol=0.01)
    right = s.face_at((4.0, 0.0, 3.0), FRONT, tol=0.01)
    assert left is not None and right is not None and left != right


def test_shape_on_gable_triangle_touching_eave_stays_distinct():
    """A shape drawn on the gable roof triangle with its bottom edge on the eave must stay its own face."""
    prj = Project()
    b = prj.add_building(box(0, 0, 6, 6), 6.0, base_z=0.0)
    prj.set_roof(b.id, RoofSpec("gable", overhang=0.0))
    pts = _rect(FRONT, (3.0, 0.0, 6.4), w=1.0, h=0.8)  # bottom edge right on eave z=6.0
    prj.draw_on_face(b.id, (3.0, 0.0, 6.4), FRONT, pts)
    s = prj.view_solid(b.id)
    inside = s.face_at((3.0, 0.0, 6.4), FRONT, tol=0.01)
    wall = s.face_at((3.0, 0.0, 3.0), FRONT, tol=0.01)
    assert inside is not None and wall is not None and inside != wall


def test_wall_rect_near_eave_overshooting_edge_or_window_does_not_fail_eave_check():
    """A rectangle entirely at or below the eave (z <= eave) must route to walls even if one corner is off-edge
    or inside a window recess (previously raised a false 'not across the eaves' error due to 5 cm roof tolerance)."""
    prj = Project()
    b = prj.add_building(box(0, 0, 5, 5), 6.0, base_z=0.0)
    wpts = _rect(FRONT, (1.5, 0.0, 3.0), w=1.0, h=2.0)
    prj.cut_shape(b.id, (1.5, 0.0, 3.0), FRONT, wpts, -0.2)
    prj.set_roof(b.id, RoofSpec("gable"))

    # Corner slightly past left wall edge (x=-0.2), top 3 cm below eave
    pts_edge = [np.array([-0.2, 0.0, 1.0]), np.array([0.8, 0.0, 1.0]),
                np.array([0.8, 0.0, 5.97]), np.array([-0.2, 0.0, 5.97])]
    prj.draw_on_face(b.id, (0.4, 0.0, 3.0), FRONT, pts_edge)
    s = prj.view_solid(b.id)
    assert s.face_at((0.4, 0.0, 3.0), FRONT, tol=0.01) != s.face_at((4.5, 0.0, 3.0), FRONT, tol=0.01)

    # Corner inside the window recess, top 3 cm below eave
    pts_win = [np.array([1.5, 0.0, 3.0]), np.array([3.5, 0.0, 3.0]),
               np.array([3.5, 0.0, 5.97]), np.array([1.5, 0.0, 5.97])]
    prj.draw_on_face(b.id, (3.0, 0.0, 4.5), FRONT, pts_win)
    s2 = prj.view_solid(b.id)
    assert s2.face_at((3.0, 0.0, 4.5), FRONT, tol=0.01) != s2.face_at((4.5, 0.0, 4.5), FRONT, tol=0.01)


def test_stepped_building_with_hip_roof_draws_and_extrudes_on_side_wall():
    """Exact bug-report workflow: stepped building with overhang, upper tier and side protrusion, then Hip roof
    applied, then draw a rectangle on the side wall and Push/Pull it out."""
    prj = Project()
    b = prj.add_building(box(0, 0, 6, 6), 6.0, base_z=0.0)
    prj.line_round(b.id, 5.5)
    prj.push_pull_band(b.id, 5.5, 0.6, above=True)
    top_rect = [np.array([1.0, 1.0, 6.0]), np.array([5.0, 1.0, 6.0]),
                np.array([5.0, 5.0, 6.0]), np.array([1.0, 5.0, 6.0])]
    prj.draw_on_face(b.id, (3.0, 3.0, 6.0), (0, 0, 1), top_rect)
    prj.push_pull_face(b.id, (3.0, 3.0, 6.0), (0, 0, 1), 0.8)
    protrusion = [np.array([6.0, 1.0, 0.0]), np.array([6.0, 2.5, 0.0]),
                  np.array([6.0, 2.5, 2.0]), np.array([6.0, 1.0, 2.0])]
    prj.draw_on_face(b.id, (6.0, 1.75, 1.0), SIDE, protrusion)
    prj.push_pull_face(b.id, (6.0, 1.75, 1.0), SIDE, 0.8)
    prj.set_roof(b.id, RoofSpec("hip"))

    pts = [np.array([6.0, 3.2, 1.0]), np.array([6.0, 5.0, 1.0]),
           np.array([6.0, 5.0, 4.5]), np.array([6.0, 3.2, 4.5])]
    before = len(prj.view_solid(b.id).faces)
    prj.draw_on_face(b.id, (6.0, 4.0, 2.5), SIDE, pts)
    s = prj.view_solid(b.id)
    assert len(s.faces) == before + 1
    assert s.face_at((6.0, 4.0, 2.5), SIDE, tol=0.01) != s.face_at((6.0, 0.5, 2.5), SIDE, tol=0.01)
    lines = solid_edge_lines(s)
    for k in range(4):
        assert _has_line(lines, pts[k], pts[(k + 1) % 4])
    prj.push_pull_face(b.id, (6.0, 4.0, 2.5), SIDE, 0.6)
    s2 = prj.view_solid(b.id)
    assert s2.face_at((6.6, 4.0, 2.5), SIDE, tol=0.01) is not None
