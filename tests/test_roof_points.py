"""Any type of roof can have its corners and lines moved by hand (the owner's video of 23 December: "all type roof can
be editable"). Before, a ridge could only be moved with a hidden tool, and about half the moves failed."""
import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import edge_moves
from postterra_sketchmapper import roof_points as rp
from postterra_sketchmapper import roofs
from postterra_sketchmapper.project import Project, SurfaceTexture
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.solid import FaceError, Solid

HOUSE = box(0, 0, 12, 8)
ELL = Polygon([(0, 0), (14, 0), (14, 7), (7, 7), (7, 13), (0, 13)])
UP, ALONG, ACROSS = (0.0, 0.0, 0.6), (0.5, 0.0, 0.0), (0.0, 0.5, 0.0)
KINDS = [*roofs.KINDS, "spire"]


def _roof(kind, plan=HOUSE, **spec):
    return roofs.build(RoofSpec(kind, **spec), plan, 10.0)


def _has(solid, p, tol=1e-6):
    return float(np.linalg.norm(solid.vertices - np.asarray(p, float), axis=1).min()) < tol


def _top(piece, n=1):
    """The *n* highest corners."""
    return sorted(rp.handles(piece)[0], key=lambda p: (-round(float(p[2]), 6), p[0], p[1]))[:n]


def _picture():
    img = np.zeros((8, 8, 3), np.uint8)
    img[:, 4:] = 200
    return SurfaceTexture(img, 2.0, 2.0, "photo")


# ---------------------------------------------------------------------------- every type
@pytest.mark.parametrize("plan", [HOUSE, ELL], ids=["house", "L"])
@pytest.mark.parametrize("kind", KINDS)
def test_every_corner_and_line_of_every_type_of_roof_goes_up(kind, plan):
    if kind == "spire" and plan is ELL:
        pytest.skip("a spire stands on a plain plan")
    piece = _roof(kind, plan)
    points, lines = rp.handles(piece)
    assert len(points) >= 4 and len(lines) >= 4
    for a, b in [(p, p) for p in points] + lines:
        up = np.array(UP) * (0.5 if kind == "multi_tier" else 1.0)  # (more, and it goes through the roof above it)
        out = rp.moved(piece, a, b, up)
        assert _has(out.solid, a + up) and _has(out.solid, b + up), (kind, a, b)
        assert out.solid.is_closed() and out.solid.volume() > piece.solid.volume()


@pytest.mark.parametrize("kind", KINDS)
def test_the_highest_corner_of_every_type_goes_sideways(kind):
    piece = _roof(kind)
    p, done = _top(piece)[0], 0
    for way in (ALONG, ACROSS, tuple(-v for v in ALONG), tuple(-v for v in ACROSS)):
        try:
            out = rp.moved(piece, p, p, way)
        except FaceError:
            continue
        done += 1
        assert _has(out.solid, p + way) and out.solid.is_closed()
    assert done >= 2, kind


def test_the_dots_are_the_roofs_real_corners():
    for kind, corners, lines in (("gable", 6, 7), ("hip", 6, 9), ("pyramid", 5, 8), ("shed", 4, 4), ("flat", 4, 4)):
        points, edges = rp.handles(_roof(kind))
        assert (len(points), len(edges)) == (corners, lines), kind
    points, _edges = rp.handles(_roof("flat", parapet=0.5))  # the parapet's inner corners go with the outer ones
    assert len(points) == 4


def test_the_slab_keeps_its_thickness():
    piece = _roof("hip")
    end = _top(piece)[0]
    out = rp.moved(piece, end, end, (0.0, 0.0, 1.0))
    for p in (piece, out):
        eaves = [v for v in rp.handles(p)[0] if v[2] < 10.5]
        assert len(eaves) == 4
        for v in eaves:  # past the walls the underside is right under each corner of the eaves
            col = p.solid.vertices[np.hypot(*(p.solid.vertices[:, :2] - v[:2]).T) < 1e-6]
            assert 0.15 < float(np.ptp(col[:, 2])) < 0.35


def test_a_ridge_moved_whole_stays_level_and_straight():
    piece = _roof("gable")
    a, b = _top(piece, 2)
    out = rp.moved(piece, a, b, (0.0, 1.0, 0.4))
    c, d = _top(out, 2)
    assert np.allclose(c, a + (0, 1.0, 0.4)) and np.allclose(d, b + (0, 1.0, 0.4))
    assert len(rp.net_of(out).faces) == 2


# ---------------------------------------------------------------------------- the ends: gable and hip
def test_a_gables_ridge_end_pulled_in_makes_a_hip_and_out_again_a_gable():
    piece = _roof("gable")
    end = max(_top(piece, 2), key=lambda p: p[0])
    hipped = rp.moved(piece, end, end, (-3.0, 0.0, 0.0))
    assert len(rp.net_of(hipped).faces) == 3 and hipped.solid.is_closed()
    walls = [f for f in range(len(hipped.solid.faces)) if hipped.solid.normal(f)[0] > 0.9]
    assert all(float(np.ptp(hipped.solid.vertices[hipped.solid.faces[f][0], 2])) < 0.6 for f in walls)  # no gable left
    back = rp.moved(hipped, end - (3.0, 0, 0), end - (3.0, 0, 0), (3.0, 0.0, 0.0))
    assert len(rp.net_of(back).faces) == 2 and back.solid.volume() == pytest.approx(piece.solid.volume(), abs=1e-6)


def test_a_hips_ridge_end_pulled_over_the_eaves_makes_a_gable():
    piece = _roof("hip")
    end = max(_top(piece, 2), key=lambda p: p[0])
    x = float(piece.solid.vertices[:, 0].max())
    out = rp.moved(piece, end, end, (x - end[0], 0.0, 0.0))
    assert len(rp.net_of(out).faces) == 3 and out.solid.is_closed()


# ---------------------------------------------------------------------------- where it can't go
def test_a_corner_does_not_go_under_the_walls_or_onto_another_corner():
    piece = _roof("hip")
    a, b = _top(piece, 2)
    with pytest.raises(FaceError, match="lower than the top of its walls"):
        rp.moved(piece, a, a, (0.0, 0.0, -5.0))
    with pytest.raises(FaceError, match="corner of the roof there already"):
        rp.moved(piece, a, a, b - a)


def test_a_ridge_end_goes_past_the_lines_of_the_roof():
    """Far across: past a hip, and the slopes round it are folded anew instead of refused."""
    piece = _roof("hip", box(0, 0, 35.7, 36.4))  # the video's: its ridge is 0.7 m long
    a, b = _top(piece, 2)
    assert np.linalg.norm(a - b) < 1.0
    for way in ((6.0, 0, 0), (0, 8.0, 0), (-7.0, 5.0, 0), (5.0, -9.0, 1.0)):
        out = rp.moved(piece, a, a, way)
        assert _has(out.solid, a + way) and _has(out.solid, b) and out.solid.is_closed()


def test_far_from_0_0_it_is_as_exact():
    at = np.array([412_345.0, 171_234.0, 0.0])
    near, far = _roof("hip"), _roof("hip", box(at[0], at[1], at[0] + 12, at[1] + 8))
    p, q = _top(near)[0], _top(far)[0]
    a, b = rp.moved(near, p, p, (1.0, 1.0, 0.5)), rp.moved(far, q, q, (1.0, 1.0, 0.5))
    assert b.solid.volume() == pytest.approx(a.solid.volume(), abs=1e-3)
    assert _has(b.solid, q + (1.0, 1.0, 0.5), 1e-5)


def test_a_solid_that_bends_a_face_never_breaks_down():
    """Solid.move_vertices raised IndexError for a face that crossed itself, seen square to its new way."""
    s = Solid.from_prism(ELL, 0.0, 3.0)
    for i in range(len(s.vertices)):
        for d in ((3.0, 3.0, 1.0), (-4.0, 2.0, 2.0), (0.0, -6.0, 1.5), (0.0, 0.0, 9.0)):
            try:
                assert s.move_vertices([i], d).volume() > 0
            except FaceError:
                pass


# ---------------------------------------------------------------------------- in the project
def _project(kind="hip", plan=HOUSE, **spec):
    prj = Project()
    b = prj.add_building(plan, 6.0)
    prj.set_roof(b.id, RoofSpec(kind, **spec))
    return prj, b.id


def _slopes(prj, bid):
    return {r[0]: r for r in prj._face_records(prj.building(bid)) if r[6] and r[2][2] > 0.05}


def test_the_project_moves_a_ridges_end_in_one_undo_step():
    prj, bid = _project()
    before, end = len(prj._undo), _top(prj.building(bid).roof)[0]
    was = prj.building(bid).roof
    prj.move_roof_line(bid, end, end, (1.0, 0.0, 0.5))
    b = prj.building(bid)
    assert len(prj._undo) == before + 1 and _has(b.roof.solid, end + (1.0, 0, 0.5))
    assert b.roof.spec.kind == "custom" and b.roof.spec.from_kind == "hip" and b.top_z == pytest.approx(b.roof.top())
    assert b.polygon.equals(HOUSE) and b.roof_z == pytest.approx(6.0)
    prj.undo()
    assert prj.building(bid).roof.spec.kind == "hip"
    assert np.allclose(prj.building(bid).roof.solid.vertices, was.solid.vertices)


def test_the_steps_of_a_drag_do_not_add_up():
    prj, bid = _project()
    end = _top(prj.building(bid).roof)[0]
    base = prj.building_pose([bid])
    for t in (0.2, 0.9, 0.4):
        prj.move_roof_line(bid, end, end, (0.0, 0.0, t), checkpoint=False, base=base)
    assert _has(prj.building(bid).roof.solid, end + (0, 0, 0.4)) and not _has(prj.building(bid).roof.solid, end)


def test_moved_again_after_it_was_moved_turned_and_saved(tmp_path):
    prj, bid = _project("gable")
    end = max(_top(prj.building(bid).roof, 2), key=lambda p: p[0])
    prj.move_roof_line(bid, end, end, (-3.0, 0.5, 0.3))
    corners = len(rp.handles(prj.building(bid).roof)[0])
    prj.move_items([bid], [], 100.0, 50.0)
    prj.rotate_items([bid], [], 30.0)
    prj.save(tmp_path / "a.ptsm")
    again = Project.open(tmp_path / "a.ptsm")
    roof = again.building(bid).roof
    assert roof.spec.extra["net"] and len(rp.handles(roof)[0]) == corners
    for p in rp.handles(roof)[0]:
        assert _has(roof.solid, p, 1e-6)
        out = rp.moved(roof, p, p, (0.0, 0.0, 0.3))
        assert out.solid.is_closed() and _has(out.solid, p + (0, 0, 0.3), 1e-6)


def test_a_mirrored_roof_can_be_moved_again():
    piece = _roof("hip")
    end = _top(piece)[0]
    piece = rp.moved(piece, end, end, (0.7, 0.4, 0.2))
    a = np.diag([-1.0, 1.0, 1.0, 1.0])
    there = piece.transformed(a)
    for p in rp.handles(there)[0]:
        assert _has(rp.moved(there, p, p, UP).solid, p + UP)


def test_the_paint_stays_on_the_slopes_it_was_on():
    """One slope is painted: when its line is lifted far, and folded, it alone keeps the picture."""
    for kind, way in (("hip", (0.0, 0.0, 3.0)), ("hip", (2.0, 1.5, 0.0)), ("gable", (-3.0, 0.0, 0.0)),
                      ("pyramid", (2.0, 1.0, 1.0))):
        prj, bid = _project(kind)
        south = next(k for k, r in _slopes(prj, bid).items() if r[2][1] < -0.1)
        prj.building_face_textures[bid] = {south: _picture()}
        end = _top(prj.building(bid).roof)[0]
        old = rp.net_of(prj.building(bid).roof)
        base = prj.building_pose([bid])
        for t in (0.5, 1.0):  # as a drag does it: always from where it was
            prj.move_roof_line(bid, end, end, tuple(t * np.array(way)), checkpoint=False, base=base)
        painted = set(prj.building_face_textures[bid]) & set(_slopes(prj, bid))
        assert painted and painted != set(_slopes(prj, bid)), (kind, way)
        for k in painted:  # each painted slope still reaches the south eaves
            f = int(k.split(":")[1])
            s = prj.building(bid).roof.solid
            assert s.vertices[s.faces[f][0], 1].min() < 0.0, (kind, way)
        assert old is not None


def test_all_slopes_painted_stay_painted():
    prj, bid = _project()
    prj.building_face_textures[bid] = {k: _picture() for k in _slopes(prj, bid)}
    end = _top(prj.building(bid).roof)[0]
    for way in ((0.0, 0.0, 4.0), (1.0, 2.0, 0.0), (0.0, -2.5, -1.0)):
        prj.move_roof_line(bid, end, end, way)
        end = end + way
        assert set(_slopes(prj, bid)) <= set(prj.building_face_textures[bid]), way


def test_dormers_and_cuts_stay_on_a_moved_roof():
    piece = _roof("gable", box(0, 0, 14, 10))
    piece = roofs.add_roof_addon(piece, "gable_dormer", (5.0, 2.5))
    end = max(_top(_roof("gable", box(0, 0, 14, 10)), 2), key=lambda p: p[0])
    out = rp.moved(piece, end, end, (0.0, 0.0, 0.8))
    assert out.spec.extra.get("addons") and out.solid.is_closed()
    plain = roofs.clear_roof_addons(out).solid.volume()
    assert out.solid.volume() > plain + 0.5  # the dormer is there


def test_move_on_an_unselected_building_uses_the_same_engine():
    """The Move tool near a ridge: Project.move_edge."""
    prj, bid = _project("mansard")
    a, b = _top(prj.building(bid).roof, 2)
    prj.move_edge(bid, a, b, (0.0, 0.0, 0.7))
    s = prj.building(bid).roof.solid
    assert _has(s, a + (0, 0, 0.7)) and s.is_closed() and prj.building(bid).roof.spec.extra.get("net")


def test_a_new_point_on_a_flat_roof_makes_a_peak():
    piece = _roof("flat")
    at = np.array([5.0, 4.0, piece.top()])
    out = rp.moved(piece, at, at, (0.0, 0.0, 2.0), add=True)
    assert _has(out.solid, at + (0, 0, 2.0)) and len(rp.net_of(out).faces) == 4 and out.solid.is_closed()
    with pytest.raises(FaceError):
        rp.moved(piece, at, at, (0.0, 0.0, 2.0))


def test_a_roof_changed_by_push_pull_still_has_its_corners_moved():
    piece = _roof("gable")
    f = int(np.argmax(piece.solid.normals()[:, 0]))
    piece = piece.with_solid(piece.solid.push_pull(f, 1.0))
    points, _lines = rp.handles(piece)
    moved = 0
    for p in points:
        try:
            moved += _has(rp.moved(piece, p, p, UP).solid, p + UP)
        except FaceError:
            pass
    assert moved == len(points)


# ---------------------------------------------------------------------------- turned houses, at the map's coordinates
def _turned(deg, far):
    t, m = np.radians(deg), np.eye(4)
    m[:2, :2], m[:2, 3] = [[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]], (far, far * 0.6)
    return m


@pytest.mark.parametrize("far", [0.0, 3e5], ids=["near", "far"])
@pytest.mark.parametrize("kind", KINDS)
def test_a_turned_house_has_the_same_dots_and_moves(kind, far):
    piece = _roof(kind)
    points, lines = rp.handles(piece)
    p = _top(piece)[0]
    for deg in (7.0, 50.0, 110.2, 163.0, 343.0):
        m = _turned(deg, far)
        there = piece.transformed(m)
        got, edges = rp.handles(there)
        assert (len(got), len(edges)) == (len(points), len(lines)), (kind, deg)
        at = m[:3, :3] @ p + m[:3, 3]
        for way in ((0.0, 0.0, 0.35), (0.4, 0.3, 0.0)):
            want = rp.moved(piece, p, p, way).solid
            out = rp.moved(there, at, at, m[:3, :3] @ np.array(way)).solid
            assert out.is_closed() and out.volume() == pytest.approx(want.volume(), abs=0.01), (kind, deg, way)
            assert len(out.faces) == len(want.faces), (kind, deg, way)


@pytest.mark.parametrize("kind", KINDS)
def test_every_roof_can_be_built_on_a_turned_house(kind):
    want = _roof(kind).solid.volume()
    for deg in (7.0, 34.0, 97.0, 343.0):
        for far in (0.0, 3e5):
            m = _turned(deg, far)
            plan = Polygon([m[:2, :2] @ q + m[:2, 3] for q in np.array(HOUSE.exterior.coords)[:-1]])
            s = _roof(kind, plan).solid
            assert s.is_closed() and s.volume() == pytest.approx(want, abs=0.01), (kind, deg, far)


# ---------------------------------------------------------------------------- what the reviews found
_crossings = edge_moves.through_itself
TEE = Polygon([(0, 0), (18, 0), (18, 6), (12, 6), (12, 14), (6, 14), (6, 6), (0, 6)])
SLANTED = [Polygon([(0, 0), (13, 1), (15, 8), (7, 11), (1, 7)]), Polygon([(0, 0), (16, 0), (14, 7), (2, 9)])]


@pytest.mark.parametrize("plan", [TEE, ELL, *SLANTED], ids=["T", "L", "slanted", "other"])
@pytest.mark.parametrize("kind", ["hip", "dutch_gable", "multi_tier"])
def test_the_same_house_turned_any_way_gets_the_same_roof(kind, plan):
    """At a few angles in a hundred it came out open, with a spike on it or a wall inside it, or not at all."""
    want = None
    for deg in np.arange(0.0, 360.0, 7.3):
        for far in (0.0, 3e5):
            t = np.radians(deg)
            m = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
            s = _roof(kind, Polygon(np.asarray(plan.exterior.coords) @ m.T + (far, far * 0.6))).solid
            got = s.volume(), s.vertices[:, 2].max(), len(s.faces)
            want = want or got
            assert s.is_closed() and got == pytest.approx(want, abs=0.02), (deg, far)


CROOKED = {  # where two slopes met a hair apart, and the roof came out open
    "pyramid": [(149.3373391, -312.4723615), (163.1964915, -311.9401905), (163.3144985, -305.1994057),
                (156.4355737, -304.79055), (157.2934486, -299.3892489), (149.4930532, -299.0894884)],
    "mansard": [(103.13743236, 470.10081489), (117.37458457, 470.29210257), (116.60785813, 477.34478067),
                (110.3493738, 476.93602235), (109.85013977, 482.40712992), (103.28045453, 482.80925377)],
    "gambrel": [(100.42844405, 511.19281997), (89.30121556, 515.2415328), (87.1707492, 514.99368034),
                (85.64465141, 507.99003416), (88.32401896, 502.65347631), (101.65394523, 505.69317753),
                (105.58835022, 505.09225579)]}


@pytest.mark.parametrize("kind", CROOKED)
def test_a_roof_on_a_crooked_house_is_whole(kind):
    assert _roof(kind, Polygon(CROOKED[kind])).solid.is_closed()


@pytest.mark.parametrize("scale", [0.7, 2.0])
@pytest.mark.parametrize("kind", ["mansard", "gambrel", "multi_tier", "spire", "hip"])
def test_a_roof_made_bigger_or_smaller_keeps_its_shape_when_a_corner_moves(kind, scale):
    """It was made again from its settings: a mansard's bend is 1.2 m in, also on a house half as big."""
    prj, bid = _project(kind)
    prj.scale_items([bid], [], scale)
    was = prj.building(bid).roof
    points, _lines = rp.handles(was)
    assert all(_has(was.solid, p, 0.002) for p in points)
    p = max(points, key=lambda p: p[2])
    prj.move_roof_line(bid, p, p, (0.0, 0.0, 0.001))
    now = prj.building(bid).roof
    assert now.solid.is_closed() and now.solid.volume() == pytest.approx(was.solid.volume(), rel=0.01)
    assert now.top() == pytest.approx(was.top(), abs=0.003)


def test_a_line_does_not_go_so_far_that_the_roof_cuts_through_itself():
    piece = _roof("multi_tier")
    points, _lines = rp.handles(piece)
    a, b = (min(points, key=lambda p: np.linalg.norm(p - q)) for q in ((1.33, 6.67, 11.61), (4.0, 4.0, 12.86)))
    with pytest.raises(FaceError):  # it came out closed, with two slopes through each other
        rp.moved(piece, a, b, (-0.24, -0.27, -0.09))
    assert _crossings(rp.moved(piece, a, b, (0.0, 0.0, 0.05)).solid) == 0


def test_the_lower_roof_of_a_multi_tier_does_not_go_through_the_one_above_it():
    piece = _roof("multi_tier")
    points, lines = rp.handles(piece)
    done = refused = 0
    for a, b in [(p, p) for p in points] + lines:
        for way in ((0, 0, 0.4), (0, 0, 0.6), (0, 0, 1.0), (-0.8, 0.5, 0)):
            try:
                out = rp.moved(piece, a, b, way)
            except FaceError:
                refused += 1
                continue
            done += 1
            assert _crossings(out.solid) == 0, (a, b, way)
    assert done > 60 and refused > 10


def test_a_moved_corner_never_vanishes():
    piece = _roof("mansard", ELL)
    points, lines = rp.handles(piece)
    done = 0
    for a, b in [(p, p) for p in points] + lines:
        for way in ((-1.61, -1.61, 0), (-2.09, -2.09, 0), (1.6, 1.6, 0), (1.6, -1.6, 0)):
            try:
                out = rp.moved(piece, a, b, way)
            except FaceError:
                continue
            done += 1
            assert _has(out.solid, a + way) and _has(out.solid, b + way), (a, b, way)
    assert done > 20


@pytest.mark.parametrize("kind", ["hip", "gable"])
def test_a_roof_light_stays_in_its_slope_when_the_ridge_goes_up(kind):
    prj, bid = _project(kind)
    s = prj.building(bid).roof.solid
    f = min(range(len(s.faces)), key=lambda g: s.normal(g)[1] + 9 * (s.normal(g)[2] < 0.1))
    n, o = s.normal(f), s.vertices[s.faces[f][0][0]]
    at = [(x, y, o[2] - (n[0] * (x - o[0]) + n[1] * (y - o[1])) / n[2]) for x, y in (
        (5.4, 1.4), (6.6, 1.4), (6.6, 2.6), (5.4, 2.6))]
    prj.cut_shape(bid, np.mean(at, axis=0), n, at, -0.1)
    assert len(prj.building(bid).roof.solid.zones) == 1
    for up in (0.15, 0.5, 1.0):
        r = prj.move_roof_line(bid, *_top(prj.building(bid).roof, 2), (0, 0, up)).roof
        assert len(r.solid.zones) == 1 and r.solid.is_closed() and prj.last_roof_note == ""
        z = r.solid.zones[0]
        assert np.allclose(np.sort(z.outline[:, 0]), [5.4, 5.4, 6.6, 6.6])
        assert r.solid.face_at(z.outline.mean(axis=0) - 0.1 * z.normal, z.normal) is not None  # its bottom


def test_a_roof_light_that_can_not_stay_is_told(monkeypatch):
    from postterra_sketchmapper import wallcut

    prj, bid = _project("gable")
    s = prj.building(bid).roof.solid
    f = min(range(len(s.faces)), key=lambda g: s.normal(g)[1] + 9 * (s.normal(g)[2] < 0.1))
    c = s.vertices[[i for loop in s.faces[f] for i in loop]].mean(axis=0)
    n = s.normal(f)
    along, up = np.array([1.0, 0.0, 0.0]), np.cross(n, [1.0, 0.0, 0.0])
    prj.cut_shape(bid, c, n, [c - along - up, c + along - up, c + along + up, c - along + up], -0.1)
    monkeypatch.setattr(wallcut, "recut", lambda s, zones, floor=None: (s.with_zones(()), 0, len(zones)))
    prj.move_roof_line(bid, *_top(prj.building(bid).roof, 2), (0, 0, 0.3))
    assert prj.last_roof_note == roofs.CUT_LOST


def test_a_gable_wall_pushed_out_stays_when_a_corner_is_moved_after():
    prj, bid = _project("gable", locked=True)
    prj.move_roof_line(bid, *_top(prj.building(bid).roof, 2), (0, 0, 0.3))
    prj.push_pull_face(bid, (12.0, 4.0, 3.0), (1.0, 0.0, 0.0), 1.5)
    before = prj.building(bid).roof.solid
    assert before.vertices[:, 0].max() > 13.0
    p = _top(prj.building(bid).roof)[0]
    after = prj.move_roof_line(bid, p, p, (0.0, 0.0, 0.001)).roof.solid
    assert after.volume() == pytest.approx(before.volume(), abs=0.1)


@pytest.mark.parametrize("kind", ["mansard", "multi_tier"])
def test_a_locked_roof_can_still_be_moved_after_a_wall_push(kind):
    prj, bid = _project(kind, locked=True)
    p = _top(prj.building(bid).roof)[0]
    prj.move_roof_line(bid, p, p, (0, 0, 0.3))
    prj.push_pull_face(bid, (12.0, 4.0, 3.0), (1.0, 0.0, 0.0), 0.8)
    piece = prj.building(bid).roof
    points, lines = rp.handles(piece)
    done = 0
    for a, b in [(p, p) for p in points] + lines:
        try:
            rp.moved(piece, a, b, (0, 0, 0.4))
            done += 1
        except FaceError:
            pass
    assert done > 0.8 * (len(points) + len(lines))
