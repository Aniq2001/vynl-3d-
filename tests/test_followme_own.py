"""Follow Me with a shape and a path of your own: the geometry (followme.py) and the tool (ui/followme_own.py)."""
import math

import numpy as np
import pytest
from shapely.geometry import Point, Polygon, box

from postterra_sketchmapper import followme as fm
from postterra_sketchmapper import sketchup_shapes as ss
from postterra_sketchmapper.solid import Solid

X, Y, Z = np.eye(3)


def _wall_shape(poly, anchor=(0.0, 0.0, 0.0), normal=Y):
    """*poly* drawn on an upright plane through the origin: its x along +X, its y up."""
    return fm.Shape.from_face(poly, np.zeros(3), X, Z, normal, anchor)


def _volume(made):
    assert ss.is_closed(made.faces), "the mesh has open edges"
    return ss.mesh_volume(made.vertices - made.vertices.mean(0), made.faces)


# ------------------------------------------------------------------ the geometry
def test_a_straight_path_leaves_the_shape_where_it_was_drawn():
    for end in (5.0, -5.0):  # out of the wall, or back through it: never turned over
        made = fm.follow(_wall_shape(box(0, 0, 0.3, 0.2)), [(0, 0, 0), (0, end, 0)])
        lo, hi = made.vertices.min(0), made.vertices.max(0)
        assert np.allclose(lo, [0, min(0, end), 0]) and np.allclose(hi, [0.3, max(0, end), 0.2])
        assert _volume(made) == pytest.approx(0.3 * 0.2 * 5)


def test_the_shape_rides_by_the_corner_clicked():
    made = fm.follow(_wall_shape(box(0, 0, 0.3, 0.2), anchor=(0.3, 0, 0.2)), [(10, 0, 5), (10, 4, 5)])
    assert np.allclose(made.vertices.min(0), [9.7, 0, 4.8]) and np.allclose(made.vertices.max(0), [10, 4, 5])


def test_a_corner_is_mitred_and_stays_level():
    # an L path 4 + 3 m with the shape centred on it: both legs keep their full section up to the corner
    made = fm.follow(_wall_shape(box(-0.1, -0.1, 0.1, 0.1)), [(0, 0, 0), (0, 4, 0), (3, 4, 0)])
    assert _volume(made) == pytest.approx(0.2 * 0.2 * 7)
    assert made.vertices[:, 2].min() == pytest.approx(-0.1) and made.vertices[:, 2].max() == pytest.approx(0.1)
    assert made.vertices[:, 1].max() == pytest.approx(4.1)
    assert not made.folds


def test_a_shape_with_a_hole_stays_hollow():
    ring = Point(0, 0).buffer(0.5, 16).difference(Point(0, 0).buffer(0.4, 16))
    made = fm.follow(_wall_shape(ring), [(0, 0, 0), (0, 2, 0), (2, 2, 1)])
    assert _volume(made) == pytest.approx(ring.area * (2 + math.sqrt(5)), rel=1e-6)


def test_a_shape_lying_on_the_ground_is_stood_up():
    # drawn in plan: its x goes to the right of the way you travel, its y goes up
    flat = fm.Shape.from_face(box(0, 0, 0.3, 0.2), np.zeros(3), X, Y, Z, (0, 0, 0))
    made = fm.follow(flat, [(0, 0, 0), (0, 5, 0)])
    assert np.allclose(made.vertices.min(0), [0, 0, 0]) and np.allclose(made.vertices.max(0), [0.3, 5, 0.2])
    up = fm.follow(flat, [(0, 0, 0), (0, 0, 5)])  # straight up: as it lies
    assert np.allclose(up.vertices.max(0), [0.3, 0.2, 5])


def test_a_closed_path_has_no_ends():
    made = fm.follow(_wall_shape(box(-0.1, -0.1, 0.1, 0.1)), [(0, 0, 0), (0, 4, 0), (6, 4, 0), (6, 0, 0)],
                     closed=True)
    assert _volume(made) == pytest.approx(0.2 * 0.2 * 20)
    assert len(made.vertices) == 16


def test_a_closed_path_up_and_down_joins_up():
    path = [(0, 0, 0), (4, 0, 1), (5, 4, 3), (0, 5, 0.5)]
    made = fm.follow(_wall_shape(box(-0.1, -0.1, 0.1, 0.1)), path, closed=True)
    n = np.linalg.norm(np.roll(path, -1, 0) - np.asarray(path, float), axis=1).sum()
    assert _volume(made) == pytest.approx(0.04 * n, rel=0.02)


def test_round_a_face_the_shape_goes_outward_and_up():
    roof = [(0, 0, 6), (10, 0, 6), (10, 6, 6), (0, 6, 6)]
    flat = fm.Shape.from_face(box(0, 0, 0.3, 0.2), np.array([50.0, 50, 0]), X, Y, Z, (50, 50, 0))
    for ring in (roof, roof[::-1]):
        made = fm.follow_round(flat, ring, Z)
        assert np.allclose(made.vertices.min(0), [-0.3, -0.3, 6]) and \
            np.allclose(made.vertices.max(0), [10.3, 6.3, 6.2])
        assert _volume(made) > 0
    inward = fm.follow_round(flat, roof, Z, flip=True)
    assert np.allclose(inward.vertices.min(0), [0, 0, 6]) and np.allclose(inward.vertices.max(0), [10, 6, 6.2])


def test_round_a_wall_face_makes_a_frame():
    door = [(2, 0, 0), (3, 0, 0), (3, 0, 2), (2, 0, 2)]  # on a wall that faces -Y
    flat = fm.Shape.from_face(box(0, 0, 0.1, 0.05), np.zeros(3), X, Y, Z, (0, 0, 0))
    made = fm.follow_round(flat, door, -Y)
    assert np.allclose(made.vertices.min(0), [1.9, -0.05, -0.1]) and np.allclose(made.vertices.max(0), [3.1, 0, 2.1])


def test_a_shape_drawn_at_the_edge_stays_put_going_round():
    # a moulding drawn under the eaves at the south wall's edge, in a plane across it: it goes round as drawn
    roof = [(0, 0, 6), (10, 0, 6), (10, 6, 6), (0, 6, 6)]
    shape = fm.Shape.from_face(box(0, 0, 0.3, 0.2), np.array([4.0, -0.3, 5.8]), Y, Z, X, (4, 0, 6))
    made = fm.follow_round(shape, roof, Z)
    assert np.allclose(made.vertices.min(0), [-0.3, -0.3, 5.8]) and np.allclose(made.vertices.max(0), [10.3, 6.3, 6])


def test_twice_as_big_grows_from_the_path():
    made = fm.follow(_wall_shape(box(0, 0, 0.3, 0.2)), [(0, 0, 0), (0, 5, 0)], scale=2)
    assert np.allclose(made.vertices.max(0), [0.6, 5, 0.4])


def test_a_shape_wider_than_the_bend_says_so():
    path = [(0, 0, 0), (0, 2, 0), (0.1, 2.1, 0), (0.1, 2.3, 0), (3, 2.3, 0)]
    made = fm.follow(_wall_shape(box(-1, 0, 1, 0.1)), path)
    assert made.folds


def test_far_from_the_origin_it_is_still_closed_and_outward():
    at = np.array([722000.0, 172000.0, 20.0])  # metres on a map grid
    shape = fm.Shape.from_face(box(0, 0, 0.3, 0.2), at, X, Z, Y, at)
    made = fm.follow(shape, [at, at + (0, 5, 0), at + (4, 5, 0)])
    assert _volume(made) > 0.3


@pytest.mark.parametrize("path", [[], [(0, 0, 0)], [(0, 0, 0), (0, 0, 0)]])
def test_a_path_needs_two_points(path):
    with pytest.raises(ValueError, match="two different points"):
        fm.follow(_wall_shape(box(0, 0, 1, 1)), path)


def test_a_shape_that_crosses_itself_is_refused():
    with pytest.raises(ValueError, match="shape"):
        _wall_shape(Polygon([(0, 0), (1, 1), (1, 0), (0, 1)]))


# ------------------------------------------------------------------ the tool
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    w._create_building(box(0, 0, 10, 6))
    w._create_building(box(20, 0, 20.3, 0.2))  # a small block: its top is the shape
    yield w
    w._may_close = lambda: True
    w.close()


def _face(win, i, normal):
    b = win.project.buildings[i]
    s = win.project.view_solid(b.id)
    f = max(range(len(s.faces)), key=lambda k: float(s.normal(k) @ np.asarray(normal, float)))
    pos = np.mean([s.vertices[j] for j in s.faces[f][0]], axis=0)
    return {"bid": b.id, "solid": s, "face": f, "pos": pos, "normal": s.normal(f)}


@pytest.fixture
def clicks(win, monkeypatch):
    """click(face=...) or click(point=...): what is under the mouse there."""
    now = {}
    monkeypatch.setattr(win, "_in_plan", lambda x, y: False)
    monkeypatch.setattr(win, "_face_under", lambda x, y: now.get("face"))
    monkeypatch.setattr(win, "_model_hit", lambda x, y: now.get("face"))
    monkeypatch.setattr(win, "_tape_point", lambda x, y: now.get("point"))
    monkeypatch.setattr(win, "_ext_snap", lambda p, x, y: p)
    monkeypatch.setattr(win, "_own_alt", lambda: now.get("alt", False))

    def click(face=None, point=None, alt=False):
        now.clear()
        now.update(face=face, point=None if point is None else np.asarray(point, float), alt=alt)
        return win._su_tools_click("followme", 1, 1)

    click.now = now
    win.followme_choose("own")
    return click


def _pick_shape(win, clicks):
    f = _face(win, 1, Z)
    f["pos"] = np.array([20.01, 0.01, f["pos"][2]])  # by its near left corner: that corner rides on the path
    assert clicks(face=f)


def test_the_menu_and_the_command_offer_your_own_shape(win):
    acts = win.followme_menu.actions()
    act = next(a for a in acts if a.text() == "Your own shape and path")
    act.trigger()
    assert win.click_mode == "followme" and win.fm_profile == "own"


def test_click_a_shape_then_a_path(win, clicks):
    _pick_shape(win, clicks)
    for p in ((0, 20, 0), (0, 25, 0), (4, 25, 0)):
        assert clicks(point=p)
    before = len(win.project._undo)
    assert win.finish_polygon()  # Enter
    m = win.project.models[-1]
    lo, hi = m.bounds()
    assert m.source == "followme:own" and len(win.project._undo) == before + 1
    assert np.allclose(lo, [0, 20, 0], atol=1e-6) and np.allclose(hi, [4, 25, 0.2], atol=1e-6)
    win._cmd_submit("2")  # twice as big, the same undo step
    assert np.allclose(win.project.models[-1].bounds()[1], [4, 25, 0.4], atol=1e-6)
    win.next_followme_profile()  # Tab: to the other side of the path
    assert np.allclose(win.project.models[-1].bounds()[1], [4, 25.6, 0.4], atol=1e-6)
    assert len(win.project.models) == 1
    win.undo()
    assert not win.project.models


def test_clicking_the_first_point_closes_the_path(win, clicks):
    _pick_shape(win, clicks)
    for p in ((0, 20, 0), (0, 25, 0), (4, 25, 0), (0, 20, 0)):
        assert clicks(point=p)
    assert len(win.project.models) == 1


def test_a_typed_length_places_the_next_point(win, clicks):
    _pick_shape(win, clicks)
    clicks(point=(0, 20, 0))
    clicks.now["point"] = np.array([0.0, 21.0, 0.0])
    win._su_tools_move(1, 1)
    win._cmd_submit("3.5")
    assert win.finish_polygon()
    assert np.allclose(win.project.models[-1].bounds()[1], [0.3, 23.5, 0.2], atol=1e-6)


def test_alt_click_a_roof_runs_the_shape_round_it(win, clicks):
    _pick_shape(win, clicks)
    b = win.project.buildings[0]
    assert clicks(face=_face(win, 0, Z), alt=True)
    m = win.project.models[-1]
    lo, hi = m.bounds()
    assert np.allclose(lo, [-0.3, -0.3, b.roof_z], atol=1e-6) and \
        np.allclose(hi, [10.3, 6.3, b.roof_z + 0.2], atol=1e-6)
    assert win.project.attached_models(b.id) == [m.id]
    win._cmd_submit("2")  # still the building's after it is made again
    assert win.project.attached_models(b.id) == [win.project.models[-1].id]


def test_esc_drops_the_path_then_the_shape_comes_again(win, clicks):
    _pick_shape(win, clicks)
    clicks(point=(0, 20, 0))
    win.escape_pressed()
    assert win.click_mode == "followme" and win.fm_profile == "own" and win._su_state is None
    assert not win.project.models


def test_clicking_nothing_first_says_what_to_click(win, clicks):
    assert not clicks(point=(0, 0, 0))
    assert "click the face" in win._last_hint
    assert not win.finish_polygon()


def test_tab_still_goes_through_the_ready_made_shapes(win):
    win.followme_choose("cornice")
    seen = {win.fm_profile}
    for _ in range(40):
        win.next_followme_profile()
        seen.add(win.fm_profile)
    assert seen == {"own", *ss.SWEEP_PROFILES, *ss.LATHE_PROFILES}


def test_the_point_that_rides_is_a_real_corner_or_the_middle():
    def at(poly, x, y):
        return tuple(np.round(fm.nearest_corner(poly, np.zeros(3), X, Y, (x, y, 0)), 6))

    curve = [(1 + math.sin(a), 1 - math.cos(a)) for a in np.linspace(0, math.pi / 2, 9)]
    moulding = Polygon([(0, 0), *curve, (2, 3), (0, 3)])
    assert at(moulding, 0.2, 0.1) == (0, 0, 0)
    assert at(moulding, 1.7, 0.4) not in {tuple(np.round((*c, 0), 6)) for c in curve[1:-1]}  # not a point of the curve
    assert at(box(0, 0, 1, 1), 0.45, 0.52) == (0.5, 0.5, 0)
    assert at(box(0, 0, 1, 1), 0.9, 0.1) == (1, 0, 0)
    assert at(Point(2, 3).buffer(1, 16), 2.8, 3.1) == (2, 3, 0)  # a round rail rides by its middle
