"""Push/Pull on a wall moves only that wall (a gable's triangle is part of it), and a roof is pushed only once it has
been selected (asked 17 December, with a picture of the gable wall ringed)."""
import numpy as np
import pytest
from shapely.affinity import rotate
from shapely.geometry import box

from postterra_sketchmapper import roofs
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec
from test_gable_edge_push import along, edge, seen_from_the_east, win  # noqa: F401  (win: the fixture)


def house(deg=0.0, kind="gable", **spec):
    p = Project()
    p.new_scene()
    b = p.add_building(rotate(box(0, 0, 24, 19), deg, origin=(0, 0)), 6.0)
    p.set_roof(b.id, RoofSpec(kind, **spec))
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return p, b.id, lambda x, y, z=0.0: np.array([c * x - s * y, s * x + c * y, z])


@pytest.mark.parametrize("t", [-5.0, -1.0, 0.2, 0.39, 0.4, 1.0, 3.0])
@pytest.mark.parametrize("z", [3.0, 8.0])
@pytest.mark.parametrize("deg", [0.0, 33.0])
def test_a_gable_wall_moves_with_its_triangle_and_the_roof_stays(deg, z, t):
    p, bid, at = house(deg)
    way, across = at(1, 0), at(0, 1)
    before = p.building(bid).roof
    shown = p.face_push_preview(bid, at(24, 9.5, z), way, t)[3]
    p.push_pull_face(bid, at(24, 9.5, z), way, t)
    b, whole = p.building(bid), p.view_solid(bid)
    assert along(p, bid, way[:2], "walls") == pytest.approx([0.0, 24.0 + t], abs=1e-3)
    eaves = 24.42 if abs(t - 0.4) < 0.02 else 24.4  # (never in one plane with the wall: 2 cm of it stays to take)
    assert along(p, bid, way[:2]) == pytest.approx(sorted([-0.4, 0.0, 24.0 + t, eaves]), abs=0.011)
    assert along(p, bid, across[:2])[0] == pytest.approx(-0.4, abs=1e-3)
    assert b.roof.solid.vertices[:, 2].max() == pytest.approx(before.solid.vertices[:, 2].max())
    assert b.roof.parametric and not b.roof.spec.locked
    assert b.roof.solid.is_closed() and whole.is_closed()
    assert shown.volume() == pytest.approx(whole.volume()) and len(shown.faces) == len(whole.faces)
    n0 = len(p._undo)
    p.undo()
    assert len(p._undo) == n0 - 1 and along(p, bid, way[:2], "walls") == pytest.approx([0.0, 24.0], abs=1e-3)


def test_wall_by_wall_and_back_again():
    p, bid, at = house()
    for q, n, t in (((12, 0, 3), (0, -1, 0), -2.0), ((24, 9.5, 8), (1, 0, 0), -2.0), ((22, 9.5, 3), (1, 0, 0), 5.0),
                    ((27, 9.5, 8), (1, 0, 0), -3.0), ((0, 9.5, 3), (-1, 0, 0), 1.0), ((12, 2, 3), (0, -1, 0), 2.0)):
        p.push_pull_face(bid, q, n, t)
        b = p.building(bid)
        assert b.roof.solid.is_closed() and p.view_solid(bid).is_closed()
    assert b.polygon.bounds == pytest.approx((-1.0, 0.0, 24.0, 19.0))
    assert along(p, bid, (1, 0)) == pytest.approx([-1.0, -0.4, 24.0, 24.4], abs=1e-3)
    assert along(p, bid, (0, 1))[0] == pytest.approx(-0.4) and along(p, bid, (0, 1))[-1] == pytest.approx(19.4)


@pytest.mark.parametrize("kind", ["gable", "hip", "flat", "shed", "mansard", "gambrel"])
def test_under_the_eaves_only_the_wall_moves(kind):
    p, bid, _at = house(kind=kind)
    roof = p.building(bid).roof.solid.vertices.copy()
    p.push_pull_face(bid, (12, 0, 3), (0, -1, 0), -2.0)
    b = p.building(bid)
    assert b.polygon.bounds[1] == pytest.approx(2.0)
    assert np.allclose(b.roof.solid.vertices, roof) and p.view_solid(bid).is_closed()


def test_the_same_by_its_wall_in_plan():
    p, bid, _at = house()
    P = np.asarray(p.building(bid).polygon.exterior.coords)
    e = next(i for i in range(len(P) - 1) if np.allclose(P[i:i + 2, 0], 24))
    p.push_pull_wall(bid, 0, e, -1.5)
    assert along(p, bid, (1, 0)) == pytest.approx([-0.4, 0.0, 22.5, 24.4], abs=1e-3)


def test_a_roof_without_eaves_stays_too_and_keeps_its_settings():
    p, bid, _at = house(overhang=0.0)
    p.push_pull_face(bid, (24, 9.5, 8), (1, 0, 0), -2.0)
    b = p.building(bid)
    assert along(p, bid, (1, 0)) == pytest.approx([0.0, 22.0, 24.0], abs=0.021) and b.roof.parametric
    assert p.view_solid(bid).is_closed()


def test_a_hand_made_roof_keeps_its_shape():
    p, bid, _at = house()
    b = p.building(bid)
    s = b.roof.solid
    f = next(f for f in range(len(s.faces)) if s.normal(f)[2] > 0.5)
    p.roof_face_edit(bid, lambda r: r.push_pull(f, 0.3))
    assert not p.building(bid).roof.parametric
    far = along(p, bid, (1, 0))
    p.push_pull_face(bid, (24, 9.5, 3), (1, 0, 0), -2.0)
    b = p.building(bid)
    assert b.polygon.bounds[2] == pytest.approx(22.0) and along(p, bid, (1, 0))[-1] == far[-1]
    assert 22.0 in along(p, bid, (1, 0)) and p.view_solid(bid).is_closed()


def test_a_roof_locked_to_its_walls_still_follows_them():
    p, bid, _at = house(locked=True)
    p.push_pull_face(bid, (24, 9.5, 3), (1, 0, 0), -2.0)
    assert along(p, bid, (1, 0)) == pytest.approx([-0.4, 0.0, 22.0, 22.4], abs=1e-3)


# ------------------------------------------------------------------------------------------------ with the mouse
def slope(p, bid):
    s = p.building(bid).roof.solid
    f = next(f for f in range(len(s.faces)) if s.normal(f)[2] > 0.5 and s.normal(f)[1] < 0)
    return s.centroid(f), s.normal(f)


@pytest.mark.parametrize("locked", [False, True])
def test_a_roof_not_selected_is_left_alone(win, locked):  # noqa: F811
    from postterra_sketchmapper.ui.roofobject import ROOF_FIRST

    b, at = seen_from_the_east(win, locked)
    p, hints = win.project, []
    win._hint = hints.append
    win.set_mode("pushpull")
    steps = len(p._undo)
    for q in (edge(p, b.id, (1, 0))[0], slope(p, b.id)[0]):
        assert not win._begin_drag(*at(q)) and win._drag is None and hints[-1] == ROOF_FIRST
    assert len(p._undo) == steps
    win.select_roof(b.id)  # as a click on it with Select does
    win.set_mode("pushpull")
    assert win.selected_roof == b.id and win._begin_drag(*at(slope(p, b.id)[0]))
    win._drag_update(*at(slope(p, b.id)[0] + (0, 0, 1.0)))
    win._end_drag()
    assert p.building(b.id).polygon.bounds == (0, 0, 24, 19) and win.selected_roof == b.id  # and again, if wanted


@pytest.mark.parametrize("z", [3.0, 8.0])
def test_the_gable_wall_is_dragged_without_the_roof(win, z):  # noqa: F811
    b, at = seen_from_the_east(win)
    p = win.project
    win.set_mode("pushpull")
    win.osnap_on = False  # 2 m in, the mouse is over the roof's verge middle: the level snap would take it there
    q = np.array([24.0, 9.5, z])
    assert win._begin_drag(*at(q))
    win._drag_update(*at(q - (2.0, 0, 0)))
    win._end_drag()
    xs = along(p, b.id, (1, 0))
    assert 21.5 < p.building(b.id).polygon.bounds[2] < 22.5 and xs[-1] == pytest.approx(24.4, abs=1e-3)
    assert p.building(b.id).polygon.bounds[2] == pytest.approx(xs[2], abs=1e-3)


def test_a_shape_drawn_on_the_roof_can_be_pulled_out_at_once(win):  # noqa: F811
    b, _at = seen_from_the_east(win)
    c, n = slope(win.project, b.id)
    u = np.array([1.0, 0, 0])
    v = np.cross(n, u)
    pts = [c - u - v, c + u - v, c + u + v, c - u + v]
    assert win._face_edit(lambda: win.project.draw_on_face(b.id, c, n, pts), "drawn")
    assert win.selected_roof == b.id
    assert win._face_edit(lambda: win.project.draw_on_face(b.id, (24, 9.5, 3), (1, 0, 0),
                                                           [(24, 8, 2), (24, 10, 2), (24, 10, 4), (24, 8, 4)]), "drawn")
    assert roofs.whole(win.project.building(b.id)).is_closed()


def test_a_buildings_lines_do_not_show_through_its_roof(win):  # noqa: F811
    import vtk

    seen_from_the_east(win)
    win.render_outlines()
    for actor in (win.outline_actor, win.highlight_actor):
        f, units = vtk.reference(0.0), vtk.reference(0.0)
        actor.GetMapper().GetCoincidentTopologyLineOffsetParameters(f, units)
        assert -1.0 < float(units) < 0.0
