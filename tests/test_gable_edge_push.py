"""Push/Pull on the roof's edge over a gable end moves that edge alone (picture of 17 December: the strip ringed in
red): the wall, its triangle and the other end stay, and the roof stays one made from its settings."""
import numpy as np
import pytest
from shapely.affinity import rotate
from shapely.geometry import box

from postterra_sketchmapper import roofs
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec


def house(deg=0.0, kind="gable", poly=None, **spec):
    p = Project()
    p.new_scene()
    b = p.add_building(rotate(poly or box(0, 0, 24, 19), deg, origin=(0, 0)), 6.0)
    p.set_roof(b.id, RoofSpec(kind, **spec))
    return p, b.id


def edge(p, bid, way):
    """(point, normal) on the one gable edge looking along *way*."""
    s = p.building(bid).roof.solid
    f, = roofs._gable_edges(s, way)
    v, t, owner = s.triangles()
    return v[t[np.flatnonzero(np.asarray(owner) == f)[0]]].mean(axis=0), s.normal(f)


def along(p, bid, way, part="roof"):
    """The places along *way* where the roof (or the walls) has corners."""
    b = p.building(bid)
    V = b.roof.solid.vertices[:, :2] if part == "roof" else np.asarray(b.polygon.exterior.coords)
    return sorted({round(float(v), 4) for v in V @ np.asarray(way, float)})


@pytest.mark.parametrize("locked", [False, True])
@pytest.mark.parametrize("deg", [0.0, 33.0])
def test_only_the_edge_moves(deg, locked):
    p, bid = house(deg, locked=locked)
    way = np.array([np.cos(np.radians(deg)), np.sin(np.radians(deg))])
    b0 = p.building(bid)
    q, n = edge(p, bid, way)
    p.push_pull_face(bid, q, n, 1.5)
    b = p.building(bid)
    assert b.roof.parametric and b.roof.spec.locked is locked and b.roof.solid.is_closed()
    assert along(p, bid, way) == pytest.approx([-0.4, 0.0, 24.0, 25.9], abs=1e-3)  # not the triangle at 24, nor -0.4
    assert b.polygon.equals(b0.polygon) and b.roof.top() == pytest.approx(b0.roof.top())
    q, n = edge(p, bid, way)
    p.push_pull_face(bid, q, n, -1.0)  # from where it is now
    assert along(p, bid, way)[-1] == pytest.approx(24.9, abs=1e-3)
    p.undo()
    p.undo()
    assert along(p, bid, way) == pytest.approx([-0.4, 0.0, 24.0, 24.4], abs=1e-3)


def test_it_stops_at_the_wall_and_can_come_out_again():
    p, bid = house()
    q, n = edge(p, bid, (1, 0))
    with pytest.raises(ValueError, match="0.38 m"):
        p.push_pull_face(bid, q, n, -1.0)
    p.push_pull_face(bid, q, n, -0.38)
    q, n = edge(p, bid, (1, 0))
    p.push_pull_face(bid, q, n, 1.0)
    assert along(p, bid, (1, 0))[-1] == pytest.approx(25.02, abs=1e-3)


def test_the_pulled_end_is_kept_when_the_roof_is_changed_moved_turned_and_saved(tmp_path):
    p, bid = house()
    q, n = edge(p, bid, (1, 0))
    p.push_pull_face(bid, q, n, 1.0)
    p.change_roof(bid, pitch=45.0)
    assert along(p, bid, (1, 0)) == pytest.approx([-0.4, 0.0, 24.0, 25.4], abs=1e-3)
    p.change_roof(bid, overhang=0.8)
    assert along(p, bid, (1, 0)) == pytest.approx([-0.8, 0.0, 24.0, 25.8], abs=1e-3)
    p.rotate_items([bid], [], 90.0)
    p.change_roof(bid, pitch=30.0)
    got = along(p, bid, (0, 1))
    assert got[-1] - got[-2] == pytest.approx(1.8, abs=1e-3) and got[1] - got[0] == pytest.approx(0.8, abs=1e-3)
    piece = roofs.RoofPiece.from_dict(p.building(bid).roof.to_dict())
    assert piece.spec.extra["ends"][0][2] == pytest.approx(1.0)


def test_the_wall_pushed_takes_the_edge_along():
    p, bid = house(locked=True)
    q, n = edge(p, bid, (1, 0))
    p.push_pull_face(bid, q, n, 1.0)
    p.push_pull_face(bid, (24.0, 9.5, 3.0), (1, 0, 0), 2.0)
    assert along(p, bid, (1, 0)) == pytest.approx([-0.4, 0.0, 26.0, 27.4], abs=1e-3)


@pytest.mark.parametrize("kind", sorted(roofs.KINDS))
def test_every_kind_of_roof(kind):
    """Each roof's gable edges can be pulled; fascias, triangles and flat roofs have none."""
    p, bid = house(kind=kind)
    s = p.building(bid).roof.solid
    for f in [f for f in range(len(s.faces)) if roofs.is_gable_edge(s, f)]:
        new = roofs.with_gable_edge(p.building(bid).roof, f, 0.5)
        assert new.solid.is_closed() and new.solid.volume() > s.volume(), kind
    if kind in ("flat", "hip"):
        assert not any(roofs.is_gable_edge(s, f) for f in range(len(s.faces)))


# ------------------------------------------------------------------------------------------------ with the mouse
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def seen_from_the_east(win, locked=False, kind="gable"):
    """(a house seen from its east end, what gives a point's place on the screen)."""
    from postterra_sketchmapper.gui import _world_to_display

    b = win.project.add_building(box(0, 0, 24, 19), 6.0)
    win.project.set_roof(b.id, RoofSpec(kind, locked=locked))
    win._after_model_change(select=[b.id])
    win.plotter.ren_win.SetSize(1400, 900)
    cam = win.plotter.camera
    cam.SetPosition(52, -12, 16)
    cam.SetFocalPoint(24, 8, 7)
    cam.SetViewUp(0, 0, 1)
    win.plotter.renderer.ResetCameraClippingRange()
    win.plotter.render()
    return b, lambda P: tuple(float(v) for v in _world_to_display(win.plotter, P))


@pytest.mark.parametrize("locked", [False, True])
def test_dragged_in_the_window(win, locked):
    b, at = seen_from_the_east(win, locked)
    p = win.project
    win.select_roof(b.id)
    win.set_mode("pushpull")
    q, n = edge(p, b.id, (1, 0))
    assert win._begin_drag(*at(q))
    win._drag_update(*at(q + n * 1.5))
    assert "edge" in win._roof_push_words(win._drag, 1.5) and win._drag.get("roofpush")
    win._end_drag()
    xs = along(p, b.id, (1, 0))
    assert xs[:3] == pytest.approx([-0.4, 0.0, 24.0], abs=1e-3) and 25.4 < xs[-1] < 26.4
    assert p.building(b.id).roof.parametric and along(p, b.id, (1, 0), "walls") == [0.0, 24.0]
    win.undo()
    assert along(p, b.id, (1, 0))[-1] == pytest.approx(24.4, abs=1e-3)
