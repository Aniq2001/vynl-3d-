"""A wall under Push/Pull follows the mouse smoothly (push_path.py, ui/smooth_push.py, gui._move_live_lines): the same
shapes, lines and colours as worked out in full, with far fewer of them worked out."""
from __future__ import annotations

import numpy as np
import pytest
import pyvista as pv
from shapely.geometry import box

from postterra_sketchmapper import gui
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.push_path import PushPath
from postterra_sketchmapper.roofs import RoofSpec

AT, OUT = (29.85, 12.0, 4.0), (1.0, 0.0, 0.0)


def _wall(kind="gable", hand=False):
    p = Project()
    p.new_scene()
    b = p.add_building(box(0, 0, 29.85, 27.4), 9.05, base_z=0.0)
    p.set_roof(b.id, RoofSpec(kind))
    if hand:
        p.roof_face_edit(b.id, lambda s: s)
    base = p.building_pose([b.id])
    asked = []

    def solve(t):
        asked.append(t)
        return p.face_push_preview(b.id, AT, OUT, float(t), base=base)

    return solve, asked


def _areas(V, F):
    """{(way a surface faces, where it is): its area}, however it is cut into triangles."""
    c = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]) / 2
    size, out = np.linalg.norm(c, axis=1), {}
    for tri, n, a in zip(F, c, size):
        if a > 1e-9:
            key = (*(np.round(n / a, 3) + 0.0), round(float(n / a @ V[tri[0]]), 2) + 0.0)
            out[key] = out.get(key, 0.0) + a
    return out


def _loops(s):
    """The faces, each ring from its lowest corner (which corner a ring starts at says nothing)."""
    return sorted(sorted(tuple(r[(k + r.index(min(r))) % len(r)] for k in range(len(r))) for r in map(list, face))
                  for face in s.faces)


@pytest.mark.parametrize("kind, hand", [("gable", True), ("gable", False), ("hip", False)])
def test_the_shapes_between_are_the_ones_worked_out_in_full(kind, hand):
    solve, asked = _wall(kind, hand)
    path, full, was = PushPath(solve), 0, 0.0
    moves = np.round(np.concatenate([np.arange(0.05, 1.8, 0.05), np.arange(1.8, -1.2, -0.05)]), 3)
    for t in moves:
        got, exact = path.at(t)
        full += exact
        V, F, _K, s = got
        V2, F2, _K2, s2 = solve(t)
        assert _loops(s) == _loops(s2), t
        assert np.allclose(s.vertices, s2.vertices, atol=1e-6)
        a, b = _areas(V, np.asarray(F)), _areas(V2, np.asarray(F2))
        assert a.keys() == b.keys() and all(abs(a[k] - b[k]) < 1e-4 for k in a), t
        for _ in range(3):
            if not path.ahead(t, 1.0 if t > was else -1.0):
                break
        was = t
    assert full < len(moves) / 2


def test_exact_always_works_it_out_once():
    solve, asked = _wall()
    path = PushPath(solve)
    path.at(0.1)
    while path.ahead(0.1, 1.0):
        pass
    t = 0.1 + 0.03
    _got, full = path.at(t)
    assert not full
    asked.clear()
    path.exact(t)
    path.exact(t)
    assert asked == [t]


def test_a_place_the_wall_cannot_reach_is_no_error_until_it_is_asked_for():
    def solve(t):
        if t > 0.1:
            raise IndexError("no such wall")
        return real(t)

    real, _asked = _wall()
    path = PushPath(solve)
    path.at(0.05)
    for _ in range(10):
        if not path.ahead(0.05, 1.0):
            break
    else:
        pytest.fail("it goes on looking for ever")
    with pytest.raises(IndexError):
        path.at(0.2)


def test_a_line_softened_with_the_eraser_stays_so():
    from postterra_sketchmapper.solid import mark_key

    solve, _asked = _wall()

    def marked(t):
        V, F, K, s = solve(t)
        i, j = sorted(s.edges())[0]
        return V, F, K, s.with_marks({mark_key(s.vertices[i], s.vertices[j]): "soft"})

    path = PushPath(marked)
    path.at(1.4)
    while path.ahead(1.4, 1.0):
        pass
    got, full = path.at(1.45)
    assert not full
    assert len(got[3].marks) == 1 and got[3].marks.keys() == marked(1.45)[3].marks.keys()


# ---- in the window
@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    w = gui.MainWindow()
    w.set_theme("dark")
    w.resize(1280, 800)
    w.show()
    w.plotter.ren_win.SetOffScreenRendering(1)
    w.plotter.ren_win.SetSize(1000, 700)
    b = w.project.add_building(box(0, 0, 29.85, 27.4), 9.05, base_z=0.0)
    w.project.set_roof(b.id, RoofSpec("gable"))
    w.project.add_building(box(60, 10, 65, 15), 2.5, base_z=0.0)
    w._after_model_change(select=[b.id])
    c = w.plotter.renderer.GetActiveCamera()
    c.SetPosition(75, -20, 14)
    c.SetFocalPoint(28, 13, 5)
    c.SetViewUp(0, 0, 1)
    w.plotter.renderer.ResetCameraClippingRange()
    w.plotter.render()
    w.synchronous = False
    w.bid = b.id
    yield w
    w._may_close = lambda: True
    w.close()


def _send(w, name, p):
    x, y = (int(round(float(v))) for v in gui._world_to_display(w.plotter, p)[:2])
    iren = w.plotter.iren.interactor
    iren.SetEventInformation(x, y, 0, 0, "0", 0, None)
    getattr(w, name)(iren, {"_on_left_press": "LeftButtonPressEvent", "_on_mouse_move": "MouseMoveEvent",
                            "_on_left_release": "LeftButtonReleaseEvent"}[name])
    if name == "_on_mouse_move" and w._drag is not None:
        w._drag_pacer.flush()


def _pull(w, qapp, places):
    """Push/Pull pressed on the wall and dragged through *places* (metres out); still held."""
    w.set_mode("pushpull")
    _send(w, "_on_mouse_move", AT)
    _send(w, "_on_left_press", AT)
    for x in places:
        _send(w, "_on_mouse_move", (AT[0] + x, *AT[1:]))
        if getattr(w, "_live", None) is not None:  # (the first one only begins the drag)
            yield w._drag
        for _ in range(4):
            qapp.processEvents()


def _drawn(w):
    out = {}
    for name, a in w.plotter.actors.items():
        if name.startswith("cut_preview") or name in ("outlines", "highlight"):
            a.GetMapper().Update()  # a new one has its mesh only after this
            m, p = pv.wrap(a.GetMapper().GetInput()), a.GetProperty()
            out[name] = (np.array(m.points), m.n_cells, tuple(p.GetColor()), p.GetLineWidth(), p.GetOpacity())
    return out


def test_what_is_drawn_while_dragging_is_what_a_full_drawing_shows(win, qapp, monkeypatch):
    moved = []
    real = win._move_live_lines
    monkeypatch.setattr(win, "_move_live_lines", lambda: moved.append(real()) or moved[-1])
    for d in _pull(win, qapp, np.arange(0.2, 2.0, 0.15)):
        assert d is not None and win._live is not None
        fast = _drawn(win)
        shape = win.project.face_push_preview(win.bid, d["pos"], d["normal"], d["t"], base=d["base"], soft=d.get("soft"))
        assert np.allclose(win._live["solid"].vertices, shape[3].vertices, atol=1e-6)
        win._live_kept, win._live["lines"] = {}, None  # every actor made again
        win._live_show(win.bid, *shape[:3], solid=shape[3])
        full = _drawn(win)
        assert fast.keys() == full.keys() and {"outlines", "highlight", "cut_preview_0"} <= fast.keys()
        for name in fast:
            assert fast[name][1:] == full[name][1:], name
            assert np.allclose(fast[name][0], full[name][0], atol=1e-6), name
    assert sum(moved) >= 4
    _send(win, "_on_left_release", (AT[0] + 1.85, *AT[1:]))
    assert win._live is None and "cut_preview_0" not in win.plotter.actors


def test_the_same_distance_is_not_worked_out_again(win, qapp, monkeypatch):
    for _d in _pull(win, qapp, (0.5, 1.0)):
        pass
    asked = []
    monkeypatch.setattr(win, "_live_show", lambda *a, **k: asked.append(a))
    monkeypatch.setattr(win, "_push_shape", lambda *a: asked.append(a))
    _send(win, "_on_mouse_move", (AT[0] + 1.0, *AT[1:]))
    assert asked == []
    assert win._drag["t"] != 0


def test_the_wall_ends_where_it_always_did(win, qapp):
    ends = []
    for synchronous in (True, False):  # worked out in full at each move, and smoothly
        win.synchronous = synchronous
        for d in _pull(win, qapp, np.arange(0.2, 1.7, 0.1)):
            t = d["t"]
        _send(win, "_on_left_release", (AT[0] + 1.6, *AT[1:]))
        b = win.project.building(win.bid)
        ends.append((t, win.project.view_solid(win.bid).vertices.copy(), b.polygon.wkb, b.roof_z))
        win.synchronous = False
        win.undo()
        qapp.processEvents()
    (t, V, poly, z), (t2, V2, poly2, z2) = ends
    assert t == t2 and t > 0.5 and poly == poly2 and z == z2
    assert np.array_equal(V, V2)


def test_where_the_mouse_rests_the_shape_is_worked_out_in_full(win, qapp):
    from PySide6 import QtTest

    for d in _pull(win, qapp, np.arange(0.2, 1.7, 0.1)):
        pass
    QtTest.QTest.qWait(300)
    assert d["_push_path"][1]._done.get(d["t"]) is not None


def test_with_a_section_cut_the_lines_and_the_filled_cut_are_drawn_again(win, qapp, monkeypatch):
    win.project.add_section_plane((0.0, 13.0, 0.0), (0.0, 1.0, 0.0))
    drawn = []
    real = win.render_outlines
    monkeypatch.setattr(win, "render_outlines", lambda: drawn.append(1) or real())
    for _d in _pull(win, qapp, (0.4, 0.8, 1.2)):
        pass
    assert len(drawn) >= 2  # (the first move only begins the drag)
