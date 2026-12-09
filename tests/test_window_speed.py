"""Placing windows stays quick on big buildings: a shape's face directions and which of its faces are roof are worked
out once per shape (a Solid never changes; every edit makes a new one), not again on every mouse move."""
import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import solid as solid_mod
from postterra_sketchmapper.project import Project


def _windowed():
    prj = Project()
    prj.new_scene()
    bid = prj.add_building(box(0, 0, 30, 10), 9.0).id
    for x in (3.0, 9.0, 15.0, 21.0, 27.0):
        ds.place_in_wall(prj, "window_round", bid, (x, 0.0, 4.5), (0.0, -1.0, 0.0), {"width": 1.2, "height": 1.2})
    return prj, bid


def test_a_second_mouse_move_over_the_same_building_works_out_no_face_again(monkeypatch):
    prj, bid = _windowed()
    ds.opening_place(prj, "window_casement", bid, (6.0, 0.0, 2.0), (0.0, -1.0, 0.0))  # the first move: works it out
    calls = []
    real = solid_mod._newell
    monkeypatch.setattr(solid_mod, "_newell", lambda pts: calls.append(1) or real(pts))
    ds.opening_place(prj, "window_casement", bid, (12.0, 0.0, 2.0), (0.0, -1.0, 0.0))
    assert len(prj.building(bid).solid.faces) > 100 and len(calls) < 10


def test_kept_face_directions_and_roof_flags_match_and_cannot_be_spoiled():
    prj, bid = _windowed()
    s = prj.building(bid).solid
    fresh = [real / np.linalg.norm(real) for real in (solid_mod._newell(s.loop_points(f)) for f in range(len(s.faces)))]
    assert np.allclose(s.normals(), fresh) and np.allclose([s.normal(f) for f in range(len(s.faces))], fresh)
    n = s.normal(3)
    n[:] = 99.0  # what a caller does with its copy can't change the kept one
    assert np.allclose(s.normal(3), fresh[3])
    roof = s.roof_faces()
    want = roof.copy()
    roof[:] = True
    assert s.roof_faces().tolist() == want.tolist()
    with pytest.raises(ValueError):
        s.normals()[0, 0] = 1.0  # the kept array itself is read-only


def test_a_new_shape_starts_with_nothing_kept():
    prj, bid = _windowed()
    s = prj.building(bid).solid
    s.normals(), s.roof_faces()
    moved = s.transformed(np.array([[1, 0, 0, 5.0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]))
    assert moved.face_at((8.0, 0.0, 2.0), (0.0, -1.0, 0.0)) == s.face_at((3.0, 0.0, 2.0), (0.0, -1.0, 0.0))
    assert moved.roof_faces().tolist() == s.roof_faces().tolist()


def test_the_window_outline_under_the_mouse_is_drawn_in_one_frame():
    from types import SimpleNamespace

    from postterra_sketchmapper import gui

    frames, asked = [], []
    plotter = SimpleNamespace(add_mesh=lambda *a, **k: asked.append(k.get("render", True)),
                              add_point_labels=lambda *a, **k: asked.append(k.get("render", True)),
                              render=lambda: frames.append(1))
    gui.MainWindow._show_preview(SimpleNamespace(plotter=plotter), [np.array([[0.0, 0, 0], [1, 0, 0]])],
                                 [(0.5, 0.0, 0.0)], ["1.00 m"])
    assert asked == [False, False] and len(frames) == 1  # one frame, not one per piece drawn
