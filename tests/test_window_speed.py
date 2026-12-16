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
    win = SimpleNamespace(plotter=plotter, _pull_line_in_front=lambda _actor: None)
    gui.MainWindow._show_preview(win, [np.array([[0.0, 0, 0], [1, 0, 0]])],
                                 [(0.5, 0.0, 0.0)], ["1.00 m"])
    assert asked == [False, False] and len(frames) == 1  # one frame, not one per piece drawn


def test_a_rebuild_only_triangulates_the_building_that_changed(monkeypatch):
    from postterra_sketchmapper import outlines

    prj = Project()
    prj.new_scene()
    ids = [prj.add_building(box(40.0 * i, 0, 40.0 * i + 30, 10), 9.0).id for i in range(3)]
    for i, bid in enumerate(ids):  # each becomes a shaped building with windows in it
        ds.place_in_wall(prj, "window_round", bid, (40.0 * i + 6, 0.0, 4.5), (0.0, -1.0, 0.0), {"width": 1.2})
    prj._rebuild()
    b = prj.building(ids[0])
    b.solid = b.solid.transformed(np.array([[1, 0, 0, 0.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]]))
    calls = []
    real = outlines.triangulate_polygon
    monkeypatch.setattr(outlines, "triangulate_polygon", lambda poly: calls.append(1) or real(poly))
    mesh = prj._rebuild()
    assert 0 < len(calls) <= len(b.solid.faces)  # the other two buildings' triangles are kept
    assert set(np.unique(mesh.building_ids)) == set(ids)


def test_kept_triangles_cannot_be_spoiled():
    prj, bid = _windowed()
    s = prj.building(bid).solid
    v, f, owner = s.triangles()
    want = [a.copy() for a in (v, f, owner)]
    v[:] = 0.0
    f[:] = 0
    owner[:] = 0
    assert all(np.array_equal(a, b) for a, b in zip(s.triangles(), want))


def test_vertices_lying_on_an_edge_are_put_into_it_in_order():
    from postterra_sketchmapper.solid import Solid

    V = [(0, 0, 0), (4, 0, 0), (0, 4, 0),  # a triangle whose first edge runs along x from 0 to 4
         (3, 0, 0), (1, 0, 0), (2, -1, 0),  # a face with two corners on that edge (in the wrong order)
         (2.5, 2e-5, 0), (2.5, 3, 1), (2.5, 3, -1),  # a corner just too far off it
         (0.5, 5e-6, 0), (0.5, -3, 1), (0.5, -3, -1)]  # and one close enough
    s = Solid._cleaned(V, [[[0, 1, 2]], [[3, 4, 5]], [[6, 7, 8]], [[9, 10, 11]]])
    got = s.loop_points(0)
    assert np.allclose(got, [(0, 0, 0), (0.5, 5e-6, 0), (1, 0, 0), (3, 0, 0), (4, 0, 0), (0, 4, 0)])
    assert [len(f[0]) for f in s.faces[1:]] == [3, 3, 3]


def test_tidying_a_shape_with_thousands_of_edges_is_quick():
    import time

    from shapely.geometry import Point

    from postterra_sketchmapper.solid import Solid

    s = Solid.from_prism(Point(0, 0).buffer(20, quad_segs=250), 0.0, 9.0)  # 1000 sides: 6000 edges
    Solid._cleaned(s.vertices, s.faces)  # (the first one imports scipy.spatial)
    times = []
    for _ in range(3):
        t = time.perf_counter()
        out = Solid._cleaned(s.vertices, s.faces)
        times.append(time.perf_counter() - t)
    assert len(out.faces) == len(s.faces) and sorted(times)[1] < 0.15


def _apartment():
    from postterra_sketchmapper import design_buildings as db

    prj = Project()
    prj.new_scene()
    return db.place_building(prj, "apartment", (40.0, 0.0, 0.0), textured=False)[0].solid  # 80+ windows


def test_drawing_a_shape_again_works_nothing_out_again(monkeypatch):
    from postterra_sketchmapper.outlines import solid_mesh
    from postterra_sketchmapper.solid import Solid

    s = _apartment()
    first = solid_mesh(s)
    calls = []
    real = Solid.normal
    monkeypatch.setattr(Solid, "normal", lambda self, f: calls.append(f) or real(self, f))
    again = solid_mesh(s)
    assert not calls and all(np.array_equal(a, b) for a, b in zip(first, again))


def test_cutting_a_big_shape_into_triangles_is_quick():
    """Measured against the triangulation itself in the same run, so a busy computer slows both alike: all the
    other work per face (its outline, the corner look-up) was 8.5x that, now about 4.3x."""
    import time

    from postterra_sketchmapper.outlines import triangulate_polygon
    from postterra_sketchmapper.solid import Solid

    s = _apartment()
    want = s.triangles()
    polys = [s.polygon2d(f)[0] for f in range(len(s.faces))]
    polys = [p if p.is_valid else p.buffer(0) for p in polys]
    tri, bare = [], []
    for _ in range(5):
        solid_mod._FACE_TRIANGLES.clear()  # no face cut into triangles before
        fresh = Solid(s.vertices, s.faces)  # nothing kept yet
        t = time.perf_counter()
        got = fresh.triangles()
        tri.append(time.perf_counter() - t)
        t = time.perf_counter()
        for p in polys:
            if p.geom_type == "Polygon" and p.area > 1e-9:
                triangulate_polygon(p)
        bare.append(time.perf_counter() - t)
    assert all(np.array_equal(a, b) for a, b in zip(got, want))
    assert min(tri) < 6.5 * min(bare)


def _cut_calls(monkeypatch) -> list:
    """The list each cutting of a face into triangles adds to."""
    from postterra_sketchmapper import outlines

    calls = []
    real = outlines.triangulate_polygon
    monkeypatch.setattr(outlines, "triangulate_polygon", lambda poly: calls.append(1) or real(poly))
    return calls


def test_faces_cut_into_triangles_before_are_not_cut_again_in_a_new_shape(monkeypatch):
    from postterra_sketchmapper.solid import Solid

    prj, bid = _windowed()
    s = prj.building(bid).solid
    v, f, owner = s.triangles()
    n = 7  # the same faces with their corners numbered differently, as an edit makes them
    renumbered = Solid(np.vstack([np.zeros((n, 3)), s.vertices]), [[[i + n for i in loop] for loop in face]
                                                                     for face in s.faces])
    calls = _cut_calls(monkeypatch)
    v2, f2, owner2 = renumbered.triangles()
    assert not calls
    assert np.array_equal(v2[n:], v) and np.array_equal(f2, f + n) and np.array_equal(owner2, owner)


def test_a_push_pull_cuts_only_the_faces_it_changed_into_triangles(monkeypatch):
    prj, bid = _windowed()
    s = prj.building(bid).solid
    s.triangles()
    back = s.face_at((15.0, 10.0, 4.0), (0.0, 1.0, 0.0))  # the plain wall: its neighbours stretch, nothing else
    pushed = s.push_pull(back, 0.4)
    calls = _cut_calls(monkeypatch)
    pushed.triangles()
    assert len(pushed.faces) > 100 and 0 < len(calls) < 12


def test_triangles_made_from_kept_faces_match_cutting_every_face_again():
    from postterra_sketchmapper.solid import Solid

    prj, bid = _windowed()
    s = prj.building(bid).solid
    s.triangles()
    pushed = s.push_pull(s.face_at((6.0, 0.0, 2.0), (0.0, -1.0, 0.0)), 0.4)
    got = pushed.triangles()
    solid_mod._FACE_TRIANGLES.clear()
    want = Solid(pushed.vertices, pushed.faces).triangles()
    assert all(np.array_equal(a, b) for a, b in zip(got, want))


def test_a_push_pull_and_its_checks_work_out_face_directions_all_at_once(monkeypatch):
    prj, bid = _windowed()
    s = prj.building(bid).solid
    back = s.face_at((15.0, 10.0, 4.0), (0.0, 1.0, 0.0))
    calls = []
    real = solid_mod._newell
    monkeypatch.setattr(solid_mod, "_newell", lambda pts: calls.append(1) or real(pts))
    pushed = s.push_pull(back, 0.4)
    pushed.heights(), pushed.feature_edges()
    assert len(pushed.faces) > 100 and len(calls) < 30


def test_face_directions_worked_out_all_at_once_match_one_by_one():
    from postterra_sketchmapper.solid import Solid

    prj, bid = _windowed()
    s = prj.building(bid).solid
    tilted = s.transformed(np.array([[0.8, -0.6, 0, 1.0], [0.6, 0.8, 0, 2.0], [0, 0, 1, 0.5], [0, 0, 0, 1.0]]))
    for shape in (s, tilted, Solid(np.zeros((3, 3)), [[[0, 1, 2]]])):  # a face with no area looks up
        fresh = Solid(shape.vertices, shape.faces)
        one_by_one = []
        for f in range(len(fresh.faces)):
            n = solid_mod._newell(fresh.loop_points(f))
            one_by_one.append(n / np.linalg.norm(n) if np.linalg.norm(n) > 0 else np.array([0.0, 0.0, 1.0]))
        assert np.allclose(fresh.normals(), one_by_one, atol=1e-12)
        assert np.allclose(Solid(shape.vertices, shape.faces).normal(len(fresh.faces) - 1), one_by_one[-1])


def test_after_start_the_helper_thread_makes_every_material_picture(monkeypatch):
    from postterra_sketchmapper import design_materials as dm
    from postterra_sketchmapper import gui

    monkeypatch.setattr(dm, "_PATTERNS", {})
    thread = gui._load_later()
    thread.join(30)
    assert not thread.is_alive() and set(dm._PATTERNS) == set(dm.NAMES)
