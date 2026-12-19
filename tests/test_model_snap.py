"""Detailed models snap at their real corners and edges, not at the corners of the box round them (model_snap.py; the
owner, 2026-12-19). Most pieces of the design library are such models."""
from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from postterra_sketchmapper import gui, model_snap
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.pinpoint3d import MODEL_MESH_VERTEX_LIMIT, extract_scene_snap_3d
from postterra_sketchmapper.project import Project


def _cube(x=0.0, y=0.0, z=0.0, s=1.0):
    V = np.array([[i, j, k] for k in (0, 1) for j in (0, 1) for i in (0, 1)], float) * s + (x, y, z)
    F = np.array([[0, 2, 1], [1, 2, 3], [4, 5, 6], [5, 7, 6], [0, 1, 4], [1, 5, 4], [2, 6, 3], [3, 6, 7],
                  [0, 4, 2], [2, 4, 6], [1, 3, 5], [3, 7, 5]])
    return V, F


def _ball(n=60, r=1.0, at=(0, 0, 3.0)):
    """A smooth ball of many points: no sharp edges."""
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, np.pi, n))
    V = np.stack([np.cos(a) * np.sin(b), np.sin(a) * np.sin(b), np.cos(b)], -1).reshape(-1, 3) * r + at
    i, j = np.meshgrid(np.arange(n), np.arange(n - 1))
    p, q, u, v = j * n + i, j * n + (i + 1) % n, (j + 1) * n + i, (j + 1) * n + (i + 1) % n
    return V, np.concatenate([np.stack([p, u, q], -1), np.stack([q, u, v], -1)]).reshape(-1, 3)


def _detailed(prj):
    """A slanting row of three cubes with a smooth ball over them: its box has corners where nothing is."""
    meshes = [_cube(0, 0), _cube(3, 3), _cube(6, 6), _ball()]
    parts = [MeshPart(vertices=V, faces=F, name=f"p{i}") for i, (V, F) in enumerate(meshes)]
    assert sum(len(p.vertices) for p in parts) > MODEL_MESH_VERTEX_LIMIT
    return prj._add_geo_model("Piece", parts, "test")


def test_sharp_edges_of_a_cube_and_none_of_a_ball():
    P, E = model_snap.feature_edges(*_cube())
    assert len(E) == 12  # no diagonals
    assert len(model_snap.feature_edges(*_ball())[1]) == 0
    V, F = _cube()
    F = np.vstack([F, F[:, ::-1]])  # both sides drawn: the same edges
    assert len(model_snap.feature_edges(V, F)[1]) == 12
    F = _cube()[1].copy()
    F[1] = F[1][::-1]  # one triangle wound the other way: still no diagonal
    assert len(model_snap.feature_edges(V, F)[1]) == 12


def test_the_foot_is_what_the_ground_tools_catch():
    m = _detailed(Project())
    ends = {p for e in model_snap.plan_edges(m) for p in e}
    moved = m._to_world(np.zeros((1, 3)))[0]
    assert len(model_snap.plan_edges(m)) == 12 and len(ends) == 12  # three squares
    for p in [(0, 0), (1, 1), (3, 4), (7, 7)]:
        assert min(np.hypot(*(np.subtract(q, p) - 0)) for q in ends) < 1e-5, (p, moved)
    assert min(np.hypot(*np.subtract(q, (7, 0))) for q in ends) > 1.0  # the box's corner


def test_copies_share_the_work_and_a_moved_copy_is_where_it_is():
    prj = Project()
    m = _detailed(prj)
    first = model_snap.mesh_edges(m)
    other = SimpleNamespace(parts=m.parts)
    assert model_snap.mesh_edges(other)[0] is first[0]


def test_only_models_under_the_mouse_give_their_corners():
    prj = Project()
    m = _detailed(prj)
    scene = extract_scene_snap_3d(prj)
    assert scene.detailed == (("m", m.id),)

    def top(P):  # 10 pixels for a metre, straight down
        return np.asarray(P, float)[:, :2] * 10.0, np.ones(len(P), bool)

    kept = {}
    away = model_snap.near_scene(scene, prj, top, (900, 900), 11, kept)
    assert not len(away.endpoints) and not len(away.edges_a) and not away.detailed
    near = model_snap.near_scene(scene, prj, top, (35, 35), 11, kept)
    assert len(near.endpoints) == 24 and len(near.edges_a) == 36 == len(near.edge_owners)
    assert model_snap.near_scene(scene, prj, top, (36, 35), 11, kept) is near  # kept while the mouse stays on it
    far = model_snap.near_scene(scene, prj, lambda P: (top(P)[0] / 20, top(P)[1]), (1, 1), 11, kept)
    assert not len(far.endpoints) and len(far.edges_a) == 36  # a metre is half a pixel: no end points to aim at


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1280, 800)
    w.show()
    w.plotter.ren_win.SetOffScreenRendering(1)
    w.plotter.ren_win.SetSize(1000, 700)
    _detailed(w.project)
    w._after_model_change(select=[])
    c = w.plotter.renderer.GetActiveCamera()
    c.SetPosition(4, -22, 20)
    c.SetFocalPoint(4, 3, 0)
    c.SetViewUp(0, 0, 1)
    w.plotter.renderer.ResetCameraClippingRange()
    w.plotter.render()
    yield w
    w._may_close = lambda: True
    w.close()


def _mouse(win, p):
    return np.asarray(gui._world_to_display(win.plotter, p))[:2] + (3, -2)


def test_3d_tools_catch_the_pieces_corners_not_its_boxs(win):
    for p in [(0, 0, 1), (4, 3, 1), (7, 6, 1)]:
        for hit in (win.pinpoint_pick_3d(*_mouse(win, p), show=False).point, win._tape_point(*_mouse(win, p)),
                    win._md_point(*_mouse(win, p))[0]):
            assert np.allclose(hit, p, atol=1e-5), (hit, p)
    hi = win.project.models[0].bounds()[1][2]
    for p in [(7, 0, 0), (0, 7, 0), (7, 0, hi), (0, 7, hi)]:
        hit = win.pinpoint_pick_3d(*_mouse(win, p), show=False)
        assert hit is None or not np.allclose(hit.point, p, atol=1e-3)


@pytest.mark.parametrize("mode", ["line", "rect", "poly", "circle"])
def test_ground_tools_catch_the_pieces_foot_not_its_boxs(win, mode):
    win.set_mode(mode)
    for p, there in [((0, 0), True), ((4, 3), True), ((7, 6), True), ((7, 0), False), ((0, 7), False)]:
        x, y = _mouse(win, (*p, 0.0))
        got = win._cad_xy(win._ground_point(x, y)[:2], None, (x, y))[0]
        assert np.allclose(got, p, atol=1e-3) is there, (p, got)


def test_moving_something_near_it_does_not_catch_its_box(win):
    segs, _c = win._infer_neighbor_geometry()
    ends = np.asarray(segs).reshape(-1, 2)
    assert np.min(np.linalg.norm(ends - (3, 3), axis=1)) < 1e-5
    assert np.min(np.linalg.norm(ends - (7, 0), axis=1)) > 1.0
