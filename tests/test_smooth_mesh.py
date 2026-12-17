"""Smooth, Simplify and Soften on models (smooth_mesh.py)."""
import math

import numpy as np
import pytest
import trimesh

from postterra_sketchmapper import csg
from postterra_sketchmapper import smooth_mesh as sm
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.solid_ops import _closed


def model(prj, V, F, **kw):
    return prj._add_geo_model("Thing", [MeshPart(vertices=np.asarray(V, float), faces=np.asarray(F), name="x", **kw)], "")


def cube(prj, size=2.0, **kw):
    b = trimesh.creation.box((size,) * 3)
    return model(prj, b.vertices + size / 2, b.faces, **kw)


def volume(m):
    V, F = m.world_mesh()
    assert _closed(V, F) and trimesh.Trimesh(*_weld(V, F), process=False).is_winding_consistent
    return csg.mesh_volume(V, F)


def _weld(V, F):
    from postterra_sketchmapper.solid_ops import _welded

    return _welded(V, F)


def test_a_cube_becomes_round_in_steps_of_four():
    prj = Project()
    m = cube(prj)
    got = sm.smooth(prj, [m.id], 1)
    assert (got["before"], got["after"]) == (12, 48)  # six faces: 24 four-sided ones
    V = prj.model(m.id).world_mesh()[0]
    assert np.allclose(np.sort(np.unique(np.round(np.abs(V - 1).max(axis=1), 6))), [5 / 9, 0.75, 1.0])
    prj.undo()
    assert prj.model(m.id).triangles == 12
    sm.smooth(prj, [m.id], 4)
    m = prj.model(m.id)
    r = np.linalg.norm(m.world_mesh()[0] - 1, axis=1)
    assert m.triangles == 12 * 4 ** 4 and 2 < volume(m) < 8 and r.max() / r.min() < 1.1


def test_sharp_edges_stay_when_asked():
    prj = Project()
    m = cube(prj)
    sm.smooth(prj, [m.id], 2, keep_angle=30)
    assert volume(prj.model(m.id)) == pytest.approx(8)  # every edge folds by 90 degrees: only finer
    c = trimesh.creation.cylinder(1.0, 3.0, sections=12)
    m = model(prj, c.vertices, c.faces)
    sm.smooth(prj, [m.id], 2, keep_angle=45)  # the rims stay sharp, the wall gets round
    m = prj.model(m.id)
    V = m.world_mesh()[0]
    lo, hi = m.bounds()
    assert hi[2] - lo[2] == pytest.approx(3) and 8.2 < volume(m) < 3 * math.pi
    rim = V[np.abs(V[:, 2] - hi[2]) < 1e-9]
    assert np.linalg.norm(rim[:, :2], axis=1).max() > 0.95 and len(np.unique(np.round(rim, 6), axis=0)) > 48


def test_an_open_sheet_keeps_its_corners_only_when_asked():
    prj = Project()
    sheet = ([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0]], [[0, 1, 2], [0, 2, 3]])
    a, b = model(prj, *sheet), model(prj, *sheet)
    sm.smooth(prj, [a.id], 3)
    sm.smooth(prj, [b.id], 3, keep_angle=40)
    assert np.allclose(prj.model(b.id).bounds()[1], [4, 4, 0])
    assert np.linalg.norm(prj.model(a.id).world_mesh()[0] - [4, 4, 0], axis=1).min() > 0.3


def test_colours_and_pictures_stay_on_their_faces():
    prj = Project()
    b = trimesh.creation.box((2, 2, 2))
    up = b.face_normals[:, 2] > 0.9
    img = np.random.default_rng(0).integers(0, 255, (8, 8, 3)).astype(np.uint8)
    V = np.asarray(b.vertices)[np.asarray(b.faces)[~up]].reshape(-1, 3)  # every corner on its own, as files have them
    n = np.repeat(b.face_normals[~up], 3, axis=0)
    uv = np.where(np.abs(n[:, :1]) > 0.9, V[:, [1, 2]], np.where(np.abs(n[:, 1:2]) > 0.9, V[:, [0, 2]], V[:, [0, 1]]))
    m = prj._add_geo_model("Box", [
        MeshPart(vertices=V, faces=np.arange(len(V)).reshape(-1, 3), uv=uv / 2, image=img, color=(1, 1, 1), name="sides"),
        MeshPart(vertices=np.asarray(b.vertices), faces=np.asarray(b.faces)[up], color=(200, 0, 0), name="top")], "")
    sm.smooth(prj, [m.id], 2, keep_angle=30)
    m = prj.model(m.id)
    side, top = m.parts
    assert side.image is img and top.color == (200, 0, 0) and top.image is None and volume(m) == pytest.approx(8)
    assert len(top.faces) == 2 * 4 ** 2 and len(side.faces) == 5 * 2 * 4 ** 2
    W = m._to_world(side.vertices)
    ok = [any(np.allclose(t * 2, w[list(k)], atol=1e-6) for k in ((1, 2), (0, 2), (0, 1))) for t, w in zip(side.uv, W)]
    assert all(ok)


def test_a_building_becomes_a_smooth_model_with_its_materials():
    from shapely.geometry import box

    from postterra_sketchmapper.project import SurfaceTexture
    from postterra_sketchmapper.roofs import RoofSpec

    prj = Project()
    b = prj.add_building(box(0, 0, 8, 6), 3.0)
    prj.set_roof(b.id, RoofSpec(kind="gable"))
    g = prj.make_group([b.id], [], "House")
    img = np.zeros((4, 4, 3), np.uint8)
    prj.textures["walls"] = SurfaceTexture(img, 1.0, 1.0, "Brick")
    prj.build_3d()
    steps = len(prj._undo)
    got = sm.smooth(prj, [], 2, 30, bids=[b.id])
    m = prj.model(got["ids"][0])
    assert prj.buildings == [] and len(prj._undo) == steps + 1 and prj.group_items(g.id)[1] == {m.id}
    assert any(p.image is not None for p in m.parts) and len(m.parts) > 1
    lo, hi = m.bounds()
    assert lo[2] == pytest.approx(0) and hi[2] > 4
    prj.undo()
    assert len(prj.buildings) == 1 and prj.models == []
    with pytest.raises(ValueError):
        sm.smooth(prj, [], 2, 30, bids=[99])


def test_smooth_refuses_what_makes_no_sense():
    prj = Project()
    m = cube(prj)
    for bad in (0, 5, -1):
        with pytest.raises(ValueError):
            sm.smooth(prj, [m.id], bad)
    with pytest.raises(ValueError, match="Select a model"):
        sm.smooth(prj, [])
    s = trimesh.creation.icosphere(5)
    big = model(prj, s.vertices, s.faces)
    with pytest.raises(ValueError, match="fewer levels"):
        sm.smooth(prj, [big.id], 3)
    assert prj.model(big.id).triangles == len(s.faces) and not prj.can_undo


def test_simplify_to_a_share_or_a_number():
    prj = Project()
    s = trimesh.creation.icosphere(4, radius=3)
    m = model(prj, s.vertices, s.faces, color=(5, 6, 7))
    before = volume(m)
    got = sm.simplify(prj, [m.id], share=0.25)
    m2 = prj.model(m.id)
    assert got["before"] == 5120 and got["after"] == pytest.approx(1280, rel=0.02) and m2.parts[0].color == (5, 6, 7)
    assert volume(m2) == pytest.approx(before, rel=0.01)
    prj.undo()
    assert sm.simplify(prj, [m.id], target=500)["after"] <= 510
    for kw in ({"share": 0}, {"share": 1}, {"target": 3}, {"target": 10 ** 9}, {}):
        with pytest.raises(ValueError):
            sm.simplify(prj, [m.id], **kw)
    with pytest.raises(ValueError, match="as simple"):
        sm.simplify(prj, [cube(prj).id], share=0.9)


def test_simplify_leaves_open_edges_and_pictures_alone():
    prj = Project()
    x, y = np.meshgrid(np.linspace(0, 10, 41), np.linspace(0, 10, 41), indexing="ij")
    V = np.column_stack([x.ravel(), y.ravel(), (np.sin(x) * 0.2).ravel()])
    i = np.arange(41 * 41).reshape(41, 41)
    q = np.column_stack([i[:-1, :-1].ravel(), i[1:, :-1].ravel(), i[1:, 1:].ravel(), i[:-1, 1:].ravel()])
    F = np.vstack([q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
    img = np.zeros((4, 4, 3), np.uint8)
    m = model(prj, V, F, uv=V[:, :2] / 10, image=img)
    got = sm.simplify(prj, [m.id], share=0.3)
    p = prj.model(m.id).parts[0]
    W = prj.model(m.id)._to_world(p.vertices)
    assert got["after"] < 0.5 * len(F) and np.allclose(p.uv, W[:, :2] / 10, atol=1e-5) and p.image is img

    def rim(P):
        return {tuple(r) for r in np.round(P[(np.abs(P[:, :2] - 5) > 5 - 1e-9).any(axis=1)], 5)}

    assert rim(W) == rim(V)


def test_soften_is_saved_undone_copied_and_goes_with_the_model(tmp_path):
    prj = Project()
    m = cube(prj)
    assert sm.soften(prj, [m.id], 120) == 1 and prj.soft_models == {m.id: 120}
    assert sm.soften(prj, [m.id], 120) == 0
    _b, (c,) = prj.copy_items([], [m.id], 5, 0)
    assert prj.soft_models[c] == 120
    prj.save(tmp_path / "a.ptsm")
    assert Project.open(tmp_path / "a.ptsm").soft_models == prj.soft_models
    doc = dict(prj.to_dict(), soft_models=[[1, "x"], "no", [2, 999], [3, float("nan")], [4, True]])
    assert Project.from_dict(doc).soft_models == {2: 180.0}
    prj.remove_items([], [c])
    assert prj.soft_models == {m.id: 120}
    sm.soften(prj, [m.id], None)
    assert prj.soft_models == {}
    prj.undo()
    assert prj.soft_models == {m.id: 120}
    with pytest.raises(ValueError):
        sm.soften(prj, [m.id], 200)
