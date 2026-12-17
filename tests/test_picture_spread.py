"""A picture over many faces and textures that run on round the corners: checked as the app draws them."""
import numpy as np
import pytest
from shapely import box

from postterra_sketchmapper import picture_spread as ps
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec


def ramp(h=64, w=256):
    """A picture whose red says how far right and green how far up it is (blue 77)."""
    x = np.tile((np.arange(w) + 0.5) / w, (h, 1))
    y = np.tile((1 - (np.arange(h) + 0.5) / h)[:, None], (1, w))
    return np.dstack([x * 255, y * 255, np.full((h, w), 77)]).round().astype(np.uint8)


def drawn(prj, want=lambda o: o.image is not None):
    """(points, normals, colours) sampled on the triangles as the app draws them (repeating pictures)."""
    P, N, C = [], [], []
    for o in prj.model_objects():
        if not want(o) or o.uv is None:
            continue
        for w in ((1 / 3, 1 / 3, 1 / 3), (0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8)):
            t, uv = o.vertices[o.faces], o.uv[o.faces]
            p = np.einsum("k,nkj->nj", w, t)
            q = np.einsum("k,nkj->nj", w, uv) % 1.0
            h, wd = o.image.shape[:2]
            C.append(o.image[np.minimum(((1 - q[:, 1]) * h).astype(int), h - 1), np.minimum((q[:, 0] * wd).astype(int), wd - 1), :3])
            n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
            N.append(n / np.linalg.norm(n, axis=1)[:, None])
            P.append(p)
    return np.vstack(P), np.vstack(N), np.vstack(C).astype(float)


@pytest.fixture
def street():
    prj = Project()
    prj.new_scene()
    for x0, x1, h in ((100.3, 110, 6), (112, 118, 9), (119, 130.3, 4)):
        prj.add_building(box(x0, 50.7, x1, 60), h)
    prj._rebuild()
    return prj


def test_a_picture_runs_across_three_fronts(street):
    ids = [b.id for b in street.buildings]
    assert ps.spread(street, ramp(), ps.look_from("front"), ids) == 3
    P, N, C = drawn(street, lambda o: o.image is not None and o.image[0, 0, 2] == 77)
    assert np.allclose(N, (0, -1, 0))
    assert np.allclose(C[:, 0], (P[:, 0] - 100.3) / 30 * 255, atol=3)
    assert np.allclose(C[:, 1], P[:, 2] / 9 * 255, atol=5)
    street.undo()
    assert not any(street.building_face_textures.values())


@pytest.mark.parametrize("view, axis, sign", [("back", 0, -1), ("right", 1, 1), ("left", 1, -1), ("top", 0, 1)])
def test_the_other_sides(street, view, axis, sign):
    ps.spread(street, ramp(), ps.look_from(view), [b.id for b in street.buildings])
    P, N, C = drawn(street, lambda o: o.image is not None and o.image[0, 0, 2] == 77)
    lo, hi = P[:, axis].min(), P[:, axis].max()
    full = {0: (100.3, 130.3), 1: (50.7, 60)}[axis]
    want = (P[:, axis] - full[0]) / (full[1] - full[0])
    assert np.allclose(C[:, 0], (want if sign > 0 else 1 - want) * 255, atol=6) and hi > lo
    assert np.allclose(N[:, 2], 1) if view == "top" else np.allclose(N[:, 2], 0)


def test_a_view_in_perspective_roofs_solids_models_and_chosen_faces(street, tmp_path):
    import trimesh

    prj = street
    prj.set_roof(prj.buildings[0].id, RoofSpec(kind="gable"))
    trimesh.creation.icosphere(subdivisions=2, radius=2).export(tmp_path / "ball.stl")
    m = prj.import_model(tmp_path / "ball.stl", position=(115, 45, 1))
    look = ps.look_of_camera((95, 20, 25), (115, 55, 2), (0, 0, 1))
    n = ps.spread(prj, ramp(), look, [b.id for b in prj.buildings], [m.id], fit="cover")
    prj._rebuild()
    P, N, C = drawn(prj, lambda o: o.image is not None and o.image[0, 0, 2] == 77)
    assert n >= 10
    q = look.places(P)
    # one straight rule for all of them, however they stand
    for k in (0, 1):
        A = np.column_stack([q[:, k], np.ones(len(q))])
        fit, *_ = np.linalg.lstsq(A, C[:, k], rcond=None)
        assert np.abs(A @ fit - C[:, k]).max() < 9, k
        assert fit[0] > 0
    ball = prj.model(m.id)
    assert len(ball.parts) == 2 and sum(len(p.faces) for p in ball.parts) == 320
    prj.undo()
    assert len(prj.model(m.id).parts) == 1
    b = prj.buildings[1]
    assert ps.spread(prj, ramp(), ps.look_from("front"), [b.id], faces={b.id: ["wall:0:0", "roof:0"]}, every=True) == 2


def test_what_cannot_be_done_is_said(street):
    with pytest.raises(ValueError, match="looks that way"):
        ps.spread(street, ramp(), ps.look_from("front"), [])
    with pytest.raises(ValueError, match="behind you"):
        ps.spread(street, ramp(), ps.look_of_camera((115, 55, 2), (115, 90, 2), (0, 0, 1)), [b.id for b in street.buildings],
                  every=True)
    with pytest.raises(ValueError, match="no picture"):
        ps.wrap_walls(street, [street.buildings[0].id])
    with pytest.raises(ValueError, match="walls"):
        ps.wrap_walls(street, [], ramp())
    assert not any(street.building_face_textures.values())


@pytest.mark.parametrize("solid", [False, True])
def test_a_texture_runs_on_round_the_corners(solid):
    prj = Project()
    prj.new_scene()
    court = box(3, 3, 12, 10).difference(box(5, 5, 8, 8))
    b = prj.add_building(court, 6.0)
    if solid:
        from postterra_sketchmapper.solid import Solid

        nb = prj.building(b.id)
        import dataclasses

        prj.buildings = [dataclasses.replace(nb, solid=Solid.from_prism(nb.polygon, nb.base_z, nb.roof_z))]
    prj._rebuild()
    assert ps.wrap_walls(prj, [b.id], ramp(), (3.0, 2.0), "Bricks", close=True, storey=3.0, rows=2) == 8
    P, N, C = drawn(prj, lambda o: o.image is not None)
    from shapely.geometry import Point
    from shapely.geometry.polygon import orient

    poly = orient(prj.building(b.id).polygon, 1.0)
    for ring in (poly.exterior, *poly.interiors):
        on = np.array([ring.distance(Point(p[:2])) < 1e-6 for p in P])
        tile = ring.length / round(ring.length / 3.0)
        around = np.array([ring.project(Point(p[:2])) for p in P[on]])
        want = around / tile % 1.0 * 255
        off = np.abs(want - C[on, 0])
        assert np.minimum(off, 255 - off).max() < 4 and on.sum() > 20
    up = P[:, 2] / 1.5 % 1.0 * 255
    off = np.abs(up - C[:, 1])
    assert np.minimum(off, 255 - off).max() < 5
    again = ps.wall_texture(prj, b.id)
    assert again.name == "Bricks" and ps.wrap_walls(prj, [b.id]) == 8


def test_in_the_window(qapp, tmp_path):
    from PIL import Image

    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui.picture_tools import SpreadBox, WrapBox

    win = gui.MainWindow()
    win.synchronous = True
    win._may_close = lambda *a: True
    try:
        prj = win.project
        b = prj.add_building(box(0, 0, 10, 8), 6.0)
        win._after_model_change()
        assert not win.ps_spread(ramp()) and not win.ps_wrap()  # nothing selected
        win._set_selection({b.id}, set())
        assert win.ps_spread(ramp(), "front") and list(prj.building_face_textures[b.id]) == ["wall:0:3"] or \
            len(prj.building_face_textures[b.id]) == 1
        win.plotter.camera_position = [(-20, -20, 15), (5, 4, 3), (0, 0, 1)]
        assert win.ps_spread(ramp(), "view") and len(prj.building_face_textures[b.id]) == 3
        assert win.ps_wrap(image=ramp(), tile=(2, 2), name="Tiles")
        Image.fromarray(ramp()).save(tmp_path / "p.png")
        dlg = SpreadBox(win)
        assert not dlg.ok.isEnabled()
        dlg.choose(str(tmp_path / "p.png"))
        assert dlg.ok.isEnabled() and dlg.choices()["name"] == "p" and dlg.choices()["view"] == "front"
        w = WrapBox(win, ps.wall_texture(prj, b.id))
        assert w.ok.isEnabled() and w.choices()["name"] == "Tiles" and w.choices()["storey"] is None
        with pytest.raises(RuntimeError, match="front, back"):
            win._ps_typed("sideways")
    finally:
        win.close()
