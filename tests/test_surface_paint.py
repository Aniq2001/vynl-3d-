"""Painting by hand on a face, a sticker or a model part: strokes, undo, and that it shows where it was painted."""
import numpy as np
import pytest
from shapely import box

from postterra_sketchmapper import surface_paint as sp
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec


def colour_of(prj, point, normal):
    """The colour the app draws at *point* on the surface looking along *normal*."""
    best = None
    for o in prj.model_objects():
        if o.uv is None or o.image is None:
            continue
        t = o.vertices[o.faces]
        a, e, g = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        n = np.cross(e, g)
        d2 = np.einsum("ij,ij->i", n, n)
        ok = d2 > 1e-18
        d = np.asarray(point, float) - a
        with np.errstate(all="ignore"):
            off = np.abs(np.einsum("ij,ij->i", d, n)) / np.sqrt(d2)
            u = np.einsum("ij,ij->i", np.cross(d, g), n) / d2
            v = np.einsum("ij,ij->i", np.cross(e, d), n) / d2
            face = np.einsum("ij,j->i", n, np.asarray(normal, float)) / np.sqrt(d2)
        hit = np.flatnonzero(ok & (off < 1e-6) & (u > -1e-9) & (v > -1e-9) & (u + v < 1 + 1e-9) & (face > 0.9))
        if len(hit):
            k = hit[0]
            uv = o.uv[o.faces[k]]
            q = (uv[0] + u[k] * (uv[1] - uv[0]) + v[k] * (uv[2] - uv[0])) % 1.0
            h, w = o.image.shape[:2]
            best = o.image[min(int((1 - q[1]) * h), h - 1), min(int(q[0] * w), w - 1), :3]
    return best


def test_strokes_soft_edge_opacity_eraser_and_undo():
    c = sp.Canvas(np.full((100, 200, 3), 200, np.uint8))
    c.start(50, 50, 20, (0, 0, 0), softness=0, opacity=0.5)
    c.to(150, 50)
    c.to(50, 50)  # back over it: no darker
    assert c.finish() and not c.finish()
    assert tuple(c.image[50, 100]) == (100, 100, 100) and tuple(c.image[70, 100]) == (200, 200, 200)
    assert c.image[40:61, 100, 0].min() == 100 and (c.image[:, 100, 0] < 200).sum() in (20, 21, 22)
    c.start(100, 50, 60, (255, 0, 0), softness=1.0)
    c.finish()
    row = c.image[50, 100:140, 1].astype(int)
    assert row[0] < 20 and np.all(np.diff(row[:31][row[:31] > 100]) >= 0)  # fades outwards
    c.start(100, 50, 30, erase=True, softness=0)
    c.finish()
    assert tuple(c.image[50, 100]) == (200, 200, 200)
    assert c.undo() and c.undo() and tuple(c.image[50, 100]) == (100, 100, 100)
    assert c.undo() and not c.undo() and (c.image == 200).all()
    assert c.redo() and tuple(c.image[50, 100]) == (100, 100, 100)
    c.start(-500, -500, 10)
    assert not c.finish() and c.can_redo  # off the picture: no step
    for _ in range(sp.KEEP_STROKES + 5):
        c.start(5, 5, 4)
        c.finish()
    assert len(c._undo) == sp.KEEP_STROKES


@pytest.fixture
def house():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(1000.3, 2000.7, 1010.3, 2008.7), 6.0)
    prj._rebuild()
    return prj, b.id


def dot(s, across, up, colour=(255, 0, 0), size=0.6):
    """Paint a dot *across*, *up* metres from the lower left corner of the face; returns the canvas."""
    c = sp.Canvas(s.image)
    ring = np.vstack(s.outline)
    px = s.pixels_per_metre
    c.start(ring[:, 0].min() + across * px, ring[:, 1].max() - up * px, size * px, colour, softness=0)
    c.finish()
    return c


def test_a_dot_lands_where_it_was_painted(house):
    prj, bid = house
    faces = sp.face_list(prj, bid)
    assert [r[0].split(" (")[0] for r in faces].count("South wall") == 1 and len(faces) == 6
    south = next(r for r in faces if r[0].startswith("South"))
    s = sp.face_surface(prj, bid, south[1])
    plain = tuple(s.image[0, 0])
    s.put(prj, dot(s, 2.0, 1.5).image)
    prj._rebuild()
    n = (0, -1, 0)
    assert tuple(colour_of(prj, (1002.3, 2000.7, 1.5), n)) == (255, 0, 0)
    assert tuple(colour_of(prj, (1002.55, 2000.7, 1.5), n)) == (255, 0, 0)
    for p in ((1002.7, 2000.7, 1.5), (1002.3, 2000.7, 1.9), (1008.3, 2000.7, 1.5), (1000.31, 2000.7, 0.01)):
        assert tuple(colour_of(prj, p, n)) == plain, p
    # painting on goes on from exactly what is there, as often as one likes
    for _ in range(3):
        again = sp.face_surface(prj, bid, south[1])
        assert again.size == s.size and again.image.shape == s.image.shape
        before = again.image.copy()
        again.put(prj, again.image)
        assert np.array_equal(sp.face_surface(prj, bid, south[1]).image, before)
    again.put(prj, dot(again, 8.0, 4.5, (0, 0, 255)).image)
    prj._rebuild()
    assert tuple(colour_of(prj, (1008.3, 2000.7, 4.5), n)) == (0, 0, 255)
    assert tuple(colour_of(prj, (1002.3, 2000.7, 1.5), n)) == (255, 0, 0)
    assert prj.building_face_textures[bid][south[1]].name == "Paint (painted)"
    for _ in range(5):
        prj.undo()
    assert not prj.building_face_textures.get(bid)


def test_on_tiles_and_on_a_roof(house):
    from postterra_sketchmapper.texturing import preset_texture

    prj, bid = house
    img, w, h = preset_texture("Brick")
    key = next(r[1] for r in sp.face_list(prj, bid) if r[0].startswith("East"))
    prj.set_face_texture(bid, key, img, w, h, name="Brick", include_merged=False)
    prj._rebuild()
    n = (1, 0, 0)
    spots = [(1010.3, 2000.7 + a, z) for a in np.linspace(0.2, 7.7, 12) for z in (0.4, 2.9, 5.5)]
    was = np.array([colour_of(prj, p, n) for p in spots], float)
    s = sp.face_surface(prj, bid, key)
    assert max(s.image.shape) <= sp.MAX_SIDE
    s.put(prj, dot(s, 4.0, 1.5).image)
    prj._rebuild()
    now = np.array([colour_of(prj, p, n) for p in spots], float)
    assert np.median(np.abs(now - was)) < 12  # the bricks are still where they were
    assert tuple(colour_of(prj, (1010.3, 2004.7, 1.5), n)) == (255, 0, 0)
    prj.set_roof(bid, RoofSpec(kind="gable"))
    prj._rebuild()
    slopes = [r for r in sp.face_list(prj, bid) if r[1].startswith("roof_solid:") and r[0].startswith("Roof")]
    assert len(slopes) == 2
    for label, key, nn, _a in slopes:
        s = sp.face_surface(prj, bid, key)
        s.put(prj, dot(s, 3.0, 1.0, (0, 255, 0)).image)
        prj._rebuild()
        f = next(x for x in sp.faces_of(prj, prj.building(bid)) if x.key == key)
        p = f.point(np.array([f.lo[0] + 3.0]), np.array([f.lo[1] + 1.0]))[0]
        assert tuple(colour_of(prj, p, nn)) == (0, 255, 0)


def test_move_turn_and_scale_what_is_on_the_face(house):
    prj, bid = house
    key = next(r[1] for r in sp.face_list(prj, bid) if r[0].startswith("South"))
    tile = np.zeros((64, 64, 3), np.uint8)
    tile[:, 32:] = 255
    prj.set_face_texture(bid, key, tile, 20.0, 20.0, include_merged=False)
    s = sp.face_surface(prj, bid, key)
    assert np.abs(s.placed().astype(int) - s.image).max() == 0

    def edge(img):  # where black turns white across the middle, metres from the face's middle
        row = img[img.shape[0] // 2, :, 0].astype(int)
        at = np.flatnonzero(np.diff((row > 127).astype(int)))
        ring = np.vstack(s.outline)
        return (at + 1 - ring[:, 0].mean()) / s.pixels_per_metre

    first = edge(s.image)
    assert np.allclose(edge(s.placed(across=-1.5)), first - 1.5, atol=0.06)
    assert np.allclose(edge(s.placed(scale=0.5)), (-5.3 / 2, first[0] / 2), atol=0.06)
    turned = s.placed(turn=90)
    assert (np.ptp(turned[:, :, 0].astype(int), axis=1) < 5).mean() > 0.9  # bands lie down now
    s.put(prj, s.placed(across=1.0))
    assert prj.face_texture_at(bid, face_key=key).tile_w == pytest.approx(s.size[0])


def test_stickers_and_model_parts(house, tmp_path):
    import trimesh

    prj, bid = house
    img = np.zeros((40, 80, 4), np.uint8)
    img[..., 3] = 128
    st = prj.add_sticker(img, (1005, 2000.7, 3), (0, -1, 0), 2.0)
    s = sp.sticker_surface(prj, 0)
    assert s.image.shape == (128, 256, 4)
    c = sp.Canvas(s.image)
    c.start(128, 64, 30, (9, 8, 7), softness=0)
    c.finish()
    s.put(prj, c.image)
    assert tuple(prj.stickers[0].image[64, 128]) == (9, 8, 7, 255) and prj.stickers[0].decal is not None
    prj.undo()
    assert prj.stickers[0].image.shape == (40, 80, 4) and st is not None
    trimesh.creation.box((2, 3, 4)).export(tmp_path / "b.stl")
    m = prj.import_model(tmp_path / "b.stl")
    with pytest.raises(ValueError, match="no picture yet"):
        sp.part_surface(prj, m.id, 0)
    from dataclasses import replace

    from postterra_sketchmapper.texturing import box_uv

    p = prj.model(m.id).parts[0]
    v, f, uv = box_uv(p.vertices, p.faces, 2.0, 2.0)
    prj.models = [replace(prj.model(m.id), parts=[replace(p, vertices=v, faces=f, uv=uv, image=img)])]
    assert sp.parts_with_pictures(prj.model(m.id)) == [0]
    s = sp.part_surface(prj, m.id, 0)
    assert s.outline and s.size[0] == pytest.approx(2.0, rel=1e-6)
    assert np.allclose(s.moved_uv(), s.uv)
    moved = s.moved_uv(across=0.25, scale=2.0)
    mid = (uv.min(axis=0) + uv.max(axis=0)) / 2
    assert np.allclose((mid + (0.25, 0) - mid) * 0 + s.moved_uv(across=0.25)[0] - s.uv[0], (-0.25, 0))
    s.put(prj, s.image, moved)
    assert np.allclose(prj.model(m.id).parts[0].uv, moved)


def test_gone_things_are_refused(house):
    prj, bid = house
    key = sp.face_list(prj, bid)[0][1]
    s = sp.face_surface(prj, bid, key)
    prj.delete_building(bid) if hasattr(prj, "delete_building") else setattr(prj, "buildings", [])
    with pytest.raises(ValueError, match="no longer"):
        s.put(prj, s.image)
    with pytest.raises(ValueError, match="no longer"):
        sp.face_surface(prj, bid, key)
    assert sp.face_list(prj, bid) == []


def test_the_window(qapp, house):
    from PySide6 import QtCore, QtGui
    from PySide6.QtTest import QTest

    from postterra_sketchmapper import gui
    from postterra_sketchmapper.ui.paint_box import PaintBox

    prj, bid = house
    win = gui.MainWindow()
    win.synchronous = True
    win._may_close = lambda *a: True
    try:
        win.project = prj
        win._after_model_change()
        assert not win.sf_paint()
        win._set_selection({bid}, set())
        win.plotter.camera_position = [(1005, 1970, 8), (1005, 2004, 3), (0, 0, 1)]
        rows = win.sf_surfaces()
        assert rows[0][0].startswith("South") and len(rows) == 6
        dlg = PaintBox(win, rows, win._sf_put)
        dlg.resize(960, 640)
        dlg.grab()  # draws
        v, key = dlg.view, dlg.surface.target[1]
        mid = QtCore.QPoint(v.width() // 2, v.height() // 2)
        QTest.mousePress(v, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, mid)
        QTest.mouseMove(v, mid + QtCore.QPoint(60, 0))
        QTest.mouseRelease(v, QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, mid + QtCore.QPoint(60, 0))
        h, w = dlg.canvas.image.shape[:2]
        assert tuple(dlg.canvas.image[h // 2, w // 2]) == (200, 30, 30) and dlg.dirty and dlg.undo_.isEnabled()
        painted = dlg.canvas.image.copy()
        assert dlg.apply() and not dlg.dirty
        assert tuple(colour_of(prj, (1005.35, 2000.7, 3.0), (0, -1, 0))) == (200, 30, 30)
        # the picture moved with the stroke on it, 2 m to the right; then back, stroke by stroke
        dlg.tool["move"].setChecked(True)
        dlg.across.setValue(2.0)
        k = dlg.surface.pixels_per_metre
        assert tuple(dlg.canvas.image[h // 2, int(w / 2 + 2 * k)]) == (200, 30, 30)
        assert tuple(dlg.canvas.image[h // 2, int(w / 2 - 0.5 * k)]) != (200, 30, 30)
        assert (dlg.canvas.clean == dlg.canvas.clean[0, 0]).all()  # the eraser still brings back the plain wall
        dlg.step(False)
        assert np.array_equal(dlg.canvas.image, painted) and dlg.across.value() == 0
        dlg.step(False)
        assert not dlg.undo_.isEnabled() and (dlg.canvas.image == dlg.canvas.image[0, 0]).all()
        dlg.step(True)
        assert np.array_equal(dlg.canvas.image, painted)
        # Alt+click takes the colour; the wheel comes closer to the mouse
        dlg.tool["brush"].setChecked(True)
        dlg.colour = (1, 2, 3)
        QTest.mouseClick(v, QtCore.Qt.LeftButton, QtCore.Qt.AltModifier, mid)
        QTest.keyRelease(v, QtCore.Qt.Key_Alt)  # else Qt holds it for the tests after this one
        assert dlg.colour == (200, 30, 30)
        at = QtCore.QPointF(100, 90)
        was = v.place(at)
        v.wheelEvent(QtGui.QWheelEvent(at, at, QtCore.QPoint(), QtCore.QPoint(0, 240), QtCore.Qt.NoButton,
                                       QtCore.Qt.NoModifier, QtCore.Qt.NoScrollPhase, False))
        assert np.allclose(v.place(at), was, atol=1e-6) and v.zoom > 1.4
        dlg.which.setCurrentIndex(1)  # what was painted is put on first
        assert not dlg.dirty and dlg.surface.target[1] != key
        dlg.sure = lambda: True
        dlg.reject()
        # a sticker
        st = prj.add_sticker(np.full((30, 60, 4), 255, np.uint8), (1005, 2000.7, 3), (0, -1, 0), 2.0)
        win._after_model_change()
        win._set_selection(set(), set())
        win.placed_list.setCurrentRow(0)
        assert win.current_sticker() is st
        dlg = PaintBox(win, win.sf_surfaces(), win._sf_put)
        assert dlg.surface.kind == "sticker" and not dlg.tool["move"].isEnabled()
        dlg._press(128, 64, False)
        dlg._release()
        dlg._ok()
        assert tuple(prj.stickers[0].image[64, 128, :3]) == (200, 30, 30)
    finally:
        win.close()
