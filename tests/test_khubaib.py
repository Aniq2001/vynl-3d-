"""Khubaib, the scale figure who says hi in a new design: his picture and outline, putting him in (with and without
an undo step), save/open, the greeting, and the speech bubble widget."""
import numpy as np
import pytest
from PIL import Image, ImageDraw
from scipy import ndimage
from shapely.geometry import Point, Polygon

from postterra_sketchmapper import khubaib as kb
from postterra_sketchmapper.project import Project


def _empty():
    prj = Project()
    prj.new_scene()
    return prj


def test_his_picture_and_outline_match(qapp):
    img = kb.picture()
    v, f, uv = kb._mesh()
    h, w = img.shape[:2]
    assert img.dtype == np.uint8 and img.shape[2] == 3 and 1100 < h < 1200 and 290 < w < 360  # the drawing, cropped
    assert 1.75 < v[:, 2].max() < 1.79 and abs(v[:, 2].min()) < 1e-9  # 1.77 m, feet on the ground
    assert np.allclose(v[:, 1], 0.0)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    assert (np.cross(b - a, c - a)[:, 1] < 0).all()  # every triangle faces the front (-y), none reversed
    # the mesh covers all of him (nothing cut off) and little of the paper round him
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    for tri in f:
        d.polygon([(uv[i, 0] * w, (1 - uv[i, 1]) * h) for i in tri], fill=255)
    inside = np.asarray(mask) > 0
    him = kb.cutout()[1]
    assert him.shape == (h, w) and him[~inside].sum() < 0.002 * him.sum()
    assert inside.sum() < 1.05 * him.sum()
    # one piece (the ruler and the hand in the pocket join him); the gap between his legs is open
    shape = kb.outline()
    assert isinstance(shape, Polygon)
    assert not shape.contains(Point(0.0, 150.0)) and shape.contains(Point(-8.0, 150.0)) and shape.contains(Point(8.0, 150.0))
    # he stands on his soles, feet either side of x = 0: the grey ground shadow drawn under him is not part of him
    feet = v[v[:, 2] < 0.03]
    assert abs(feet[:, 0].min() + feet[:, 0].max()) < 0.03 and np.ptp(feet[:, 0]) < 0.40


def test_his_look_is_the_postterra_drawing(qapp):
    img = kb.picture()
    him = kb.cutout()[1]

    def near(rgb, tol=10, where=None):
        hit = np.abs(img.astype(int) - rgb).max(axis=2) <= tol
        return int(hit[him if where is None else where].sum())

    # navy PostTerra polo, khaki chinos, skin, blue-grey trainers on light soles, the ruler in his hand
    assert near(kb.SHIRT) > 15000 and near(kb.TROUSERS) > 30000 and near(kb.SKIN) > 3000
    assert near(kb.SHOE) > 1500 and near(kb.SOLE, 6) > 300 and near(kb.RULER, 6) > 1000
    # no paper left round him: his edge pixels are his own colours, not half white, so no pale fringe in the view
    lo = img.min(axis=2)
    assert (lo[~him] < 250).all()
    rim = him & ~ndimage.binary_erosion(him)
    # an edge pixel at least half way from the colour well inside him next to it to white is half paper
    _, (iy, ix) = ndimage.distance_transform_edt(~ndimage.binary_erosion(him, iterations=6), return_indices=True)
    inner = img[iy, ix].astype(int)
    half = (img.astype(int) >= inner + 0.5 * (255 - inner) + 4).all(axis=2)
    light_parts = (np.abs(img.astype(int) - kb.SOLE).max(axis=2) <= 6) | (np.abs(img.astype(int) - kb.RULER).max(axis=2) <= 12)
    assert (rim & half & ~light_parts).sum() < 20, (rim & half & ~light_parts).sum()  # was 51 at the gap by his legs


def test_a_new_design_starts_with_him_and_no_undo_step(qapp):
    prj = _empty()
    g, m = kb.add_figure(prj, position=(*kb.SPOT, 0.0), undo=False)
    assert not prj.can_undo
    assert [x.source for x in prj.models] == [kb.SOURCE] and m.name == "Khubaib"
    d = prj.definition(g.definition)
    assert d.name == "Khubaib" and d.face_camera and d.shadows_face_sun and d.attributes["type"] == kb.KIND
    assert np.allclose(g.matrix[:3, 3], (-2.0, -1.0, 0.0)) and g.models == [m.id]
    assert np.allclose(kb.head_point(m)[:3], (-2.0, -1.0, kb.HEAD_TOP + 0.12))
    lo, hi = m.bounds()
    assert np.isclose(lo[2], 0.0) and 1.75 < hi[2] < 1.79
    assert kb.figures(prj) == [m]


def test_adding_him_is_one_undo_step_and_reuses_his_component(qapp):
    prj = _empty()
    prj.add_building(Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]), 6.0)
    g, m = kb.add_figure(prj)
    assert np.allclose(g.matrix[:3, 3], (-2.0, -1.0, 0.0))  # front-left of the building
    assert prj.undo() and not kb.figures(prj) and not prj.definitions and len(prj.buildings) == 1
    assert prj.redo() and len(kb.figures(prj)) == 1
    g = prj.groups[0]
    prj.remove_items([], list(g.models))  # Delete on him: his copy goes with his model
    assert not kb.figures(prj) and len(prj.definitions) == 1  # his component stays in the list
    g2, m2 = kb.add_figure(prj, position=(5.0, -3.0, 0.0))
    assert len(prj.definitions) == 1 and g2.definition == "Khubaib"
    assert m2 is not None and m2.source == kb.SOURCE and np.allclose(m2.matrix[:3, 3], (5.0, -3.0, 0.0))
    assert prj.undo() and not kb.figures(prj)


def test_save_and_open_keep_him(qapp, tmp_path):
    prj = _empty()
    kb.add_figure(prj, undo=False)
    path = tmp_path / "with_khubaib.ptsm"
    prj.save(str(path))
    back = Project.open(str(path))
    found = kb.figures(back)
    assert len(found) == 1 and found[0].name == "Khubaib"
    part = found[0].parts[0]
    assert np.array_equal(part.image[..., :3], kb.picture()) and (part.image[..., 3:] == 255).all()
    assert np.allclose(part.vertices, kb.mesh_part().vertices)
    d = back.definitions[0]
    assert d.face_camera and d.attributes.get("type") == kb.KIND and back.groups[0].definition == d.name


def test_the_greeting_follows_the_time_of_day():
    assert kb.greeting(8)[0].startswith("Hi! I'm Khubaib")
    assert kb.greeting(8)[1].startswith("Good morning")
    assert kb.greeting(14)[1].startswith("Good afternoon")
    assert kb.greeting(21)[1].startswith("Good evening") and kb.greeting(2)[1].startswith("Good evening")


def test_the_speech_bubble(qapp, monkeypatch):
    import shiboken6
    from PySide6 import QtCore, QtGui, QtWidgets
    from PySide6.QtTest import QTest

    from postterra_sketchmapper.ui import khubaibtools as kt

    monkeypatch.setattr(kt.motion, "enabled", lambda: False)
    host = QtWidgets.QWidget()
    host.resize(900, 600)
    bubble = kt.SpeechBubble(host)
    assert not bubble.speaking and not bubble.isVisible()
    bubble.say(*kb.greeting(10), ms=0)
    assert bubble.speaking and "Khubaib" in bubble.accessibleName()
    assert 200 < bubble.width() <= kt.SpeechBubble.MAX_W + 60 and 90 < bubble.height() < 320
    tip = bubble.tip()
    assert tip.y() >= bubble.height() - 3 and tip.x() < bubble.width() / 3  # the tail points down at his head
    bubble.move(QtCore.QPoint(300, 400) - tip)
    pic = bubble.grab().toImage()
    centre = QtGui.QColor(pic.pixel(bubble.width() // 2, 12 + kt.SpeechBubble.SHADOW))
    assert centre.lightness() > 240  # white inside
    QTest.mouseClick(bubble, QtCore.Qt.LeftButton, pos=QtCore.QPoint(bubble.width() // 2, bubble.height() // 3))
    assert not bubble.speaking and not bubble.isVisible()
    bubble.say("Hi", "again", ms=0)
    bubble.hide()  # out of sight when its time is up: it must not come back later
    bubble.close_bubble()
    assert not bubble.speaking
    shiboken6.delete(host)  # gone now: a widget left for Python's shutdown can crash the exit


def test_the_greeting_setting(qapp):
    from postterra_sketchmapper.ui import khubaibtools as kt

    assert kt.greets_new_designs()  # on until turned off
    kt.set_greets_new_designs(False)
    assert not kt.greets_new_designs()
    kt.set_greets_new_designs(True)
    assert kt.greets_new_designs()
