"""Khubaib, the scale figure who says hi in a new design: his picture and outline, putting him in (with and without
an undo step), save/open, the greeting, and the speech bubble widget."""
import numpy as np
import pytest
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from postterra_sketchmapper import khubaib as kb
from postterra_sketchmapper.project import Project


def _empty():
    prj = Project()
    prj.new_scene()
    return prj


def test_his_picture_and_outline_match(qapp):
    img = kb.picture()
    v, f, uv = kb._mesh()
    assert img.shape == (1074, 384, 3) and img.dtype == np.uint8
    assert 1.75 < v[:, 2].max() < 1.79 and abs(v[:, 2].min()) < 1e-9  # 1.77 m, feet on the ground
    assert np.allclose(v[:, 1], 0.0)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    assert (np.cross(b - a, c - a)[:, 1] < 0).all()  # every triangle faces the front (-y), none reversed
    # the mesh covers every coloured pixel of the picture (nothing of him is cut off) and little else
    h, w = img.shape[:2]
    mask = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(mask)
    for tri in f:
        d.polygon([(uv[i, 0] * w, (1 - uv[i, 1]) * h) for i in tri], fill=255)
    inside = np.asarray(mask) > 0
    coloured = np.abs(img.astype(int) - kb.INK).sum(axis=2) > 60
    assert coloured[~inside].sum() < 0.002 * coloured.sum()
    assert inside.sum() < 1.1 * (coloured.sum() + 0.25 * inside.sum())
    # his outline is one piece (the rolled plan and the hand in the pocket join him)
    assert isinstance(kb.outline(), Polygon)


def test_his_colours(qapp):
    img = kb.picture()

    def near(rgb, tol=12):
        return (np.abs(img.astype(int) - rgb).max(axis=2) <= tol).sum()

    assert near(kb.SHIRT) > 15000 and near(kb.TROUSERS) > 15000 and near(kb.SKIN) > 2000 and near(kb.HAIR) > 1500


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
    host.show()
    bubble.show()
    pic = bubble.grab().toImage()
    centre = QtGui.QColor(pic.pixel(bubble.width() // 2, 12 + kt.SpeechBubble.SHADOW))
    assert centre.lightness() > 240  # white inside
    QTest.mouseClick(bubble, QtCore.Qt.LeftButton, pos=QtCore.QPoint(bubble.width() // 2, bubble.height() // 3))
    assert not bubble.speaking and not bubble.isVisible()
    bubble.say("Hi", "again", ms=0)
    bubble.hide()  # out of sight when its time is up: it must not come back later
    bubble.close_bubble()
    assert not bubble.speaking
    host.close()
    host.deleteLater()  # gone before Python shuts down (a live widget then can crash the exit)
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)


def test_the_greeting_setting(qapp):
    from postterra_sketchmapper.ui import khubaibtools as kt

    assert kt.greets_new_designs()  # on until turned off
    kt.set_greets_new_designs(False)
    assert not kt.greets_new_designs()
    kt.set_greets_new_designs(True)
    assert kt.greets_new_designs()
