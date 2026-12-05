"""The Stickers on a photo window: open a photo of the building, drag four handles onto a wall's corners, add more
walls, save the picture."""
import numpy as np
import pytest
from PIL import Image
from PySide6 import QtCore
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui.photo_wrap_dialog import PhotoWrapDialog
from postterra_sketchmapper.walls import building_walls


def _red(w=40, h=20):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0] = 255
    img[..., 3] = 255
    return img


def _project(south=True, east=False):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 6), 5.0, base_z=0.0)
    if south:
        prj.add_sticker(_red(), (5.0, 0.0, 2.5), (0.0, -1.0, 0.0), width=4.0)  # u 3..7 of 10, z 1.5..3.5
    if east:
        prj.add_sticker(_red(), (10.0, 3.0, 2.5), (1.0, 0.0, 0.0), width=4.0)  # u 1..5 of 6
    return prj, b


def _wall(b, name):
    return next(w.index for w in building_walls(b.polygon) if w.name == name)


def _photo(tmp_path, size=(400, 300), name="house.jpg"):
    p = tmp_path / name
    Image.new("RGB", size, (128, 128, 128)).save(p)
    return str(p)


def _xy(points):
    return [(round(p.x(), 3), round(p.y(), 3)) for p in points]


def test_the_handles_start_as_a_rectangle_in_the_middle(qapp, tmp_path):
    prj, _b = _project()
    dlg = PhotoWrapDialog(prj)
    dlg.load_photo(_photo(tmp_path))
    # bottom-left, bottom-right, top-right, top-left at 25/75 % across and 30/80 % down
    assert _xy(dlg.canvas.corners()) == [(100, 240), (300, 240), (300, 90), (100, 90)]


def test_it_opens_on_the_chosen_wall_or_the_first_with_stickers(qapp):
    prj, b = _project(south=True, east=True)
    east, south = _wall(b, "East wall"), _wall(b, "South wall")
    assert PhotoWrapDialog(prj, b.id, south).wall.currentData() == south
    assert PhotoWrapDialog(prj).wall.currentData() == east  # East comes before South in the list
    assert "1 sticker" in PhotoWrapDialog(prj, b.id, south).wall.currentText()


def test_before_a_photo_it_asks_for_one(qapp):
    prj, _b = _project()
    dlg = PhotoWrapDialog(prj)
    assert "photo" in dlg.note.text().lower() and not dlg.add_btn.isEnabled() and not dlg.save_btn.isEnabled()


def test_a_wall_without_stickers_says_so(qapp, tmp_path):
    prj, _b = _project(south=False)
    dlg = PhotoWrapDialog(prj)
    dlg.load_photo(_photo(tmp_path))
    assert "no stickers" in dlg.note.text() and not dlg.add_btn.isEnabled() and not dlg.save_btn.isEnabled()


def test_the_result_is_the_photo_with_the_wall_on_it(qapp, tmp_path):
    prj, _b = _project()
    dlg = PhotoWrapDialog(prj)
    dlg.load_photo(_photo(tmp_path))
    out = dlg.result()
    assert out.size == (400, 300)
    r, g, _ = out.getpixel((200, 165))  # the middle of the wall: the sticker
    assert r > 150 and g < 110
    assert out.getpixel((10, 10)) == pytest.approx((128, 128, 128), abs=3)


def test_add_another_wall_keeps_the_earlier_one(qapp, tmp_path):
    prj, b = _project(south=True, east=True)
    dlg = PhotoWrapDialog(prj, b.id, _wall(b, "South wall"))
    dlg.load_photo(_photo(tmp_path))
    dlg.canvas.set_corners([QtCore.QPointF(*p) for p in [(20, 280), (180, 280), (180, 20), (20, 20)]])
    dlg.add_wall()
    assert _xy(dlg.canvas.corners()) == [(100, 240), (300, 240), (300, 90), (100, 90)]  # ready for the next wall
    dlg.wall.setCurrentIndex(dlg.wall.findData(_wall(b, "East wall")))
    dlg.canvas.set_corners([QtCore.QPointF(*p) for p in [(220, 280), (380, 280), (380, 20), (220, 20)]])
    out = dlg.result()
    assert out.getpixel((100, 150))[0] > 150 and out.getpixel((300, 150))[0] > 150


def test_dragging_a_handle_moves_that_corner(qapp, tmp_path):
    prj, _b = _project()
    dlg = PhotoWrapDialog(prj)
    dlg.resize(900, 700)
    dlg.show()
    dlg.load_photo(_photo(tmp_path))
    QTest.qWait(50)
    canvas = dlg.canvas
    seen = []
    canvas.cornersChanged.connect(lambda: seen.append(1))
    before = canvas.corners()
    at = canvas.to_widget(before[0]).toPoint()
    QTest.mousePress(canvas, Qt.LeftButton, Qt.NoModifier, at)
    QTest.mouseMove(canvas, at + QtCore.QPoint(30, 0))
    QTest.mouseRelease(canvas, Qt.LeftButton, Qt.NoModifier, at + QtCore.QPoint(30, 0))
    after = canvas.corners()
    assert after[0].x() > before[0].x() + 5 and after[1:] == before[1:] and seen
    dlg.close()


def test_the_window_saves_jpg_and_png(qapp, tmp_path):
    prj, _b = _project()
    dlg = PhotoWrapDialog(prj)
    dlg.load_photo(_photo(tmp_path))
    for name in ("out.png", "out.jpg"):
        dlg.save(str(tmp_path / name))
        with Image.open(tmp_path / name) as im:
            assert im.size == (400, 300) and im.mode == "RGB"
