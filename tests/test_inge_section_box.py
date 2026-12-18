"""The Section Box as IngeTrazo's (ui/section_box_part.py)."""
import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from shapely.geometry import Polygon

from test_click_drags import move, no_snap, win  # noqa: F401
from test_erase_edges import aim, px

from postterra_sketchmapper import batch5 as b5
from postterra_sketchmapper.ui import section_box_part as sbp


@pytest.fixture
def two(win):
    prj = win.project
    a = prj.add_building(Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]), 6.0)
    b = prj.add_building(Polygon([(20, 0), (24, 0), (24, 4), (20, 4)]), 3.0)
    win._after_model_change(select=[])
    aim(win, (30, -30, 20), (12, 4, 3))
    no_snap(win)
    return a, b


def test_the_ray_meets_the_front_face_or_the_one_ahead():
    box = {"lo": [0, 0, 0], "hi": [10, 8, 6], "on": True}
    assert sbp.face_hit(box, (5, -10, 3), (0, 1, 0)) == 2  # from outside: the face it goes in by (low y)
    assert sbp.face_hit(box, (5, 4, 3), (0, 1, 0)) == 3  # from inside: the face ahead (high y)
    assert sbp.face_hit(box, (5, -10, 30), (0, 1, 0)) is None
    new = sbp.box_around([0, 0, 0], [10, 8, 6])
    assert new["lo"] == pytest.approx([-0.5, -0.5, -0.5]) and new["hi"] == pytest.approx([10.5, 8.5, 6.5])
    assert sbp.box_around([0, 0, 0], [0.1, 0.1, 0.1])["lo"][0] == pytest.approx(-0.01)


def test_a_new_box_round_the_selection_and_the_one_there_taken_up(win, two):
    a, b = two
    win._tool_chosen("sectionbox")  # nothing selected: round the whole model
    assert win.section_box()["hi"][0] == pytest.approx(24 + 0.05 * 24)
    win._ext_finish()
    win._tool_chosen("sectionbox")  # again: the same box, not a new one
    assert win.section_box()["hi"][0] == pytest.approx(24 + 0.05 * 24)
    win._ext_finish()
    win._set_selection({b.id}, set())
    win._tool_chosen("sectionbox")  # something selected: a new box round it
    box = win.section_box()
    assert box["lo"][0] == pytest.approx(20 - 0.2) and box["hi"][2] == pytest.approx(3 + 0.2)
    assert win._selection() == ([], [])
    assert "sbox_arrows" in win.plotter.actors


def test_a_face_drags_by_itself_and_a_typed_number_goes_out_before_any_move(win, two):
    win._tool_chosen("sectionbox")
    box = win.section_box()
    c = b5.face_centre(box, 1)
    on_face = c + np.array([0, 3.0, 1.5])  # on the high-x face, well away from its grip
    assert win._sb_grip_at(*px(win, on_face)) == 1
    move(win, px(win, on_face))
    assert "sbox_face" in win.plotter.actors  # the face under the mouse is lit
    assert win.click_at(*px(win, on_face)) and win._sb_move["face"] == 1
    assert win._su_draw_typed("2")  # before any movement: out
    assert win.section_box()["hi"][0] == pytest.approx(box["hi"][0] + 2)
    box = win.section_box()
    win.click_at(*px(win, b5.face_centre(box, 1)))
    move(win, px(win, b5.face_centre(box, 1) - np.array([3.0, 0, 0])))
    assert any(k.startswith("sbox_label") for k in win.plotter.actors)  # the distance at the face
    assert win._su_draw_typed("-50cm")  # the drag goes in; minus turns it round: out 0.5
    assert win.section_box()["hi"][0] == pytest.approx(box["hi"][0] + 0.5)


def test_tab_ends_and_the_switch_without_a_box_says_so(win, two):
    win._tool_chosen("sectionbox")
    QtWidgets.QApplication.sendEvent(win.plotter.interactor,
                                     QtGui.QKeyEvent(QtCore.QEvent.KeyPress, QtCore.Qt.Key_Tab, QtCore.Qt.NoModifier))
    assert win.click_mode == "select" and win.section_box() is not None
    assert win.remove_section_box()
    assert not win._sb_switch(True)
    assert win.statusBar().currentMessage() == sbp.NO_BOX and win.click_mode == "select"


def test_an_empty_model_has_nothing_to_box(win):
    win._tool_chosen("sectionbox")
    assert win.section_box() is None and win.statusBar().currentMessage() == sbp.EMPTY
