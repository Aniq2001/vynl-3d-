"""The 3D view's hint chip: a pill of frosted glass in the view's lower-left corner that wraps long hints instead of
running off the edge, glides to its new size when the hint changes, and lets clicks through to the view."""
import pytest
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import motion
from postterra_sketchmapper.ui.viewchip import MARGIN, PAD_X, PAD_Y, ViewChip

LONG = ("Start · draw with Rectangle (R) or Polygon (L), open a scan, import a 3D model (Ctrl+I), or type a command "
        "below; HELP lists them all")


@pytest.fixture
def still(qapp):
    motion.set_enabled(False, remember=False)
    yield
    motion.set_enabled(True, remember=False)


@pytest.fixture
def moving(qapp):
    motion.set_enabled(True, remember=False)
    yield


def _chip(width=900, height=500, reserve=0):
    host = QtWidgets.QWidget()
    host.resize(width, height)
    host.show()
    chip = ViewChip(host)
    chip.set_area(QtCore.QRect(0, 0, width, height), reserve_right=reserve)
    QtWidgets.QApplication.processEvents()
    return host, chip


def test_no_hint_no_chip(still):
    host, chip = _chip()
    chip.show_text("")
    assert not chip.isVisible()


def test_a_hint_sits_in_the_lower_left_corner(still):
    host, chip = _chip()
    chip.show_text("Click a building to select it")
    QtWidgets.QApplication.processEvents()
    g = chip.geometry()
    assert chip.isVisible() and chip.text() == "Click a building to select it"
    assert g.left() == MARGIN and g.bottom() == host.height() - 1 - MARGIN
    assert g.height() < 40  # one line


def test_the_chip_keeps_to_the_part_of_the_window_it_is_given(still):
    host, chip = _chip()
    chip.set_area(QtCore.QRect(300, 0, 300, 400))  # the 3D view in the middle of three
    chip.show_text("Measure")
    g = chip.geometry()
    assert g.left() == 300 + MARGIN and g.bottom() == 399 - MARGIN


def test_a_long_hint_wraps_instead_of_running_off_the_view(still):
    host, chip = _chip(width=420, reserve=60)
    chip.show_text(LONG)
    g = chip.geometry()
    assert g.right() <= 420 - 1 - MARGIN - 60  # clear of the axes in the lower-right corner
    assert g.height() > 40  # more than one line
    one = QtWidgets.QLabel(LONG)
    assert one.sizeHint().width() > g.width()


def test_the_chip_lets_clicks_through_to_the_view(still):
    host, chip = _chip()
    assert chip.testAttribute(Qt.WA_TransparentForMouseEvents)


def test_a_new_hint_glides_the_chip_to_its_new_size(moving):
    host, chip = _chip()
    chip.show_text("Select")
    QTest.qWait(400)
    start = chip.geometry()
    chip.show_text("Click a building or a model to select it, then edit it with the tool rail")
    QTest.qWait(20)
    target = chip.target_geometry()
    assert chip.geometry() != target and target.width() > start.width()  # still on its way
    QTest.qWait(600)
    assert chip.geometry() == target


def test_the_glass_behind_the_chip_covers_where_it_is_and_where_it_is_going(still):
    host, chip = _chip()
    chip.show_text("Select")
    chip.show_text(LONG)
    slot = chip.slot()
    assert slot.contains(chip.geometry()) and slot.contains(chip.target_geometry())
    assert slot.left() == 0 and slot.width() == host.width()  # the whole width, for a chip that grows sideways
    assert slot.bottom() == host.height() - 1


def test_the_text_keeps_its_final_lines_while_the_chip_glides(moving):
    host, chip = _chip()
    chip.show_text("Select")
    QTest.qWait(400)
    text = "Click two corners on the ground to draw a new building · Esc cancels"
    chip.show_text(text)
    QTest.qWait(20)
    target = chip.target_geometry()
    assert chip.geometry().width() < target.width()  # the glass is still growing…
    r = chip.text_rect()
    assert r.width() == target.width() - 2 * PAD_X  # …but the text is already laid out at its final width
    assert r.height() <= chip.fontMetrics().height() + 1  # on one line, not wrapped into the narrow glass
    QTest.qWait(600)
    assert chip.text_rect() == QtCore.QRect(PAD_X, PAD_Y, target.width() - 2 * PAD_X, target.height() - 2 * PAD_Y)


def test_a_wrapped_hint_is_drawn_on_the_lines_it_was_measured_for(still):
    host, chip = _chip(width=420, reserve=60)
    chip.show_text(LONG)
    g, r = chip.geometry(), chip.text_rect()
    assert r.height() == g.height() - 2 * PAD_Y and r.width() <= g.width() - 2 * PAD_X
