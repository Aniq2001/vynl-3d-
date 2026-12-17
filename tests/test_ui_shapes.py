"""The Shapes panel (ui/shapes.py): tiles in groups, search, size / turn, the height kept with New height."""
import pytest
from PySide6 import QtCore, QtWidgets

from postterra_sketchmapper.modeling import SHAPES
from postterra_sketchmapper.ui.shapes import SHAPE_MIME, ShapesPanel, shape_pixmap


@pytest.fixture
def panel(qapp):
    new_h = QtWidgets.QDoubleSpinBox()
    new_h.setRange(0.5, 500)
    new_h.setValue(6.0)
    p = ShapesPanel(new_h)
    p.new_h = new_h
    yield p
    p.deleteLater()


def test_a_tile_for_every_shape_and_a_click_chooses_it(panel):
    assert [t.key for t in panel.tiles] == [k for k, _n, _g in SHAPES]
    got = []
    panel.chosen.connect(got.append)
    next(t for t in panel.tiles if t.key == "star").click()
    assert got == ["star"]
    assert all(not t.icon().isNull() for t in panel.tiles)


def test_search_shows_the_matching_shapes_together(panel):
    panel.show()
    assert panel.filter("circle") == 3  # Circle, Half circle, Quarter circle
    shown = [t.key for t in panel.tiles if t.isVisibleTo(panel)]
    assert shown == ["circle", "half", "quarter"]
    grid = panel._groups[1][1]
    assert [grid.itemAtPosition(0, c).widget().key for c in range(3)] == ["circle", "half", "quarter"]
    assert not panel._groups[0][0].isVisibleTo(panel)  # the Basic heading has nothing to show
    assert panel.filter("teapot") == 0 and panel.none.isVisibleTo(panel)
    assert panel.filter("") == len(SHAPES) and not panel.none.isVisibleTo(panel)


def test_size_turn_and_the_height_shared_with_new_height(panel):
    panel.size_box.setValue(20)
    panel.turn.setValue(45)
    assert panel.size_turn() == (20.0, 45.0)
    panel.height_box.setValue(9.5)
    assert panel.new_h.value() == 9.5
    panel.new_h.setValue(3.0)
    assert panel.height_box.value() == 3.0


def test_tile_pictures_leave_courtyards_clear(qapp):
    img = shape_pixmap("courtyard", "#E6F1FB", "#185FA5", size=40, dpr=1.0).toImage()
    assert img.pixelColor(20, 20).alpha() == 0  # the middle of the courtyard
    assert img.pixelColor(6, 20).alpha() > 200  # the building around it
    assert SHAPE_MIME.startswith("application/")
