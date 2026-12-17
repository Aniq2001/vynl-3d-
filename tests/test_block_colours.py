"""Theme studio > Colours > Blocks: plain blocks are white until a person picks other colours."""
import pytest
from PySide6 import QtWidgets

from postterra_sketchmapper.project import OLD_COLORS, Project
from postterra_sketchmapper.outlines import ROOF, WALL
from postterra_sketchmapper.ui import appearance as ap
from postterra_sketchmapper.ui import store

WHITE, RED, BLUE = (255, 255, 255), (200, 30, 20), (20, 60, 200)


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper.gui import MainWindow

    store.set_block_colours(walls=WHITE, roof=WHITE)
    w = MainWindow()
    w._may_close = lambda *a: True
    w.synchronous = True
    w.new_scene()
    yield w
    w.close()
    store.set_block_colours(walls=WHITE, roof=WHITE)


def _colours(w):
    return w.project.colors[WALL], w.project.colors[ROOF]


def test_a_new_block_is_white(win):
    assert Project().colors[WALL] == WHITE and Project().colors[ROOF] == WHITE and _colours(win) == (WHITE, WHITE)


def test_picking_colours_the_design_and_new_ones(win, monkeypatch):
    studio = win.open_theme_studio()
    from PySide6 import QtGui
    monkeypatch.setattr(QtWidgets.QColorDialog, "getColor", lambda *a, **k: QtGui.QColor(*RED))
    studio.findChild(QtWidgets.QPushButton, "block_walls").click()
    assert _colours(win) == (RED, WHITE) and win.wall_color.rgb == RED
    win.project.undo()
    assert _colours(win) == (WHITE, WHITE)  # one undo step
    win.new_scene()
    assert _colours(win) == (RED, WHITE)  # kept for new designs
    studio.findChild(QtWidgets.QPushButton, "block_white").click()
    assert _colours(win) == (WHITE, WHITE) and store.block_colours() == {"walls": WHITE, "roof": WHITE}
    assert ap.own_themes() == []  # no copy of the theme is made for it
    studio.close()


def test_undo_changes_puts_the_colours_back(win):
    win.project.colors[ROOF] = BLUE  # a design with its own roof colour
    studio = win.open_theme_studio()
    studio.set_block_colours(walls=RED, roof=RED)
    assert _colours(win) == (RED, RED)
    studio.undo_changes()
    assert _colours(win) == (WHITE, BLUE) and store.block_colours() == {"walls": WHITE, "roof": WHITE}
    studio.close()


def test_a_saved_design_keeps_its_colours(tmp_path):
    prj = Project()
    prj.colors.update(OLD_COLORS)
    prj.save(tmp_path / "old.ptsketch")
    assert Project.open(tmp_path / "old.ptsketch").colors[ROOF] == OLD_COLORS[ROOF]


def test_a_bad_saved_colour_is_white():
    store.settings().setValue("block_colour_walls", "#12")
    assert store.block_colours()["walls"] == WHITE
