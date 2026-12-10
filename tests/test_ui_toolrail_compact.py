"""The compact tool rail (smaller icons, tighter buttons), lying down in rows on the top or bottom edge, and the
movable tool bar that carries it."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from postterra_sketchmapper.ui import theme as th
from postterra_sketchmapper.ui.toolrail import RailBar, ToolRail


@pytest.fixture
def rail(qapp):
    owner = QtWidgets.QWidget()
    group = QtGui.QActionGroup(owner)
    tools = []
    for i in range(19):
        act = QtGui.QAction(f"Tool {i}", owner, checkable=True)
        group.addAction(act)
        tools.append(act)
    acts = tools[:6] + [None] + tools[6:13] + [None] + tools[13:]
    host = QtWidgets.QWidget()  # in the app the rail sits in a tool bar, not in a window of its own
    host.resize(1600, 1200)
    r = ToolRail(acts, bottom=[QtGui.QAction("Sun", owner, checkable=True)], parent=host)
    r.owner = owner
    host.show()
    _settle()
    yield r, tools
    host.close()
    host.deleteLater()
    owner.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)  # now, not inside a later test


def _settle():
    for _ in range(5):
        QtWidgets.QApplication.processEvents()


# --------------------------------------------------------------------------- compact sizes

def test_normal_icons_are_16_in_a_28_by_26_button(rail):
    r, _ = rail
    b = r.buttons()[0]
    assert b.iconSize() == QtCore.QSize(16, 16) and b.size() == QtCore.QSize(28, 26)


def test_small_is_14_and_large_stays_24(rail):
    r, _ = rail
    r.set_icon_size("small")
    assert r.buttons()[0].iconSize().width() == 14 and r.buttons()[0].width() == 26
    r.set_icon_size("large")
    assert r.buttons()[0].iconSize().width() == 24 and r.buttons()[0].height() == 34


def test_the_rail_is_narrow_with_normal_icons(rail):
    r, _ = rail
    _settle()
    assert r._sizes[1].width() <= 36  # was 48


def test_rail_corners_are_tighter():
    css = th._QSS.template
    assert "#ToolRail { background: $glass; border: 1px solid $glass_edge; border-radius: 12px; }" in css
    assert "border-radius: 7px" in css.split("#ToolRail QToolButton {")[1].split("}")[0]


def test_a_rail_closed_right_after_a_resize_leaves_no_broken_timer(qapp):
    """set_icon_size and set_labels move the pill on the next turn of the event loop: a rail deleted before then
    must not raise later (it broke whatever test ran next)."""
    from PySide6.QtTest import QTest

    owner = QtWidgets.QWidget()
    act = QtGui.QAction("Tool", owner, checkable=True)
    r = ToolRail([act])
    r.set_icon_size("large")
    r.set_labels(True)
    r.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)
    QTest.qWait(30)  # the waiting snaps run here
    owner.deleteLater()


# --------------------------------------------------------------------------- lying down (top or bottom edge)

def _lie_down(r):
    r.set_orientation(Qt.Horizontal)
    _settle()
    r.resize(r._sizes[1].width() + 10, r._sizes[1].height())
    _settle()


def test_lying_down_puts_every_button_in_one_row(rail):
    r, _ = rail
    _lie_down(r)
    tools = r.buttons()[:-1]
    assert r.lanes() == 1 and len({b.y() for b in tools}) == 1
    assert [b.x() for b in tools] == sorted(b.x() for b in tools)
    assert r.buttons()[-1].x() > tools[-1].x()  # the Sun at the far end


def test_the_lines_stand_up_when_the_rail_lies_down(rail):
    r, _ = rail
    _lie_down(r)
    assert all(line.width() == 1 and line.height() > 10 for line in r._lines)


def test_a_narrow_space_gets_two_rows(rail):
    r, _ = rail
    _lie_down(r)
    r.resize(r._sizes[1].width() - 60, r._sizes[2].height())
    _settle()
    assert r.lanes() == 2 and max(b.geometry().right() for b in r.buttons()) <= r.width()


def test_standing_up_again_gives_one_column(rail):
    r, _ = rail
    _lie_down(r)
    r.set_orientation(Qt.Vertical)
    _settle()
    r.resize(r._sizes[1].width(), r._sizes[1].height() + 20)
    _settle()
    assert r.orientation() == Qt.Vertical and r.columns() == 1
    assert len({b.x() for b in r.buttons()[:-1]}) == 1
    assert all(line.height() == 1 for line in r._lines)


def test_the_pill_follows_the_tool_lying_down(rail):
    r, tools = rail
    tools[9].setChecked(True)
    _lie_down(r)
    r.pill.snap()
    assert r.pill.widget.geometry() == r.buttons()[9].geometry()


def test_words_under_icons_still_fit_lying_down(rail):
    r, _ = rail
    r.set_labels(True)
    r.set_orientation(Qt.Horizontal)
    _settle()
    r.resize(1000, r._sizes[2].height())
    _settle()
    assert r.lanes() == 2 and max(b.geometry().right() for b in r.buttons()) <= r.width()


# --------------------------------------------------------------------------- the movable tool bar

def test_rail_bar_moves_floats_and_docks_anywhere(rail):
    r, _ = rail
    bar = RailBar("Tools", r)
    assert bar.isMovable() and bar.isFloatable() and bar.allowedAreas() == Qt.AllToolBarAreas
    assert bar.objectName() == "RailHolder" and not bar.toggleViewAction().isVisible()


def test_rail_bar_lays_its_rail_down_with_it(rail):
    r, _ = rail
    bar = RailBar("Tools", r)
    bar.orientationChanged.emit(Qt.Horizontal)
    assert r.orientation() == Qt.Horizontal
    bar.orientationChanged.emit(Qt.Vertical)
    assert r.orientation() == Qt.Vertical


def test_the_place_menu_offers_four_edges(rail):
    r, _ = rail
    bar, got = RailBar("Tools", r), []
    bar.placeWanted.connect(got.append)
    menu = bar.place_menu()
    edges = [a for a in menu.actions() if not a.isSeparator() and a.menu() is None]
    assert [a.text() for a in edges] == ["Left", "Top", "Right", "Bottom"]  # then the Animation choices
    edges[1].trigger()
    assert got == ["top"]


def test_the_grip_is_drawn_outside_the_rail(rail):
    r, _ = rail
    win = QtWidgets.QMainWindow()
    bar = RailBar("Tools", r)
    bar.retint_grip("#202020")
    win.addToolBar(Qt.LeftToolBarArea, bar)
    win.resize(400, 900)
    win.show()
    _settle()
    try:
        g = bar.grip_rect()
        assert not g.isEmpty() and not g.intersects(r.geometry())
        img = bar.grab().toImage()
        dpr = img.devicePixelRatio()
        assert any(img.pixelColor(int(x * dpr), int(y * dpr)).alpha() > 0
                   for x in range(g.left(), g.right()) for y in range(g.top(), g.bottom()))
    finally:
        win.close()
        win.deleteLater()


def test_set_place_marks_the_bar_for_its_padding(rail):
    r, _ = rail
    bar = RailBar("Tools", r)
    bar.set_place("top")
    assert bar.property("place") == "top"


def test_the_grip_is_only_our_six_dots(rail):
    """With the theme on, the style must not draw its own grip under ours (it showed as a faint second grip)."""
    r, _ = rail
    win = QtWidgets.QMainWindow()
    win.setStyleSheet(th.stylesheet("light"))
    bar = RailBar("Tools", r)
    win.addToolBar(Qt.LeftToolBarArea, bar)
    win.resize(400, 900)
    win.show()
    _settle()
    try:
        bar.retint_grip("#00000000")  # our dots invisible: anything left in the grip was drawn by the style
        g = bar.grip_rect()
        img = bar.grab().toImage()
        dpr = img.devicePixelRatio()
        base = img.pixelColor(int((g.left() + 1) * dpr), int((g.top() + 1) * dpr))
        drawn = sum(1 for x in range(g.left(), g.right() + 1) for y in range(g.top(), g.bottom() + 1)
                    if img.pixelColor(int(x * dpr), int(y * dpr)) != base)
        assert drawn == 0
    finally:
        win.close()
        win.deleteLater()
