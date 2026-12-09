"""Small screens (1366 x 768, or 1920 x 1080 at 125-150 %): the tool rail goes two by two when the window is short."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from postterra_sketchmapper.ui.toolrail import ToolRail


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
    host.resize(400, 1200)
    r = ToolRail(acts, bottom=[QtGui.QAction("Sun", owner, checkable=True)], parent=host)
    r.owner = owner
    host.show()
    yield r, tools
    host.close()
    host.deleteLater()
    owner.deleteLater()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.DeferredDelete)  # now, not inside a later test


def _settle():
    for _ in range(5):
        QtWidgets.QApplication.processEvents()


def test_a_short_window_gets_two_columns_and_a_tall_one_one(rail):
    r, tools = rail
    _settle()
    one, two = r._sizes[1], r._sizes[2]
    assert two.height() < one.height() * 0.65 and two.width() > one.width()
    assert r.minimumSizeHint().height() == two.height()  # so the window may be shorter than one column
    r.resize(two.width(), one.height() - 40)
    _settle()
    assert r.columns() == 2
    assert max(b.geometry().bottom() for b in r.buttons()) <= r.height()  # every button can be seen
    r.resize(one.width(), one.height() + 20)
    _settle()
    assert r.columns() == 1
    assert len({b.x() for b in r.buttons()[:-1]}) == 1  # one column again


def test_the_chosen_tool_keeps_its_pill_when_the_buttons_go_two_by_two(rail):
    r, tools = rail
    _settle()
    tools[9].setChecked(True)
    r.resize(r._sizes[2].width(), r._sizes[2].height() + 10)
    _settle()
    QtWidgets.QApplication.processEvents()
    r.pill.snap()
    assert r.columns() == 2
    assert r.pill.widget.geometry() == r.buttons()[9].geometry()


def test_bigger_icons_or_words_are_measured_again(rail):
    r, tools = rail
    _settle()
    before = r._sizes[1].height()
    r.set_icon_size("large")
    assert r._sizes[1].height() > before
    r.set_labels(True)
    assert r._sizes[2].width() > r._sizes[1].width()
