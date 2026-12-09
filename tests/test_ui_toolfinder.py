"""The top bar's "Find a tool…" box: every tool and ☰ command, matched by words in any order (names before tooltips),
run with Enter or a click, and a popup that never takes the keyboard from the box."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import theme as th
from postterra_sketchmapper.ui.toolfinder import KEY_ROLE, MAX_ROWS, WHERE_ROLE, FindBox, collect, rank


def _act(owner, text, tip="", enabled=True, fired=None):
    a = QtGui.QAction(text, owner)
    if tip:
        a.setToolTip(tip)
    a.setEnabled(enabled)
    a.fired = 0

    def hit(*_):
        a.fired += 1
    a.triggered.connect(hit)
    return a


@pytest.fixture
def menu(qapp):
    owner = QtWidgets.QWidget()
    m = QtWidgets.QMenu("Menu", owner)
    acts = {}
    f = m.addMenu("&File")
    for t in ("New model…", "Open project…"):
        acts[t] = _act(owner, t)
        f.addAction(acts[t])
    tools = m.addMenu("&Tools")
    for t, tip in (("Rectangle", "Click two corners on the ground"), ("Push/Pull", "Drag a roof up or down"),
                   ("Stairs", "steps up a storey"), ("Steps", ""),
                   ("Designs…", "ready buildings, stairs, doors")):
        a = _act(owner, t, tip)
        tools.addAction(a)
        acts[t] = a
    view = m.addMenu("&View")
    cam = view.addMenu("Camera")
    acts["Orbit"] = _act(owner, "Orbit", "Drag to orbit")
    cam.addAction(acts["Orbit"])
    edit = m.addMenu("&Edit")
    acts["Paste"] = _act(owner, "Paste", enabled=False)
    edit.addAction(acts["Paste"])
    acts["Shapes"] = _act(owner, "Shapes", "ready building shapes")
    m.owner = owner
    yield m, acts
    owner.deleteLater()


@pytest.fixture
def entries(menu):
    m, acts = menu
    return collect(m, [(acts["Shapes"], "Tool")])


@pytest.fixture
def box(menu, qapp):
    m, acts = menu
    leave = QtWidgets.QWidget()
    b = FindBox()
    b.set_source(lambda: collect(m, [(acts["Shapes"], "Tool")]))
    b.set_leave_to(leave)
    host = QtWidgets.QWidget()
    lay = QtWidgets.QHBoxLayout(host)
    lay.addWidget(b)
    host.show()
    b.setFocus()
    yield b
    b.popup.hide()
    host.close()
    host.deleteLater()
    leave.deleteLater()


# --------------------------------------------------------------------------- collect and rank

def test_every_word_must_match_in_any_order(entries):
    assert [e.name for e in rank(entries, "model new")] == ["New model…"]


def test_tooltip_words_find_a_command(entries):
    assert [e.name for e in rank(entries, "door")] == ["Designs…"]  # "doors" is only in its tip


def test_name_matches_come_before_tooltip_matches(entries):
    assert [e.name for e in rank(entries, "step")] == ["Steps", "Stairs"]  # Stairs is first in the menu


def test_where_names_the_section_and_submenu(entries):
    assert next(e for e in entries if e.name == "Orbit").where == "View › Camera"
    assert next(e for e in entries if e.name == "Rectangle").where == "Tools"
    assert next(e for e in entries if e.name == "Shapes").where == "Tool"


def test_each_command_appears_once(menu):
    m, acts = menu
    got = collect(m, [(acts["Rectangle"], "Tool"), (acts["Shapes"], "Tool")])
    assert [e.name for e in got].count("Rectangle") == 1


def test_an_empty_search_finds_nothing(entries):
    assert rank(entries, "") == [] and rank(entries, "   ") == []


# --------------------------------------------------------------------------- the box

def test_enter_runs_the_first_match_and_clears_the_box(box, menu):
    _, acts = menu
    QTest.keyClicks(box, "push")
    assert box.popup.isVisible() and box.results()[0].name == "Push/Pull"
    QTest.keyClick(box, Qt.Key_Return)
    assert acts["Push/Pull"].fired == 1 and box.text() == "" and not box.popup.isVisible()


def test_arrows_choose_and_enter_runs_the_chosen(box):
    QTest.keyClicks(box, "step")
    QTest.keyClick(box, Qt.Key_Down)
    chosen = box.results()[box.current_row()]
    assert chosen.name == "Stairs"
    QTest.keyClick(box, Qt.Key_Return)
    assert chosen.action.fired == 1


def test_a_click_runs_a_row(box, menu):
    _, acts = menu
    QTest.keyClicks(box, "step")
    lst = box.popup_list()
    rect = lst.visualItemRect(lst.item(1))
    QTest.mouseClick(lst.viewport(), Qt.LeftButton, Qt.NoModifier, rect.center())
    assert acts["Stairs"].fired == 1 and box.text() == ""


def test_disabled_commands_show_but_do_not_run(box, menu):
    _, acts = menu
    QTest.keyClicks(box, "paste")
    assert [e.name for e in box.results()] == ["Paste"]
    assert not (box.popup_list().item(0).flags() & Qt.ItemIsEnabled)
    QTest.keyClick(box, Qt.Key_Return)
    assert acts["Paste"].fired == 0


def test_escape_clears_and_leaves(box):
    QTest.keyClicks(box, "rect")
    QTest.keyClick(box, Qt.Key_Escape)
    assert box.text() == "" and not box.popup.isVisible()


def test_no_match_shows_a_greyed_row_and_enter_does_nothing(box):
    QTest.keyClicks(box, "zzz")
    item = box.popup_list().item(0)
    assert item.text().startswith("Nothing called") and not (item.flags() & Qt.ItemIsEnabled)
    QTest.keyClick(box, Qt.Key_Return)
    assert box.text() == "zzz" and box.results() == []


def test_at_most_eight_rows(qapp):
    owner = QtWidgets.QWidget()
    m = QtWidgets.QMenu("Menu", owner)
    tools = m.addMenu("Tools")
    for i in range(12):
        tools.addAction(_act(owner, f"Tool {i}"))
    b = FindBox()
    b.set_source(lambda: collect(m, []))
    b.show()
    QTest.keyClicks(b, "tool")
    assert MAX_ROWS == 8 and len(b.results()) == 8 and b.popup_list().count() == 8
    b.popup.hide()
    b.deleteLater()
    owner.deleteLater()


def test_each_row_shows_where_and_the_shortcut(box, menu):
    _, acts = menu
    acts["Rectangle"].setShortcut(QtGui.QKeySequence("R"))
    QTest.keyClicks(box, "rectangle")
    row = box.popup_list().item(0)
    assert row.text() == "Rectangle" and row.data(WHERE_ROLE) == "Tools" and row.data(KEY_ROLE) == "R"


def test_the_popup_never_takes_the_keyboard(box):
    assert box.popup.windowFlags() & Qt.WindowDoesNotAcceptFocus
    assert box.popup.testAttribute(Qt.WA_ShowWithoutActivating)
    assert box.popup_list().focusPolicy() == Qt.NoFocus


def test_the_box_says_find_a_tool_and_stays_small(box):
    assert box.placeholderText() == "Find a tool…"
    assert box.minimumWidth() == 140 and box.maximumWidth() == 220


def test_the_popup_follows_the_theme(box):
    box.set_theme("dark")
    assert th.palette("dark")["text"].lower() in box.popup.styleSheet().lower()


def test_coming_back_to_the_box_shows_what_enter_would_run(box, menu):
    """Leave the box with words in it, come back (Ctrl+K), press Enter: the matches show again before anything
    runs, so Enter never runs a command the user cannot see."""
    _, acts = menu
    QTest.keyClicks(box, "push")
    QtWidgets.QApplication.sendEvent(box, QtGui.QFocusEvent(QtCore.QEvent.FocusOut, Qt.OtherFocusReason))
    assert not box.popup.isVisible() and box.text() == "push"  # the words stay in the box
    QtWidgets.QApplication.sendEvent(box, QtGui.QFocusEvent(QtCore.QEvent.FocusIn, Qt.ShortcutFocusReason))
    assert box.popup.isVisible() and box.results()[0].name == "Push/Pull"
    box.popup.hide()  # even if the list was closed some other way, Enter shows it rather than running blind
    QTest.keyClick(box, Qt.Key_Return)
    assert acts["Push/Pull"].fired == 0 and box.popup.isVisible()
