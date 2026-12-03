"""The window's building blocks: segmented switches, fold-outs, step bar, top bar and tool rail."""
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt

from vynl3d.ui.rightpanel import RightPanel, visible_sections
from vynl3d.ui.toolrail import ToolRail
from vynl3d.ui.topbar import StepBar, TopBar
from vynl3d.ui.widgets import Fold, OkCard, Segmented, elide


def test_elide_keeps_short_names_and_shortens_long_ones():
    assert elide("Building 1", 20) == "Building 1"
    s = elide("Building 1 tower with a very long Cloud Mapper name", 20)
    assert len(s) == 20 and s.endswith("…") and s.startswith("Building 1 tower")


def test_segmented_reports_clicks_and_set_index_is_silent(qapp):
    seg, got = Segmented(["3D", "Plan + 3D", "3 views"]), []
    seg.changed.connect(got.append)
    seg.set_index(1)
    assert seg.index() == 1 and got == []
    seg._buttons[2].click()
    assert seg.index() == 2 and got == [2]
    seg._buttons[2].click()  # clicking the current one keeps it on
    assert seg.index() == 2


def test_fold_starts_closed_and_opens(qapp):
    content = QtWidgets.QLabel("x")
    f = Fold("Advanced", content)
    f.show()
    assert not f.is_open() and not content.isVisible()
    f.set_open(True)
    assert f.is_open() and content.isVisible()
    f._header.click()
    assert not f.is_open()


def test_ok_card_switches_kind(qapp):
    card = OkCard()
    card.set_text("4 buildings", "ok")
    assert card.property("kind") == "ok" and card.text() == "4 buildings"
    card.set_text("No buildings yet", "todo")
    assert card.property("kind") == "todo"


def test_step_bar_states_and_clicks(qapp):
    bar, got = StepBar(["Open file", "Buildings", "Stickers", "Export"]), []
    bar.stepClicked.connect(got.append)
    bar.set_state({0, 1}, 2)
    assert [bar.step_state(i) for i in range(4)] == ["done", "done", "current", "todo"]
    bar.set_state({0}, None)
    assert [bar.step_state(i) for i in range(4)] == ["done", "todo", "todo", "todo"]
    bar._buttons[3].click()
    assert got == [3]


def test_top_bar_signals_and_long_file_names(qapp):
    menu, undo, redo = QtWidgets.QMenu(), QtGui.QAction("Undo"), QtGui.QAction("Redo")
    top = TopBar(menu, undo, redo, ["Open file", "Buildings", "Stickers", "Export"])
    present, themes, exports = [], [], []
    top.presentToggled.connect(present.append)
    top.themeToggled.connect(lambda: themes.append(1))
    top.exportClicked.connect(lambda: exports.append(1))
    top.set_present(True)
    assert top.mode_seg.index() == 1 and present == []  # set from code: no signal
    top.mode_seg._buttons[0].click()
    top.theme_btn.click()
    top.export_btn.click()
    assert present == [False] and themes == [1] and exports == [1]
    long_name = "St Peter Church outline with every courtyard and tower.bin"
    top.set_file_name(long_name)
    assert top.file_label.text() != long_name and top.file_label.toolTip() == long_name


def test_tool_rail_has_one_button_per_action_with_words_under_icons(qapp):
    acts = [QtGui.QAction(t) for t in ("Select", "Rectangle", "Paint")]
    rail = ToolRail([acts[0], acts[1], None, acts[2]], bottom=[QtGui.QAction("Sun")])
    texts = [b.text() for b in rail.buttons()]
    assert texts == ["Select", "Rectangle", "Paint", "Sun"]
    assert all(b.toolButtonStyle() == Qt.ToolButtonTextUnderIcon for b in rail.buttons())
    acts[1].setCheckable(True)
    rail.buttons()[1].click()
    assert acts[1].isChecked()  # the button drives the real action


def test_tool_rail_draws_each_tools_icon_in_the_theme_colours(qapp):
    acts = [QtGui.QAction(t) for t in ("Select", "Rectangle")]
    acts[0].setProperty("tablerIcon", "pointer")
    acts[1].setProperty("tablerIcon", "square")
    rail = ToolRail(acts)
    rail.retint("#2C2C2A", "#0C447C")
    assert all(not a.icon().isNull() for a in acts)
    on = acts[0].icon().pixmap(24, 24, QtGui.QIcon.Normal, QtGui.QIcon.On).toImage()
    off = acts[0].icon().pixmap(24, 24, QtGui.QIcon.Normal, QtGui.QIcon.Off).toImage()
    assert on != off  # the chosen tool is drawn in the accent colour


def test_sections_follow_selection_tool_and_sun():
    assert visible_sections(False, 0, "select", False) == []
    assert visible_sections(True, 0, "select", False) == ["sticker"]
    assert visible_sections(False, 2, "select", False) == ["building"]
    assert visible_sections(True, 1, "rect", True) == ["sticker", "building", "drawing", "sun"]
    assert visible_sections(False, 0, "paint", False) == []
    assert all(visible_sections(False, 0, m, False) == ["drawing"]
               for m in ("rect", "poly", "pushpull", "movebld", "rotatebld"))


def test_right_panel_shows_only_the_named_sections_under_the_tree(qapp):
    tree = QtWidgets.QLabel("tree")
    parts = {k: QtWidgets.QLabel(k) for k in ("sticker", "building", "drawing", "sun")}
    panel = RightPanel(tree, parts)
    panel.resize(300, 800)
    panel.show()
    panel.show_sections(["building", "sun"])
    assert [k for k, w in parts.items() if w.isVisibleTo(panel)] == ["building", "sun"]
    assert tree.isVisibleTo(panel)
    panel.show_sections([])
    assert not any(w.isVisibleTo(panel) for w in parts.values())
