"""The window's building blocks: segmented switches, fold-outs, step bar, top bar and tool rail."""
import numpy as np
from PySide6 import QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

import datetime

from PySide6.QtCore import QPoint
from PySide6.QtTest import QTest

from postterra_sketchmapper.library import StickerLibrary
from postterra_sketchmapper.ui.library_panel import LibraryPanel
from postterra_sketchmapper.ui.present import PresentOverlay, TitleCard, present_subtitle, quarter_time
from postterra_sketchmapper.ui.rightpanel import RightPanel, visible_sections
from postterra_sketchmapper.ui.toolrail import ToolRail
from postterra_sketchmapper.ui.topbar import StepBar, TopBar
from postterra_sketchmapper.ui.viewbar import ViewBar
from postterra_sketchmapper.ui.wallbar import WallBar
from postterra_sketchmapper.walls import ROOF, building_walls
from postterra_sketchmapper.ui.widgets import Fold, OkCard, Segmented, elide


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


def test_a_glass_pill_sits_under_the_current_step(qapp):
    from postterra_sketchmapper.ui import motion

    motion.set_enabled(False, remember=False)
    try:
        bar = StepBar(["Open file", "Buildings", "Stickers", "Export"])
        bar.show()
        bar.set_state({0}, 1)
        QtWidgets.QApplication.processEvents()
        assert bar.objectName() == "StepBar"
        assert bar.pill.widget.isVisible() and bar.pill.widget.geometry() == bar._buttons[1].geometry()
        bar.set_state({0, 1}, 2)
        assert bar.pill.widget.geometry() == bar._buttons[2].geometry()
        bar.set_state({0, 1, 2, 3}, None)
        assert not bar.pill.widget.isVisible()
        assert not bar._buttons[0].isCheckable()  # a click still just asks for that step
    finally:
        motion.set_enabled(True, remember=False)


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


def test_tool_rail_has_one_button_per_action_compact_with_words_on_request(qapp):
    acts = [QtGui.QAction(t) for t in ("Select", "Rectangle", "Paint")]
    rail = ToolRail([acts[0], acts[1], None, acts[2]], bottom=[QtGui.QAction("Sun")])
    texts = [b.text() for b in rail.buttons()]
    assert texts == ["Select", "Rectangle", "Paint", "Sun"]
    assert not rail.labels()  # compact by default: icons only, the names are in the tooltips
    assert all(b.toolButtonStyle() == Qt.ToolButtonIconOnly for b in rail.buttons())
    compact = rail.sizeHint()
    rail.set_labels(True)
    assert all(b.toolButtonStyle() == Qt.ToolButtonTextUnderIcon for b in rail.buttons())
    assert rail.sizeHint().width() > compact.width()  # the words need a wider rail
    rail.set_labels(False)
    assert rail.sizeHint() == compact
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


def _red(w=16, h=8):
    img = np.zeros((h, w, 4), np.uint8)
    img[..., 0], img[..., 3] = 220, 255
    return img


def test_library_panel_filters_and_reports_picks(qapp, tmp_path):
    store = StickerLibrary(tmp_path)
    store.ensure_starters()
    grid, picked = QtWidgets.QListWidget(), []
    panel = LibraryPanel(store, grid)
    panel.picked.connect(picked.append)
    assert grid.count() == 6
    panel._search.setText("sa")
    assert [i.name for i in panel.shown()] == ["SALE"] and grid.count() == 1
    panel._search.setText("")
    panel._chips.set_index(3)  # Signs
    panel._chips.changed.emit(3)
    assert {i.name for i in panel.shown()} == {"OPEN", "SALE", "Arrow"}
    grid.setCurrentRow(0)
    assert picked and picked[-1].category == "Signs"


def test_library_panel_adds_to_the_chosen_category_and_selects_it(qapp, tmp_path):
    store = StickerLibrary(tmp_path)
    store.ensure_starters()
    grid, picked = QtWidgets.QListWidget(), []
    panel = LibraryPanel(store, grid)
    panel.picked.connect(picked.append)
    logo = panel.add_image("logo", _red())  # "All" is chosen: it goes to Logos
    assert logo.category == "Logos" and picked[-1].path == logo.path
    panel._chips.set_index(4)  # Patterns
    panel._chips.changed.emit(4)
    assert panel.add_image("tiles", _red()).category == "Patterns"
    assert panel.add_image("Hello", _red(), "Text").category == "Text"
    panel._search.setText("zzz")
    panel.select(logo)  # hidden by the search and the chip: both are cleared so it can be seen
    assert panel.query() == "" and panel.category() is None
    assert panel.shown()[grid.currentRow()].path == logo.path


def test_library_panel_rename_move_and_remove_keep_the_grid_in_step(qapp, tmp_path):
    store = StickerLibrary(tmp_path)
    grid = QtWidgets.QListWidget()
    panel = LibraryPanel(store, grid)
    it = panel.add_image("a", _red())
    it = panel.rename_item(it, "b")
    assert [i.name for i in panel.shown()] == ["b"] and grid.currentRow() == 0
    it = panel.move_item(it, "Signs")
    assert panel.shown()[grid.currentRow()].category == "Signs"
    panel.remove_item(it)
    assert panel.shown() == [] and grid.count() == 0


def test_view_bar_switches_layouts_fits_and_holds_the_show_menu(qapp):
    acts = [QtGui.QAction(t, checkable=True) for t in ("Scan points", "Outlines")]
    bar, layouts, fits = ViewBar(acts), [], []
    bar.layoutChanged.connect(layouts.append)
    bar.fitClicked.connect(lambda: fits.append(1))
    assert [b.text() for b in bar.switch._buttons] == ["3D", "Plan + 3D", "3 views"]
    bar.set_index(2)
    assert bar.index() == 2 and layouts == []  # set from code (Ctrl+3): no signal
    bar.switch._buttons[1].click()
    bar.fit_btn.click()
    assert layouts == [1] and fits == [1]
    assert [a.text() for a in bar.show_menu.actions()] == ["Scan points", "Outlines"]


def test_wall_bar_lists_walls_with_sticker_counts_and_the_roof(qapp):
    ws = building_walls(box(0, 0, 10, 6))
    bar, got = WallBar(), []
    bar.wallClicked.connect(got.append)
    bar.show_building("A very long building name from Cloud Mapper", ws, {2: 1}, selected=2)
    texts = [b.text() for b in bar.chips()]
    assert texts == ["North wall", "East wall", "South wall · 1 sticker", "West wall", "Roof"]
    assert bar.chips()[2].isChecked() and not bar.chips()[0].isChecked()
    bar.chips()[-1].click()
    assert got == [ROOF] and bar.chips()[-1].isChecked()
    assert bar.label.text().endswith(":") and len(bar.label.text()) <= 25


def test_wall_bar_counts_roof_stickers_and_shows_a_tip(qapp):
    ws = building_walls(box(0, 0, 10, 6))
    bar = WallBar()
    bar.show_building("A", ws, {0: 2, ROOF: 1}, selected=None)
    assert [b.text() for b in bar.chips()][0] == "North wall · 2 stickers" and bar.chips()[-1].text() == "Roof · 1 sticker"
    bar.show_tip("Select a building to see its walls.")
    assert bar.chips() == [] and bar.label.text() == "Select a building to see its walls."


def test_wall_bar_drops_the_old_chips_straight_away(qapp):
    bar = WallBar()
    bar.show_building("Big", building_walls(box(0, 0, 20, 6).union(box(0, 0, 6, 20))), {}, selected=None)
    bar.show_building("Small", building_walls(box(0, 0, 10, 6)), {}, selected=None)
    row = [bar._row_lay.itemAt(i).widget() for i in range(bar._row_lay.count())]
    assert [w.text() for w in row if w is not None] == [b.text() for b in bar.chips()]


def test_a_dropped_wall_bar_is_cleaned_up_safely(qapp):
    def make():
        bar = WallBar()
        bar.show_building("A", building_walls(box(0, 0, 10, 6)), {}, selected=None)
        bar.show_tip("Select a building to see its walls.")
    make()
    QTest.qWait(20)  # crashed: deleting an old chip dropped the last reference to its bar, which deleted it again


def test_present_subtitle_and_sun_time_read_like_the_mockup():
    assert present_subtitle(datetime.date(2026, 12, 3)) == "Vinyl design · 3 December 2026"
    assert quarter_time(60) == "15:00" and quarter_time(57) == "14:15"


def test_title_card_double_click_edits_the_title(qapp):
    card, got = TitleCard(), []
    card.titleEdited.connect(got.append)
    card.set_title("St Peter outline")
    card.show()
    QTest.mouseDClick(card.title, Qt.LeftButton)
    assert card.is_editing() and card.editor.text() == "St Peter outline"
    card.editor.setText("St Peter Church")
    QTest.keyClick(card.editor, Qt.Key_Return)
    assert got == ["St Peter Church"] and not card.is_editing() and card.title.isVisibleTo(card)
    QTest.mouseDClick(card.title, Qt.LeftButton)
    card.cancel_editing()
    assert got == ["St Peter Church"] and not card.editor.isVisibleTo(card)


def test_a_long_title_is_shortened_but_kept_whole_for_the_tooltip_and_editing(qapp):
    card = TitleCard()
    long = "St Peter's church, north side, with the new entrance canopy and the parish hall annexe (option 3)"
    card.set_title(long)
    assert card.title.text().endswith("…") and len(card.title.text()) <= 40, card.title.text()
    assert long in card.title.toolTip()
    card.start_editing()
    assert card.editor.text() == long
    card.cancel_editing()
    card.set_title("St Peter outline")
    assert card.title.text() == "St Peter outline"


def test_title_editor_keeps_return_and_esc_from_window_shortcuts(qapp):
    win = QtWidgets.QMainWindow()
    card = TitleCard()
    win.setCentralWidget(card)
    fired = []
    for key in (Qt.Key_Return, Qt.Key_Escape):  # the main window uses both (Finish polygon, Select tool)
        act = QtGui.QAction(win, shortcut=QtGui.QKeySequence(key))
        act.triggered.connect(lambda _=False, k=key: fired.append(k))
        win.addAction(act)
    got = []
    card.titleEdited.connect(got.append)
    card.set_title("A")
    win.show()
    win.activateWindow()
    QTest.qWaitForWindowActive(win)
    card.start_editing()
    card.editor.setText("B")
    QTest.keyClick(card.editor, Qt.Key_Return)
    assert got == ["B"] and fired == []
    card.start_editing()
    QTest.keyClick(card.editor, Qt.Key_Escape)
    assert not card.is_editing() and got == ["B"] and fired == []
    win.close()


def test_present_overlay_floats_over_the_view_and_leaves_its_middle_to_the_camera(qapp):
    host = QtWidgets.QWidget()
    host.resize(900, 640)
    view = QtWidgets.QWidget(host)
    view.setGeometry(0, 40, 900, 600)
    ov = PresentOverlay(host, view, sun_range=(16, 80))
    host.show()
    ov.show()
    assert ov.geometry() == view.geometry()
    mask = ov.mask()
    assert not mask.contains(QPoint(450, 300)), "the middle of the view must stay free for orbit and zoom"
    for w in (ov.title_card, ov.bar, ov.full_btn):
        assert w.isVisibleTo(ov) and mask.contains(w.geometry().center())
    assert ov.title_card.geometry().top() < 40 and ov.title_card.geometry().left() < 40  # top left
    assert ov.full_btn.geometry().right() > 860  # top right
    assert abs(ov.bar.geometry().center().x() - 450) <= 1 and ov.bar.geometry().bottom() > 540  # bottom centre
    view.setGeometry(0, 40, 700, 500)
    assert ov.geometry() == view.geometry() and abs(ov.bar.geometry().center().x() - 350) <= 1


def test_present_bar_controls_send_their_signals(qapp):
    host = QtWidgets.QWidget()
    view = QtWidgets.QWidget(host)
    ov = PresentOverlay(host, view, sun_range=(16, 80))
    got = []
    ov.turnToggled.connect(lambda on: got.append(("turn", on)))
    ov.lookChanged.connect(lambda look: got.append(("look", look)))
    ov.sunChanged.connect(lambda v: got.append(("sun", v)))
    ov.saveClicked.connect(lambda: got.append("save"))
    ov.fullClicked.connect(lambda: got.append("full"))
    bar = ov.bar
    assert bar.before_after.index() == 2  # After
    bar.turn_btn.click()
    bar.before_after._buttons[0].click()
    bar.sun_slider.setValue(60)
    bar.save_btn.click()
    ov.full_btn.click()
    assert got == [("turn", True), ("look", "before"), ("sun", 60), "save", "full"]
    assert bar.sun_label.text() == "15:00"
    ov.set_sun(57)
    assert bar.sun_slider.value() == 57 and bar.sun_label.text() == "14:15" and got[-1] == "full"  # silent


def test_spacing_moves_the_cards(qapp):
    from PySide6 import QtCore, QtWidgets
    from postterra_sketchmapper.ui import floatpanel
    host = QtWidgets.QWidget(); host.resize(800, 600)
    card = floatpanel.FloatPanel("A", host, "left"); card.show()
    try:
        floatpanel.set_spacing("roomy")
        floatpanel.place_panels([card], QtCore.QRect(0, 0, 800, 600))
        assert card.geometry().left() == 20 and card.geometry().top() == 20
    finally:
        floatpanel.set_spacing("normal")

def test_rail_icon_size(qapp):
    from PySide6 import QtGui
    from postterra_sketchmapper.ui.toolrail import ToolRail
    rail = ToolRail([QtGui.QAction("A")])
    rail.set_icon_size("large")
    assert rail.buttons()[0].iconSize().width() == 24


def test_present_offers_before_compare_after(qapp):
    host = QtWidgets.QWidget()
    view = QtWidgets.QWidget(host)
    ov = PresentOverlay(host, view, sun_range=(16, 80))
    bar = ov.bar
    assert [b.text() for b in bar.before_after._buttons] == ["Before", "Compare", "After"]
    got = []
    ov.lookChanged.connect(got.append)
    bar.before_after._buttons[1].click()
    assert got == ["compare"]
    ov.set_look("before")
    assert bar.before_after.index() == 0 and got == ["compare"]  # silent: the window already knows
    ov.set_look("after")
    assert bar.before_after.index() == 2
