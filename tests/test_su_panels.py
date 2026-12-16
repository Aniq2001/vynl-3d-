"""SketchUp's Large Tool Set (the tall bar of tools, two per row) and its Default Tray (one card of folding sections),
with the options to show, hide and arrange them: ui/large_toolset.py and ui/default_tray.py."""
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt


def _new_window():
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    return w


def _close(w):
    w._may_close = lambda *a: True
    w.close()


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    w = _new_window()
    yield w
    _close(w)


def _settle():
    QtWidgets.QApplication.processEvents()
    QtWidgets.QApplication.processEvents()


def _menu(win, *path):
    menu = win.main_menu
    for title in path:
        menu = next(a.menu() for a in menu.actions()
                    if a.menu() is not None and a.text().replace("&", "") == title)
    return menu


def _inside(widget, ancestor) -> bool:
    w = widget
    while w is not None:
        if w is ancestor:
            return True
        w = w.parentWidget()
    return False


# ---------------------------------------------------------------------------------------------- Large Tool Set
EXPECTED_GROUPS = [
    ["Select", "Lasso", "Paint Bucket", "Eraser", "Tag", "Make Component"],
    ["Line", "Freehand", "Rectangle", "Rotated Rectangle", "Circle", "Polygon", "Arc", "2 Point Arc", "3 Point Arc",
     "Pie"],
    ["Move", "Push/Pull", "Rotate", "Follow Me", "Scale", "Offset", "Flip", "Mirror"],
    ["Tape Measure", "Dimension", "Protractor", "Text", "Axes", "3D Text"],
    ["Orbit", "Pan", "Zoom", "Zoom Window", "Zoom Extents", "Previous"],
    ["Position Camera", "Walk", "Look Around", "Section Plane"],
    ["Sandbox", "Solid Tools"],
]
MISSING = set()  # SketchUp tools with no SketchMapper match: greyed, the tooltip says so


def test_large_tool_set_has_sketchups_groups():
    from postterra_sketchmapper.ui.large_toolset import LARGE_TOOL_SET

    assert [[label for _slug, label, _how in group] for group in LARGE_TOOL_SET] == EXPECTED_GROUPS
    slugs = [slug for group in LARGE_TOOL_SET for slug, _l, _h in group]
    assert len(slugs) == len(set(slugs))
    assert {label for group in LARGE_TOOL_SET for _s, label, how in group if how is None} == MISSING


def test_every_large_tool_set_icon_is_our_own_file(qapp):  # a pixmap needs the app, or Python dies
    from postterra_sketchmapper.ui import theme as th
    from postterra_sketchmapper.ui.large_toolset import LARGE_TOOL_SET, icon_for

    for group in LARGE_TOOL_SET:
        for slug, label, _how in group:
            name = icon_for(slug)
            assert (th.ICON_DIR / f"{name}.svg").exists(), (label, name)
            assert th._svg_pixmap(name, "#202020", 24) is not None, (label, name)


def test_large_tool_set_bar_stands_two_per_row_with_lines(win):
    from postterra_sketchmapper.ui.large_toolset import LARGE_TOOL_SET
    from postterra_sketchmapper.ui.toolrail import RailBar

    bar, rail = win.lts_bar, win.lts_rail
    assert isinstance(bar, RailBar)
    assert rail.lanes() == 2
    assert len(rail.buttons()) == sum(len(g) for g in LARGE_TOOL_SET)
    assert len(rail._lines) == len(LARGE_TOOL_SET) - 1
    # two per row: the first group's six buttons fill three rows of two
    lay = rail.layout()
    rows = {}
    for b in rail.buttons()[:6]:
        r, c, _rs, _cs = lay.getItemPosition(lay.indexOf(b))
        rows.setdefault(r, []).append(c)
    assert sorted(len(cols) for cols in rows.values()) == [2, 2, 2]
    # still two per row when the window is tall enough for one
    rail.resize(rail.width(), 4000)
    rail._fit()
    assert rail.lanes() == 2


def test_large_tool_set_buttons_are_the_windows_own_actions(win):
    acts = win.lts_actions
    assert acts["select"] is win.tool_actions["select"]
    assert acts["lasso"] is win.tool_actions["lasso"]
    assert acts["arc2"] is win.tool_actions["curve"]  # 2 Point Arc is the Curve tool
    assert acts["make_component"] is win.make_component_act
    assert acts["zoom_extents"] is win.zoom_extents_act
    acts["rect"].trigger()
    assert win.click_mode == "rect"
    acts["orbit"].trigger()
    assert win.click_mode == "orbit"
    acts["select"].trigger()
    assert win.click_mode == "select"
    assert win.tool_actions["select"].isChecked()


def test_tools_without_a_match_are_greyed_with_a_tooltip(win):
    from postterra_sketchmapper.ui.large_toolset import LARGE_TOOL_SET

    missing = [(slug, label) for g in LARGE_TOOL_SET for slug, label, how in g if how is None]
    for slug, label in missing:
        act = win.lts_actions[slug]
        assert not act.isEnabled()
        assert label in act.toolTip() and "not in SketchMapper" in act.toolTip()
    shown = {b.defaultAction() for b in win.lts_rail.buttons()}
    assert all(win.lts_actions[s] in shown for s, _l in missing)  # greyed, never a gap


def test_flip_sandbox_and_solid_tools_open_their_menus(win):
    win.show_large_tool_set(True)
    _settle()
    for slug, menu in (("flip", win.flip_along_menu), ("sandbox", win.sandbox_menu),
                       ("solid", win.solid_tools_menu)):
        win.lts_actions[slug].trigger()
        assert menu.isVisible(), slug  # opened beside the button, without a second event loop
        menu.hide()
    assert win.flip_along_menu.title() == "Flip Along"


def test_mirror_and_axes_run_their_commands(win, monkeypatch):
    ran = []
    monkeypatch.setattr(win, "run_command", lambda text: ran.append(text))
    win.lts_actions["mirror"].trigger()
    win.lts_actions["axes"].trigger()
    assert ran == ["mirror", "axes"]


def test_view_toolbars_turns_each_bar_on_and_off_and_remembers(win):
    toolbars = _menu(win, "View", "Toolbars")
    texts = [a.text() for a in toolbars.actions() if not a.isSeparator()]
    for want in ("Large Tool Set", "Drawing tools", "Panel icons"):
        assert any(t.startswith(want) for t in texts), texts
    acts = win.toolbar_actions
    assert not acts["lts"].isChecked() and not win.lts_bar.isVisibleTo(win)  # new installs: as before
    acts["lts"].trigger()
    assert acts["lts"].isChecked() and win.lts_bar.isVisibleTo(win)
    acts["rail"].trigger()
    assert not win.rail_bar.isVisibleTo(win)
    _close(win)
    again = _new_window()
    try:
        assert again.lts_bar.isVisibleTo(again) and again.toolbar_actions["lts"].isChecked()
        assert not again.rail_bar.isVisibleTo(again) and not again.toolbar_actions["rail"].isChecked()
    finally:
        _close(again)


def test_large_tool_set_edge_is_remembered(win):
    win.show_large_tool_set(True)
    assert win.bar_place("lts") == "left"
    win.lts_bar.placeWanted.emit("right")
    _settle()
    assert win.bar_place("lts") == "right"
    _close(win)
    again = _new_window()
    try:
        assert again.bar_place("lts") == "right"
    finally:
        _close(again)


def test_large_tool_set_right_click_can_hide_it(win):
    win.show_large_tool_set(True)
    menu = win.lts_bar.place_menu()
    hide = next(a for a in menu.actions() if a.text().startswith("Hide"))
    hide.trigger()
    assert not win.lts_bar.isVisibleTo(win) and not win.toolbar_actions["lts"].isChecked()


# ---------------------------------------------------------------------------------------------- Default Tray
SECTIONS = ["outliner", "components", "styles", "tags", "shadows", "fog", "scenes", "instructor", "materials"]


def test_default_tray_has_sketchups_sections_in_order(win):
    from postterra_sketchmapper.ui.default_tray import SKETCHUP_SECTIONS

    assert list(SKETCHUP_SECTIONS) == SECTIONS
    assert not win.default_tray_shown()
    win.show_default_tray(True)
    _settle()
    assert win.default_tray_shown() and win.default_tray.isVisibleTo(win)
    assert win.default_tray.windowTitle() == "Default Tray"
    assert win.tray_section_order() == SECTIONS
    titles = {"outliner": "Outliner", "components": "Components", "styles": "Styles", "tags": "Tags",
              "shadows": "Shadows", "fog": "Fog", "scenes": "Scenes", "instructor": "Instructor", "materials": "Materials"}
    for key in SECTIONS:
        sec = win.tray_sections[key]
        assert sec.title() == titles[key]
        assert sec.close_btn is not None and sec.chevron is not None
        page = win.tray_page_body(key)
        assert _inside(page, sec), key  # the panel's own page, lent to the section
    win.show_default_tray(False)
    _settle()
    assert not win.default_tray.isVisibleTo(win)
    for key in SECTIONS:  # every page is given back to its panel
        assert win.tray_pages[key].widget() is win.tray_page_body(key)


def test_sections_fold_and_close_and_come_back_from_the_window_menu(win):
    win.show_default_tray(True)
    sec = win.tray_sections["shadows"]
    assert sec.is_open()
    sec.header.click()
    assert not sec.is_open() and not sec.body.isVisibleTo(sec)
    win.fold_tray_section("shadows", True)
    assert sec.is_open() and sec.body.isVisibleTo(sec)
    sec.close_btn.click()
    _settle()
    assert "shadows" not in win.tray_section_order()
    assert win.tray_pages["shadows"].widget() is win.tray_page_body("shadows")
    tick = win.default_tray_actions["shadows"]
    assert not tick.isChecked()
    tick.trigger()
    _settle()
    assert win.tray_section_order()[-1] == "shadows"
    assert _inside(win.tray_page_body("shadows"), win.tray_sections["shadows"])


def test_window_menu_has_the_default_tray_options(win):
    titles = [a.text().replace("&", "") for a in win.main_menu.actions() if a.menu() is not None]
    assert "Window" in titles and titles.index("Window") == titles.index("View") + 1
    tray = _menu(win, "Window", "Default Tray")
    texts = [a.text() for a in tray.actions() if not a.isSeparator()]
    for want in ("Show Default Tray", "Components", "Materials", "Entity Info", "Dock on the left",
                 "Dock on the right", "Float", "Reset to SketchUp's sections"):
        assert want in texts, texts
    win.default_tray_actions["show"].trigger()
    assert win.default_tray_shown()
    win.default_tray_actions["show"].trigger()
    assert not win.default_tray_shown()
    from postterra_sketchmapper.ui.menupanel import read_menu  # the ☰ panel shows Window with its own icon

    sections = {s.title: s for s in read_menu(win.main_menu)}
    assert sections["Window"].icon == "layout-sidebar-right"


def test_sections_move_up_and_down(win):
    win.show_default_tray(True)
    win.move_tray_section("tags", -1)
    assert win.tray_section_order()[:4] == ["outliner", "components", "tags", "styles"]
    win.move_tray_section("components", 1)
    assert win.tray_section_order()[:4] == ["outliner", "tags", "components", "styles"]
    win.move_tray_section("tags", -1)
    assert win.tray_section_order()[:2] == ["tags", "outliner"]
    win.move_tray_section("tags", -1)  # already first: stays
    assert win.tray_section_order()[0] == "tags"
    menu = win.tray_sections["styles"].header_menu()
    assert [a.text() for a in menu.actions() if not a.isSeparator()][:3] == ["Move up", "Move down", "Close"]


def test_tray_docks_left_or_right_or_floats(win):
    win.show_default_tray(True)
    assert win.default_tray.side == "right"
    win.dock_default_tray("left")
    assert win.default_tray.side == "left" and win.default_tray.isVisibleTo(win)
    win.dock_default_tray("float")
    _settle()
    assert win.default_tray_place() == "float"
    assert not win.default_tray.isVisibleTo(win) and win.default_tray_window.isVisibleTo(win)
    assert _inside(win.tray_sections["materials"], win.default_tray_window)
    win.dock_default_tray("right")
    _settle()
    assert win.default_tray.side == "right" and win.default_tray.isVisibleTo(win)
    assert not win.default_tray_window.isVisibleTo(win)
    assert _inside(win.tray_sections["materials"], win.default_tray)


def test_default_tray_choices_are_remembered(win):
    win.show_default_tray(True)
    win.close_tray_section("instructor")
    win.add_tray_section("entity")
    win.move_tray_section("materials", -1)
    win.fold_tray_section("styles", False)
    win.dock_default_tray("left")
    order = win.tray_section_order()
    _close(win)
    again = _new_window()
    try:
        _settle()
        assert again.default_tray_shown()
        assert again.tray_section_order() == order
        assert not again.tray_sections["styles"].is_open()
        assert again.default_tray.side == "left"
    finally:
        _close(again)


def test_reset_brings_back_sketchups_sections(win):
    win.show_default_tray(True)
    win.close_tray_section("tags")
    win.add_tray_section("modelinfo")
    win.reset_tray_sections()
    assert win.tray_section_order() == SECTIONS


def test_panel_icon_opens_its_section_in_the_default_tray(win):
    win.show_default_tray(True)
    win.fold_tray_section("materials", False)
    win.open_panel("materials")
    _settle()
    assert win.tray_sections["materials"].is_open()
    assert not win.tray_dock.isVisibleTo(win)  # not a second copy of the page beside it
    assert not win.tray_actions["materials"].isChecked()
    # a panel that is not a section still opens as before
    win.open_panel("designs")
    _settle()
    assert win.tray_dock.isVisibleTo(win) and win.current_panel() == "designs"


def test_showing_the_tray_closes_the_same_panel_open_by_its_icon(win):
    win.open_panel("tags")
    _settle()
    assert win.current_panel() == "tags"
    win.show_default_tray(True)
    _settle()
    assert win.current_panel() is None
    assert _inside(win.tray_page_body("tags"), win.tray_sections["tags"])


def test_open_sections_are_filled_and_follow_the_model(win):
    win.show_default_tray(True)
    win.add_scene_now()
    win._dt_refresh()
    assert win.scene_list.count() >= 1


# ---------------------------------------------------------------------------------------------- Tags and Materials
def test_tags_head_search_add_eye_and_dashes(win, monkeypatch):
    from postterra_sketchmapper.ui.tray_heads import TagEyeDelegate

    win.project.add_layer("Walls")
    win.project.add_layer("Roof")
    win._refresh_layers()
    t = win.layer_tree
    headers = [t.headerItem().text(i) for i in range(t.columnCount())]
    assert headers[0] == "Name" and headers[-1] == "Dashes"
    head = t.header()  # the name gets the room; Locked and Dashes only what they need
    assert head.sectionResizeMode(0) == QtWidgets.QHeaderView.Stretch and not head.stretchLastSection()
    assert head.sectionResizeMode(1) == head.sectionResizeMode(2) == QtWidgets.QHeaderView.ResizeToContents
    assert t.sizeHintForColumn(2) >= t.fontMetrics().horizontalAdvance("Default") + 12  # never cut to "Defa…"
    assert isinstance(t.itemDelegateForColumn(0), TagEyeDelegate)
    assert win.tag_folder_btn.isEnabled() and "Add a tag folder" in win.tag_folder_btn.toolTip()
    win.tag_search.setText("wal")
    names = {t.topLevelItem(i).data(0, Qt.UserRole): t.topLevelItem(i).isHidden() for i in range(t.topLevelItemCount())}
    assert names["Walls"] is False and names["Roof"] is True
    win.tag_search.clear()
    assert not any(t.topLevelItem(i).isHidden() for i in range(t.topLevelItemCount()))
    monkeypatch.setattr(t, "editItem", lambda *a: None)
    before = len(win.project.layers)
    win.tag_add_btn.click()
    _settle()
    assert len(win.project.layers) == before + 1
    assert win.project.layers[-1].name.startswith("Tag")
    # the eye: a click on it hides the tag
    item = next(t.topLevelItem(i) for i in range(t.topLevelItemCount())
                if t.topLevelItem(i).data(0, Qt.UserRole) == "Walls")
    TagEyeDelegate.toggle(item)
    _settle()
    assert win.project.layer("Walls").visible is False


def test_materials_head_swatch_name_tabs_and_library(win, monkeypatch):
    searched = []
    monkeypatch.setattr(win.acg_box, "search", lambda: searched.append(win.acg_box.search_edit.text()))
    assert win.mat_tabs.count() == 2 and [win.mat_tabs.tabText(i) for i in (0, 1)] == ["Select", "Edit"]
    page = win.tray_page_body("materials")
    page.show()
    win.choose_material("Brick")
    win._dt_sync_swatch()
    assert win.mat_name.text() == "Brick" and not win.mat_swatch.pixmap().isNull()
    win.mat_tabs.setCurrentIndex(1)
    assert not win.mat_list.isVisibleTo(page) and win.mat_w.isVisibleTo(page)
    win.mat_tabs.setCurrentIndex(0)
    assert win.mat_list.isVisibleTo(page) and not win.mat_w.isVisibleTo(page)
    libs = [win.mat_library.itemText(i) for i in range(win.mat_library.count())]
    assert "Stone" in libs and libs[0] == "In this app"
    win.mat_library.setCurrentText("Brick")
    shown = [win.mat_list.item(i).text() for i in range(win.mat_list.count()) if not win.mat_list.item(i).isHidden()]
    assert shown == ["Brick"]
    assert searched == ["brick"]
    win.mat_library.setCurrentText("Stone")
    assert searched[-1] == "stone"
    win.mat_back.click()
    assert win.mat_library.currentText() == "Brick"
    win.mat_forward.click()
    assert win.mat_library.currentText() == "Stone"
    win.mat_home.click()
    assert win.mat_library.currentText() == "In this app"
    assert not any(win.mat_list.item(i).isHidden() for i in range(win.mat_list.count()))


# ---------------------------------------------------------------------------------------------- the rest
def test_status_line_says_what_the_tool_does(win):
    line = win.status_tool_line
    win.set_mode("select")
    win._lts_sync_status()
    assert line.text().startswith("Click or drag to select")
    assert "Shift + Ctrl" in line.text()
    win.set_mode("rect")
    win._lts_sync_status()
    assert "corner" in line.text().lower()
    win.statusBar().showMessage("Saved")
    _settle()
    assert not line.isVisibleTo(win.statusBar())
    win.statusBar().clearMessage()
    _settle()
    assert line.isVisibleTo(win.statusBar())
    # it lies in the message's own place (a message takes its turn there), so the row keeps its room to type
    win.resize(1500, 900)
    _settle()
    assert line.parentWidget() is win.status_message
    assert line.geometry() == win.status_message.rect()


def test_sketchup_layout_in_one_click_and_back(win):
    win.use_sketchup_layout()
    _settle()
    assert win.lts_bar.isVisibleTo(win) and win.bar_place("lts") == "left"
    assert not win.rail_bar.isVisibleTo(win)
    assert win.default_tray_shown() and win.default_tray.side == "right"
    assert win.tray_section_order() == SECTIONS
    win.use_postterra_layout()
    _settle()
    assert not win.lts_bar.isVisibleTo(win) and win.rail_bar.isVisibleTo(win)
    assert not win.default_tray_shown()


def test_present_hides_both_and_brings_them_back(win):
    win.show()  # Present keeps what was visible (off-screen: no window on the desktop)
    win.use_sketchup_layout()
    _settle()
    win.enter_present()
    _settle()
    assert not win.lts_bar.isVisibleTo(win) and not win.default_tray.isVisibleTo(win)
    win.leave_present()
    _settle()
    assert win.lts_bar.isVisibleTo(win) and win.default_tray.isVisibleTo(win)
    assert win.default_tray_shown()


@pytest.mark.parametrize("theme", ["light", "dark", "contrast"])
def test_both_panels_follow_every_theme(win, theme):
    from postterra_sketchmapper.ui import theme as th

    win.use_sketchup_layout()
    win.set_theme(theme)
    _settle()
    pal = th.palette(theme)
    sec = win.tray_sections["tags"]
    assert pal["text"].lower() in sec.styleSheet().lower() or pal["text"].lower() in sec.header.styleSheet().lower()
    icon = win.lts_actions["lasso"].icon()
    assert not icon.isNull()
    img = icon.pixmap(24, 24).toImage()
    want = QtGui.QColor(pal["text"])
    near = [c for c in (img.pixelColor(x, y) for x in range(img.width()) for y in range(img.height()))
            if c.alpha() > 200 and abs(c.red() - want.red()) + abs(c.green() - want.green())
            + abs(c.blue() - want.blue()) < 24]
    assert near  # drawn in the theme's text colour
    tabs = win.mat_tabs  # Select / Edit keep their room (High contrast draws tabs with a style sheet: no padding)
    assert all(tabs.tabRect(i).width() >= tabs.fontMetrics().horizontalAdvance(tabs.tabText(i)) + 16
               for i in range(tabs.count())), [tabs.tabRect(i).width() for i in range(tabs.count())]
