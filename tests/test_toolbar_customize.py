"""Comprehensive automated QA tests for customizable toolbar icon pixel sizing (12-36 px),
user-arrangeable & show/hideable Drawing Tools (`win.rail`) and Panel Icons (`win.tray_rail`),
persistence, reset to defaults, ToolbarCustomizeDialog, context menus, menus, Find a tool,
and Theme Studio -> Layout integration.
"""
from __future__ import annotations

import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from PySide6.QtTest import QTest

from postterra_sketchmapper.ui import store, toolfinder
from postterra_sketchmapper.ui.toolbar_customize import ICON_PX_PRESETS, ToolbarCustomizeDialog


def _settle(rounds: int = 6) -> None:
    for _ in range(rounds):
        QtWidgets.QApplication.processEvents()


def _new_window():
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1500, 900)
    w.show()
    _settle()
    return w


@pytest.fixture
def win(qapp):
    w = _new_window()
    yield w
    dlg = getattr(w, "_tbc_dialog", None)
    if dlg is not None:
        try:
            dlg.close()
        except RuntimeError:
            pass
    studio = getattr(w, "_theme_studio", None)
    if studio is not None:
        try:
            studio.close()
        except RuntimeError:
            pass
    w._may_close = lambda *a: True
    w.close()
    _settle()


def _painted_pixels(pixmap: QtGui.QPixmap, min_alpha: int = 80) -> list[QtGui.QColor]:
    assert not pixmap.isNull()
    assert pixmap.width() > 0 and pixmap.height() > 0
    img = pixmap.toImage()
    return [
        img.pixelColor(x, y)
        for x in range(img.width())
        for y in range(img.height())
        if img.pixelColor(x, y).alpha() >= min_alpha
    ]


def _actions_of(rail) -> list[QtGui.QAction]:
    return [b.defaultAction() for b in rail.buttons()]


def _tool_actions_of(rail) -> list[QtGui.QAction]:
    bottom = {b.defaultAction() for b in getattr(rail, "_bottom", ())}
    return [b.defaultAction() for b in rail.buttons() if b.defaultAction() not in bottom]


def _button_for(rail, action: QtGui.QAction) -> QtWidgets.QToolButton:
    matches = [b for b in rail.buttons() if b.defaultAction() is action]
    assert len(matches) == 1, f"Expected 1 button for {action.text()!r}, found {len(matches)}"
    return matches[0]


def _find_list_row(lw: QtWidgets.QListWidget, key: str) -> int:
    for i in range(lw.count()):
        if lw.item(i).data(Qt.UserRole) == key:
            return i
    raise AssertionError(f"Key {key!r} not found in list widget {lw.objectName()!r}")


def _submenu(menu: QtWidgets.QMenu, title: str) -> QtWidgets.QMenu:
    for act in menu.actions():
        sub = act.menu()
        if sub is not None and sub.title().replace("&", "") == title:
            return sub
    raise AssertionError(f"Submenu {title!r} not found in {menu.title()!r}")


# =====================================================================
# 1. Pixel Icon Sizing (12 px - 36 px)
# =====================================================================

def test_default_startup_preserves_stock_16px_and_three_key_layout_schema(win):
    layout = store.ui_layout()
    assert set(layout.keys()) == {"mirror", "spacing", "icons"}
    assert layout == {"mirror": False, "spacing": "normal", "icons": "normal"}
    assert store.icon_px() == 0
    assert store.toolbar_config("rail") == {"order": [], "hidden": []}
    assert store.toolbar_config("tray") == {"order": [], "hidden": []}

    for rail in (win.rail, win.tray_rail, win.lts_rail):
        assert rail is not None
        assert rail.icon_px() == 16
        assert rail.buttons(), f"{rail} should have buttons at startup"
        for btn in rail.buttons():
            assert btn.iconSize() == QtCore.QSize(16, 16)
            assert btn.size() == QtCore.QSize(28, 26)


def test_set_rail_icon_px_resizes_all_rails_clamps_keeps_sharp_svgs_and_persists(win):
    for px in (24, 12, 36):
        win.set_rail_icon_px(px)
        _settle()
        assert store.icon_px() == px
        # ui_layout() 3-key schema must remain untouched
        assert set(store.ui_layout().keys()) == {"mirror", "spacing", "icons"}

        for rail in (win.rail, win.tray_rail, win.lts_rail):
            assert rail.icon_px() == px
            assert rail._rendered_icon_px >= max(24, px * 2)
            for btn in rail.buttons():
                assert btn.iconSize() == QtCore.QSize(px, px)
                assert btn.size() == QtCore.QSize(px + 12, px + 10)
            # Sample icons must render sharp, non-empty painted SVG pixmaps at requested size
            for btn in rail.buttons()[:5]:
                pm = btn.icon().pixmap(px, px)
                assert _painted_pixels(pm), f"Blank SVG pixmap at {px} px for {btn.defaultAction().text()!r}"

    # Clamping out-of-range values
    win.set_rail_icon_px(5)
    _settle()
    assert store.icon_px() == 12
    for rail in (win.rail, win.tray_rail, win.lts_rail):
        assert rail.icon_px() == 12
        assert rail.buttons()[0].iconSize() == QtCore.QSize(12, 12)
        assert rail.buttons()[0].size() == QtCore.QSize(24, 22)

    win.set_rail_icon_px(99)
    _settle()
    assert store.icon_px() == 36
    for rail in (win.rail, win.tray_rail, win.lts_rail):
        assert rail.icon_px() == 36
        assert rail.buttons()[0].iconSize() == QtCore.QSize(36, 36)
        assert rail.buttons()[0].size() == QtCore.QSize(48, 46)
        assert rail._rendered_icon_px >= 72
        assert _painted_pixels(rail.buttons()[0].icon().pixmap(36, 36))

    # Clearing custom pixel size restores preset (16 px)
    win.set_rail_icon_px(None)
    _settle()
    assert store.icon_px() == 0
    for rail in (win.rail, win.tray_rail, win.lts_rail):
        assert rail.icon_px() == 16
        assert rail.buttons()[0].iconSize() == QtCore.QSize(16, 16)


# =====================================================================
# 2. Arranging & Show/Hide Tools on Drawing Tools Rail
# =====================================================================

def test_drawing_tools_reorder_preserves_clicks_and_sliding_pill(win):
    pinned = ["protractor", "pushpull", "paint"]
    win.apply_toolbar_customization("rail", pinned, [])
    _settle()

    acts = _actions_of(win.rail)
    assert acts[:3] == [
        win.tool_actions["protractor"],
        win.tool_actions["pushpull"],
        win.tool_actions["paint"],
    ]

    # Clicking pinned buttons activates tool mode & syncs SlidingPill
    protractor_btn = win.rail.buttons()[0]
    pushpull_btn = win.rail.buttons()[1]
    assert protractor_btn in win.rail.pill._buttons
    assert pushpull_btn in win.rail.pill._buttons

    QTest.mouseClick(protractor_btn, Qt.LeftButton)
    _settle()
    assert win.click_mode == "protractor"
    assert protractor_btn.isChecked() is True
    assert win.tool_actions["protractor"].isChecked() is True
    assert win.rail.pill.widget.isVisible()

    QTest.mouseClick(pushpull_btn, Qt.LeftButton)
    _settle()
    assert win.click_mode == "pushpull"
    assert pushpull_btn.isChecked() is True
    assert protractor_btn.isChecked() is False


def test_drawing_tools_hide_and_keep_at_least_one_visible(win):
    to_hide = ["paint", "eraser", "tape"]
    win.apply_toolbar_customization("rail", [], to_hide)
    _settle()

    visible_acts = _tool_actions_of(win.rail)
    for key in to_hide:
        assert win.tool_actions[key] not in visible_acts

    # Attempting to hide every single tool still keeps at least 1 tool visible (plus bottom Sun action)
    all_keys = [entry["key"] for entry in win._tbc_rail_catalog()]
    win.apply_toolbar_customization("rail", all_keys, all_keys)
    _settle()

    remaining_tools = _tool_actions_of(win.rail)
    assert len(remaining_tools) == 1
    assert remaining_tools[0] is win._tbc_rail_actions[all_keys[0]]
    assert win.sun_act in _actions_of(win.rail)


def test_drawing_tools_add_optional_sketchup_tools_live_with_svgs_and_clicks(win):
    optional = ["followme", "dimension", "freehand"]
    # Confirm they are in the catalog and hidden by default on stock rail
    catalog_by_key = {e["key"]: e for e in win._tbc_rail_catalog()}
    for key in optional:
        assert key in catalog_by_key
        assert catalog_by_key[key]["visible"] is False
        assert win.tool_actions[key] not in _actions_of(win.rail)

    # Add optional tools to the front of the rail (keeping all other optional tools hidden)
    other_extra = [k for k in win._tbc_extra_rail_keys if k not in optional]
    new_order = optional + list(win._tbc_stock_rail_keys) + other_extra
    win.apply_toolbar_customization("rail", new_order, other_extra)
    _settle()

    rail_acts = _actions_of(win.rail)
    for idx, key in enumerate(optional):
        assert rail_acts[idx] is win.tool_actions[key]
        btn = win.rail.buttons()[idx]
        assert btn.isVisibleTo(win)
        pm = btn.icon().pixmap(24, 24)
        assert _painted_pixels(pm), f"Optional tool {key!r} has an empty SVG icon"

        QTest.mouseClick(btn, Qt.LeftButton)
        _settle()
        assert win.click_mode == key
        assert btn.isChecked() is True


# =====================================================================
# 3. Arranging & Show/Hide Panel Icons (win.tray_rail)
# =====================================================================

def test_panel_icons_reorder_hide_safety_guard_and_panel_toggling(win):
    stock_catalog = win._tbc_tray_catalog()
    stock_keys = [e["key"] for e in stock_catalog]
    assert len(stock_keys) >= 4

    # Move last two panel icons to the front and hide two middle ones
    moved_front = [stock_keys[-1], stock_keys[-2]]
    hidden = [stock_keys[1], stock_keys[2]]
    new_order = moved_front + [k for k in stock_keys if k not in moved_front]

    win.apply_toolbar_customization("tray", new_order, hidden)
    _settle()

    visible_acts = _actions_of(win.tray_rail)
    expected_visible_keys = [k for k in new_order if k not in hidden]
    assert visible_acts == [win._tbc_tray_actions[k] for k in expected_visible_keys]
    for k in hidden:
        assert win._tbc_tray_actions[k] not in visible_acts

    # Clicking a reordered panel icon button still toggles its panel cleanly
    toggle_btn = next(b for b in win.tray_rail.buttons() if b.defaultAction().isCheckable())
    toggle_act = toggle_btn.defaultAction()
    before = toggle_act.isChecked()
    QTest.mouseClick(toggle_btn, Qt.LeftButton)
    _settle()
    assert toggle_act.isChecked() is (not before)
    QTest.mouseClick(toggle_btn, Qt.LeftButton)
    _settle()
    assert toggle_act.isChecked() is before

    # Safety guard: hiding all tray panel icons keeps at least 1 visible
    win.apply_toolbar_customization("tray", stock_keys, stock_keys)
    _settle()
    assert len(win.tray_rail.buttons()) == 1


# =====================================================================
# 4. Persistence & Reset to Default
# =====================================================================

def test_persistence_reload_on_fresh_window_and_reset_to_default(win):
    stock_rail_keys = list(win._tbc_stock_rail_keys)
    stock_tray_keys = list(win._tbc_stock_tray_keys)

    # Customize pixel size, Drawing Tools rail (add followme, pin protractor, hide tape), and Panel Icons rail
    other_extra = [k for k in win._tbc_extra_rail_keys if k != "followme"]
    custom_rail_order = ["protractor", "followme"] + [k for k in stock_rail_keys if k != "protractor"] + other_extra
    custom_rail_hidden = ["tape"] + other_extra

    custom_tray_order = [stock_tray_keys[-1]] + stock_tray_keys[:-1]
    custom_tray_hidden = [stock_tray_keys[1]]

    win.set_rail_icon_px(26)
    win.apply_toolbar_customization("rail", custom_rail_order, custom_rail_hidden)
    win.apply_toolbar_customization("tray", custom_tray_order, custom_tray_hidden)
    _settle()

    assert store.icon_px() == 26
    saved_rail = store.toolbar_config("rail")
    saved_tray = store.toolbar_config("tray")
    assert saved_rail["order"][:2] == ["protractor", "followme"]
    assert "tape" in saved_rail["hidden"]
    assert "followme" not in saved_rail["hidden"]
    assert saved_tray["order"] == custom_tray_order
    assert saved_tray["hidden"] == custom_tray_hidden

    # Fresh MainWindow reloads saved icon_px, rail order/visibility, and tray order/visibility
    win2 = _new_window()
    try:
        assert win2.rail.icon_px() == 26
        assert win2.tray_rail.icon_px() == 26
        assert win2.lts_rail.icon_px() == 26

        rail2_acts = _actions_of(win2.rail)
        assert rail2_acts[:2] == [win2.tool_actions["protractor"], win2.tool_actions["followme"]]
        assert win2.tool_actions["tape"] not in rail2_acts

        tray2_acts = _actions_of(win2.tray_rail)
        expected_tray2 = [win2._tbc_tray_actions[k] for k in custom_tray_order if k not in custom_tray_hidden]
        assert tray2_acts == expected_tray2

        # Reset to default restores stock order, stock visibility, and stock 16 px size
        win2.reset_toolbar_customization()
        _settle()

        assert store.icon_px() == 0
        assert store.toolbar_config("rail") == {"order": [], "hidden": []}
        assert store.toolbar_config("tray") == {"order": [], "hidden": []}
        assert win2.rail.icon_px() == 16
        assert win2.tray_rail.icon_px() == 16
        assert win2.lts_rail.icon_px() == 16
        assert _tool_actions_of(win2.rail) == [win2._tbc_rail_actions[k] for k in win2._tbc_stock_rail_keys]
        assert win2.sun_act in _actions_of(win2.rail)
        assert _actions_of(win2.tray_rail) == [win2._tbc_tray_actions[k] for k in win2._tbc_stock_tray_keys]
    finally:
        win2._may_close = lambda *a: True
        win2.close()
        _settle()


# =====================================================================
# 5. Dialog, Context Menu, Main Menu, Find a Tool, and Theme Studio
# =====================================================================

def test_customize_dialog_controls_live_preview_cancel_revert_and_ok_commit(win):
    stock_rail_acts = _actions_of(win.rail)
    stock_tray_acts = _actions_of(win.tray_rail)

    dlg = win.open_toolbar_customizer("rail")
    _settle()
    assert isinstance(dlg, ToolbarCustomizeDialog)
    assert dlg.objectName() == "ToolbarCustomizeDialog"
    assert dlg.isVisible()
    assert dlg.tabs.currentIndex() == 0
    assert dlg.icon_px_spin.value() == 16
    assert dlg.icon_px_slider.value() == 16

    # SpinBox <-> Slider <-> Preset buttons stay synced and live-update rails without persisting yet
    dlg.icon_px_spin.setValue(28)
    _settle()
    assert dlg.icon_px_slider.value() == 28
    assert win.rail.icon_px() == 28
    assert win.tray_rail.icon_px() == 28
    assert win.lts_rail.icon_px() == 28
    assert store.icon_px() == 0  # live preview only until OK

    dlg.icon_px_slider.setValue(20)
    _settle()
    assert dlg.icon_px_spin.value() == 20
    assert win.rail.icon_px() == 20

    for px in ICON_PX_PRESETS:
        assert px in dlg.preset_buttons
    dlg.preset_buttons[32].click()
    _settle()
    assert dlg.icon_px_spin.value() == 32
    assert win.rail.icon_px() == 32

    # Search filter hides non-matching items cleanly without losing items or order
    total_rail_items = dlg.rail_list.count()
    dlg.rail_search.setText("protractor")
    _settle()
    visible_rows = [i for i in range(dlg.rail_list.count()) if not dlg.rail_list.item(i).isHidden()]
    assert len(visible_rows) >= 1
    assert any(dlg.rail_list.item(i).data(Qt.UserRole) == "protractor" for i in visible_rows)
    assert dlg.rail_list.count() == total_rail_items
    dlg.rail_search.clear()
    _settle()
    assert all(not dlg.rail_list.item(i).isHidden() for i in range(dlg.rail_list.count()))

    # Pin to Top, Move Down, Move Up on Drawing Tools list
    prot_row = _find_list_row(dlg.rail_list, "protractor")
    dlg.rail_list.setCurrentRow(prot_row)
    dlg.rail_pin_btn.click()
    _settle()
    assert dlg.rail_list.item(0).data(Qt.UserRole) == "protractor"
    assert _actions_of(win.rail)[0] is win.tool_actions["protractor"]

    dlg.rail_down_btn.click()
    _settle()
    assert dlg.rail_list.item(1).data(Qt.UserRole) == "protractor"
    assert _actions_of(win.rail)[1] is win.tool_actions["protractor"]

    dlg.rail_up_btn.click()
    _settle()
    assert dlg.rail_list.item(0).data(Qt.UserRole) == "protractor"
    assert _actions_of(win.rail)[0] is win.tool_actions["protractor"]

    # Checking an optional tool ("followme") adds it live
    fm_row = _find_list_row(dlg.rail_list, "followme")
    dlg.rail_list.item(fm_row).setCheckState(Qt.Checked)
    _settle()
    assert win.tool_actions["followme"] in _actions_of(win.rail)

    # Reset Default button on rail tab restores stock rail live
    dlg.rail_reset_btn.click()
    _settle()
    assert _actions_of(win.rail) == stock_rail_acts

    # Modify both rail & tray live, then Cancel -> must revert everything cleanly
    paint_row = _find_list_row(dlg.rail_list, "paint")
    dlg.rail_list.setCurrentRow(paint_row)
    dlg.rail_pin_btn.click()
    dlg.tabs.setCurrentIndex(1)
    last_tray_row = dlg.tray_list.count() - 1
    last_tray_key = dlg.tray_list.item(last_tray_row).data(Qt.UserRole)
    dlg.tray_list.setCurrentRow(last_tray_row)
    dlg.tray_pin_btn.click()
    _settle()
    assert _actions_of(win.rail)[0] is win.tool_actions["paint"]
    assert _actions_of(win.tray_rail)[0] is win._tbc_tray_actions[last_tray_key]

    dlg.cancel_btn.click()
    _settle()

    assert win.rail.icon_px() == 16
    assert win.tray_rail.icon_px() == 16
    assert win.lts_rail.icon_px() == 16
    assert _actions_of(win.rail) == stock_rail_acts
    assert _actions_of(win.tray_rail) == stock_tray_acts
    assert store.icon_px() == 0
    assert store.toolbar_config("rail") == {"order": [], "hidden": []}
    assert store.toolbar_config("tray") == {"order": [], "hidden": []}

    # Re-open, make changes, and click OK -> commits to store
    dlg2 = win.open_toolbar_customizer("rail")
    _settle()
    dlg2.icon_px_spin.setValue(22)
    pp_row = _find_list_row(dlg2.rail_list, "pushpull")
    dlg2.rail_list.setCurrentRow(pp_row)
    dlg2.rail_pin_btn.click()
    dlg2.ok_btn.click()
    _settle()

    assert store.icon_px() == 22
    assert win.rail.icon_px() == 22
    assert store.toolbar_config("rail")["order"][0] == "pushpull"
    assert _actions_of(win.rail)[0] is win.tool_actions["pushpull"]


def test_context_menus_button_right_click_view_menu_and_find_a_tool(win, monkeypatch):
    # 1. place_menu() on both bars includes "Customize icons & size…" and routes to the matching tab
    rail_menu = win.rail_bar.place_menu()
    rail_cust = [a for a in rail_menu.actions() if a.text() == "Customize icons & size…"]
    assert len(rail_cust) == 1

    rail_cust[0].trigger()
    _settle()
    assert win._tbc_dialog is not None and win._tbc_dialog.isVisible()
    assert win._tbc_dialog.tabs.currentIndex() == 0

    tray_menu = win.tray_bar.place_menu()
    tray_cust = [a for a in tray_menu.actions() if a.text() == "Customize icons & size…"]
    assert len(tray_cust) == 1

    tray_cust[0].trigger()
    _settle()
    assert win._tbc_dialog.tabs.currentIndex() == 1
    win._tbc_dialog.close()
    _settle()
    rail_menu.deleteLater()
    tray_menu.deleteLater()

    # 2. Right-clicking directly on an icon button on either pill bar reaches RailBar's menu
    opened_action_texts: list[list[str]] = []

    def _intercept_bar_menu(bar):
        real_place_menu = bar.place_menu

        def _wrapped():
            m = real_place_menu()
            m.exec = lambda *args, **kwargs: (
                opened_action_texts.append([a.text() for a in m.actions() if a.text()]),
                None,
            )[1]
            return m

        monkeypatch.setattr(bar, "place_menu", _wrapped)

    _intercept_bar_menu(win.rail_bar)
    _intercept_bar_menu(win.tray_bar)

    for btn in (win.rail.buttons()[0], win.tray_rail.buttons()[0]):
        pos = btn.rect().center()
        ev = QtGui.QContextMenuEvent(QtGui.QContextMenuEvent.Mouse, pos, btn.mapToGlobal(pos))
        QtWidgets.QApplication.sendEvent(btn, ev)
        assert ev.isAccepted()
        _settle(2)

    assert len(opened_action_texts) == 2
    assert "Customize icons & size…" in opened_action_texts[0]
    assert "Customize icons & size…" in opened_action_texts[1]

    # 3. View -> Tool bar menu contains customize_toolbar_act
    view_menu = _submenu(win.main_menu, "View")
    bar_menu = _submenu(view_menu, "Tool bar")
    assert win.customize_toolbar_act in bar_menu.actions()

    # 4. Find a tool… collects customize_toolbar_act
    entries = toolfinder.collect(win.main_menu, [])
    found_acts = [entry.action for entry in entries]
    assert win.customize_toolbar_act in found_acts


def test_theme_studio_layout_page_exposes_icon_px_and_customize_button(win):
    studio = win.open_theme_studio()
    _settle()

    spin = studio.findChild(QtWidgets.QSpinBox, "layout_icon_px_spin")
    slider = studio.findChild(QtWidgets.QSlider, "layout_icon_px_slider")
    btn = studio.findChild(QtWidgets.QPushButton, "layout_customize_toolbar")
    preset_combo = studio.findChild(QtWidgets.QComboBox, "layout_icons")

    assert spin is not None
    assert slider is not None
    assert btn is not None
    assert preset_combo is not None
    assert spin.value() == 16
    assert slider.value() == 16

    # Adjusting spin updates slider, all rails, and store.icon_px()
    spin.setValue(28)
    _settle()
    assert slider.value() == 28
    assert win.rail.icon_px() == 28
    assert win.tray_rail.icon_px() == 28
    assert win.lts_rail.icon_px() == 28
    assert store.icon_px() == 28

    # Adjusting slider updates spin and all rails
    slider.setValue(14)
    _settle()
    assert spin.value() == 14
    assert win.rail.icon_px() == 14
    assert store.icon_px() == 14

    # Picking a preset clears custom icon_px and syncs the spin/slider to the preset size
    idx = preset_combo.findData("large")
    assert idx >= 0
    preset_combo.setCurrentIndex(idx)
    _settle()
    assert store.icon_px() == 0
    assert win.rail.icon_px() == 24
    assert spin.value() == 24
    assert slider.value() == 24

    # Clicking "Customize toolbar icons…" opens ToolbarCustomizeDialog
    btn.click()
    _settle()
    assert win._tbc_dialog is not None
    assert win._tbc_dialog.isVisible()
    assert isinstance(win._tbc_dialog, ToolbarCustomizeDialog)
