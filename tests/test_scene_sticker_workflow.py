"""Tests for removing the left-side Workflow floating panel and combining the full Sticker workflow into the
right-side Scene panel window."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtWidgets
from shapely.geometry import box


def _settle(rounds: int = 6):
    for _ in range(rounds):
        QtWidgets.QApplication.processEvents()


def _img(w: int = 40, h: int = 20, colour=(220, 40, 40, 255)) -> np.ndarray:
    a = np.zeros((h, w, 4), np.uint8)
    a[..., :] = colour
    return a


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.resize(1500, 900)
    w.show()
    _settle()
    yield w
    w._may_close = lambda: True
    w.close()


def _scene_with_sticker(win):
    win.project.new_scene()
    b = win.project.add_building(box(0, 0, 12, 8), height=8.0, base_z=0.0)
    st = win.project.add_sticker(
        _img(40, 20),
        center=(6.0, 0.0, 4.0),
        normal=(0.0, -1.0, 0.0),
        width=4.0,
        height=2.0,
        name="Shop Logo",
    )
    win.render_all()
    win._refresh_placed_list()
    _settle()
    return b, st


def test_workflow_panel_removed_on_startup_and_left_view_is_free(win):
    # Left-side Workflow panel window must stay hidden; right-side Scene panel is visible.
    assert not win.dock.isVisibleTo(win)
    assert win.scene_dock.isVisibleTo(win)
    # Full left side of the 3D viewport is free of any floating Workflow card.
    view_rect = win.plotter.interactor.geometry()
    free = win.free_view_rect()
    assert free.left() == view_rect.left()
    assert free.right() < view_rect.right()  # right panel occupies right side only
    # Only the right-side panel toggle button sits in the top bar (no left Workflow toggle button).
    assert len(win.top_bar.panel_btns) == 1
    assert win.top_bar.panel_btns[0].defaultAction() is win.side_panel_actions["right"]
    # View › Panels menu does not expose the removed Workflow panel.
    view_menu = next(a.menu() for a in win.main_menu.actions()
                     if a.menu() is not None and a.text().replace("&", "") == "View")
    panels_menu = next(a.menu() for a in view_menu.actions()
                       if a.menu() is not None and a.text() == "Panels")
    panel_texts = [a.text() for a in panels_menu.actions() if not a.isSeparator()]
    assert not any("Workflow" in t for t in panel_texts), panel_texts
    assert not any("left panels" in t for t in panel_texts), panel_texts


def test_sticker_workflow_and_selected_controls_are_hosted_in_scene_dock(win):
    assert win.scene_dock.isAncestorOf(win.library_panel)
    assert win.scene_dock.isAncestorOf(win.facade_btn)
    assert win.scene_dock.isAncestorOf(win.sticker_box)
    assert win.scene_dock.isAncestorOf(win.sticker_done_btn)
    assert not win.dock.isAncestorOf(win.library_panel)
    assert not win.dock.isAncestorOf(win.facade_btn)
    # Scene | Stickers segmented switch works inside the right panel.
    assert win.right_panel.mode_switch is not None
    assert win.right_panel.active_page() == "scene"
    win.right_panel.mode_switch._buttons[1].click()
    _settle()
    assert win.right_panel.active_page() == "stickers"
    assert win.library_panel.isVisibleTo(win)
    assert win.facade_btn.isVisibleTo(win)
    assert win.paste_sticker_act.isEnabled()
    assert not win.dock.isVisibleTo(win)
    win.right_panel.mode_switch._buttons[0].click()
    _settle()
    assert win.right_panel.active_page() == "scene"
    assert win.scene_tree.isVisibleTo(win)
    assert not win.paste_sticker_act.isEnabled()


def test_entering_place_mode_or_picking_library_sticker_opens_right_panel_without_workflow_dock(win):
    # Even if Scene dock was closed or replaced by a tray panel, entering place mode restores it to Stickers.
    win.open_panel("stickers")
    _settle()
    assert win.tray_dock.isVisibleTo(win) and not win.scene_dock.isVisibleTo(win)

    win.set_mode("place")
    _settle()
    assert win.scene_dock.isVisibleTo(win)
    assert win.right_panel.active_page() == "stickers"
    assert win.library_panel.isVisibleTo(win)
    assert win.sticker_done_btn.isVisibleTo(win)
    assert not win.dock.isVisibleTo(win)

    # Done button leaves place mode and hides itself.
    win.sticker_done_btn.click()
    _settle()
    assert win.click_mode == "select"
    assert not win.sticker_done_btn.isVisibleTo(win)
    assert not win.dock.isVisibleTo(win)

    # Clicking a sticker in the library re-enters place mode and shows the right-panel Stickers workflow.
    win.right_panel.set_page("scene")
    win.scene_dock.hide()
    _settle()
    win.library_panel.select(win.library_panel.shown()[0])
    _settle()
    assert win.click_mode == "place"
    assert win.scene_dock.isVisibleTo(win)
    assert win.right_panel.active_page() == "stickers"
    assert win.sticker_done_btn.isVisibleTo(win)
    assert not win.dock.isVisibleTo(win)


def test_selected_sticker_box_and_all_edits_work_inside_scene_dock(win):
    _b, st = _scene_with_sticker(win)
    win.placed_list.setCurrentRow(0)
    _settle()

    # Visible on Scene page AND on Stickers page inside win.scene_dock.
    assert win.right_panel.active_page() == "scene"
    assert win.sticker_box.isVisibleTo(win)
    assert win.scene_dock.isAncestorOf(win.sticker_box)
    assert win.st_name.text() == "Shop Logo"

    win.go_to_step(2)
    _settle()
    assert win.right_panel.active_page() == "stickers"
    assert win.sticker_box.isVisibleTo(win)
    assert win.library_panel.isVisibleTo(win)
    assert not win.dock.isVisibleTo(win)

    # Width with Keep proportions updates height proportionally.
    win.s_lock.setChecked(True)
    win.s_w.setValue(6.0)
    win._sticker_timer.stop()
    win._apply_sticker_edits()
    assert st.width == pytest.approx(6.0)
    assert st.height == pytest.approx(3.0)

    # Unlock proportions and change height independently.
    win.s_lock.setChecked(False)
    win.s_h.setValue(1.5)
    win._sticker_timer.stop()
    win._apply_sticker_edits()
    assert st.width == pytest.approx(6.0)
    assert st.height == pytest.approx(1.5)

    # Wrap round corners toggle updates sticker.
    win.s_wrap.setChecked(False)
    assert st.wrap is False
    win.s_wrap.setChecked(True)
    assert st.wrap is True

    # Rotation slider & spin stay in sync and update sticker.
    win.s_rot_slider.setValue(45)
    assert win.s_rot.value() == pytest.approx(45.0)
    win._sticker_timer.stop()
    win._apply_sticker_edits()
    assert st.rotation == pytest.approx(45.0)

    # Opacity slider updates sticker.
    win.s_op.setValue(60)
    win._sticker_timer.stop()
    win._apply_sticker_edits()
    assert st.opacity == pytest.approx(0.60)

    # Delete sticker button removes the placed sticker and hides sticker_box.
    del_btn = next(b for b in win.sticker_box.findChildren(QtWidgets.QPushButton)
                   if b.text() == "Delete sticker")
    del_btn.click()
    _settle()
    assert len(win.project.stickers) == 0
    assert not win.sticker_box.isVisibleTo(win)


def test_go_to_step_and_show_step_focus_right_panel_never_reopening_workflow_dock(win):
    win.scene_dock.hide()
    _settle()
    win.go_to_step(2)
    _settle()
    assert win.tabs.currentIndex() == 2
    assert win.scene_dock.isVisibleTo(win)
    assert win.right_panel.active_page() == "stickers"
    assert not win.dock.isVisibleTo(win)

    win._show_step(1)
    _settle()
    assert win.tabs.currentIndex() == 1
    assert win.right_panel.active_page() == "scene"
    assert not win.dock.isVisibleTo(win)

    win._show_step(2)
    _settle()
    assert win.tabs.currentIndex() == 2
    assert win.right_panel.active_page() == "stickers"
    assert win.scene_dock.isVisibleTo(win)
    assert not win.dock.isVisibleTo(win)


def test_internal_attributes_and_present_mode_remain_safe(win):
    # Legacy hidden attributes remain instantiated so commands / tests never AttributeError.
    for attr in ("tabs", "dock", "t_scope", "t_target", "t_source", "t_w", "t_h",
                 "wall_color", "roof_color", "p_cell", "summary_card", "build_btn"):
        assert hasattr(win, attr), f"missing expected attribute {attr}"

    # Present mode hides scene_dock and restores it without ever showing win.dock.
    win.enter_present()
    _settle()
    assert not win.scene_dock.isVisibleTo(win)
    assert not win.dock.isVisibleTo(win)
    win.leave_present()
    _settle()
    assert win.scene_dock.isVisibleTo(win)
    assert not win.dock.isVisibleTo(win)
