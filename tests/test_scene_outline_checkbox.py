"""Tests for the Outline checkbox in the right-side Scene panel."""
from __future__ import annotations

import pytest
from PySide6 import QtCore, QtWidgets
from shapely.geometry import box

from postterra_sketchmapper.ui.rightpanel import RightPanel


def _settle(rounds: int = 6):
    for _ in range(rounds):
        QtWidgets.QApplication.processEvents()


def _rect_in(widget: QtWidgets.QWidget, ancestor: QtWidgets.QWidget) -> QtCore.QRect:
    return QtCore.QRect(widget.mapTo(ancestor, QtCore.QPoint(0, 0)), widget.size())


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


def test_outline_checkbox_placement_and_layout_in_light_and_dark_themes(win):
    chk = win.right_panel.outline_check
    assert chk is win.right_panel.outline_checkbox
    assert chk is win.scene_outline_check
    assert chk is win.outline_checkbox
    assert win.scene_dock.isAncestorOf(chk)
    assert chk.isVisibleTo(win)
    assert chk.text() == "Outline"
    assert chk.isChecked() is True
    assert win.show_outlines.isChecked() is True
    assert "Shift+O" in chk.toolTip()

    for theme_name in ("light", "dark"):
        win.set_theme(theme_name)
        _settle()
        bar = win.right_panel._top_bar
        chk_rect = _rect_in(chk, bar)
        seg_rect = _rect_in(win.right_panel.mode_switch, bar)
        bar_rect = QtCore.QRect(QtCore.QPoint(0, 0), bar.size())
        assert bar_rect.contains(chk_rect), f"{theme_name}: Outline checkbox clipped in top bar"
        assert bar_rect.contains(seg_rect), f"{theme_name}: Scene|Stickers pill clipped in top bar"
        assert chk_rect.right() < seg_rect.left(), f"{theme_name}: Outline checkbox overlaps Scene|Stickers"
        assert chk_rect.width() >= chk.minimumSizeHint().width(), f"{theme_name}: Outline checkbox squeezed"
        assert seg_rect.width() >= win.right_panel.mode_switch.minimumSizeHint().width(), (
            f"{theme_name}: Scene|Stickers pill squeezed"
        )

    # Remains visible when switching to Stickers page and back to Scene.
    win.right_panel.set_page("stickers")
    _settle()
    assert chk.isVisibleTo(win)
    win.right_panel.set_page("scene")
    _settle()
    assert chk.isVisibleTo(win)


def test_outline_checkbox_toggles_building_flat_face_and_dashed_outlines(win):
    prj = win.project
    prj.new_scene()
    b1 = prj.add_building(box(0, 0, 10, 8), height=6.0, base_z=0.0)
    b2 = prj.add_building(box(20, 0, 30, 8), height=6.0, base_z=0.0)
    prj.add_layer("DashedTag")
    prj.move_to_layer([b2.id], [], "DashedTag")
    win.render_all()
    assert win.set_tag_dash("DashedTag", "Dashed")
    # Drawn flat face (height=0) draws its outline via style_edges.
    win.new_h.setValue(0.0)
    win._create_building(box(-12, 0, -4, 6))
    _settle()

    assert win.outline_actor is not None
    assert "style_edges" in win.plotter.actors
    assert "tag_dashes" in win.plotter.actors

    # Uncheck Outline in Scene panel -> hides building, flat-face, and dashed outlines immediately.
    win.right_panel.outline_check.setChecked(False)
    _settle()
    assert win.show_outlines.isChecked() is False
    assert win.show_outlines_act.isChecked() is False
    assert win.outline_actor is None
    assert "style_edges" not in win.plotter.actors
    assert "tag_dashes" not in win.plotter.actors

    # Re-check Outline in Scene panel -> restores all outlines immediately.
    win.right_panel.outline_check.setChecked(True)
    _settle()
    assert win.show_outlines.isChecked() is True
    assert win.show_outlines_act.isChecked() is True
    assert win.outline_actor is not None
    assert "style_edges" in win.plotter.actors
    assert "tag_dashes" in win.plotter.actors


def test_outline_checkbox_stays_in_sync_with_show_outlines_and_shortcut_action(win):
    prj = win.project
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 8), height=6.0, base_z=0.0)
    win.render_all()
    _settle()

    chk = win.right_panel.outline_check
    assert chk.isChecked() is True
    assert win.outline_actor is not None

    # Programmatic toggle on win.show_outlines updates the Scene panel checkbox.
    win.show_outlines.toggle()
    _settle()
    assert win.show_outlines.isChecked() is False
    assert chk.isChecked() is False
    assert win.outline_actor is None

    win.show_outlines.toggle()
    _settle()
    assert win.show_outlines.isChecked() is True
    assert chk.isChecked() is True
    assert win.outline_actor is not None

    # View -> Toggle edges (Shift+O) action updates both checkboxes and viewport.
    view_menu = next(
        a.menu() for a in win.main_menu.actions()
        if a.menu() is not None and a.text().replace("&", "") == "View"
    )
    toggle_edges_act = next(a for a in view_menu.actions() if a.text() == "Toggle edges")
    assert toggle_edges_act.shortcut().toString() == "Shift+O"
    toggle_edges_act.trigger()
    _settle()
    assert win.show_outlines.isChecked() is False
    assert chk.isChecked() is False
    assert win.outline_actor is None

    toggle_edges_act.trigger()
    _settle()
    assert win.show_outlines.isChecked() is True
    assert chk.isChecked() is True
    assert win.outline_actor is not None


def test_right_panel_without_sticker_workflow_shows_outline_checkbox_above_tree(qapp):
    tree = QtWidgets.QLabel("tree")
    parts = {k: QtWidgets.QLabel(k) for k in ("sticker", "building", "drawing", "sun")}
    panel = RightPanel(tree, parts)
    panel.resize(260, 600)
    panel.show()
    _settle()

    seen = []
    panel.outlineToggled.connect(seen.append)
    assert panel.mode_switch is None
    assert panel.outline_check.isVisibleTo(panel)
    assert panel.outline_check.text() == "Outline"
    assert panel.outline_check.isChecked() is True
    assert _rect_in(panel.outline_check, panel).bottom() <= _rect_in(tree, panel).top()

    panel.outline_check.setChecked(False)
    assert seen == [False]
    panel.outline_check.setChecked(True)
    assert seen == [False, True]
