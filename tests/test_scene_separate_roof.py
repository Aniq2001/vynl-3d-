"""Separate Roof object in the Scene panel, independent visibility, Roof inspector card, and Outliner sync."""
import numpy as np
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper.project import Project
from postterra_sketchmapper.roofs import RoofSpec
from postterra_sketchmapper.ui.rightpanel import visible_sections


def _tree_rows(tree):
    """All (kind, key, item) tuples in *tree* in traversal order."""
    out = []

    def walk(parent):
        for i in range(parent.childCount()):
            it = parent.child(i)
            data = it.data(0, Qt.UserRole)
            key = tuple(data) if data else (None, None)
            out.append((key[0], key[1], it))
            walk(it)

    walk(tree.invisibleRootItem())
    return out


def _find_item(tree, kind, key):
    for k, v, it in _tree_rows(tree):
        if k == kind and v == key:
            return it
    return None


def _roof_face_count(objs, bid):
    total = 0
    for o in objs:
        ids = getattr(o, "building_ids", None)
        rp = getattr(o, "roof_part", None)
        if ids is not None and rp is not None:
            total += int(np.sum((ids == bid) & rp))
    return total


def _wall_face_count(objs, bid):
    total = 0
    for o in objs:
        ids = getattr(o, "building_ids", None)
        rp = getattr(o, "roof_part", None)
        if ids is not None:
            if rp is not None:
                total += int(np.sum((ids == bid) & ~rp))
            else:
                total += int(np.sum(ids == bid))
    return total


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    b = w.project.add_building(box(0, 0, 10, 6), 6.0)
    w.project.set_roof(b.id, RoofSpec("gable", locked=False))
    w._after_model_change()
    w._refresh_scene_tree()
    w.bid = b.id
    yield w
    w._may_close = lambda: True
    w.close()


def test_right_panel_visible_sections_shows_roof_instead_of_building():
    assert visible_sections(False, 1, "select", False, roof_selected=True) == ["roof"]
    assert visible_sections(False, 1, "select", False, roof_selected=False) == ["building"]
    assert visible_sections(True, 1, "select", True, roof_selected=True) == ["sticker", "roof", "sun"]
    assert visible_sections(False, 0, "select", False, roof_selected=False) == []


def test_scene_outline_includes_roof_metadata():
    prj = Project()
    prj.new_scene()
    b1 = prj.add_building(box(0, 0, 10, 6), 6.0)
    b2 = prj.add_building(box(20, 0, 30, 6), 6.0)
    prj.set_roof(b2.id, RoofSpec("gable", locked=False))

    rows = {r["id"]: r for r in prj.scene_outline()["buildings"]}
    assert rows[b1.id]["has_roof"] is False
    assert rows[b1.id]["roof_kind"] is None
    assert rows[b1.id]["roof_label"] is None
    assert rows[b1.id]["roof_size"] is None

    assert rows[b2.id]["has_roof"] is True
    assert rows[b2.id]["roof_kind"] == "gable"
    assert rows[b2.id]["roof_label"] == "Gable"
    assert rows[b2.id]["roof_locked"] is False
    assert rows[b2.id]["roof_size"]["width"] == pytest.approx(6.8, abs=0.05)
    assert rows[b2.id]["roof_size"]["length"] == pytest.approx(10.8, abs=0.05)
    assert rows[b2.id]["roof_size"]["height"] > 0

    prj.set_roof_locked(b2.id, True)
    rows2 = {r["id"]: r for r in prj.scene_outline()["buildings"]}
    assert rows2[b2.id]["roof_locked"] is True


def test_scene_tree_separates_roof_from_building(win):
    bid = win.bid
    top = [win._tree_key(win.scene_tree.topLevelItem(i))
           for i in range(win.scene_tree.topLevelItemCount())]
    assert top == [("building", bid), ("roof", bid)]

    bld_item = _find_item(win.scene_tree, "building", bid)
    roof_item = _find_item(win.scene_tree, "roof", bid)
    assert bld_item is not None and roof_item is not None

    # Dead "Roof: ..." dummy child is removed when building has a separate roof row
    child_texts = [bld_item.child(i).text(0) for i in range(bld_item.childCount())]
    assert any(t.startswith("Walls:") for t in child_texts)
    assert not any(t.startswith("Roof:") for t in child_texts)

    # Separate roof row properties
    assert "Gable roof" in roof_item.text(0)
    assert f"Building #{bid}" in roof_item.text(0)
    assert bool(roof_item.flags() & Qt.ItemIsUserCheckable)
    assert bool(roof_item.flags() & Qt.ItemIsSelectable)
    assert roof_item.checkState(0) == Qt.Checked
    assert "1 building · 1 roof" in win.scene_note.text()


def test_clicking_roof_row_selects_only_roof_and_shows_roof_card(win):
    bid = win.bid
    bld_item = _find_item(win.scene_tree, "building", bid)
    roof_item = _find_item(win.scene_tree, "roof", bid)

    win.scene_tree.clearSelection()
    roof_item.setSelected(True)
    QtWidgets.QApplication.processEvents()

    assert win.selected_roof == bid
    assert win.selected_roof_building() is not None and win.selected_roof_building().id == bid
    assert [win._tree_key(it) for it in win.scene_tree.selectedItems()] == [("roof", bid)]
    assert "roof" in win.right_panel.shown()
    assert "building" not in win.right_panel.shown()
    assert "Gable roof" in win.roof_box.title()
    assert win.ri["type"].text() == "Gable roof"
    assert not win.ri_lock.isChecked()

    # Clicking building row clears roof selection and restores building inspector card
    bld_item = _find_item(win.scene_tree, "building", bid)
    win.scene_tree.clearSelection()
    bld_item.setSelected(True)
    QtWidgets.QApplication.processEvents()

    assert win.selected_roof is None
    assert win.selected_roof_building() is None
    assert [win._tree_key(it) for it in win.scene_tree.selectedItems()] == [("building", bid)]
    assert "building" in win.right_panel.shown()
    assert "roof" not in win.right_panel.shown()


def test_3d_select_roof_syncs_scene_tree_and_roof_card(win):
    bid = win.bid
    assert win.select_roof(bid)
    QtWidgets.QApplication.processEvents()

    assert [win._tree_key(it) for it in win.scene_tree.selectedItems()] == [("roof", bid)]
    assert "roof" in win.right_panel.shown()
    assert "building" not in win.right_panel.shown()

    win.clear_roof_selection()
    QtWidgets.QApplication.processEvents()

    assert win.selected_roof is None
    assert [win._tree_key(it) for it in win.scene_tree.selectedItems()] == [("building", bid)]
    assert "building" in win.right_panel.shown()
    assert "roof" not in win.right_panel.shown()


def test_unticking_roof_row_hides_only_roof_keeps_walls(win):
    bid = win.bid
    assert _roof_face_count(win.model_objs, bid) > 0
    assert _wall_face_count(win.model_objs, bid) > 0

    roof_item = _find_item(win.scene_tree, "roof", bid)
    roof_item.setCheckState(0, Qt.Unchecked)
    QtWidgets.QApplication.processEvents()

    assert bid in win.hidden_roof_ids
    assert bid not in win.hidden_ids
    assert _roof_face_count(win.model_objs, bid) == 0
    assert _wall_face_count(win.model_objs, bid) > 0
    # Project model_objects respects hidden_roofs directly
    objs = win.project.model_objects(hidden_roofs={bid})
    assert _roof_face_count(objs, bid) == 0
    assert _wall_face_count(objs, bid) > 0
    # Outlines omit hidden roof solid
    b = win.project.building(bid)
    assert win._live_solid(b) is b.solid

    # Re-tick restores the roof
    win._refresh_scene_tree()
    roof_item = _find_item(win.scene_tree, "roof", bid)
    assert roof_item.checkState(0) == Qt.Unchecked
    roof_item.setCheckState(0, Qt.Checked)
    QtWidgets.QApplication.processEvents()

    assert bid not in win.hidden_roof_ids
    assert _roof_face_count(win.model_objs, bid) > 0
    assert _wall_face_count(win.model_objs, bid) > 0


def test_delete_from_roof_card_removes_only_roof_and_roof_row(win):
    bid = win.bid
    roof_item = _find_item(win.scene_tree, "roof", bid)
    win.scene_tree.clearSelection()
    roof_item.setSelected(True)
    QtWidgets.QApplication.processEvents()

    del_btn = next(b for b in win.roof_box.findChildren(QtWidgets.QPushButton) if b.text() == "Delete roof")
    del_btn.click()
    win._refresh_scene_tree()
    QtWidgets.QApplication.processEvents()

    b = win.project.building(bid)
    assert b is not None and b.roof is None
    assert win.selected_roof is None
    assert _find_item(win.scene_tree, "roof", bid) is None
    assert _find_item(win.scene_tree, "building", bid) is not None


def test_lock_checkbox_on_roof_card_updates_roof_locked(win):
    bid = win.bid
    win.select_roof(bid)
    QtWidgets.QApplication.processEvents()

    assert not win.ri_lock.isChecked()
    assert not win.project.building(bid).roof.spec.locked

    win.ri_lock.click()
    QtWidgets.QApplication.processEvents()
    assert win.project.building(bid).roof.spec.locked is True
    assert win.selected_roof == bid
    assert win.ri_lock.isChecked()

    win.ri_lock.click()
    QtWidgets.QApplication.processEvents()
    assert win.project.building(bid).roof.spec.locked is False
    assert not win.ri_lock.isChecked()


def test_grouped_building_keeps_roof_row_as_sibling_in_group(win):
    bid = win.bid
    grp = win.project.make_group([bid], [], "House Group")
    win._after_model_change()
    win._refresh_scene_tree()

    grp_item = _find_item(win.scene_tree, "grp", grp.id)
    assert grp_item is not None
    child_keys = [win._tree_key(grp_item.child(i)) for i in range(grp_item.childCount())]
    assert child_keys == [("building", bid), ("roof", bid)]


def test_outliner_lists_roof_separately_and_syncs_selection_and_unhide(win):
    bid = win.bid
    win.run_command("OUTLINER")
    win.refresh_outliner()
    QtWidgets.QApplication.processEvents()

    tree = win.outliner_tree
    top = [tree.topLevelItem(i).data(0, Qt.UserRole) for i in range(tree.topLevelItemCount())]
    assert ("building", bid) in top and ("roof", bid) in top

    # Selecting roof in Outliner selects ONLY the roof
    roof_it = next(tree.topLevelItem(i) for i in range(tree.topLevelItemCount())
                   if tree.topLevelItem(i).data(0, Qt.UserRole) == ("roof", bid))
    tree.clearSelection()
    roof_it.setSelected(True)
    QtWidgets.QApplication.processEvents()
    assert win.selected_roof == bid

    # Hiding roof and running su_unhide_all restores it
    win.set_roof_hidden(bid, True)
    assert bid in win.hidden_roof_ids
    assert win.su_unhide_all() >= 1
    assert bid not in win.hidden_roof_ids


def test_scene_tree_context_menu_for_roof_row(win, monkeypatch):
    from PySide6 import QtCore

    bid = win.bid
    captured = []
    real_qmenu = QtWidgets.QMenu

    class _FakeMenu(real_qmenu):
        def exec(self, *_a, **_kw):
            captured.append(self)
            return None

    monkeypatch.setattr(QtWidgets, "QMenu", _FakeMenu)

    roof_item = _find_item(win.scene_tree, "roof", bid)
    monkeypatch.setattr(win.scene_tree, "itemAt", lambda _pos: roof_item)
    win._tree_menu(QtCore.QPoint(5, 5))
    assert captured
    actions = {a.text(): a for a in captured[-1].actions() if a.text()}
    assert {"Zoom to roof", "Hide roof", "Lock roof to walls", "Delete roof"} <= set(actions)

    # Trigger Hide roof via context menu
    actions["Hide roof"].trigger()
    assert bid in win.hidden_roof_ids

    # Re-open menu: now offers "Show roof" and "Show all buildings"
    win._refresh_scene_tree()
    roof_item = _find_item(win.scene_tree, "roof", bid)
    monkeypatch.setattr(win.scene_tree, "itemAt", lambda _pos: roof_item)
    win._tree_menu(QtCore.QPoint(5, 5))
    actions2 = {a.text(): a for a in captured[-1].actions() if a.text()}
    assert "Show roof" in actions2 and "Show all buildings" in actions2
    actions2["Show roof"].trigger()
    assert bid not in win.hidden_roof_ids

    # Trigger Lock roof to walls via context menu
    actions2["Lock roof to walls"].trigger()
    assert win.project.building(bid).roof.spec.locked is True

    # Trigger Delete roof via context menu
    actions2["Delete roof"].trigger()
    assert win.project.building(bid) is not None
    assert win.project.building(bid).roof is None

