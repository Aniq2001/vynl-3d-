"""Tests for SketchUp Full Architectural Scenes, Component Edit Isolation (Hide Rest of Model /
Hide Similar Components), and Outliner Drag-and-Drop Reparenting."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project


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
        menu = next(
            a.menu()
            for a in menu.actions()
            if a.menu() is not None and a.text().replace("&", "") == title
        )
    return menu


def _add_test_model(prj: Project, name: str = "BoxModel", x: float = 0.0, y: float = 0.0) -> int:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ],
        dtype=float,
    )
    faces = np.array(
        [
            [0, 1, 2], [0, 2, 3],
            [4, 6, 5], [4, 7, 6],
            [0, 4, 5], [0, 5, 1],
            [1, 5, 6], [1, 6, 2],
            [2, 6, 7], [2, 7, 3],
            [3, 7, 4], [3, 4, 0],
        ],
        dtype=np.int64,
    )
    m_mat = np.eye(4, dtype=float)
    m_mat[:3, 3] = [x, y, 0.0]
    mid = prj._next_model_id()
    prj.models.append(
        ModelObject(
            id=mid,
            name=name,
            parts=[MeshPart(vertices=verts, faces=faces, name=name, color=(180, 160, 140))],
            matrix=m_mat,
            layer="0",
        )
    )
    return mid


def _find_outliner_item(tree: QtWidgets.QTreeWidget, kind: str, key: int) -> QtWidgets.QTreeWidgetItem | None:
    def _walk(item: QtWidgets.QTreeWidgetItem):
        if item.data(0, Qt.UserRole) == (kind, key):
            return item
        for i in range(item.childCount()):
            found = _walk(item.child(i))
            if found is not None:
                return found
        return None

    for i in range(tree.topLevelItemCount()):
        found = _walk(tree.topLevelItem(i))
        if found is not None:
            return found
    return None


# ================================================================== 1. Full Architectural Scenes
def test_scene_captures_and_restores_all_architectural_properties(win):
    prj = win.project
    prj.add_layer("Walls")
    prj.add_layer("Furniture")
    b1 = prj.add_building(box(0, 0, 5, 5), 4.0)
    b2 = prj.add_building(box(10, 0, 15, 5), 6.0)
    b2.layer = "Furniture"
    mid = _add_test_model(prj, name="Table", x=2.0, y=2.0)
    win._after_model_change()

    # Configure rich architectural state for Scene 1
    win._set_camera({
        "position": [25.0, -35.0, 20.0],
        "focal_point": [5.0, 2.0, 2.0],
        "up": [0.0, 0.0, 1.0],
        "parallel": False,
        "parallel_scale": 18.0,
        "view_angle": 35.0,
    })
    prj.layer("Walls").visible = True
    prj.layer("Furniture").visible = False
    win.hidden_ids = {b2.id}
    win.hidden_models = {mid}
    win.set_section([4.0, 2.0, 1.5], [1.0, 0.0, 0.0])
    win._set_section_on(True)
    win._set_section_plane_shown(False)
    win.set_face_style("xray")
    win.set_back_edges(True)
    win.set_fog(True, start=15.0, end=95.0, use_bg=False, color=(155, 175, 195))
    win.sun_lat.setValue(35.5)
    win.sun_date.setDate(QtCore.QDate(2026, 6, 21))
    win.sun_time.setValue(38)  # 09:30
    win.sun_on.setChecked(True)
    win.set_draw_axes(30.0, (2.0, 4.0))

    s1 = win.add_scene_now("Section Study")
    assert s1["name"] == "Section Study"
    assert s1["include_camera"] is True
    assert s1["include_hidden"] is True
    assert s1["include_tags"] is True
    assert s1["include_section"] is True
    assert s1["include_style"] is True
    assert s1["include_shadows"] is True
    assert s1["include_axes"] is True
    assert s1["hidden"]["buildings"] == [b2.id]
    assert s1["hidden"]["models"] == [mid]
    assert s1["tags"]["Furniture"] is False and s1["tags"]["Walls"] is True
    assert s1["section"]["active"] is True
    assert s1["style"]["face_style"] == "xray" and s1["style"]["xray"] is True
    assert s1["style"]["back_edges"] is True
    assert s1["style"]["fog"]["enabled"] is True and s1["style"]["fog"]["color"] == [155, 175, 195]
    assert s1["shadows"]["enabled"] is True and s1["shadows"]["time_step"] == 38
    assert s1["axes"]["angle"] == pytest.approx(30.0) and s1["axes"]["origin"] == pytest.approx([2.0, 4.0])

    # Configure contrasting state for Scene 2
    win._set_camera({
        "position": [-20.0, -40.0, 30.0],
        "focal_point": [0.0, 0.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "parallel": True,
        "parallel_scale": 22.0,
        "view_angle": 30.0,
    })
    prj.layer("Furniture").visible = True
    prj.layer("Walls").visible = False
    win.hidden_ids = set()
    win.hidden_models = set()
    win.clear_section()
    win.set_face_style("textured")
    win.set_back_edges(False)
    win.set_fog(False)
    win.sun_lat.setValue(51.5)
    win.sun_date.setDate(QtCore.QDate(2026, 12, 21))
    win.sun_time.setValue(56)  # 14:00
    win.sun_on.setChecked(False)
    win.set_draw_axes(0.0, (0.0, 0.0))

    s2 = win.add_scene_now("Exterior Ortho")
    assert s2["section"]["active"] is False

    # Switch back to Scene 1 -> every enabled property must restore
    win.go_to_scene(0, animate=False)
    assert np.allclose(win._camera_state()["position"], [25.0, -35.0, 20.0], atol=1e-4)
    assert win._camera_state()["parallel"] is False
    assert prj.layer("Furniture").visible is False
    assert prj.layer("Walls").visible is True
    assert win.hidden_ids == {b2.id}
    assert win.hidden_models == {mid}
    assert win.section is not None
    assert np.allclose(win.section["origin"], [4.0, 2.0, 1.5])
    assert np.allclose(win.section["normal"], [1.0, 0.0, 0.0])
    assert win.section_on is True
    assert win.section_plane_shown is False
    assert win.face_style == "xray"
    assert win.back_edges is True
    assert win.fog_settings()["enabled"] is True
    assert win.fog_settings()["color"] == [155, 175, 195]
    assert win.sun_on.isChecked() is True
    assert win.sun_lat.value() == pytest.approx(35.5)
    assert win.sun_date.date() == QtCore.QDate(2026, 6, 21)
    assert win.sun_time.value() == 38
    assert win.draw_axes()[0] == pytest.approx(30.0)
    assert np.allclose(win.draw_axes()[1], [2.0, 4.0])

    # Switch to Scene 2 -> every property cleanly switches back
    win.go_to_scene(1, animate=False)
    assert np.allclose(win._camera_state()["position"], [-20.0, -40.0, 30.0], atol=1e-4)
    assert win._camera_state()["parallel"] is True
    assert prj.layer("Furniture").visible is True
    assert prj.layer("Walls").visible is False
    assert win.hidden_ids == set()
    assert win.hidden_models == set()
    assert win.section is None
    assert win.face_style == "textured"
    assert win.back_edges is False
    assert win.fog_settings()["enabled"] is False
    assert win.sun_on.isChecked() is False
    assert win.sun_lat.value() == pytest.approx(51.5)
    assert win.sun_time.value() == 56
    assert win.draw_axes()[0] == pytest.approx(0.0)
    assert np.allclose(win.draw_axes()[1], [0.0, 0.0])


def test_scene_panel_property_flags_control_restore(win):
    prj = win.project
    prj.add_layer("Roof")
    prj.layer("Roof").visible = False
    win.set_face_style("mono")
    win._set_camera({
        "position": [10.0, -20.0, 15.0],
        "focal_point": [0.0, 0.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "parallel": False,
        "parallel_scale": 10.0,
        "view_angle": 30.0,
    })
    win.open_panel("scenes")
    win.add_scene_now("Style Only")
    _settle()

    # Panel exposes all 7 checkboxes and Update button
    expected_flags = {
        "include_camera", "include_hidden", "include_tags",
        "include_section", "include_style", "include_shadows", "include_axes",
    }
    assert set(win.scene_prop_checks.keys()) == expected_flags
    assert win.scene_update_btn is not None and win.scene_update_btn.isEnabled()

    # Disable Camera & Tags on Scene 0 via the panel checkboxes
    win.scene_list.setCurrentRow(0)
    _settle()
    win.scene_prop_checks["include_camera"].setChecked(False)
    win.scene_prop_checks["include_tags"].setChecked(False)
    _settle()
    assert prj.scenes[0]["include_camera"] is False
    assert prj.scenes[0]["include_tags"] is False

    # Mutate camera, tag visibility, and face style
    new_pos = [99.0, -88.0, 77.0]
    win._set_camera({
        "position": new_pos,
        "focal_point": [1.0, 2.0, 3.0],
        "up": [0.0, 0.0, 1.0],
        "parallel": False,
        "parallel_scale": 15.0,
        "view_angle": 30.0,
    })
    prj.layer("Roof").visible = True
    win.set_face_style("textured")

    # Switching to Scene 0 must restore face style, but keep current camera & Roof tag visibility
    win.go_to_scene(0, animate=False)
    assert win.face_style == "mono"
    assert np.allclose(win._camera_state()["position"], new_pos, atol=1e-4)
    assert prj.layer("Roof").visible is True


def test_update_scene_and_undo_redo(win):
    prj = win.project
    prj.add_layer("Structure")
    prj.layer("Structure").visible = True
    win.set_face_style("textured")
    win.set_draw_axes(0.0, (0.0, 0.0))
    win._set_camera({
        "position": [10.0, -10.0, 10.0],
        "focal_point": [0.0, 0.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "parallel": False,
        "parallel_scale": 10.0,
        "view_angle": 30.0,
    })
    scene = win.add_scene_now("Plan A")
    scene_id = scene["id"]

    # Change live state and disable include_axes so Update preserves old axes snapshot
    prj.update_scene(scene_id, include_axes=False, checkpoint=False)
    prj.layer("Structure").visible = False
    win.set_face_style("shaded")
    win.sun_on.setChecked(True)
    win.set_draw_axes(45.0, (5.0, 5.0))
    win._set_camera({
        "position": [50.0, -60.0, 40.0],
        "focal_point": [2.0, 2.0, 0.0],
        "up": [0.0, 0.0, 1.0],
        "parallel": False,
        "parallel_scale": 20.0,
        "view_angle": 30.0,
    })

    win.update_scene_now(scene_id)
    assert prj.scenes[0]["style"]["face_style"] == "shaded"
    assert prj.scenes[0]["tags"]["Structure"] is False
    assert prj.scenes[0]["shadows"]["enabled"] is True
    assert np.allclose(prj.scenes[0]["camera"]["position"], [50.0, -60.0, 40.0], atol=1e-4)
    # include_axes was False -> original axes snapshot stayed at 0°
    assert prj.scenes[0]["axes"]["angle"] == pytest.approx(0.0)

    # Undo reverts Scene 0 to before update_scene_now
    win.undo()
    assert prj.scenes[0]["style"]["face_style"] == "textured"
    assert prj.scenes[0]["tags"]["Structure"] is True
    assert prj.scenes[0]["shadows"]["enabled"] is False
    assert np.allclose(prj.scenes[0]["camera"]["position"], [10.0, -10.0, 10.0], atol=1e-4)

    # Redo restores updated Scene 0
    win.redo()
    assert prj.scenes[0]["style"]["face_style"] == "shaded"
    assert prj.scenes[0]["tags"]["Structure"] is False
    assert prj.scenes[0]["shadows"]["enabled"] is True
    assert np.allclose(prj.scenes[0]["camera"]["position"], [50.0, -60.0, 40.0], atol=1e-4)


def test_legacy_camera_only_ptsm_and_full_scene_roundtrip(win, tmp_path):
    # 1. Craft a legacy .ptsm containing ONLY camera-only scene dict
    prj = Project()
    prj.new_scene()
    prj.add_layer("Interior")
    legacy_path = tmp_path / "legacy_scenes.ptsm"
    prj.save(legacy_path)
    with zipfile.ZipFile(legacy_path, "r") as zin:
        doc = json.loads(zin.read("project.json"))
    doc["scenes"] = [{
        "name": "Legacy Camera",
        "camera": {
            "position": [12.0, -18.0, 14.0],
            "focal_point": [1.0, 2.0, 0.0],
            "up": [0.0, 0.0, 1.0],
            "parallel": False,
            "parallel_scale": 12.0,
            "view_angle": 30.0,
        },
    }]
    with zipfile.ZipFile(legacy_path, "w", zipfile.ZIP_DEFLATED) as zout:
        zout.writestr("project.json", json.dumps(doc))

    loaded_zip = Project.open(legacy_path)
    loaded_dict = Project.from_dict(doc)
    for loaded in (loaded_zip, loaded_dict):
        assert len(loaded.scenes) == 1
        sc = loaded.scenes[0]
        assert sc["name"] == "Legacy Camera"
        assert sc["camera"]["position"] == [12.0, -18.0, 14.0]
        assert sc["include_camera"] is True
        # Legacy scene has no extra state snapshots -> will not clobber live state
        assert "tags" not in sc and "style" not in sc and "shadows" not in sc and "section" not in sc

    # Switching to legacy scene restores camera without clobbering live style/tags/fog/shadows
    win.project = loaded_zip
    win.project.layer("Interior").visible = False
    win.set_face_style("mono")
    win.set_fog(True, start=10.0, end=80.0)
    win.sun_on.setChecked(True)
    win.set_draw_axes(25.0, (1.0, 2.0))
    win.go_to_scene(0, animate=False)
    assert np.allclose(win._camera_state()["position"], [12.0, -18.0, 14.0], atol=1e-4)
    assert win.project.layer("Interior").visible is False
    assert win.face_style == "mono"
    assert win.fog_settings()["enabled"] is True
    assert win.sun_on.isChecked() is True
    assert win.draw_axes()[0] == pytest.approx(25.0)

    # 2. Full architectural scene save & reload round-trip
    win.add_scene_now("Full Arch", include_shadows=False)
    full_path = tmp_path / "full_scenes.ptsm"
    win.project.save(full_path)
    reopened = Project.open(full_path)
    assert len(reopened.scenes) == 2
    full_sc = reopened.scenes[1]
    assert full_sc["name"] == "Full Arch"
    assert full_sc["include_shadows"] is False
    assert full_sc["include_style"] is True
    assert full_sc["tags"]["Interior"] is False
    assert full_sc["style"]["face_style"] == "mono"
    assert full_sc["style"]["fog"]["enabled"] is True
    assert full_sc["axes"]["angle"] == pytest.approx(25.0)


# ================================================================== 2. Hide Rest of Model & Hide Similar Components
def test_hide_rest_of_model_group_edit_isolation_and_restore(win):
    prj = win.project
    b_in = prj.add_building(box(0, 0, 4, 4), 4.0)
    b_out = prj.add_building(box(10, 0, 14, 4), 5.0)
    m_out = _add_test_model(prj, name="Lamp", x=12.0, y=6.0)
    grp = prj.make_group([b_in.id], [], "Core Group")
    win._after_model_change()

    # Verify View -> Component Edit menu actions and shortcut
    comp_edit = _menu(win, "View", "Component Edit")
    labels = [a.text().replace("&", "") for a in comp_edit.actions()]
    assert "Hide Rest of Model" in labels
    assert "Hide Similar Components" in labels
    assert win.hide_rest_act.shortcut().toString() == "Ctrl+Alt+H"

    # Enter group edit with isolation OFF -> outside geometry is faded, not hidden
    assert win.open_group(grp.id)
    assert win.hide_rest_of_model is False
    assert win.edit_hidden_context() == (set(), set())
    assert win.faded_context() == ({b_out.id}, {m_out})
    assert len(win._faded_names) > 0

    # Toggle Hide Rest of Model ON -> non-context actors completely hidden
    win.set_hide_rest_of_model(True)
    assert win.hide_rest_of_model is True
    assert win.hide_rest_act.isChecked() is True
    assert win.edit_hidden_context() == ({b_out.id}, {m_out})
    assert win.faded_context() == (set(), set())
    assert win._faded_names == []
    hb, hm = win._hidden_now()
    assert b_out.id in hb and b_in.id not in hb
    assert m_out in hm
    # Manual hidden sets must not be polluted
    assert win.hidden_ids == set() and win.hidden_models == set()

    # Toggle Hide Rest of Model OFF while still inside group -> faded actors return
    win.set_hide_rest_of_model(False)
    assert win.edit_hidden_context() == (set(), set())
    assert win.faded_context() == ({b_out.id}, {m_out})
    assert len(win._faded_names) > 0

    # Turn ON again, then exit group edit -> everything cleanly restored
    win.set_hide_rest_of_model(True)
    assert win._faded_names == []
    assert win.close_group()
    assert win.edit_path == []
    assert win.edit_hidden_context() == (set(), set())
    hb2, hm2 = win._hidden_now()
    assert b_out.id not in hb2 and m_out not in hm2


def test_hide_similar_components_orthogonal_to_hide_rest(win):
    prj = win.project
    b_chair = prj.add_building(box(0, 0, 2, 2), 2.0)
    b_room = prj.add_building(box(20, 0, 26, 6), 4.0)
    _defn, c1 = prj.make_component([b_chair.id], [], name="Chair")
    mat = np.eye(4)
    mat[:3, 3] = [6.0, 0.0, 0.0]
    c2 = prj.place_component("Chair", matrix=mat)
    c2_b, _ = prj.group_items(c2.id)
    assert len(c2_b) == 1
    win._after_model_change()

    assert win.open_group(c1.id)
    # 1. Both OFF -> both sibling c2 and unrelated room are faded
    assert win.edit_hidden_context() == (set(), set())
    assert win.faded_context()[0] == (c2_b | {b_room.id})

    # 2. Hide Similar Components ON, Hide Rest OFF -> sibling c2 hidden, room stays faded
    win.set_hide_similar_components(True)
    assert win.hide_similar_act.isChecked() is True
    assert win.edit_hidden_context()[0] == c2_b
    assert win.faded_context()[0] == {b_room.id}
    assert len(win._faded_names) > 0

    # 3. Hide Rest ON, Hide Similar OFF -> room hidden, sibling c2 stays faded
    win.set_hide_similar_components(False)
    win.set_hide_rest_of_model(True)
    assert win.edit_hidden_context()[0] == {b_room.id}
    assert win.faded_context()[0] == c2_b
    assert len(win._faded_names) > 0

    # 4. Both ON -> complete isolation, zero faded actors
    win.set_hide_similar_components(True)
    assert win.edit_hidden_context()[0] == (c2_b | {b_room.id})
    assert win.faded_context() == (set(), set())
    assert win._faded_names == []

    # 5. Exit edit context -> all restored
    assert win.close_group()
    assert win.edit_hidden_context() == (set(), set())
    hb, _ = win._hidden_now()
    assert not (hb & (c2_b | {b_room.id}))


# ================================================================== 3. Outliner Drag-and-Drop Reparenting
def test_outliner_reparent_hierarchy_drag_drop_and_undo_redo(win):
    prj = win.project
    b1 = prj.add_building(box(0, 0, 4, 4), 4.0)
    b1.name = "Tower A"
    b2 = prj.add_building(box(8, 0, 12, 4), 5.0)
    b2.name = "Tower B"
    b3 = prj.add_building(box(16, 0, 20, 4), 6.0)
    b3.name = "Annex"
    mid = _add_test_model(prj, name="Tree", x=22.0, y=0.0)
    g1 = prj.make_group([b1.id], [], "Wing 1")
    g2 = prj.make_group([b2.id], [], "Wing 2")
    win._after_model_change()

    win.open_panel("outliner")
    win.refresh_outliner()
    _settle()

    tree = win.outliner_tree
    assert tree.dragEnabled() is True
    assert tree.acceptDrops() is True
    assert tree.dragDropMode() == QtWidgets.QAbstractItemView.InternalMove

    # Check item drag/drop flags
    g1_it = _find_outliner_item(tree, "group", g1.id)
    b3_it = _find_outliner_item(tree, "building", b3.id)
    m_it = _find_outliner_item(tree, "model", mid)
    assert g1_it is not None and b3_it is not None and m_it is not None
    assert bool(g1_it.flags() & Qt.ItemIsDragEnabled) and bool(g1_it.flags() & Qt.ItemIsDropEnabled)
    assert bool(b3_it.flags() & Qt.ItemIsDragEnabled) and not bool(b3_it.flags() & Qt.ItemIsDropEnabled)
    assert bool(m_it.flags() & Qt.ItemIsDragEnabled) and not bool(m_it.flags() & Qt.ItemIsDropEnabled)

    # 1. Reparent top-level model into Wing 1
    assert win.outliner_reparent([("model", mid)], g1.id) is True
    assert prj.owner_of("model", mid) == g1.id
    m_it_nested = _find_outliner_item(tree, "model", mid)
    assert m_it_nested is not None and m_it_nested.parent().data(0, Qt.UserRole) == ("group", g1.id)

    # 2. Reparent Wing 2 (child group) into Wing 1
    assert win.outliner_reparent([("group", g2.id)], g1.id) is True
    assert prj.group(g2.id).parent == g1.id
    g2_it_nested = _find_outliner_item(tree, "group", g2.id)
    assert g2_it_nested is not None and g2_it_nested.parent().data(0, Qt.UserRole) == ("group", g1.id)

    # 3. Synthetic Qt QDropEvent: drag loose building Annex onto Wing 1 item
    b3_it = _find_outliner_item(tree, "building", b3.id)
    g1_it = _find_outliner_item(tree, "group", g1.id)
    tree.clearSelection()
    b3_it.setSelected(True)
    g1_center = tree.visualItemRect(g1_it).center()
    mime = QtCore.QMimeData()
    drop_into = QtGui.QDropEvent(
        QtCore.QPointF(g1_center),
        Qt.MoveAction,
        mime,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    # Emulate internal drag source by monkeypatching source() to tree
    drop_into.source = lambda: tree
    tree.dropEvent(drop_into)
    assert drop_into.isAccepted()
    assert prj.owner_of("building", b3.id) == g1.id

    # 4. Synthetic Qt QDropEvent onto empty viewport background -> un-nest Annex back to top level
    b3_it_nested = _find_outliner_item(tree, "building", b3.id)
    assert b3_it_nested is not None and b3_it_nested.parent() is not None
    tree.clearSelection()
    b3_it_nested.setSelected(True)
    empty_pt = QtCore.QPoint(tree.viewport().width() - 2, tree.viewport().height() - 2)
    # Guarantee empty_pt hits no item
    if tree.itemAt(empty_pt) is not None:
        empty_pt = QtCore.QPoint(5, tree.viewport().height() + 400)
    drop_root = QtGui.QDropEvent(
        QtCore.QPointF(empty_pt),
        Qt.MoveAction,
        mime,
        Qt.LeftButton,
        Qt.NoModifier,
    )
    drop_root.source = lambda: tree
    tree.dropEvent(drop_root)
    assert drop_root.isAccepted()
    assert prj.owner_of("building", b3.id) is None
    b3_top = _find_outliner_item(tree, "building", b3.id)
    assert b3_top is not None and b3_top.parent() is None

    # 5. Undo/Redo reverses and replays reparent cleanly
    win.undo()  # undoes un-nest -> Annex back in Wing 1
    assert prj.owner_of("building", b3.id) == g1.id
    win.undo()  # undoes Annex into Wing 1 -> Annex back at top level
    assert prj.owner_of("building", b3.id) is None
    win.undo()  # undoes Wing 2 into Wing 1 -> Wing 2 back at top level
    assert prj.group(g2.id).parent is None
    g2_top = _find_outliner_item(tree, "group", g2.id)
    assert g2_top is not None and g2_top.parent() is None

    win.redo()  # replays Wing 2 into Wing 1
    assert prj.group(g2.id).parent == g1.id
    g2_again = _find_outliner_item(tree, "group", g2.id)
    assert g2_again is not None and g2_again.parent().data(0, Qt.UserRole) == ("group", g1.id)


def test_outliner_reparent_rejects_cycles_self_and_component_recursion(win):
    prj = win.project
    b1 = prj.add_building(box(0, 0, 3, 3), 3.0)
    b2 = prj.add_building(box(5, 0, 8, 3), 3.0)
    b3 = prj.add_building(box(10, 0, 13, 3), 3.0)
    g1 = prj.make_group([b1.id], [], "Outer")
    g2 = prj.make_group([b2.id], [], "Middle")
    g3 = prj.make_group([b3.id], [], "Inner")
    assert prj.reparent_item("group", g2.id, g1.id) is True
    assert prj.reparent_item("group", g3.id, g2.id) is True
    win._after_model_change()

    undo_before = len(prj._undo)

    # Cannot drag group into itself
    assert prj.can_reparent("group", g1.id, g1.id)[0] is False
    with pytest.raises(ValueError, match="itself"):
        prj.reparent_item("group", g1.id, g1.id)
    assert win.outliner_reparent([("group", g1.id)], g1.id) is False

    # Cannot drag group into its child or grandchild (cycle prevention)
    assert prj.can_reparent("group", g1.id, g2.id)[0] is False
    assert prj.can_reparent("group", g1.id, g3.id)[0] is False
    with pytest.raises(ValueError, match="descendant"):
        prj.reparent_item("group", g1.id, g3.id)
    assert win.outliner_reparent([("group", g1.id)], g2.id) is False
    assert win.outliner_reparent([("group", g1.id)], g3.id) is False

    # Hierarchy & undo stack untouched by rejected cycles
    assert prj.group(g1.id).parent is None
    assert prj.group(g2.id).parent == g1.id
    assert prj.group(g3.id).parent == g2.id
    assert len(prj._undo) == undo_before

    # Cannot drag a component instance into another copy of the same component definition
    b_comp = prj.add_building(box(20, 0, 22, 2), 2.0)
    _d, c1 = prj.make_component([b_comp.id], [], name="Unit")
    m = np.eye(4)
    m[:3, 3] = [5.0, 0.0, 0.0]
    c2 = prj.place_component("Unit", matrix=m)
    assert prj.can_reparent("component", c1.id, c2.id)[0] is False
    with pytest.raises(ValueError, match="copy of itself"):
        prj.reparent_item("component", c1.id, c2.id)
    assert win.outliner_reparent([("component", c1.id)], c2.id) is False
