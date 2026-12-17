"""Comprehensive automated QA test suite for 100% SketchUp Pro toolset & feature parity.

Verifies:
1. Large Tool Set: all 42/42 (38+) actions in ``win.lts_actions`` enabled — zero greyed-out tools.
2. Freehand Tool: ``simplify_freehand_points``, ``commit_freehand`` 3D building in 1 undo step, Undo/Redo,
   and ``FREEHAND`` CAD command.
3. Center-Point Arc Tool: ``center_arc_points`` geometry accuracy (90°, 180°, -45°, 24s), ``commit_center_arc``,
   ``ARC`` / ``ARCCENTER`` CAD commands, and VCB ``24s`` typing.
4. Pie Tool: ``pie_sector_points`` geometry accuracy (90°, 270°, 24s), ``commit_pie`` closed wedge 3D building
   in 1 undo step, and ``PIE`` CAD command.
5. Outliner Panel: hierarchical display of groups, buildings, and 3D models, ``OutlinerSearchEdit`` filtering,
   selection sync, and ``OUTLINER`` CAD command.
6. Fog Panel: ``set_fog``, ``fog_settings``, widget sync, ``Project.to_dict`` / ``from_dict`` round-trip,
   and ``FOG`` CAD command.
7. Two-Point Perspective: ``set_two_point_perspective(True)`` horizon leveling (``focal[2] == pos[2]``) &
   ``ViewUp == (0, 0, 1)``, and ``TWOPOINT`` / ``2PP`` CAD commands.
8. Hide / Unhide Last / Unhide All + View -> Hidden Objects: LIFO stack restore order and translucent ghost toggle.
9. Tag Folders & Dashes: ``tag_folder_btn`` enabled, ``add_tag_folder``, ``set_tag_folder``, folder eye toggle
   hiding/showing child tags together, ``set_tag_dash``, ``TAGFOLDER`` CAD command, and ``Project.to_dict`` /
   ``from_dict`` round-trip.
10. SketchUp Workspace Mode & Help Manual: ``SKETCHUP`` CAD command shows Large Tool Set + Default Tray,
    and ``HelpDialog`` documents Freehand, Pie, Outliner, Fog, Two-Point Perspective, and Tag Folders.
"""
from __future__ import annotations

import math

import numpy as np
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.project import ModelObject, Project, _translation
from postterra_sketchmapper.ui.help_dialog import (
    MANUAL_SECTIONS,
    HelpDialog,
    render_section_html,
)
from postterra_sketchmapper.ui.large_toolset import LARGE_TOOL_SET, MISSING_HINTS
from postterra_sketchmapper.ui.sketchup_draw_tools import (
    center_arc_points,
    pie_sector_points,
    simplify_freehand_points,
)
from postterra_sketchmapper.ui.tray_heads import FOLDER_ROLE, TagEyeDelegate


def _settle():
    QtWidgets.QApplication.processEvents()
    QtWidgets.QApplication.processEvents()


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.new_h.setValue(6.0)  # draw blocks at once, not flat shapes
    w.synchronous = True
    yield w
    w._may_close = lambda *a: True
    w.close()


def _add_test_model(prj: Project, name: str = "Cedar Tree", x: float = 18.0, y: float = -6.0) -> int:
    v = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.5]], dtype=float)
    f = np.array([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], dtype=np.int64)
    m = ModelObject(
        id=prj._next_model_id(),
        name=name,
        parts=[MeshPart(vertices=v, faces=f, name="mesh")],
        matrix=_translation(x, y, 0.0),
    )
    prj.models.append(m)
    return m.id


# ------------------------------------------------------------------ 1. Pure geometry tests (fast, no MainWindow)
def test_freehand_simplify_removes_jitter_and_preserves_shape():
    # Straight segment with small hand jitter along y=0 plus a crisp corner at (10, 0) -> (10, 8)
    xs = np.linspace(0.0, 10.0, 41)
    jitter = np.sin(np.linspace(0.0, 12.0 * math.pi, 41)) * 0.02
    leg1 = np.column_stack([xs, jitter])
    ys = np.linspace(0.0, 8.0, 33)[1:]
    leg2 = np.column_stack([np.full_like(ys, 10.0) + np.cos(ys * 5.0) * 0.015, ys])
    raw = np.vstack([leg1, leg2])

    simplified = simplify_freehand_points(raw, tol=0.08)
    assert len(simplified) < len(raw) // 4
    assert np.allclose(simplified[0], raw[0])
    assert np.allclose(simplified[-1], raw[-1])
    # Corner near (10, 0) must be preserved
    assert any(np.linalg.norm(p - np.array([10.0, 0.0])) < 0.25 for p in simplified)


@pytest.mark.parametrize(
    ("sweep", "pieces", "expected_end"),
    [
        (90.0, None, (0.0, 5.0, 0.0)),
        (180.0, None, (-5.0, 0.0, 0.0)),
        (-45.0, None, (5.0 * math.cos(-math.pi / 4), 5.0 * math.sin(-math.pi / 4), 0.0)),
        (90.0, 24, (0.0, 5.0, 0.0)),
    ],
)
def test_center_arc_points_geometry_accuracy(sweep, pieces, expected_end):
    centre = (0.0, 0.0, 0.0)
    start = (5.0, 0.0, 0.0)
    pts, radius, sweep_deg = center_arc_points(centre, start, sweep, pieces=pieces, per_turn=24)

    assert radius == pytest.approx(5.0)
    assert sweep_deg == pytest.approx(sweep)
    assert np.allclose(pts[0], start)
    assert np.allclose(pts[-1], expected_end, atol=1e-6)
    # Every point lies on the circle of radius 5 in the Z=0 plane
    assert np.allclose(pts[:, 2], 0.0, atol=1e-9)
    assert np.allclose(np.linalg.norm(pts - np.array(centre), axis=1), 5.0, atol=1e-6)
    if pieces is not None:
        assert len(pts) == pieces + 1  # 24s -> 24 segments -> 25 vertices


@pytest.mark.parametrize(
    ("sweep", "pieces", "expected_arc_end"),
    [
        (90.0, None, (0.0, 4.0, 0.0)),
        (270.0, None, (0.0, -4.0, 0.0)),
        (90.0, 24, (0.0, 4.0, 0.0)),
    ],
)
def test_pie_sector_points_geometry_accuracy(sweep, pieces, expected_arc_end):
    centre = (0.0, 0.0, 0.0)
    start = (4.0, 0.0, 0.0)
    ring, radius, sweep_deg = pie_sector_points(centre, start, sweep, pieces=pieces, per_turn=24)

    assert radius == pytest.approx(4.0)
    assert sweep_deg == pytest.approx(sweep)
    # Closed wedge ring: [centre, start, ...arc..., centre]
    assert np.allclose(ring[0], centre)
    assert np.allclose(ring[-1], centre)
    assert np.allclose(ring[1], start)
    assert np.allclose(ring[-2], expected_arc_end, atol=1e-6)
    arc_only = ring[1:-1]
    assert np.allclose(np.linalg.norm(arc_only - np.array(centre), axis=1), 4.0, atol=1e-6)
    if pieces is not None:
        assert len(arc_only) == pieces + 1
        assert len(ring) == pieces + 3


# ------------------------------------------------------------------ 2. Large Tool Set: 100% enabled (zero greyed)
def test_large_tool_set_all_tools_enabled(win):
    total_spec = sum(len(group) for group in LARGE_TOOL_SET)
    assert total_spec >= 38
    assert MISSING_HINTS == {}
    assert all(how is not None for group in LARGE_TOOL_SET for _slug, _label, how in group)
    assert len(win.lts_actions) == total_spec

    # Newly unlocked SketchUp tools are always enabled even on an empty scene
    for slug in ("freehand", "arc", "pie"):
        assert win.lts_actions[slug].isEnabled(), f"{slug} should be enabled"
    assert win.lts_actions["freehand"] is win.tool_actions["freehand"]
    assert win.lts_actions["arc"] is win.tool_actions["arc_center"]
    assert win.lts_actions["pie"] is win.tool_actions["pie"]

    # With a building selected, Make Component also unlocks -> 100% (42/42) Large Tool Set actions enabled
    b = win.project.add_building(box(0, 0, 4, 4), 4.0)
    win._after_model_change(select=[b.id])
    _settle()
    disabled = [slug for slug, act in win.lts_actions.items() if not act.isEnabled()]
    assert disabled == [], f"Found disabled Large Tool Set tools: {disabled}"


# ------------------------------------------------------------------ 3. Freehand, Center-Point Arc, and Pie in MainWindow
def test_freehand_commit_undo_and_cad_command(win):
    win.run_command("FREEHAND")
    assert win.click_mode == "freehand"
    assert win.tool_actions["freehand"].isChecked()

    before = len(win.project.buildings)
    # Noisy freehand loop roughly 6 m x 4 m
    t = np.linspace(0.0, 2.0 * math.pi, 60, endpoint=False)
    pts = np.column_stack([3.0 * np.cos(t) + 0.03 * np.sin(7 * t), 2.0 * np.sin(t) + 0.03 * np.cos(5 * t)])
    bid = win.commit_freehand(pts)
    assert bid is not None
    assert len(win.project.buildings) == before + 1

    bld = win.project.building(bid)
    assert bld is not None and bld.polygon.is_valid
    assert 14.0 < bld.polygon.area < 23.0  # approx pi * 3 * 2 ≈ 18.85 m²

    # Single Undo step removes the building; Redo restores it
    win.undo()
    assert len(win.project.buildings) == before
    assert win.project.building(bid) is None
    win.redo()
    assert len(win.project.buildings) == before + 1


def test_center_arc_commit_cad_commands_and_vcb_24s(win, monkeypatch):
    # ARC and ARCCENTER CAD commands switch mode to arc_center
    win.run_command("ARC")
    assert win.click_mode == "arc_center"
    win.set_mode("select")
    win.run_command("ARCCENTER")
    assert win.click_mode == "arc_center"

    # VCB typing "24s" via command bar submit routes into _su_draw_typed
    win._cmd_submit("24s")
    assert win._su_draw_pieces == 24

    # Interactive click + VCB typed radius & sweep hands off to poly with 24 segments (25 pts)
    monkeypatch.setattr(win, "_in_plan", lambda x, y: True)
    monkeypatch.setattr(win, "_plan_point", lambda x, y, base=None: np.array([x / 10.0, y / 10.0, 0.0]))
    assert win._su_draw_click(0, 0)  # centre at (0, 0)
    win._last_mouse = (50, 0)
    win._cmd_submit("5")
    win._cmd_submit("180")
    assert win.click_mode == "poly"
    assert len(win._draw_pts) == 25  # 24 segments + start point

    # Programmatic commit_center_arc creates a valid 3D building in 1 undo step
    before = len(win.project.buildings)
    bid = win.commit_center_arc((10.0, 0.0, 0.0), (14.0, 0.0, 0.0), 180.0, pieces=24)
    assert bid is not None
    assert len(win.project.buildings) == before + 1
    bld = win.project.building(bid)
    assert bld is not None and bld.polygon.is_valid
    assert 22.0 < bld.polygon.area < math.pi * 16.0 / 2.0 + 0.5  # half circle of r=4 ≈ 25.13 m²

    win.undo()
    assert len(win.project.buildings) == before


def test_pie_commit_undo_and_cad_command(win):
    win.run_command("PIE")
    assert win.click_mode == "pie"
    assert win.tool_actions["pie"].isChecked()

    win._cmd_submit("24s")
    assert win._su_draw_pieces == 24

    before = len(win.project.buildings)
    bid_90 = win.commit_pie((0.0, 0.0, 0.0), (4.0, 0.0, 0.0), 90.0)
    assert bid_90 is not None
    assert len(win.project.buildings) == before + 1
    b90 = win.project.building(bid_90)
    assert b90 is not None and b90.polygon.is_valid
    assert b90.polygon.area == pytest.approx(0.25 * math.pi * 16.0, rel=0.03)

    # 1 undo step removes the pie wedge building cleanly
    win.undo()
    assert len(win.project.buildings) == before

    # 270° three-quarter pie wedge
    bid_270 = win.commit_pie((12.0, 0.0, 0.0), (16.0, 0.0, 0.0), 270.0, pieces=24)
    assert bid_270 is not None
    b270 = win.project.building(bid_270)
    assert b270 is not None and b270.polygon.is_valid
    assert b270.polygon.area == pytest.approx(0.75 * math.pi * 16.0, rel=0.03)


# ------------------------------------------------------------------ 4. Outliner Panel
def test_outliner_hierarchy_search_and_selection(win):
    prj = win.project
    b_alpha = prj.add_building(box(0, 0, 4, 4), 4.0)
    b_alpha.name = "Alpha Tower"
    b_beta = prj.add_building(box(8, 0, 12, 4), 5.0)
    b_beta.name = "Beta Pavilion"
    mid = _add_test_model(prj, name="Cedar Tree", x=18.0, y=-4.0)
    grp = prj.make_group([b_alpha.id], [], "North Wing")
    win._after_model_change()

    win.run_command("OUTLINER")
    win.refresh_outliner()
    _settle()

    search = win.findChild(QtWidgets.QLineEdit, "OutlinerSearchEdit")
    assert search is not None and search is win.outliner_search
    tree = win.outliner_tree
    assert tree is not None

    # Inspect top-level and nested hierarchy: group contains Alpha Tower; Beta Pavilion & Cedar Tree at top level
    top_items = [tree.topLevelItem(i) for i in range(tree.topLevelItemCount())]
    top_data = {it.data(0, Qt.UserRole): it for it in top_items}
    assert ("group", grp.id) in top_data
    assert ("building", b_beta.id) in top_data
    assert ("model", mid) in top_data

    grp_item = top_data[("group", grp.id)]
    assert grp_item.childCount() == 1
    alpha_item = grp_item.child(0)
    assert alpha_item.data(0, Qt.UserRole) == ("building", b_alpha.id)

    # Search filtering: "Alpha" keeps parent group + Alpha visible, hides Beta & Cedar
    search.setText("Alpha")
    _settle()
    assert not grp_item.isHidden()
    assert not alpha_item.isHidden()
    assert top_data[("building", b_beta.id)].isHidden()
    assert top_data[("model", mid)].isHidden()

    # Search filtering: "Cedar" shows only the 3D model
    search.setText("Cedar")
    _settle()
    assert not top_data[("model", mid)].isHidden()
    assert grp_item.isHidden()
    assert top_data[("building", b_beta.id)].isHidden()

    # Clearing search restores all items
    search.clear()
    _settle()
    assert not grp_item.isHidden()
    assert not top_data[("building", b_beta.id)].isHidden()
    assert not top_data[("model", mid)].isHidden()

    # Selecting an item in Outliner updates MainWindow selection
    tree.clearSelection()
    top_data[("building", b_beta.id)].setSelected(True)
    _settle()
    assert b_beta.id in win._selected_building_ids()

    tree.clearSelection()
    top_data[("model", mid)].setSelected(True)
    _settle()
    assert mid in win.selected_models


# ------------------------------------------------------------------ 5. Fog Panel & Project round-trip
def test_fog_panel_project_roundtrip_and_cad_command(win):
    res = win.set_fog(True, start=20, end=120, use_bg=False, color=(180, 190, 200))
    assert res == {
        "enabled": True,
        "start": 20.0,
        "end": 120.0,
        "use_bg": False,
        "color": [180, 190, 200],
    }
    assert win.fog_settings() == res
    assert win.project.fog == res
    assert win.fog_enable_chk.isChecked() is True
    assert win.fog_start_slider.value() == 20
    assert win.fog_end_slider.value() == 120
    assert win.fog_use_bg_chk.isChecked() is False

    # Project.to_dict() / from_dict() round-trip
    doc = win.project.to_dict()
    assert doc["fog"] == res
    restored = Project.from_dict(doc)
    assert restored.fog == res

    # FOG CAD command toggles and opens panel without error
    win.run_command("FOG OFF")
    assert win.fog_settings()["enabled"] is False
    win.run_command("FOG ON")
    assert win.fog_settings()["enabled"] is True
    win.run_command("FOG")
    assert win.fog_settings()["enabled"] is True


# ------------------------------------------------------------------ 6. Two-Point Perspective
def test_two_point_perspective_camera_leveling_and_cad_commands(win):
    cam = win.main_view.renderer.GetActiveCamera()
    # Start from a tilted oblique 3D camera so leveling actually changes focal[2] & ViewUp
    cam.SetPosition(30.0, -30.0, 25.0)
    cam.SetFocalPoint(0.0, 0.0, 2.0)
    cam.SetViewUp(0.15, 0.25, 0.95)

    assert win.set_two_point_perspective(True) is True
    assert win.is_two_point_perspective() is True
    assert not cam.GetParallelProjection()

    pos = cam.GetPosition()
    focal = cam.GetFocalPoint()
    up = cam.GetViewUp()
    assert focal[2] == pytest.approx(pos[2], abs=1e-6)
    assert up == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)

    # Turn off and re-enable via TWOPOINT / 2PP CAD commands
    win.run_command("TWOPOINT OFF")
    assert win.is_two_point_perspective() is False

    cam.SetPosition(20.0, -25.0, 18.0)
    cam.SetFocalPoint(0.0, 0.0, 0.0)
    win.run_command("TWOPOINT")
    assert win.is_two_point_perspective() is True
    assert cam.GetFocalPoint()[2] == pytest.approx(cam.GetPosition()[2], abs=1e-6)
    assert cam.GetViewUp() == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)

    win.set_two_point_perspective(False)
    cam.SetPosition(15.0, -15.0, 14.0)
    cam.SetFocalPoint(0.0, 0.0, 1.0)
    win.run_command("2PP")
    assert win.is_two_point_perspective() is True
    assert cam.GetFocalPoint()[2] == pytest.approx(cam.GetPosition()[2], abs=1e-6)
    assert cam.GetViewUp() == pytest.approx((0.0, 0.0, 1.0), abs=1e-6)


# ------------------------------------------------------------------ 7. Hide / Unhide Last / Unhide All + Hidden Objects
def test_hide_unhide_lifo_and_show_hidden_objects(win):
    b1 = win.project.add_building(box(0, 0, 5, 5), 4.0)
    b1.name = "House 1"
    b2 = win.project.add_building(box(10, 0, 15, 5), 6.0)
    b2.name = "House 2"
    win._after_model_change()

    # Hide building 1, then hide building 2
    win._set_selection({b1.id}, set())
    assert win.su_hide_selection() == 1
    assert b1.id in win.hidden_ids and b2.id not in win.hidden_ids

    win._set_selection({b2.id}, set())
    assert win.su_hide_selection() == 1
    assert b1.id in win.hidden_ids and b2.id in win.hidden_ids

    # su_unhide_last() restores building 2 ONLY while building 1 stays hidden
    assert win.su_unhide_last() == 1
    assert b2.id not in win.hidden_ids
    assert b1.id in win.hidden_ids

    # View -> Hidden Objects toggles ghost preview on and off cleanly while b1 is hidden
    assert win.show_hidden_objects() is False
    assert win.set_show_hidden_objects(True) is True
    assert win.show_hidden_objects() is True
    assert len(win._supro_ghost_actors) >= 1
    assert win.set_show_hidden_objects(False) is False
    assert win.show_hidden_objects() is False
    assert win._supro_ghost_actors == []

    # su_unhide_all() restores building 1 too
    assert win.su_unhide_all() == 1
    assert len(win.hidden_ids) == 0

    # CAD commands HIDE / UNHIDE / UNHIDEALL
    win._set_selection({b1.id}, set())
    win.run_command("HIDE")
    win._set_selection({b2.id}, set())
    win.run_command("HIDE")
    assert {b1.id, b2.id} <= win.hidden_ids
    win.run_command("UNHIDE")
    assert b2.id not in win.hidden_ids and b1.id in win.hidden_ids
    win.run_command("UNHIDEALL")
    assert len(win.hidden_ids) == 0


# ------------------------------------------------------------------ 8. Tag Folders & Dashes + Round-trip
def test_tag_folders_dashes_eye_toggle_and_roundtrip(win):
    assert win.tag_folder_btn.isEnabled() is True

    win.project.add_layer("Columns")
    win.project.add_layer("Beams")
    folder = win.add_tag_folder("Structure")
    assert folder == "Structure"
    assert "Structure" in win.project.tag_folders

    assert win.set_tag_folder("Columns", "Structure") is True
    assert win.set_tag_folder("Beams", "Structure") is True
    assert win.project.layer("Columns").folder == "Structure"
    assert win.project.layer("Beams").folder == "Structure"

    # Find folder row in layer_tree and toggle its eye: hides ALL child tags together
    win._refresh_layers()
    _settle()
    tree = win.layer_tree
    folder_item = next(
        tree.topLevelItem(i)
        for i in range(tree.topLevelItemCount())
        if tree.topLevelItem(i).data(0, FOLDER_ROLE) == "Structure"
    )
    assert folder_item.childCount() == 2

    TagEyeDelegate.toggle(folder_item)
    _settle()
    assert win.project.layer("Columns").visible is False
    assert win.project.layer("Beams").visible is False

    # Re-fetch folder item (tree refreshed) and toggle eye back ON: shows ALL child tags together
    folder_item = next(
        tree.topLevelItem(i)
        for i in range(tree.topLevelItemCount())
        if tree.topLevelItem(i).data(0, FOLDER_ROLE) == "Structure"
    )
    TagEyeDelegate.toggle(folder_item)
    _settle()
    assert win.project.layer("Columns").visible is True
    assert win.project.layer("Beams").visible is True

    # Set tag dash style
    assert win.set_tag_dash("Columns", "Dashed") is True
    assert win.project.layer("Columns").dash == "Dashed"

    # TAGFOLDER CAD command
    win.run_command("TAGFOLDER MEP")
    assert "MEP" in win.project.tag_folders

    # Project.to_dict() / from_dict() round-trip preserves folders & dashes
    doc = win.project.to_dict()
    assert "Structure" in doc["tag_folders"] and "MEP" in doc["tag_folders"]
    restored = Project.from_dict(doc)
    assert "Structure" in restored.tag_folders and "MEP" in restored.tag_folders
    assert restored.layer("Columns").folder == "Structure"
    assert restored.layer("Beams").folder == "Structure"
    assert restored.layer("Columns").dash == "Dashed"


# ------------------------------------------------------------------ 9. SketchUp Workspace Mode & Help Manual
def test_sketchup_workspace_cad_command_and_help_manual(win):
    win.run_command("SKETCHUP")
    _settle()
    assert win.lts_bar.isVisibleTo(win)
    assert win.default_tray_shown()
    assert win.default_tray.isVisibleTo(win)

    # HelpDialog & rendered manual contain every new SketchUp Pro feature
    section_keys = [sec[0] for sec in MANUAL_SECTIONS]
    combined_html = "\n".join(render_section_html(k, "light") for k in section_keys)
    required = [
        "Freehand",
        "Pie",
        "Outliner",
        "Fog",
        "Two-Point Perspective",
        "Tag Folders",
    ]
    for kw in required:
        assert kw in combined_html, f"Expected {kw!r} in Help Manual HTML"

    dlg = win.show_guide()
    _settle()
    assert isinstance(dlg, HelpDialog)
    browser = dlg.findChild(QtWidgets.QTextBrowser, "HelpContentBrowser")
    assert browser is not None
    plain_all = []
    for k in section_keys:
        dlg.select_section(k)
        _settle()
        plain_all.append(browser.toPlainText())
    full_plain = "\n".join(plain_all)
    for kw in required:
        assert kw in full_plain, f"Expected {kw!r} in rendered HelpDialog plain text"
    dlg.close()

    # SKETCHUP OFF returns cleanly to PostTerra layout
    win.run_command("SKETCHUP OFF")
    _settle()
    assert not win.lts_bar.isVisibleTo(win)
    assert not win.default_tray_shown()
