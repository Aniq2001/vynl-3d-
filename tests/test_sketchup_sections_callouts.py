"""Tests for SketchUp Multiple Named Section Planes, Live 3D Section Cut Fill,
and Leader-Arrow Text Callouts with Auto-Measurements."""
from __future__ import annotations

import json
import zipfile

import numpy as np
import pytest
from shapely.geometry import Polygon, box

from postterra_sketchmapper import roofs, section_fill
from postterra_sketchmapper.project import DEFAULT_SECTION_FILL_COLOR, KNOWN_KEYS, Project


def _mesh_area(verts: np.ndarray, faces: np.ndarray) -> float:
    if len(faces) == 0:
        return 0.0
    v0 = verts[faces[:, 0]]
    v1 = verts[faces[:, 1]]
    v2 = verts[faces[:, 2]]
    return float(0.5 * np.linalg.norm(np.cross(v1 - v0, v2 - v0), axis=1).sum())


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    yield w
    w._may_close = lambda: True
    w.close()


# =========================================================================== 1. Project section planes & persistence
def test_multiple_named_section_planes_crud_undo_redo_and_ptsm_roundtrip(tmp_path):
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 6), height=8.0, base_z=0.0)

    sp_a = prj.add_section_plane((5.0, 3.0, 4.0), (1.0, 0.0, 0.0))
    assert sp_a["id"] == 1
    assert sp_a["name"] == "Section A"
    assert sp_a["symbol"] == "A"
    assert sp_a["active"] is True and sp_a["visible"] is True
    assert np.allclose(sp_a["normal"], (1.0, 0.0, 0.0))

    sp_b = prj.add_section_plane((5.0, 3.0, 4.0), (0.0, 2.0, 0.0), name="North Cut", symbol="B")
    assert sp_b["id"] == 2
    assert sp_b["name"] == "North Cut"
    assert sp_b["symbol"] == "B"
    assert np.allclose(sp_b["normal"], (0.0, 1.0, 0.0))  # normalized to unit length
    assert len(prj.active_section_planes()) == 2

    # Toggle active & visible
    prj.set_section_plane_active(sp_a["id"], False)
    assert [sp["id"] for sp in prj.active_section_planes()] == [sp_b["id"]]
    prj.set_section_plane_visible(sp_b["id"], False)
    assert prj.section_plane_by_id(sp_b["id"])["visible"] is False

    # Reverse cut direction
    prj.reverse_section_plane(sp_b["id"])
    assert np.allclose(prj.section_plane_by_id(sp_b["id"])["normal"], (0.0, -1.0, 0.0))

    # Section fill settings
    assert prj.section_fill_enabled is True
    assert prj.section_fill_color == DEFAULT_SECTION_FILL_COLOR
    prj.set_section_fill(enabled=False, color="#3a1f24")
    assert prj.section_fill_enabled is False
    assert prj.section_fill_color == "#3a1f24"

    # Save & reopen .ptsm
    path = tmp_path / "sections.ptsm"
    prj.save(path)
    with zipfile.ZipFile(path) as z:
        doc = json.loads(z.read("project.json"))
    assert set(doc) <= KNOWN_KEYS

    loaded = Project.open(path)
    assert loaded.extra_doc == {}
    assert len(loaded.section_planes) == 2
    assert loaded.section_planes[0]["name"] == "Section A" and loaded.section_planes[0]["active"] is False
    assert loaded.section_planes[1]["name"] == "North Cut" and loaded.section_planes[1]["visible"] is False
    assert np.allclose(loaded.section_planes[1]["normal"], (0.0, -1.0, 0.0))
    assert loaded.section_fill_enabled is False
    assert loaded.section_fill_color == "#3a1f24"

    # Undo & redo every step
    assert prj.undo()  # undoes set_section_fill
    assert prj.section_fill_enabled is True and prj.section_fill_color == DEFAULT_SECTION_FILL_COLOR
    assert prj.undo()  # undoes reverse
    assert np.allclose(prj.section_plane_by_id(sp_b["id"])["normal"], (0.0, 1.0, 0.0))
    assert prj.redo()  # redoes reverse
    assert np.allclose(prj.section_plane_by_id(sp_b["id"])["normal"], (0.0, -1.0, 0.0))

    # Delete individual plane + undo
    prj.remove_section_plane(sp_a["id"])
    assert len(prj.section_planes) == 1
    assert prj.undo()
    assert len(prj.section_planes) == 2


def test_legacy_single_section_plane_backward_compatibility(tmp_path):
    prj = Project()
    prj.new_scene()
    assert prj.section_plane is None

    # Legacy set_section API
    sp = prj.set_section((1.0, 2.0, 3.0), (0.0, 0.0, -5.0))
    assert prj.section_plane is not None
    assert prj.section_plane["id"] == sp["id"]
    assert np.allclose(prj.section_plane["origin"], (1.0, 2.0, 3.0))
    assert np.allclose(prj.section_plane["normal"], (0.0, 0.0, -1.0))

    # Calling set_section again updates the existing active plane rather than duplicating
    prj.set_section((4.0, 5.0, 6.0), (1.0, 0.0, 0.0))
    assert len(prj.section_planes) == 1
    assert np.allclose(prj.section_plane["origin"], (4.0, 5.0, 6.0))

    # Legacy single section_plane property setter
    prj.section_plane = {"origin": [2.0, 3.0, 1.0], "normal": [0.0, 1.0, 0.0]}
    assert len(prj.section_planes) == 1 and prj.section_planes[0]["symbol"] == "A"
    prj.section_plane = None
    assert prj.section_planes == []

    # Legacy .ptsm with top-level "section_plane" key migrates cleanly on open
    p = tmp_path / "legacy.ptsm"
    prj.add_building(box(0, 0, 8, 8), height=6.0)
    prj.save(p)
    with zipfile.ZipFile(p) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist()]
    with zipfile.ZipFile(p, "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in items:
            if info.filename == "project.json":
                doc = json.loads(data)
                doc.pop("section_planes", None)
                doc["section_plane"] = {"origin": [4.0, 4.0, 2.0], "normal": [0.0, 0.0, -1.0]}
                data = json.dumps(doc).encode()
            z.writestr(info.filename, data)

    reopened = Project.open(p)
    assert len(reopened.section_planes) == 1
    assert reopened.section_plane["name"] == "Section A"
    assert np.allclose(reopened.section_plane["origin"], (4.0, 4.0, 2.0))
    assert np.allclose(reopened.section_plane["normal"], (0.0, 0.0, -1.0))


# =========================================================================== 2. Live 3D Section Cut Fill geometry
def test_section_fill_rectangular_building_horizontal_and_vertical():
    prj = Project()
    prj.new_scene()
    prj.add_building(box(0, 0, 10, 6), height=8.0, base_z=0.0)

    # Horizontal plan cut at z = 4 keeping below (normal = -Z)
    verts, faces, loops = section_fill.project_section_fill(prj, (5.0, 3.0, 4.0), (0.0, 0.0, -1.0))
    assert len(faces) >= 2 and len(loops) == 1
    assert _mesh_area(verts, faces) == pytest.approx(60.0, rel=1e-4)
    # Offset slightly toward +normal (-Z) to avoid Z-fighting and self-clipping
    assert np.allclose(verts[:, 2], 4.0 - section_fill.DEFAULT_FILL_OFFSET, atol=1e-6)
    # Triangle normals should face -normal (+Z, toward viewer on cut side)
    n0 = np.cross(verts[faces[0, 1]] - verts[faces[0, 0]], verts[faces[0, 2]] - verts[faces[0, 0]])
    assert n0[2] > 0.0

    # Vertical section cut at x = 5 keeping +X
    v2, f2, l2 = section_fill.project_section_fill(prj, (5.0, 3.0, 4.0), (1.0, 0.0, 0.0))
    assert len(f2) >= 2 and len(l2) == 1
    assert _mesh_area(v2, f2) == pytest.approx(48.0, rel=1e-4)
    assert np.allclose(v2[:, 0], 5.0 + section_fill.DEFAULT_FILL_OFFSET, atol=1e-6)

    # Non-intersecting plane outside the building yields empty cap
    v3, f3, l3 = section_fill.project_section_fill(prj, (25.0, 0.0, 4.0), (1.0, 0.0, 0.0))
    assert len(f3) == 0 and l3 == []


def test_section_fill_l_shaped_and_courtyard_hole_buildings():
    prj = Project()
    prj.new_scene()
    # L-shaped building: 10x4 + 4x6 = 64 m² footprint, height 6 m
    l_poly = box(0, 0, 10, 4).union(box(0, 0, 4, 10))
    b_l = prj.add_building(l_poly, height=6.0, base_z=0.0)

    v_h, f_h, l_h = section_fill.project_section_fill(prj, (2.0, 2.0, 3.0), (0.0, 0.0, -1.0))
    assert len(l_h) == 1
    assert _mesh_area(v_h, f_h) == pytest.approx(64.0, rel=1e-4)

    # Vertical slice through the tall wing (x = 2 -> y in [0, 10], z in [0, 6] => 60 m²)
    v_v1, f_v1, _ = section_fill.project_section_fill(prj, (2.0, 0.0, 3.0), (1.0, 0.0, 0.0))
    assert _mesh_area(v_v1, f_v1) == pytest.approx(60.0, rel=1e-4)

    # Vertical slice through the short wing (x = 7 -> y in [0, 4], z in [0, 6] => 24 m²)
    v_v2, f_v2, _ = section_fill.project_section_fill(prj, (7.0, 0.0, 3.0), (1.0, 0.0, 0.0))
    assert _mesh_area(v_v2, f_v2) == pytest.approx(24.0, rel=1e-4)

    # Courtyard building with interior hole (12x12 outer - 4x4 hole = 128 m²)
    courtyard = Polygon(
        [(20, 0), (32, 0), (32, 12), (20, 12)],
        holes=[[(24, 4), (28, 4), (28, 8), (24, 8)]],
    )
    prj.add_building(courtyard, height=5.0, base_z=0.0)
    v_c, f_c, l_c = section_fill.project_section_fill(
        prj, (26.0, 6.0, 2.5), (0.0, 0.0, -1.0), hidden_bids={b_l.id}
    )
    assert len(l_c) == 2  # outer ring + inner courtyard hole
    assert _mesh_area(v_c, f_c) == pytest.approx(128.0, rel=1e-4)
    # Verify no triangle centroid falls inside the open courtyard (24..28, 4..8)
    centroids = v_c[f_c].mean(axis=1)
    in_hole = (
        (centroids[:, 0] > 24.05) & (centroids[:, 0] < 27.95)
        & (centroids[:, 1] > 4.05) & (centroids[:, 1] < 7.95)
    )
    assert not np.any(in_hole)


def test_section_fill_pitched_gable_roof_building():
    prj = Project()
    prj.new_scene()
    # 10m (X) x 6m (Y) building, walls 0..4m, gable roof rise 3m -> ridge along X at y=3, z=7m
    b = prj.add_building(box(0, 0, 10, 6), height=4.0, base_z=0.0)
    spec = roofs.RoofSpec(kind="gable", rise=3.0, overhang=0.0)
    b = prj.set_roof(b.id, spec)
    assert b.roof is not None

    # Vertical section at x = 5 cuts through both walls (6x4 = 24 m²) and the solid pitched gable roof
    verts, faces, loops = section_fill.project_section_fill(prj, (5.0, 3.0, 3.0), (1.0, 0.0, 0.0))
    assert len(faces) >= 3 and len(loops) >= 1
    area_v = _mesh_area(verts, faces)
    # Must include the full 24 m² wall cross-section PLUS the solid pitched gable roof cross-section (> 24 m²)
    assert area_v > 25.0
    # Upper cap vertices extend up into the pitched gable roof ridge (~7 m)
    assert float(verts[:, 2].max()) > 6.8

    # Horizontal cut mid-way up the gable roof at z = 5.5 slices cleanly across the pitched roof slopes
    vh, fh, lh = section_fill.project_section_fill(prj, (5.0, 3.0, 5.5), (0.0, 0.0, -1.0))
    assert len(fh) >= 2 and len(lh) >= 1
    assert _mesh_area(vh, fh) > 1.0

    # Sloped gable roof face auto-area callout
    slope_hit = section_fill.inspect_callout_target(
        prj, (5.0, 1.5, 4.0 + b.roof.spec.thickness + 1.5), bid=b.id, normal=(0.0, -1.0, 1.0)
    )
    assert slope_hit["auto_kind"] == "face"
    assert slope_hit["value"] > 30.0
    assert slope_hit["text"].endswith(" m²")


# =========================================================================== 3. Leader-Arrow Callouts geometry & Project
def test_callout_auto_measurements_face_edge_vertex_and_empty_space():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 6), height=8.0, base_z=0.0)

    # Clicking top roof face -> area 60.00 m²
    face_roof = section_fill.inspect_callout_target(prj, (5.0, 3.0, 8.0), bid=b.id, normal=(0.0, 0.0, 1.0))
    assert face_roof["auto_kind"] == "face"
    assert face_roof["text"] == "60.00 m²"
    assert face_roof["owner"] == ["b", b.id]

    # Clicking front wall face (y=0, length 10, height 8) -> area 80.00 m²
    face_wall = section_fill.inspect_callout_target(prj, (5.0, 0.0, 4.0), bid=b.id, normal=(0.0, -1.0, 0.0))
    assert face_wall["auto_kind"] == "face"
    assert face_wall["text"] == "80.00 m²"

    # Clicking front bottom edge (length 10 m) -> "10.00 m"
    edge_h = section_fill.inspect_callout_target(prj, (5.0, 0.0, 0.02), bid=b.id)
    assert edge_h["auto_kind"] == "edge"
    assert edge_h["text"] == "10.00 m"

    # Clicking vertical corner edge (height 8 m) -> "8.00 m"
    edge_v = section_fill.inspect_callout_target(prj, (0.0, 0.0, 4.0), bid=b.id)
    assert edge_v["auto_kind"] == "edge"
    assert edge_v["text"] == "8.00 m"

    # Clicking corner vertex (10, 6, 8) -> "10.00, 6.00, 8.00 m"
    vert = section_fill.inspect_callout_target(prj, (10.02, 5.99, 8.01), bid=b.id)
    assert vert["auto_kind"] == "vertex"
    assert vert["text"] == "10.00, 6.00, 8.00 m"
    assert np.allclose(vert["anchor"], (10.0, 6.0, 8.0))

    # Clicking empty space -> note
    empty = section_fill.inspect_callout_target(prj, (-30.0, -30.0, 0.0))
    assert empty["auto_kind"] == "note"
    assert empty["text"] == ""


def test_leader_arrowhead_geometry_and_callout_project_persistence_undo(tmp_path):
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 10, 6), height=8.0, base_z=0.0)

    # Arrowhead mesh tip lies exactly at anchor
    av, af = section_fill.build_leader_arrowhead((5.0, 0.0, 4.0), (5.0, -2.5, 5.5))
    assert av.shape == (5, 3) and af.shape == (6, 3)
    assert np.allclose(av[0], (5.0, 0.0, 4.0))

    # Add leader-arrow callout
    i = prj.add_text_callout("80.00 m²", (5.0, 0.0, 4.0), (5.0, -2.5, 5.5), auto_kind="face")
    a = prj.annotations[i]
    assert a["text"] == "80.00 m²"
    assert a["anchor"] == [5.0, 0.0, 4.0]
    assert a["leader_end"] == [5.0, -2.5, 5.5]
    assert a["point"] == [5.0, -2.5, 5.5]
    assert a["auto_kind"] == "face"
    assert a["owner"] == ["b", b.id]
    assert prj.text_labels is prj.annotations

    # Edit text + undo/redo
    prj.update_annotation(i, text="South Facade 80.00 m²")
    assert prj.annotations[i]["text"] == "South Facade 80.00 m²"
    assert prj.undo()
    assert prj.annotations[i]["text"] == "80.00 m²"
    assert prj.redo()
    assert prj.annotations[i]["text"] == "South Facade 80.00 m²"

    # Moving the owning building moves both anchor and leader_end together
    prj.move_items([b.id], [], 3.0, 4.0)
    assert np.allclose(prj.annotations[i]["anchor"], (8.0, 4.0, 4.0))
    assert np.allclose(prj.annotations[i]["leader_end"], (8.0, 1.5, 5.5))
    assert np.allclose(prj.annotations[i]["point"], (8.0, 1.5, 5.5))

    # .ptsm round-trip
    p = tmp_path / "callouts.ptsm"
    prj.save(p)
    reopened = Project.open(p)
    assert len(reopened.annotations) == 1
    assert reopened.annotations[0]["anchor"] == pytest.approx([8.0, 4.0, 4.0])
    assert reopened.annotations[0]["leader_end"] == pytest.approx([8.0, 1.5, 5.5])
    assert reopened.annotations[0]["auto_kind"] == "face"
    assert reopened.annotations[0]["text"] == "South Facade 80.00 m²"

    # Delete + undo
    prj.remove_annotation(0)
    assert prj.annotations == []
    assert prj.undo()
    assert len(prj.annotations) == 1


# =========================================================================== 4. MainWindow UI & VTK rendering
def test_ui_multiple_section_planes_live_cut_fill_tray_and_context_menu(win):
    win.project.add_building(box(0, 0, 10, 6), height=8.0, base_z=0.0)
    win._after_model_change()

    def clip_counts():
        return [
            (a.GetMapper().GetClippingPlanes().GetNumberOfItems() if a.GetMapper().GetClippingPlanes() else 0)
            for a in win.model_actors
        ]

    # Add two orthogonal named section planes
    sp_a = win.add_section_plane((5.0, 3.0, 4.0), (1.0, 0.0, 0.0), name="Section A", symbol="A")
    sp_b = win.add_section_plane((5.0, 3.0, 4.0), (0.0, 0.0, -1.0), name="Plan Cut", symbol="B")
    assert all(c == 2 for c in clip_counts())
    assert f"section_cut_fill_{sp_a['id']}" in win.plotter.actors
    assert f"section_cut_fill_{sp_b['id']}" in win.plotter.actors
    # Each fill cap is clipped by the OTHER active plane (1 clipping plane), never by itself
    cap_a = win.plotter.actors[f"section_cut_fill_{sp_a['id']}"]
    assert cap_a.GetMapper().GetClippingPlanes().GetNumberOfItems() == 1

    # Tray list shows both named planes
    assert win.section_list.count() == 2
    assert "[A] Section A" in win.section_list.item(0).text()
    assert "[B] Plan Cut" in win.section_list.item(1).text()

    # Toggle Section Fill off -> fill caps disappear, clipping planes stay
    win.set_section_fill_enabled(False)
    assert f"section_cut_fill_{sp_a['id']}" not in win.plotter.actors
    assert all(c == 2 for c in clip_counts())
    win.set_section_fill_enabled(True)
    assert f"section_cut_fill_{sp_a['id']}" in win.plotter.actors

    # Deactivate plane A -> only 1 clipping plane & only plane B fill cap remain
    win.set_section_plane_active(sp_a["id"], False)
    assert all(c == 1 for c in clip_counts())
    assert f"section_cut_fill_{sp_a['id']}" not in win.plotter.actors
    assert f"section_cut_fill_{sp_b['id']}" in win.plotter.actors

    # Reverse plane B via UI helper
    win.reverse_section_plane(sp_b["id"])
    assert np.allclose(win.project.section_plane_by_id(sp_b["id"])["normal"], (0.0, 0.0, 1.0))

    # Align View to Section B -> camera looks straight along +normal = (0, 0, +1)
    assert win.align_view_to_section(sp_b["id"])
    cam = win._main_camera()
    dop = np.asarray(cam.GetDirectionOfProjection(), float)
    dop /= np.linalg.norm(dop)
    assert np.allclose(dop, (0.0, 0.0, 1.0), atol=1e-4)

    # Right-click context menu on a section plane exposes SketchUp section actions
    win._section_plane_at = lambda x, y, pixels=12: sp_b["id"]
    menu = win.view_menu_at(100, 100)
    labels = [a.text() for a in menu.actions() if a.text()]
    assert any("Active Cut" in t for t in labels)
    assert "Reverse Cut" in labels
    assert "Align View to Section" in labels
    assert "Section Fill" in labels
    assert "Delete Section Plane" in labels

    # Delete plane B, then Undo brings it back along with its live cut fill cap
    win.delete_section_plane(sp_b["id"])
    assert len(win.project.section_planes) == 1
    win.undo()
    assert len(win.project.section_planes) == 2
    assert f"section_cut_fill_{sp_b['id']}" in win.plotter.actors

    # Legacy clear_section removes all planes & clipping
    win.clear_section()
    assert win.project.section_planes == []
    assert not any(clip_counts())


def test_ui_text_callout_two_click_leader_rendering_edit_and_undo(win, monkeypatch):
    from PySide6 import QtWidgets

    b = win.project.add_building(box(0, 0, 10, 6), height=8.0, base_z=0.0)
    win._after_model_change()

    # Simulate Click 1 on front wall face (5, 0, 4), Click 2 offset -> auto-fills "80.00 m²"
    monkeypatch.setattr(
        win,
        "_model_hit",
        lambda x, y: {"bid": b.id, "mid": None, "pos": np.array([5.0, 0.0, 4.0]), "normal": np.array([0.0, -1.0, 0.0])},
    )
    monkeypatch.setattr(win, "pinpoint_pick_3d", lambda *args, **kwargs: None)
    monkeypatch.setattr(win, "_text_callout_endpoint_at", lambda x, y, anc: np.array([5.0, -2.5, 5.5]))
    captured = {}

    def fake_get_text(parent, title, label, text=""):
        captured["prefill"] = text
        return text, True

    monkeypatch.setattr(QtWidgets.QInputDialog, "getText", staticmethod(fake_get_text))
    monkeypatch.setattr(QtWidgets.QInputDialog, "getMultiLineText", staticmethod(fake_get_text))  # (inge_annotate)

    win.set_mode("text")
    assert win._text_at(200, 200)  # Click 1: captures anchor and enters pending leader placement
    assert win._text_callout_pending is not None
    assert win._text_callout_pending["auto_kind"] == "face"
    assert win._text_callout_pending["auto_text"] == "80.00 m²"

    assert win._text_at(260, 240)  # Click 2: commits leader endpoint with pre-filled area
    assert captured["prefill"] == "80.00 m²"
    assert len(win.project.annotations) == 1
    assert "annotations-labels" in win.plotter.actors
    assert "annotation_leaders" in win.plotter.actors
    assert "annotation_arrowheads" in win.plotter.actors

    # Edit text callout + undo/redo
    assert win.edit_annotation(0, text="Main Wall 80.00 m²")
    assert win.project.annotations[0]["text"] == "Main Wall 80.00 m²"
    win.undo()
    assert win.project.annotations[0]["text"] == "80.00 m²"
    win.undo()
    assert win.project.annotations == []
    assert "annotation_leaders" not in win.plotter.actors
    win.redo()
    assert len(win.project.annotations) == 1
    assert "annotation_leaders" in win.plotter.actors

    # Enter commits a pending callout at its default offset (single-click + Enter workflow)
    assert win._text_at(200, 200)
    assert win._text_callout_pending is not None
    assert win.finish_polygon()
    assert win._text_callout_pending is None
    assert len(win.project.annotations) == 2
    assert win.project.annotations[1]["auto_kind"] == "face"
