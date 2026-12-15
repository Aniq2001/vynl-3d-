"""Unit and offscreen Qt UI tests for Step-by-Step Build Stages & Construction Guide."""
from __future__ import annotations

import base64
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtGui, QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import build_stages as bs
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.outlines import Building, extrude_buildings
from postterra_sketchmapper.project import ModelObject, Project, Sticker
from postterra_sketchmapper.ui.stages_dialog import PHASE_ALL, BuildStagesDialog, add_menu_entry


# ---------------------------------------------------------------------------
# Helpers to build realistic 3D test meshes & projects
# ---------------------------------------------------------------------------

def _box_mesh(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float,
              color: tuple[int, int, int] = (170, 120, 76), name: str = "part") -> MeshPart:
    verts = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=float)
    faces = np.array([
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3],
        [1, 2, 6], [1, 6, 5],
    ], dtype=np.int64)
    return MeshPart(name=name, vertices=verts, faces=faces, color=color)


def _aframe_prism_part(width: float, length: float, z_base: float, z_peak: float,
                       color: tuple[int, int, int], name: str = "roof") -> MeshPart:
    hw = width / 2.0
    verts = np.array([
        [-hw, 0.0, z_base], [hw, 0.0, z_base], [0.0, 0.0, z_peak],
        [-hw, length, z_base], [hw, length, z_base], [0.0, length, z_peak],
    ], dtype=float)
    faces = np.array([
        [0, 2, 1], [3, 4, 5],
        [0, 1, 4], [0, 4, 3],
        [1, 2, 5], [1, 5, 4],
        [2, 0, 3], [2, 3, 5],
    ], dtype=np.int64)
    return MeshPart(name=name, vertices=verts, faces=faces, color=color)


def _sample_aframe_project() -> Project:
    """Create a realistic 3-phase A-frame cabin project with framing, shell, and site models."""
    prj = Project()
    prj.new_scene()
    prj.title = "A-Frame Cabin"

    # Phase 1: Foundation piers + timber deck grid + A-frame structural rafters
    frame_parts = [
        _box_mesh(-3.15, -2.6, 0.0, 3.15, 6.3, 0.45, (158, 114, 72), "deck_platform"),
        _box_mesh(-3.0, -2.4, 0.45, -2.85, 6.1, 0.65, (148, 100, 58), "sill_left"),
        _box_mesh(2.85, -2.4, 0.45, 3.0, 6.1, 0.65, (148, 100, 58), "sill_right"),
    ]
    # Add timber rafters / ridge beam
    for y in np.linspace(0.2, 6.1, 7):
        frame_parts.append(_box_mesh(-3.15, y - 0.06, 0.45, -2.95, y + 0.06, 4.0, (146, 98, 56), f"rafter_l_{y:.1f}"))
        frame_parts.append(_box_mesh(2.95, y - 0.06, 0.45, 3.15, y + 0.06, 4.0, (146, 98, 56), f"rafter_r_{y:.1f}"))
    frame_parts.append(_box_mesh(-0.1, 0.0, 7.2, 0.1, 6.3, 7.4, (132, 88, 50), "ridge_beam"))

    m_frame = ModelObject(
        id=1,
        name="A-Frame Timber & Steel Frame",
        parts=frame_parts,
        matrix=np.eye(4),
        source="design:aframe_frame",
    )
    m_purlin = ModelObject(
        id=2,
        name="Galvanized C-Purlin Grid (2x4)",
        parts=[_box_mesh(-3.1, 0.0, 0.25, 3.1, 6.3, 0.35, (172, 178, 184), "cpurlin")],
        matrix=np.eye(4),
        source="design:steel_cpurlin",
    )

    # Phase 2: Finished A-frame cabin roof shell + glazed front + building utility block
    m_cabin = ModelObject(
        id=3,
        name="Matte Black Standing-Seam Roof & Glazing",
        parts=[
            _aframe_prism_part(6.3, 6.3, 0.45, 7.4, (44, 50, 56), "cladding"),
            _box_mesh(-2.1, -0.05, 0.45, 2.1, 0.08, 3.2, (124, 168, 192), "french_doors_glass"),
        ],
        matrix=np.eye(4),
        source="design:aframe_cabin",
    )
    b_annex = Building(
        polygon=box(3.5, 1.5, 5.5, 4.5),
        base_z=0.0,
        roof_z=2.8,
        id=1,
        name="Utility Porch Shed",
    )

    # Phase 3: Outdoor trees & deck bench
    m_tree_l = ModelObject(
        id=4,
        name="Pine Tree (West)",
        parts=[
            _box_mesh(-5.6, 2.0, 0.0, -5.2, 2.4, 2.2, (105, 74, 48), "trunk"),
            _aframe_prism_part(2.6, 2.6, 1.8, 7.8, (64, 108, 58), "canopy"),
        ],
        matrix=np.array([
            [1, 0, 0, -5.4],
            [0, 1, 0, 0.9],
            [0, 0, 1, 0.0],
            [0, 0, 0, 1],
        ], dtype=float),
        source="design:tree_pine",
    )
    m_bench = ModelObject(
        id=5,
        name="Deck Timber Bench",
        parts=[_box_mesh(-1.6, -1.9, 0.45, -0.4, -1.3, 0.95, (162, 108, 64), "bench")],
        matrix=np.eye(4),
        source="design:bench",
    )
    st = Sticker(
        name="Cabin Sign",
        image=np.full((8, 8, 4), 200, dtype=np.uint8),
        center=np.array([0.0, -2.5, 1.0]),
        normal=np.array([0.0, -1.0, 0.0]),
        width=0.6,
        height=0.3,
    )

    prj.buildings = [b_annex]
    prj.building_mesh = extrude_buildings(prj.buildings)
    prj.models = [m_frame, m_purlin, m_cabin, m_tree_l, m_bench]
    prj.stickers = [st]
    return prj


# ---------------------------------------------------------------------------
# 1. Stage inference & explicit overrides
# ---------------------------------------------------------------------------

def test_stages_constants():
    assert set(bs.STAGES.keys()) == {1, 2, 3}
    assert "Foundation" in bs.STAGES[1] and "Framing" in bs.STAGES[1]
    assert "Shell" in bs.STAGES[2] and "Roof" in bs.STAGES[2]
    assert "Finishes" in bs.STAGES[3] and "Site" in bs.STAGES[3]


@pytest.mark.parametrize("source,name,expected", [
    ("design:aframe_frame", "A-Frame Frame", 1),
    ("design:steel_cpurlin", "C-Purlin 2x4", 1),
    ("design:steel_hollow", "Hollow Steel", 1),
    ("design:pier_deck_grid", "Pier Grid", 1),
    ("design:aframe_truss", "Truss", 1),
    ("design:pillar_round", "Round Pillar", 1),
    ("", "Timber Frame & Joists", 1),
    ("design:aframe_cabin", "A-Frame Cabin", 2),
    ("design:door_panel", "Front Door", 2),
    ("design:window_sliding", "Window Frame", 2),
    ("design:roof_gable", "Gable Roof", 2),
    ("design:stairs_straight", "Stairs", 2),
    ("design:balcony", "Upper Balcony", 2),
    ("", "Window Frame", 2),
    ("design:tree_pine", "Pine Tree", 3),
    ("design:tree_round", "Tree", 3),
    ("design:bench", "Park Bench", 3),
    ("design:lamp", "Street Lamp", 3),
    ("design:car", "Sedan", 3),
    ("figure:khubaib", "Khubaib", 3),
    ("", "Patio Furniture Set", 3),
])
def test_infer_stage_sources_and_names(source, name, expected):
    obj = ModelObject(id=1, name=name, parts=[], matrix=np.eye(4), source=source)
    assert bs.infer_stage(obj) == expected


def test_infer_stage_building_and_sticker_defaults():
    b = Building(polygon=box(0, 0, 5, 5), base_z=0.0, roof_z=3.0, id=1, name="Main House")
    assert bs.infer_stage(b) == 2

    b_found = Building(polygon=box(0, 0, 5, 5), base_z=0.0, roof_z=0.4, id=2, name="Foundation Slab")
    assert bs.infer_stage(b_found) == 1

    st = Sticker(
        name="Logo",
        image=np.zeros((4, 4, 4), dtype=np.uint8),
        center=np.zeros(3),
        normal=np.array([0.0, 0.0, 1.0]),
        width=1.0,
        height=1.0,
    )
    assert bs.infer_stage(st) == 3


def test_explicit_stage_overrides_attributes_and_tags():
    @dataclass
    class DuckItem:
        name: str = "Pine Tree"
        source: str = "design:tree_pine"
        attributes: dict = field(default_factory=dict)
        tags: list = field(default_factory=list)
        stage: int | None = None

    # Default is Phase 3 (tree)
    assert bs.infer_stage(DuckItem()) == 3
    # Explicit `attributes["build_stage"]` overrides source/name
    assert bs.infer_stage(DuckItem(attributes={"build_stage": 1})) == 1
    assert bs.infer_stage(DuckItem(attributes={"stage": "2"})) == 2
    # Explicit `tags` override
    assert bs.infer_stage(DuckItem(tags=["exterior", "stage:1"])) == 1
    assert bs.infer_stage(DuckItem(tags={"phase_2"})) == 2
    # Direct `.stage` attribute wins
    assert bs.infer_stage(DuckItem(stage=1, attributes={"build_stage": 2})) == 1


def test_project_stage_override_and_save_roundtrip(tmp_path):
    prj = _sample_aframe_project()
    tree = next(m for m in prj.models if m.source == "design:tree_pine")
    assert bs.get_item_stage(prj, "model", tree) == 3

    bs.set_item_stage(prj, "model", tree.id, 1)
    assert bs.get_item_stage(prj, "model", tree) == 1

    # Persists cleanly through Project.save / Project.open via extra_doc
    ptsm = tmp_path / "staged.ptsm"
    prj.save(ptsm)
    reopened = Project.open(ptsm)
    tree2 = next(m for m in reopened.models if m.id == tree.id)
    assert bs.get_item_stage(reopened, "model", tree2) == 1

    # Clearing override reverts to auto-inference
    bs.set_item_stage(reopened, "model", tree2.id, None)
    assert bs.get_item_stage(reopened, "model", tree2) == 3


# ---------------------------------------------------------------------------
# 2. stage_plan & items_for_phase
# ---------------------------------------------------------------------------

def test_stage_plan_and_items_for_phase():
    prj = _sample_aframe_project()
    plan = bs.stage_plan(prj)
    assert [s.stage for s in plan] == [1, 2, 3]

    # Phase 1: frame + c-purlin (2 models, 0 buildings)
    assert plan[0].model_count == 2
    assert plan[0].building_count == 0
    assert plan[0].width_m == pytest.approx(6.3, abs=0.05)
    assert plan[0].height_m == pytest.approx(7.4, abs=0.05)

    # Phase 2: cabin + utility building
    assert plan[1].model_count == 1
    assert plan[1].building_count == 1
    assert plan[1].cumulative_count == 4

    # Phase 3: tree + bench + sticker
    assert plan[2].model_count == 2
    assert plan[2].sticker_count == 1
    assert plan[2].cumulative_count == 7

    # Non-destructive visibility stepping
    p1 = bs.items_for_phase(prj, 1)
    assert len(p1["visible_buildings"]) == 0
    assert len(p1["hidden_buildings"]) == 1
    assert len(p1["visible_objects"]) == 2
    assert len(p1["hidden_objects"]) == 3

    p2 = bs.items_for_phase(prj, 2)
    assert len(p2["visible_buildings"]) == 1
    assert len(p2["hidden_buildings"]) == 0
    assert len(p2["visible_objects"]) == 3
    assert len(p2["hidden_objects"]) == 2

    p3 = bs.items_for_phase(prj, 3)
    assert len(p3["hidden_buildings"]) == 0
    assert len(p3["hidden_objects"]) == 0
    assert len(p3["visible_objects"]) == 5
    assert len(p3["visible_buildings"]) == 1


# ---------------------------------------------------------------------------
# 3. PNG Poster & HTML Guide Exports
# ---------------------------------------------------------------------------

def test_export_build_guide_png_auto_rendered(tmp_path):
    prj = _sample_aframe_project()
    out = tmp_path / "guide_auto.png"
    written = bs.export_build_guide_png(prj, out, title="STEP-BY-STEP A-FRAME CABIN BUILD GUIDE")

    assert written == out
    assert out.exists() and out.stat().st_size > 15_000

    with Image.open(out) as im:
        assert im.width >= 1000
        assert im.height >= 1500
        arr = np.asarray(im.convert("RGB"))
        # Verify rich non-blank visual content (high color variance & dark/light pixels)
        assert float(arr.std()) > 20.0
        assert int(arr.min()) < 80
        assert int(arr.max()) > 230


def test_export_build_guide_png_with_custom_images_types(tmp_path, qapp):
    prj = _sample_aframe_project()
    # Mix PIL.Image, numpy ndarray, and Qt QImage!
    pil_img = Image.new("RGB", (320, 200), (190, 140, 95))
    np_img = np.full((200, 320, 3), [70, 95, 110], dtype=np.uint8)
    q_img = QtGui.QImage(320, 200, QtGui.QImage.Format_RGB32)
    q_img.fill(QtGui.QColor(80, 130, 85))

    out = tmp_path / "guide_mixed.png"
    bs.export_build_guide_png(
        prj,
        out,
        phase_images={1: pil_img, 2: np_img, 3: q_img},
        title="CUSTOM SNAPSHOT GUIDE",
    )
    assert out.exists() and out.stat().st_size > 10_000
    with Image.open(out) as im:
        assert im.size == (1240, 1820)


def test_export_build_guide_html(tmp_path):
    prj = _sample_aframe_project()
    out = tmp_path / "guide.html"
    written = bs.export_build_guide_html(prj, out, title="A-FRAME BUILD SHEET")

    assert written == out
    text = out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in text
    assert "A-FRAME BUILD SHEET" in text
    assert "PHASE 1:" in text and "PHASE 2:" in text and "PHASE 3:" in text
    assert "A-Frame Timber &amp; Steel Frame" in text
    assert "Matte Black Standing-Seam Roof &amp; Glazing" in text
    assert "Pine Tree (West)" in text

    # Verify 3 embedded valid base64 PNG data URIs
    uris = re.findall(r'data:image/png;base64,([A-Za-z0-9+/=]+)', text)
    assert len(uris) == 3
    for payload in uris:
        raw = base64.b64decode(payload)
        assert raw[:8] == b"\x89PNG\r\n\x1a\n"


# ---------------------------------------------------------------------------
# 4. Offscreen Qt UI Tests (BuildStagesDialog)
# ---------------------------------------------------------------------------

def test_stages_dialog_stepping_assign_export_and_restore(qapp, tmp_path):
    prj = _sample_aframe_project()
    applied_calls: list[dict | None] = []

    dlg = BuildStagesDialog(prj, on_apply_phase=lambda vis: applied_calls.append(vis))
    dlg.show()
    qapp.processEvents()

    # Initial state is Show All
    assert dlg.current_phase == PHASE_ALL
    assert dlg.items_table.rowCount() == 6  # 1 building + 5 models
    assert dlg.preview_label.pixmap() is not None and not dlg.preview_label.pixmap().isNull()

    # Step to Phase 1 via button click
    dlg.phase_buttons[1].click()
    qapp.processEvents()
    assert dlg.current_phase == 1
    assert dlg.phase_slider.value() == 1
    assert applied_calls and len(applied_calls[-1]["visible_objects"]) == 2
    assert len(applied_calls[-1]["hidden_buildings"]) == 1

    # Step to Phase 2 via Next button
    dlg.step_next()
    qapp.processEvents()
    assert dlg.current_phase == 2
    assert len(applied_calls[-1]["visible_buildings"]) == 1
    assert len(applied_calls[-1]["hidden_objects"]) == 2

    # Step to Phase 3 via slider
    dlg.phase_slider.setValue(3)
    qapp.processEvents()
    assert dlg.current_phase == 3
    assert len(applied_calls[-1]["hidden_objects"]) == 0

    # Custom stage assignment on selected row
    dlg.items_table.selectRow(0)
    dlg.assign_stage_combo.setCurrentIndex(2)  # Phase 3
    changed = dlg.assign_selected_stage()
    assert changed == 1

    # Programmatic PNG & HTML export through dialog
    png_out = tmp_path / "ui_guide.png"
    html_out = tmp_path / "ui_guide.html"
    dlg.export_png(png_out)
    dlg.export_html(html_out)
    assert png_out.exists() and png_out.stat().st_size > 15_000
    assert html_out.exists() and "PHASE 1:" in html_out.read_text(encoding="utf-8")

    # Closing with restore checked invokes on_apply_phase(None)
    dlg.restore_chk.setChecked(True)
    dlg.close()
    qapp.processEvents()
    assert applied_calls[-1] is None


def test_add_menu_entry_creates_action(qapp):
    menu = QtWidgets.QMenu()

    class DummyWin:
        project = _sample_aframe_project()
        hidden_ids = set()
        hidden_models = set()

    act = add_menu_entry(menu, DummyWin())
    assert act is not None
    assert "Build Stages" in act.text()
