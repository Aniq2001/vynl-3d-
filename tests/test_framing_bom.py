"""Unit and offscreen UI tests for Structural Framing & Bill of Materials (BOM)."""
from __future__ import annotations

import ast
import csv
import io
import math
from pathlib import Path

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper.framing_bom import (
    M2_TO_SQFT,
    M_TO_FT,
    AFrameBomSpec,
    BomLine,
    BomReport,
    calculate_aframe_bom,
    calculate_project_bom,
    ft_to_m,
    m2_to_sqft,
    m_to_ft,
    sqft_to_m2,
)
from postterra_sketchmapper.groups import ComponentDef, Group
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.outlines import Building
from postterra_sketchmapper.project import ModelObject, Project


# --------------------------------------------------------------------------- pure engine tests
def test_framing_bom_has_zero_qt_dependency():
    src = Path(__file__).resolve().parent.parent / "postterra_sketchmapper" / "framing_bom.py"
    tree = ast.parse(src.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert "PySide6" not in imported
    assert "PyQt5" not in imported
    assert "PyQt6" not in imported


def test_unit_conversions_round_trip():
    assert m_to_ft(6.1) == pytest.approx(6.1 * M_TO_FT, rel=1e-9)
    assert ft_to_m(m_to_ft(7.4)) == pytest.approx(7.4, rel=1e-9)
    assert m2_to_sqft(37.21) == pytest.approx(37.21 * M2_TO_SQFT, rel=1e-9)
    assert sqft_to_m2(m2_to_sqft(97.65)) == pytest.approx(97.65, rel=1e-9)


def test_default_aframe_bom_exact_geometry_and_totals():
    spec = AFrameBomSpec()
    rep = calculate_aframe_bom(spec)

    assert isinstance(rep, BomReport)
    assert rep.currency == "RM"
    assert len(rep.lines) == 6  # Foundation, 2x Structure, 2x Roofing & Cladding, Flooring (no labour when 0)

    s = rep.summary
    expected_footprint = 6.1 * 6.1
    expected_deck = 6.1 * 2.6
    expected_slope = math.hypot(6.1 / 2.0, 7.4)
    expected_roof = 2.0 * expected_slope * 6.1

    assert s["footprint_m2"] == pytest.approx(expected_footprint, rel=1e-4)
    assert s["footprint_sqft"] == pytest.approx(expected_footprint * M2_TO_SQFT, rel=1e-4)
    assert s["deck_area_m2"] == pytest.approx(expected_deck, rel=1e-4)
    assert s["slope_length_m"] == pytest.approx(expected_slope, rel=1e-4)
    assert s["roof_area_m2"] == pytest.approx(expected_roof, rel=1e-4)
    assert s["roof_area_sqft"] == pytest.approx(expected_roof * M2_TO_SQFT, rel=1e-4)

    # Framing grid matches 6 primary 2"x4" beams across 20 ft (6.1 m) width
    assert len(rep.grid["primary_beams"]) == 6
    assert s["rafter_pairs"] == 6
    assert s["pier_count"] == len(rep.grid["pier_xy"])
    assert s["pier_count"] >= 16
    assert s["joist_count"] == len(rep.grid["secondary_joists"])
    assert s["cpurlin_2x4_pcs"] >= 20
    assert s["hollow_15x3_pcs"] >= 30

    # Every concrete pier sits directly on a primary beam X coordinate
    beam_xs = set(rep.grid["beam_xs"])
    for px, _py in rep.grid["pier_xy"]:
        assert px in beam_xs

    # Exact subtotal arithmetic on every line
    for ln in rep.lines:
        assert isinstance(ln, BomLine)
        assert ln.subtotal == pytest.approx(round(ln.qty * ln.unit_rate, 2), abs=1e-9)
    assert rep.grand_total == pytest.approx(round(sum(ln.subtotal for ln in rep.lines), 2), abs=1e-9)
    assert rep.grand_total > 0


def test_handwritten_20x20_sheet_reference_scale():
    """A 20x20 ft (6.1x6.1 m) cabin with 20 ft slope (peak ~5.3 m), no deck, 0% waste."""
    spec = AFrameBomSpec(
        width_m=6.1,
        length_m=6.1,
        peak_height_m=5.3,
        deck_depth_m=0.0,
        joist_spacing_m=0.61,
        stock_length_m=6.1,
        waste_pct=0.0,
        labour_lump=6000.0,
    )
    rep = calculate_aframe_bom(spec)
    s = rep.summary
    assert s["primary_beam_count"] == 6
    assert s["rafter_pairs"] == 6
    assert s["footprint_sqft"] == pytest.approx(400.5, abs=1.0)
    assert s["roof_area_sqft"] == pytest.approx(803.0, abs=10.0)
    assert any(ln.category == "Labour" and ln.subtotal == 6000.0 for ln in rep.lines)
    assert s["labour_total"] == 6000.0
    assert rep.grand_total == pytest.approx(s["material_total"] + 6000.0, abs=1e-6)


def test_monotonicity_and_custom_currency():
    small = calculate_aframe_bom(AFrameBomSpec(width_m=4.5, length_m=4.5, deck_depth_m=0.0, currency="USD"))
    large = calculate_aframe_bom(AFrameBomSpec(width_m=8.0, length_m=10.0, deck_depth_m=3.0, currency="USD"))
    assert large.grand_total > small.grand_total
    assert large.summary["cpurlin_2x4_pcs"] > small.summary["cpurlin_2x4_pcs"]
    assert large.summary["hollow_15x3_pcs"] > small.summary["hollow_15x3_pcs"]
    assert large.summary["pier_count"] > small.summary["pier_count"]
    assert "USD" in small.to_csv()
    assert "USD" in small.to_text()


def test_spec_validation_rejects_invalid_inputs():
    with pytest.raises(ValueError):
        calculate_aframe_bom(AFrameBomSpec(width_m=0.0))
    with pytest.raises(ValueError):
        calculate_aframe_bom(AFrameBomSpec(deck_depth_m=-1.0))
    with pytest.raises(ValueError):
        calculate_aframe_bom(AFrameBomSpec(waste_pct=-5.0))
    with pytest.raises(ValueError):
        calculate_aframe_bom(AFrameBomSpec(cpurlin_2x4_rate=-10.0))


def test_csv_and_text_export_round_trip(tmp_path):
    rep = calculate_aframe_bom(AFrameBomSpec(labour_lump=2500.0))

    csv_path = rep.write_csv(tmp_path / "quote.csv")
    assert csv_path.exists()
    rows = list(csv.reader(io.StringIO(csv_path.read_text(encoding="utf-8"))))
    assert rows[0][0] == "Category"
    assert "Subtotal (RM)" in rows[0]
    assert len(rows) == 1 + len(rep.lines) + 1  # header + lines + grand total
    assert rows[-1][0] == "TOTAL"
    assert float(rows[-1][6]) == pytest.approx(rep.grand_total, abs=0.01)

    txt_path = rep.write_text(tmp_path / "quote.txt")
    txt = txt_path.read_text(encoding="utf-8")
    assert "GRAND TOTAL:" in txt
    assert f"RM {rep.grand_total:,.2f}" in txt
    assert '2"x4" Galvanized C-Purlin' in txt
    assert '1.5"x3" Hollow Steel Section' in txt


# --------------------------------------------------------------------------- project takeoff tests
def _box_model(mid: int, source: str, dx: float, dy: float, dz: float, layer: str = "0") -> ModelObject:
    verts = np.array(
        [
            [0.0, 0.0, 0.0],
            [dx, 0.0, 0.0],
            [dx, dy, 0.0],
            [0.0, dy, 0.0],
            [0.0, 0.0, dz],
            [dx, 0.0, dz],
            [dx, dy, dz],
            [0.0, dy, dz],
        ],
        dtype=float,
    )
    faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64)
    part = MeshPart(name="body", vertices=verts, faces=faces)
    return ModelObject(id=mid, name=source, parts=[part], matrix=np.eye(4), layer=layer, source=source)


def test_project_bom_none_and_empty_project():
    rep_none = calculate_project_bom(None)
    assert rep_none.lines == ()
    assert rep_none.grand_total == 0.0

    prj = Project()
    prj.title = "Empty Site"
    rep_empty = calculate_project_bom(prj)
    assert rep_empty.lines == ()
    assert rep_empty.grand_total == 0.0
    assert rep_empty.summary["building_count"] == 0


def test_project_bom_with_buildings_and_aframe_steel_designs():
    prj = Project()
    prj.title = "Kuching Cabin Lot"

    # 1) A 10m x 8m x 3m building (floor=80 m2, wall=108 m2, roof=80 m2)
    prj.buildings.append(Building(polygon=box(0, 0, 10, 8), base_z=0.0, roof_z=3.0, id=1, name="Main House"))

    # 2) Placed A-Frame finished cabin + standalone C-purlin + hollow steel + pier deck
    cabin_m = _box_model(101, "design:aframe_cabin", 6.3, 8.9, 7.4)
    cpurlin_m = _box_model(102, "design:steel_cpurlin", 0.05, 6.0, 0.10)
    hollow_m = _box_model(103, "design:steel_hollow", 0.038, 6.0, 0.075)
    deck_m = _box_model(104, "design:pier_deck_grid", 6.0, 6.0, 0.45)
    truss_m = _box_model(105, "design:aframe_truss", 6.1, 0.1, 7.4)
    prj.models.extend([cabin_m, cpurlin_m, hollow_m, deck_m, truss_m])

    # Register ComponentDef attributes for the cabin so exact params are read
    prj.definitions.append(
        ComponentDef(
            name="AFrameCabinDef",
            attributes={"design": "aframe_cabin", "values": "width=6.3;length=6.3;peak_height=7.4;deck_depth=2.6"},
        )
    )
    prj.groups.append(Group(id=1, name="Cabin1", definition="AFrameCabinDef", models=[101]))

    rep = calculate_project_bom(prj)
    s = rep.summary
    assert s["building_count"] == 1
    assert s["aframe_cabin_count"] == 1
    assert s["cpurlin_model_count"] == 1
    assert s["hollow_model_count"] == 1
    assert s["pier_deck_count"] == 1
    assert s["truss_count"] == 1
    assert s["footprint_m2"] == pytest.approx(80.0 + 6.3 * 6.3, rel=1e-3)
    assert s["pier_count"] > 20
    assert s["cpurlin_2x4_pcs"] > 30
    assert s["hollow_15x3_pcs"] > 40
    assert rep.grand_total > 0

    # Hiding a layer excludes its models
    prj.add_layer("HiddenSteel")
    hidden_bar = _box_model(106, "design:steel_cpurlin", 0.05, 6.0, 0.10, layer="HiddenSteel")
    prj.models.append(hidden_bar)
    prj.layer("HiddenSteel").visible = False
    rep_hidden = calculate_project_bom(prj)
    assert rep_hidden.summary["cpurlin_2x4_pcs"] == rep.summary["cpurlin_2x4_pcs"]


# --------------------------------------------------------------------------- offscreen UI tests
def test_bom_dialog_offscreen_live_recalc_export_and_callbacks(qapp, tmp_path):
    from PySide6 import QtWidgets
    from postterra_sketchmapper.ui import theme
    from postterra_sketchmapper.ui.appearance import preset
    from postterra_sketchmapper.ui.bom_dialog import FramingBomDialog, add_menu_entry

    prj = Project()
    prj.title = "Test Lot"
    prj.buildings.append(Building(polygon=box(0, 0, 6.1, 6.1), base_z=0.0, roof_z=3.0, id=1))

    placed: list[tuple[str, dict]] = []

    def _on_place(key: str, params: dict):
        placed.append((key, dict(params)))
        return True

    dlg = FramingBomDialog(project=prj, place_callback=_on_place)
    dlg.show()
    qapp.processEvents()

    assert dlg.aframe_table.rowCount() == 6
    initial_total = dlg.active_report().grand_total
    assert f"RM {initial_total:,.2f}" in dlg.grand_total_label.text()
    assert "20.0 ft" in dlg.ft_labels["width"].text()

    # Change width, rate, currency, and add labour -> live recalc
    dlg.spin_width.setValue(8.0)
    dlg.spin_cpurlin_rate.setValue(120.0)
    dlg.spin_labour.setValue(5000.0)
    dlg.edit_currency.setText("SGD")
    qapp.processEvents()

    updated = dlg.active_report()
    assert updated.grand_total > initial_total
    assert updated.currency == "SGD"
    assert dlg.aframe_table.rowCount() == 7  # includes Labour row now
    assert f"SGD {updated.grand_total:,.2f}" in dlg.grand_total_label.text()
    assert "26.2 ft" in dlg.ft_labels["width"].text()

    # Export CSV, Text, Copy Quote
    csv_out = dlg.export_csv(tmp_path / "dialog_bom.csv")
    assert csv_out is not None and csv_out.exists()
    assert "Subtotal (SGD)" in csv_out.read_text(encoding="utf-8")

    txt_out = dlg.export_text(tmp_path / "dialog_quote.txt")
    assert txt_out is not None and txt_out.exists()
    assert "GRAND TOTAL:" in txt_out.read_text(encoding="utf-8")

    copied = dlg.copy_quote()
    assert "GRAND TOTAL:" in copied

    # Place Phase 1 & Phase 2 callbacks
    assert dlg.btn_place_frame.isVisible()
    assert dlg.btn_place_cabin.isVisible()
    dlg.btn_place_frame.click()
    dlg.btn_place_cabin.click()
    assert [k for k, _ in placed] == ["aframe_frame", "aframe_cabin"]
    assert placed[0][1]["width"] == pytest.approx(8.0)

    # Switch to Current Project Takeoff tab
    dlg.tabs.setCurrentIndex(1)
    qapp.processEvents()
    assert dlg.project_table.rowCount() >= 3
    assert dlg.active_report().summary["building_count"] == 1

    # Verify dark theme painting of FramingGridWidget
    dlg.tabs.setCurrentIndex(0)
    theme.set_active(preset("dark"))
    dlg.grid_canvas.repaint()
    qapp.processEvents()
    pm = dlg.grid_canvas.grab()
    assert not pm.isNull() and pm.width() > 200 and pm.height() > 150
    theme.set_active(preset("light"))

    # Verify add_menu_entry helper
    menu = QtWidgets.QMenu()
    act = add_menu_entry(menu, dlg)
    assert "Framing && BOM" in act.text()  # (shown with one &)

    dlg.close()
    dlg.deleteLater()
    qapp.processEvents()
