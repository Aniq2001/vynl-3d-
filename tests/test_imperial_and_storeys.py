"""Tests for imperial feet & inches parsing, model display units, and multi-storey floor/level management."""
from __future__ import annotations

import json
import math
import zipfile

import numpy as np
import pytest
from PySide6 import QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import box

from postterra_sketchmapper import cad, storeys, stretch, units
from postterra_sketchmapper.cad import CadInputError
from postterra_sketchmapper.project import KNOWN_KEYS, Project
from postterra_sketchmapper.ui import su_keys as sk

FT = units.FOOT_M
IN = units.INCH_M


# ==============================================================================
# 1. Imperial feet & inches parsing
# ==============================================================================

@pytest.mark.parametrize("text, expected", [
    # Feet
    ("30'", 30 * FT),
    ("10.5'", 10.5 * FT),
    (".5'", 0.5 * FT),
    ("30ft", 30 * FT),
    ("10 ft", 10 * FT),
    ("10.5 FT", 10.5 * FT),
    ("30\u2032", 30 * FT),
    # Inches
    ('9"', 9 * IN),
    ('4.5"', 4.5 * IN),
    ('.5"', 0.5 * IN),
    ("9in", 9 * IN),
    ("6 in", 6 * IN),
    ("9''", 9 * IN),
    ("9\u2033", 9 * IN),
    # Combined architectural feet + inches
    ("10'6\"", 10 * FT + 6 * IN),
    ("10'-6\"", 10 * FT + 6 * IN),
    ("10' 6\"", 10 * FT + 6 * IN),
    ("10'- 6\"", 10 * FT + 6 * IN),
    ("10'6.5\"", 10 * FT + 6.5 * IN),
    ("10' 6 1/2\"", 10 * FT + 6.5 * IN),
    ("10' 3-1/2\"", 10 * FT + 3.5 * IN),
    ("10'-3 1/2\"", 10 * FT + 3.5 * IN),
    ("10'-3-1/2\"", 10 * FT + 3.5 * IN),
    ("10' 1/2\"", 10 * FT + 0.5 * IN),
    ("10'6", 10 * FT + 6 * IN),
    ("10'6.5", 10 * FT + 6.5 * IN),
    ("10' 6 1/2", 10 * FT + 6.5 * IN),
    ("10ft 6in", 10 * FT + 6 * IN),
    ("10 ft 6 in", 10 * FT + 6 * IN),
    ("30'-0\"", 30 * FT),
    # Fractional inches
    ('3/4"', 0.75 * IN),
    ('4 1/2"', 4.5 * IN),
    ('4-1/2"', 4.5 * IN),
    ("3/4 in", 0.75 * IN),
    ("4 1/2in", 4.5 * IN),
    # Negative values
    ("-10'6\"", -(10 * FT + 6 * IN)),
    ("-10'-6\"", -(10 * FT + 6 * IN)),
    ("-30'", -30 * FT),
    ('-9"', -9 * IN),
    ('-4 1/2"', -4.5 * IN),
    ('-3/4"', -0.75 * IN),
    # Arithmetic & mixed expressions
    ("10' + 6\"", 10 * FT + 6 * IN),
    ("10' - 6\"", 10 * FT - 6 * IN),
    ("10'-2'", 8 * FT),
    ("30' - 10'", 20 * FT),
    ("2 * 10'6\"", 21 * FT),
    ("10'6\" / 2", 5 * FT + 3 * IN),
    ("10'6\" + 9\"", 11 * FT + 3 * IN),
    ("10'6\" - 9\"", 9 * FT + 9 * IN),
    ("(30' - 10') / 2", 10 * FT),
    ("3m + 1'", 3.0 + FT),
])
def test_parse_length_imperial(text, expected):
    assert cad.parse_length(text) == pytest.approx(expected, rel=1e-9, abs=1e-9)


@pytest.mark.parametrize("text", [
    "10'6'", "10'a", "3/0\"", "10' 3/0\"", "3 4", "__import__('os')", "1e3ft", "5inch",
])
def test_parse_length_imperial_rejects(text):
    with pytest.raises(CadInputError):
        cad.parse_length(text)


def test_parse_point_and_slope_imperial():
    assert cad.parse_point("30',70'") == pytest.approx((30 * FT, 70 * FT, None))
    assert cad.parse_point("10'6\",12'") == pytest.approx((10 * FT + 6 * IN, 12 * FT, None))
    assert cad.parse_point("30',70',10'6\"") == pytest.approx((30 * FT, 70 * FT, 10 * FT + 6 * IN))
    assert cad.parse_point("@10',5'", last=(1.0, 2.0)) == pytest.approx((1.0 + 10 * FT, 2.0 + 5 * FT, None))
    assert cad.parse_point("@10'6\"<90", last=(0.0, 0.0)) == pytest.approx((0.0, 10 * FT + 6 * IN, None))
    assert cad.parse_angle('3":1\'') == pytest.approx(math.degrees(math.atan2(3, 12)))


@pytest.mark.parametrize("text, want", [
    ("10'", True), ('9"', True), ("10'6\"", True), ("10'-6\"", True),
    ("30ft", True), ("6 in", True), ('4 1/2"', True), ("10m", True), ("850cm", True),
    ("1.5", False), ("2", False), ("3:12", False), ("", False),
])
def test_has_length_unit_imperial_and_metric(text, want):
    assert sk.has_length_unit(text) is want


def test_stretch_typed_imperial():
    lo, hi = (0.0, 0.0, 0.0), (5.0, 4.0, 3.0)
    f = stretch.typed("30'", lo, hi, (1, 0, 0), uniform=False)
    assert f[0] == pytest.approx((30 * FT) / 5.0)
    assert f[1] == pytest.approx(1.0) and f[2] == pytest.approx(1.0)

    f2 = stretch.typed("10'6\"", lo, hi, (0, 0, 1), uniform=False)
    assert f2[2] == pytest.approx((10 * FT + 6 * IN) / 3.0)

    f3 = stretch.typed('9"', lo, hi, (1, 0, 0), uniform=False)
    assert f3[0] == pytest.approx((9 * IN) / 5.0)


# ==============================================================================
# 2. Display unit formatting & conversion
# ==============================================================================

def test_units_format_length_and_area():
    assert set(units.UNIT_MODES) == {"m", "cm", "mm", "ft_in", "ft"}
    assert units.format_length(3.5, "m") == "3.50 m"
    assert units.format_length(3.5, "cm") == "350.0 cm"
    assert units.format_length(1.234, "mm") == "1234 mm"
    assert units.format_length(30 * FT, "ft") == "30.00 ft"
    assert units.format_length(30 * FT, "ft_in") == "30'-0\""
    assert units.format_length(10 * FT + 6 * IN, "ft_in") == "10'-6\""
    assert units.format_length(9 * IN, "ft_in") == '9"'
    assert units.format_length(4.5 * IN, "ft_in") == '4 1/2"'
    assert units.format_length(0.75 * IN, "ft_in") == '3/4"'
    assert units.format_length(0.0, "ft_in") == '0"'
    assert units.format_length(-(10 * FT + 6 * IN), "ft_in") == "-10'-6\""
    # Carry-over near 12 inches rolls cleanly to 1'-0"
    assert units.format_length(11.99 * IN, "ft_in") == "1'-0\""

    # Round-trip ft_in formatting back through cad.parse_length
    for val in (30 * FT, 10 * FT + 6 * IN, 9 * IN, 4.5 * IN, 12 * FT + 3.75 * IN, -(8 * FT + 2.25 * IN)):
        formatted = units.format_length(val, "ft_in")
        assert cad.parse_length(formatted) == pytest.approx(val, abs=1e-3)

    # Area formatting
    assert units.format_area(100.0, "m") == "100.00 m²"
    assert units.format_area(100.0, "m", decimals=1) == "100.0 m²"
    assert units.format_area(30 * FT * 70 * FT, "ft_in") == "2,100.0 sq ft"
    assert units.format_area(30 * FT * 70 * FT, "ft") == "2,100.0 sq ft"
    assert units.format_area(2.0, "cm") == "20,000 cm²"
    assert units.format_area(1.0, "mm") == "1,000,000 mm²"

    # Conversions & normalization
    assert units.from_unit(units.to_unit(5.5, "ft"), "ft") == pytest.approx(5.5)
    assert units.from_unit(units.to_unit(5.5, "cm"), "cm") == pytest.approx(5.5)
    assert units.normalize_unit("imperial") == "ft_in"
    assert units.normalize_unit("invalid-unit") == "m"

    # cad.format_length backward compatibility + unit option
    assert cad.format_length(12.345) == "12.35 m"
    assert cad.format_length(10 * FT + 6 * IN, unit="ft_in") == "10'-6\""


def test_project_display_unit_roundtrip(tmp_path):
    assert {"display_unit", "storeys", "active_storey_id"} <= KNOWN_KEYS
    prj = Project()
    assert prj.display_unit == "m"
    assert "display_unit" not in prj.to_dict()

    prj.set_display_unit("ft_in")
    assert prj.display_unit == "ft_in"
    assert prj.has_unsaved_changes
    path = tmp_path / "house_imperial.ptsm"
    prj.save(path)
    with zipfile.ZipFile(path) as z:
        doc = json.loads(z.read("project.json"))
    assert doc["display_unit"] == "ft_in"
    assert set(doc) <= KNOWN_KEYS

    loaded = Project.open(path)
    assert loaded.display_unit == "ft_in"
    assert loaded.extra_doc == {}

    loaded2 = Project.from_dict(prj.to_dict())
    assert loaded2.display_unit == "ft_in"

    loaded.new_scene()
    assert loaded.display_unit == "m"


# ==============================================================================
# 3. Multi-Storey Floor / Level Manager (pure engine + Project + undo + .ptsm)
# ==============================================================================

def test_storeys_lifecycle_active_visibility_solo_and_undo():
    prj = Project()
    assert prj.storeys == []
    assert prj.active_storey_id is None
    assert prj.ground_z() == 0.0

    # Quick init creates Ground Floor (0.0 m, h=3.0 m) and activates it
    created = prj.init_default_storeys()
    assert len(created) == 1
    gf = created[0]
    assert (gf.name, gf.elevation, gf.height, gf.visible, gf.locked) == ("Ground Floor", 0.0, 3.0, True, False)
    assert prj.active_storey_id == gf.id

    # Add First Floor & Terrace
    ff = prj.add_storey("First Floor", height=3.2)
    assert ff.elevation == pytest.approx(3.0)
    assert ff.height == pytest.approx(3.2)
    terrace = prj.add_storey("Terrace", height=2.5)
    assert terrace.elevation == pytest.approx(6.2)

    # Buildings drawn on Ground Floor vs First Floor
    b_gf = prj.add_building(box(0, 0, 10, 8), 3.0)
    assert b_gf.base_z == pytest.approx(0.0)
    assert b_gf.storey_id == gf.id

    # Unassigned building sitting at z=3.0 matches First Floor by elevation
    b_unassigned = prj.add_building(box(12, 0, 16, 4), 3.2, base_z=3.0)
    assert b_unassigned.storey_id is None

    prj.set_active_storey(ff.id)
    assert prj.ground_z() == pytest.approx(3.0)
    assert prj.base_ground_z() == pytest.approx(0.0)
    b_ff = prj.add_building(box(0, 0, 10, 8), 3.2)
    assert b_ff.base_z == pytest.approx(3.0)
    assert b_ff.storey_id == ff.id

    assert [b.id for b in prj.storey_buildings(gf.id)] == [b_gf.id]
    assert {b.id for b in prj.storey_buildings(ff.id)} == {b_unassigned.id, b_ff.id}
    assert prj.storey_buildings(terrace.id) == []

    # Visibility & hidden_items / model_objects
    prj.set_storey_visible(gf.id, False)
    assert not prj.storey(gf.id).visible
    hb, _ = prj.hidden_items()
    assert b_gf.id in hb and b_ff.id not in hb
    drawn_bids = {int(bid) for o in prj.model_objects()
                  if getattr(o, "building_ids", None) is not None for bid in o.building_ids}
    assert b_gf.id not in drawn_bids and b_ff.id in drawn_bids

    # Undo visibility change
    assert prj.undo()
    assert prj.storey(gf.id).visible
    assert b_gf.id not in prj.hidden_items()[0]

    # Solo storey
    prj.solo_storey(ff.id)
    assert not prj.storey(gf.id).visible
    assert prj.storey(ff.id).visible
    assert not prj.storey(terrace.id).visible
    hb, _ = prj.hidden_items()
    assert b_gf.id in hb and b_ff.id not in hb

    prj.show_all_storeys()
    assert all(s.visible for s in prj.storeys)

    # Locking a storey locks its buildings
    prj.set_storey_locked(gf.id, True)
    assert b_gf.id in prj.locked_items()[0]
    assert b_ff.id not in prj.locked_items()[0]

    # Remove storey detaches buildings and updates active_storey_id
    prj.remove_storey(ff.id)
    assert prj.storey(ff.id) is None
    assert prj.building(b_ff.id).storey_id is None
    assert prj.active_storey_id == gf.id
    assert prj.undo()
    assert prj.storey(ff.id) is not None
    assert prj.building(b_ff.id).storey_id == ff.id


def test_add_floor_slab_variants():
    prj = Project()
    prj.init_default_storeys(height=3.0)
    gf = prj.storeys[0]
    ff = prj.add_storey("First Floor", height=3.0)
    terrace = prj.add_storey("Terrace", height=2.5)

    # Ground building 10x8
    prj.add_building(box(0, 0, 10, 8), 3.0)

    # 1. Explicit polygon footprint
    slab_gf = prj.add_floor_slab(gf.id, box(-0.5, -0.5, 10.5, 8.5), thickness=0.20)
    assert slab_gf.storey_id == gf.id
    assert slab_gf.height == pytest.approx(0.20)
    assert slab_gf.roof_z == pytest.approx(0.0)
    assert slab_gf.base_z == pytest.approx(-0.20)
    assert slab_gf.area == pytest.approx(11.0 * 9.0)

    # 2. Derived from another level id
    slab_ff = prj.add_floor_slab(ff.id, gf.id, thickness=0.15)
    assert slab_ff.storey_id == ff.id
    assert slab_ff.height == pytest.approx(0.15)
    assert slab_ff.roof_z == pytest.approx(3.0)
    assert slab_ff.base_z == pytest.approx(2.85)

    # 3. Derived automatically (None -> falls back to level below)
    slab_terrace = prj.add_floor_slab(terrace.id, None, thickness=0.15)
    assert slab_terrace.storey_id == terrace.id
    assert slab_terrace.roof_z == pytest.approx(6.0)
    assert slab_terrace.base_z == pytest.approx(5.85)
    assert slab_terrace.id in {b.id for b in prj.storey_buildings(terrace.id)}

    # Undo removes terrace slab cleanly
    assert prj.undo()
    assert prj.building(slab_terrace.id) is None


def test_duplicate_storey_up_buildings_and_rooms_single_undo():
    from postterra_sketchmapper import rooms as rm

    prj = Project()
    prj.init_default_storeys(height=3.0)
    gf = prj.storeys[0]
    from postterra_sketchmapper.project import SurfaceTexture

    b1 = prj.add_building(box(0, 0, 9.144, 21.336), 3.0)
    prj.building_textures[b1.id] = {"walls": SurfaceTexture(np.full((8, 8, 3), 180, np.uint8), 1.0, 1.0, "Plaster")}
    r1 = rm.Room(
        id=1, name="Living", outline=((0.0, 0.0), (5.0, 0.0), (5.0, 4.0), (0.0, 4.0)),
        origin=(1.0, 1.0), angle=0.0, thickness=0.2286, height=3.0, floor=0.15, base_z=0.0,
    )
    prj.rooms.append(r1)

    undo_before = len(prj._undo)
    upper = prj.duplicate_storey_up(gf.id)
    assert len(prj._undo) == undo_before + 1  # single undo step!
    assert upper.name == "First Floor"
    assert upper.elevation == pytest.approx(3.0)
    assert upper.height == pytest.approx(3.0)
    assert prj.active_storey_id == upper.id

    up_blds = prj.storey_buildings(upper.id)
    assert len(up_blds) == 1
    assert up_blds[0].base_z == pytest.approx(3.0)
    assert up_blds[0].roof_z == pytest.approx(6.0)
    assert up_blds[0].storey_id == upper.id
    assert "walls" in prj.building_textures.get(up_blds[0].id, {})

    up_rooms = prj.storey_rooms(upper.id)
    assert len(up_rooms) == 1
    assert up_rooms[0].base_z == pytest.approx(3.0)
    assert up_rooms[0].id != r1.id

    # Hiding upper storey also excludes its rooms from rooms_solid()
    prj.set_storey_visible(upper.id, False)
    solid_gf_only = prj.rooms_solid()
    assert solid_gf_only is not None
    assert float(solid_gf_only.vertices[:, 2].max()) <= 3.05

    # Undo visibility, then ONE undo reverts the entire duplicate_storey_up!
    assert prj.undo()  # undo visibility
    assert prj.undo()  # undo duplicate_storey_up
    assert len(prj.storeys) == 1
    assert len(prj.buildings) == 1
    assert len(prj.rooms) == 1
    assert prj.active_storey_id == gf.id

    # Redo restores everything cleanly
    assert prj.redo()
    assert len(prj.storeys) == 2
    assert len(prj.buildings) == 2
    assert len(prj.rooms) == 2


def test_storeys_ptsm_roundtrip(tmp_path):
    prj = Project()
    prj.set_display_unit("ft_in")
    prj.init_default_storeys(height=10 * FT)
    gf = prj.storeys[0]
    prj.add_building(box(0, 0, 30 * FT, 70 * FT), 10 * FT)
    ff = prj.duplicate_storey_up(gf.id)
    prj.add_floor_slab(ff.id, gf.id, thickness=6 * IN)
    prj.set_storey_visible(gf.id, False)
    prj.set_storey_locked(ff.id, True)

    path = tmp_path / "two_storey_house.ptsm"
    prj.save(path)

    loaded = Project.open(path)
    assert loaded.display_unit == "ft_in"
    assert len(loaded.storeys) == 2
    assert loaded.active_storey_id == ff.id
    assert loaded.storey(gf.id).visible is False
    assert loaded.storey(ff.id).locked is True
    assert loaded.storey(ff.id).elevation == pytest.approx(10 * FT)
    assert len(loaded.storey_buildings(gf.id)) == 1
    assert len(loaded.storey_buildings(ff.id)) == 2  # duplicated building + slab
    assert loaded.extra_doc == {}


# ==============================================================================
# 4. Offscreen MainWindow UI tests (Model Units + Levels / Storeys tray panel)
# ==============================================================================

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


def _settle():
    QtWidgets.QApplication.processEvents()
    QtWidgets.QApplication.processEvents()


def test_mainwindow_units_selector_and_imperial_formatting(win):
    win.open_panel("modelinfo")
    _settle()
    combo = win.mi_units
    codes = [combo.itemData(i) for i in range(combo.count())]
    assert codes == list(units.UNIT_MODES)
    assert combo.currentData() == "m"

    # Switch to Architectural Feet & Inches via combo box
    idx = combo.findData("ft_in")
    assert idx >= 0
    combo.setCurrentIndex(idx)
    _settle()
    assert win.project.display_unit == "ft_in"

    # Add a 30' x 70' x 10'6" building and check Entity Info & 3D dimension labels
    b = win.project.add_building(box(0, 0, 30 * FT, 70 * FT), 10 * FT + 6 * IN, base_z=0.0)
    win._after_model_change(select=[b.id])
    win.open_panel("entity")
    _settle()

    # Check Entity Info labels contain architectural ft-in & sq ft
    labels = [w.text() for w in win.tray_pages["entity"].findChildren(QtWidgets.QLabel)]
    assert any("sq ft" in t for t in labels), labels
    assert any("10'-6\"" in t for t in labels), labels

    # Check 3D wall size boxes formatted in ft-in
    dim_texts = [sb.text for sb in getattr(win, "_size_boxes", ())]
    assert any("30'-0\"" in t for t in dim_texts), dim_texts
    assert any("70'-0\"" in t for t in dim_texts), dim_texts
    assert any("height 10'-6\"" in t for t in dim_texts), dim_texts


def test_mainwindow_storeys_panel_controls(win):
    assert "storeys" in win.tray_actions
    win.open_panel("storeys")
    _settle()
    assert win.current_panel() == "storeys"
    assert win.storey_tree.topLevelItemCount() == 0

    # Add Ground Floor via button using imperial height 10'
    win.storey_height_edit.setText("10'")
    win.storey_add_btn.click()
    _settle()
    assert len(win.project.storeys) == 1
    gf = win.project.storeys[0]
    assert gf.name == "Ground Floor"
    assert gf.height == pytest.approx(10 * FT)
    assert win.project.active_storey_id == gf.id
    assert win.storey_tree.topLevelItemCount() == 1

    # Add a 30' x 70' building on Ground Floor
    b_gf = win.project.add_building(box(0, 0, 30 * FT, 70 * FT), 10 * FT)
    assert b_gf.base_z == pytest.approx(0.0)

    # Duplicate Level Up via button -> First Floor with duplicated building
    win.storey_dup_btn.click()
    _settle()
    assert len(win.project.storeys) == 2
    ff = next(s for s in win.project.storeys if s.id != gf.id)
    assert ff.elevation == pytest.approx(10 * FT)
    assert win.project.active_storey_id == ff.id
    assert win.project.ground_z() == pytest.approx(10 * FT)
    assert len(win.project.storey_buildings(ff.id)) == 1

    # Add Slab on First Floor via button
    win.storey_slab_btn.click()
    _settle()
    assert len(win.project.storey_buildings(ff.id)) == 2

    # Solo First Floor via button
    win.storey_solo_btn.click()
    _settle()
    assert win.project.storey(ff.id).visible is True
    assert win.project.storey(gf.id).visible is False

    # Toggle Ground Floor visibility back on via checkbox in storey_tree
    gf_item = next(
        win.storey_tree.topLevelItem(i)
        for i in range(win.storey_tree.topLevelItemCount())
        if win.storey_tree.topLevelItem(i).data(0, Qt.UserRole) == gf.id
    )
    gf_item.setCheckState(0, Qt.Checked)
    _settle()
    assert win.project.storey(gf.id).visible is True

    # Set Ground Floor active via button (re-query item after tree refresh)
    gf_item = next(
        win.storey_tree.topLevelItem(i)
        for i in range(win.storey_tree.topLevelItemCount())
        if win.storey_tree.topLevelItem(i).data(0, Qt.UserRole) == gf.id
    )
    win.storey_tree.setCurrentItem(gf_item)
    win.storey_active_btn.click()
    _settle()
    assert win.project.active_storey_id == gf.id
    assert win.project.ground_z() == pytest.approx(0.0)

    # Delete First Floor via button
    ff_item = next(
        win.storey_tree.topLevelItem(i)
        for i in range(win.storey_tree.topLevelItemCount())
        if win.storey_tree.topLevelItem(i).data(0, Qt.UserRole) == ff.id
    )
    win.storey_tree.setCurrentItem(ff_item)
    win.storey_del_btn.click()
    _settle()
    assert len(win.project.storeys) == 1

    # Undo restores deleted level
    win.undo()
    _settle()
    assert len(win.project.storeys) == 2


def test_mainwindow_imperial_rectangle_and_scale(win):
    # Draw a 30'x70' rectangle by typing "30',70'" after first corner
    win.set_mode("rect")
    win._draw_pts = [np.array([0.0, 0.0])]
    win._cursor_xy = np.array([5.0, 5.0])
    win._cmd_submit("30',70'")
    _settle()
    assert len(win.project.buildings) == 1
    x0, y0, x1, y1 = win.project.buildings[0].polygon.bounds
    assert (x1 - x0, y1 - y0) == pytest.approx((30 * FT, 70 * FT))

    # Scale with imperial unit "40'"
    b = win.project.buildings[0]
    lo, hi = np.array(b.polygon.bounds[:2]), np.array(b.polygon.bounds[2:])
    ctr = (lo + hi) / 2
    win.project.checkpoint()
    d = {
        "kind": "scale", "ids": [b.id], "mids": [],
        "pos": np.array([hi[0], ctr[1], 1.0]), "origin": (*ctr, 0.0),
        "copy": None, "r0": float(hi[0] - ctr[0]), "base": win.project.item_pose([b.id], []),
    }
    win._remember_drag(d)
    win._cmd_submit("40'")
    _settle()
    nx0, ny0, nx1, ny1 = win.project.building(b.id).polygon.bounds
    assert (nx1 - nx0) == pytest.approx(40 * FT)
