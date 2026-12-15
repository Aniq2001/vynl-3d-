"""Tests for the Zero-AI Auto Floor Plan Generator (auto_floorplan.py + Smart Automations)."""
from __future__ import annotations

import pytest
from PySide6 import QtWidgets
from shapely.geometry import Polygon

from postterra_sketchmapper import auto_floorplan as afp
from postterra_sketchmapper import rectpoly as rp
from postterra_sketchmapper import room_ops
from postterra_sketchmapper import rooms as rm
from postterra_sketchmapper import smart_automation as sa
from postterra_sketchmapper.project import Project


@pytest.mark.parametrize("preset", list(afp.PRESETS.keys()))
def test_all_presets_generate_valid_rooms_openings_and_single_undo(preset):
    prj = Project()
    res = afp.generate_floor_plan(prj, preset=preset, add_openings=True)

    assert res.preset == preset
    assert len(res.room_ids) >= 3
    assert len(prj.rooms) == len(res.room_ids)
    assert res.doors >= 2
    assert res.windows >= 1
    assert res.total_area_m2 > 15.0

    # Verify zero interior overlap between rooms on the same floor
    polys = [Polygon(r.world_outline()) for r in prj.rooms]
    for i in range(len(polys)):
        for j in range(i + 1, len(polys)):
            assert polys[i].intersection(polys[j]).area < 1e-4

    # Verify 3D solid walls + cut openings build cleanly
    solid = room_ops.rooms_solid(prj)
    assert solid is not None
    assert len(solid.faces) > 0

    # One single undo removes the entire floor plan cleanly
    assert prj.undo() is True
    assert len(prj.rooms) == 0
    assert len(prj.groups) == 0


def test_multistorey_and_second_plan_shifts_clear():
    prj = Project()
    r1 = afp.generate_floor_plan(prj, preset="2-Bed Terrace", floors=2, height_m=3.0)
    assert r1.floors == 2
    zs = sorted({round(r.base_z, 2) for r in prj.rooms})
    assert len(zs) == 2
    assert zs[1] > zs[0] + 2.9
    first_max_x = max(rp.bbox(r.world_outline())[2] for r in prj.rooms)

    r2 = afp.generate_floor_plan(prj, preset="Studio", floors=1)
    second_min_x = min(rp.bbox(rm.find(prj.rooms, rid).world_outline())[0] for rid in r2.room_ids)
    assert second_min_x > first_max_x


def test_partition_selected_building_footprint():
    prj = Project()
    b = prj.add_building(Polygon([(10, 20), (24, 20), (24, 31), (10, 31)]), height=3.2)

    res = sa.run_automation(
        "auto_floorplan",
        prj,
        selected_bids=[b.id],
        preset="3-Bed Bungalow",
        add_openings=True,
    )
    assert res.changed is True
    assert res.open_dialog == "plan_3d"
    assert len(prj.rooms) == 7

    # All generated rooms lie cleanly inside the selected building's bounding box
    bx0, by0, bx1, by1 = b.polygon.bounds
    for r in prj.rooms:
        rx0, ry0, rx1, ry1 = rp.bbox(r.world_outline())
        assert rx0 >= bx0 - 0.05 and rx1 <= bx1 + 0.05
        assert ry0 >= by0 - 0.05 and ry1 <= by1 + 0.05


def test_mainwindow_smart_automation_floorplan_switches_to_plan_3d():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        # Open Smart Automation dialog filtered to Floor Plan
        dlg = win.open_smart_automations(initial_search="Floor Plan")
        visible_cards = [c for c in dlg._cards if not c.isHidden()]
        assert any(c.spec.key == "auto_floorplan" for c in visible_cards)
        dlg.close()

        # Run Auto Floor Plan via MainWindow mixin -> creates rooms + switches to Plan + 3D
        res = win._sa_run_automation("auto_floorplan", {"preset": "Studio", "floors": 1, "add_openings": True})
        assert res.changed is True
        assert len(win.project.rooms) == 3
        assert len(win.order) == 2
        assert win._is_plan(win.order[0])
    finally:
        win._may_close = lambda: True
        win.close()
        app.processEvents()
