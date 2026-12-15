"""Tests & visual verification for the Zero-AI Smart Automations engine, hub UI, and TopBar button."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
from PySide6 import QtGui, QtWidgets
from shapely.geometry import Polygon

from postterra_sketchmapper import build_stages as bs
from postterra_sketchmapper import project as proj_mod
from postterra_sketchmapper import showcase as sc
from postterra_sketchmapper import smart_automation as sa
from postterra_sketchmapper.ui.automation_dialog import SmartAutomationDialog, add_menu_entry
from postterra_sketchmapper.ui.topbar import TopBar

SCRATCH_DIR = Path(
    r"C:\Users\User\.gemini\antigravity\brain\66421518-26ff-4acf-a953-1e2243c3da70\scratch"
)


@pytest.fixture(scope="module")
def qapp():
    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    return app


def _sample_project() -> proj_mod.Project:
    prj = proj_mod.Project()
    # Slightly skewed quad (2 deg off square), floating at base_z=2.5, awkward height 6.37
    b1 = prj.add_building(Polygon([(0.0, 0.0), (10.0, 0.25), (9.8, 8.1), (-0.1, 8.0)]), height=6.37)
    # Offset second building
    b2 = prj.add_building(Polygon([(18.0, 5.0), (26.0, 5.0), (26.0, 12.0), (18.0, 12.0)]), height=9.22)
    # Manually lift b1 so snap_ground has real work to do
    prj.buildings = [
        (b1.__class__(**{**b1.__dict__, "base_z": 2.5, "roof_z": 8.87}) if b.id == b1.id else b)
        for b in prj.buildings
    ]
    return prj


def test_snap_ground_and_undo():
    prj = _sample_project()
    assert prj.buildings[0].base_z == pytest.approx(2.5)
    res = sa.run_automation("snap_ground", prj)
    assert res.changed is True
    assert all(abs(b.base_z) < 1e-4 for b in prj.buildings)
    assert prj.can_undo
    prj.undo()
    assert prj.buildings[0].base_z == pytest.approx(2.5)


def test_align_and_space_row():
    prj = _sample_project()
    res = sa.run_automation("align_space", prj, gap_m=2.5, axis="X")
    assert res.changed is True
    b0, b1 = sorted(prj.buildings, key=lambda b: b.polygon.bounds[0])
    # Front edges aligned in Y and separated by exactly 2.5 m in X
    assert b0.polygon.bounds[1] == pytest.approx(b1.polygon.bounds[1], abs=1e-3)
    gap = b1.polygon.bounds[0] - b0.polygon.bounds[2]
    assert gap == pytest.approx(2.5, abs=1e-3)


def test_linear_array_copy():
    prj = _sample_project()
    n0 = len(prj.buildings)
    res = sa.run_automation("linear_array", prj, selected_bids=[prj.buildings[0].id], count=4, spacing_m=15.0, axis="X")
    assert res.changed is True
    assert len(prj.buildings) == n0 + 3


def test_auto_roof_all_flat():
    prj = _sample_project()
    res = sa.run_automation("auto_roof", prj, roof_kind="gable", pitch_deg=28.0, overhang_m=0.4)
    assert res.changed is True
    assert all(b.roof is not None and b.roof.spec.kind == "gable" for b in prj.buildings)


def test_square_outlines_and_level_heights():
    prj = _sample_project()
    res_sq = sa.run_automation("square_outlines", prj, angle_tol_deg=6.0)
    assert res_sq.changed is True
    # Check first building corners are now exact 90 degrees
    coords = list(prj.buildings[0].polygon.exterior.coords)[:-1]
    assert len(coords) == 4
    for i in range(4):
        p0 = np.array(coords[i])
        p1 = np.array(coords[(i + 1) % 4])
        p2 = np.array(coords[(i + 2) % 4])
        u = p1 - p0
        v = p2 - p1
        dot = abs(float(np.dot(u, v)) / (np.linalg.norm(u) * np.linalg.norm(v)))
        assert dot < 1e-4

    res_h = sa.run_automation("level_heights", prj, increment_m=0.5)
    assert res_h.changed is True
    for b in prj.buildings:
        assert abs(b.height * 2.0 - round(b.height * 2.0)) < 1e-3


def test_client_ready_pipeline_all_stages_cards_scenes():
    prj = _sample_project()
    res = sa.run_automation("client_ready_pipeline", prj)
    assert res.changed is True
    assert len(res.details) == 6
    # All buildings named
    assert all((b.name or "").strip() for b in prj.buildings)
    # Build stages saved
    stages = bs.stage_plan(prj)
    assert sum(s.building_count for s in stages) == len(prj.buildings)
    # Showcase cards generated
    cards = sc.list_cards(prj)
    assert len(cards) == len(prj.buildings)
    assert all(len(c.units) >= 2 for c in cards)
    # 4 camera scenes generated
    names = {s["name"] for s in prj.scenes}
    assert {"Hero 3/4 View", "Top Site Plan", "Front Elevation", "Aerial Overview"}.issubset(names)


def test_topbar_button_and_hub_dialog_screenshot(qapp):
    # Verify TopBar has auto_btn and emits automationClicked
    menu = QtWidgets.QMenu()
    undo_a = QtGui.QAction("Undo")
    redo_a = QtGui.QAction("Redo")
    bar = TopBar(menu, undo_a, redo_a, ["Open", "Build", "Stickers", "Export"])
    clicked = []
    bar.automationClicked.connect(lambda: clicked.append(True))
    bar.auto_btn.click()
    assert clicked == [True]
    bar.retint("dark")
    bar.retint("light")

    # Verify SmartAutomationDialog filtering, execution & screenshot
    class _StubWin:
        theme_name = "dark"

        def __init__(self):
            self.project = _sample_project()

        def _selection(self):
            return [], []

        def undo(self):
            self.project.undo()

    win = _StubWin()
    dlg = SmartAutomationDialog(win)
    dlg.show()
    qapp.processEvents()

    # Category filter
    dlg.cat_btns["Showcase & Present"].click()
    vis = [c for c in dlg._cards if c.isVisible()]
    assert len(vis) == 3
    dlg.cat_btns["All"].click()

    # Search filter
    dlg.search_edit.setText("roof")
    vis_roof = [c for c in dlg._cards if c.isVisible()]
    assert len(vis_roof) == 1 and vis_roof[0].spec.key == "auto_roof"
    dlg.search_edit.clear()

    # Execute pipeline from hero button
    dlg.pipeline_btn.click()
    qapp.processEvents()
    assert "Client-ready pipeline finished" in dlg.log_box.toPlainText()

    # Capture visual screenshot for inspection
    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    out_png = SCRATCH_DIR / "smart_automations_hub.png"
    assert dlg.grab().save(str(out_png), "PNG")
    assert out_png.stat().st_size > 10_000

    # Menu helper
    opened = []

    class _MenuWin:
        def open_smart_automations(self):
            opened.append(True)

    m = QtWidgets.QMenu()
    act = add_menu_entry(m, _MenuWin())
    act.trigger()
    assert opened == [True]
    dlg.close()
