"""Edge-case and regression tests covering Smart Automations, Community online setup,
export/loaders, Present Studio, Esdeath pet rendering, and Designs panel wrapping."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest
from PySide6 import QtCore, QtWidgets
from shapely.geometry import Polygon

from postterra_sketchmapper import community as cm
from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import export as exp
from postterra_sketchmapper import loaders
from postterra_sketchmapper import project as proj_mod
from postterra_sketchmapper import roofs
from postterra_sketchmapper import smart_automation as sa
from postterra_sketchmapper.project import _solid_of


class _FakeFetcher:
    def __init__(self, responses=None):
        self.responses = dict(responses or {})
        self.calls = []

    def get(self, url, done):
        self.calls.append(("GET", url))
        data, offline = self.responses.get(url, (None, False))
        done(data, offline)

    def post(self, url, body, content_type, done):
        self.calls.append(("POST", url))
        done(b"{}", 500, False)


def test_snap_ground_handles_roofed_and_solid_buildings_with_single_undo():
    prj = proj_mod.Project()
    b_roof = prj.add_building(Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]), height=4.0)
    prj.set_roof(b_roof.id, roofs.RoofSpec(kind="gable", pitch=25.0, overhang=0.4, locked=True))
    b_solid = prj.add_building(Polygon([(14, 0), (22, 0), (22, 6), (14, 6)]), height=3.5)
    sol = _solid_of(b_solid)
    prj.buildings = [
        (b.__class__(**{**b.__dict__, "solid": sol}) if b.id == b_solid.id else b)
        for b in prj.buildings
    ]
    prj.move_items([b_roof.id, b_solid.id], [], 0.0, 0.0, 2.5)
    assert all(b.base_z == pytest.approx(2.5) for b in prj.buildings)

    undo_before = len(prj._undo)
    res = sa.run_automation("snap_ground", prj)
    assert res.changed is True
    assert len(prj._undo) == undo_before + 1

    rb = prj.building(b_roof.id)
    sb = prj.building(b_solid.id)
    assert rb.base_z == pytest.approx(0.0, abs=1e-4)
    assert rb.roof is not None and rb.roof.eave == pytest.approx(rb.roof_z, abs=1e-4)
    assert sb.base_z == pytest.approx(0.0, abs=1e-4)
    assert sb.solid is not None and float(sb.solid.vertices[:, 2].min()) == pytest.approx(0.0, abs=1e-4)

    assert prj.undo()
    assert prj.building(b_roof.id).base_z == pytest.approx(2.5, abs=1e-4)
    assert prj.building(b_solid.id).base_z == pytest.approx(2.5, abs=1e-4)


def test_linear_array_uses_single_undo_checkpoint():
    prj = proj_mod.Project()
    b = prj.add_building(Polygon([(0, 0), (5, 0), (5, 5), (0, 5)]), height=3.0)
    undo_before = len(prj._undo)

    res = sa.run_automation("linear_array", prj, selected_bids=[b.id], count=4, spacing_m=7.0, axis="X")
    assert res.changed is True
    assert len(prj.buildings) == 4
    assert len(prj._undo) == undo_before + 1

    assert prj.undo()
    assert len(prj.buildings) == 1


def test_framing_bom_automation_calculates_real_report_and_opens_dialog(qapp, monkeypatch):
    from postterra_sketchmapper.ui import automation_dialog, bom_dialog

    prj = proj_mod.Project()
    prj.add_building(Polygon([(0, 0), (10, 0), (10, 8), (0, 8)]), height=4.0)
    res = sa.run_automation("framing_bom", prj)
    assert res.open_dialog == "bom"
    assert "structural line item" in res.summary
    assert "RM " in res.summary

    opened = []

    class _StubBomDialog:
        def __init__(self, project, parent=None):
            opened.append((project, parent))

        def exec(self):
            opened.append("exec")
            return 1

    monkeypatch.setattr(bom_dialog, "FramingBomDialog", _StubBomDialog)

    class _Host(automation_dialog.SmartAutomationTools):
        def __init__(self, project):
            self.project = project

    host = _Host(prj)
    host._sa_run_automation("framing_bom")
    assert opened == [(prj, host), "exec"]


def test_project_audit_repairs_invalid_polygon_and_collapsed_height():
    prj = proj_mod.Project()
    b = prj.add_building(Polygon([(0, 0), (10, 0), (10, 10), (0, 10)]), height=4.0)
    self_x = Polygon([(0, 0), (10, 0), (10, 10), (5, 10), (5, -2), (3, -2), (3, 10), (0, 10)])
    assert not self_x.is_valid
    prj.buildings = [
        b.__class__(**{**prj.buildings[0].__dict__, "polygon": self_x, "name": "", "roof_z": b.base_z + 0.1})
    ]

    res = sa.run_automation("project_audit", prj)
    assert res.changed is True
    assert len(prj.buildings) == 1
    repaired = prj.buildings[0]
    assert repaired.polygon.is_valid and repaired.polygon.area > 1.0
    assert repaired.name == "Building 1"
    assert repaired.height >= 2.9


def test_square_outlines_preserves_courtyard_holes_and_refits_locked_roof():
    prj = proj_mod.Project()
    courtyard = Polygon(
        [(0.0, 0.0), (20.0, 0.25), (19.8, 20.1), (-0.1, 19.9)],
        [[(6.0, 6.0), (14.0, 6.0), (14.0, 14.0), (6.0, 14.0)]],
    )
    b = prj.add_building(courtyard, height=4.0)
    prj.set_roof(b.id, roofs.RoofSpec(kind="gable", pitch=25.0, overhang=0.4, locked=True))

    res = sa.run_automation("square_outlines", prj, angle_tol_deg=6.0)
    assert res.changed is True
    out = prj.building(b.id)
    assert out.polygon.is_valid
    assert len(out.polygon.interiors) == 1
    assert out.roof is not None and out.roof.fits(out.polygon, out.roof_z)


def test_automation_dialog_filter_resets_row_stretch_and_escapes_ampersands(qapp):
    from postterra_sketchmapper.ui.automation_dialog import SmartAutomationDialog

    class _StubWin:
        theme_name = "light"

        def __init__(self):
            self.project = proj_mod.Project()

        def _selection(self):
            return [], []

    dlg = SmartAutomationDialog(_StubWin())
    for cat, btn in dlg.cat_btns.items():
        if "&" in cat:
            assert "&&" in btn.text()

    dlg.search_edit.setText("roof")
    assert dlg._grid.rowStretch(1) == 1
    dlg.search_edit.clear()
    assert dlg._grid.rowStretch(1) == 0
    dlg.close()


def test_community_catalog_url_validation_and_corrupt_cache(tmp_path):
    assert cm.normalize_catalog_base("owner/repo") == "https://raw.githubusercontent.com/owner/repo/main/"
    assert cm.normalize_catalog_base("owner/repo@dev") == "https://raw.githubusercontent.com/owner/repo/dev/"
    assert cm.normalize_catalog_base("https://github.com/owner/repo.git") == (
        "https://raw.githubusercontent.com/owner/repo/main/"
    )
    assert cm.normalize_catalog_base("not a valid url") == ""

    res = cm.probe_catalog_url("not a valid url")
    assert res["ok"] is False
    assert res["status_code"] is None
    assert "Invalid catalog address" in res["reason"]

    # Corrupted cached index.json (non-dict "index" value) should not crash
    folder = tmp_path / "community"
    folder.mkdir()
    (folder / "index.json").write_text(json.dumps({"fetched": 1.0, "index": ["bad"]}), encoding="utf-8")
    c = cm.Community(_FakeFetcher(), folder)
    assert c.entries() == []


def test_community_local_entry_deduplicates_by_sha256(tmp_path):
    folder = tmp_path / "community"
    blob = b"fake-ptpreset-payload"
    digest = hashlib.sha256(blob).hexdigest()
    index_doc = {
        "presets": [
            {
                "id": "approved-house",
                "kind": "design",
                "name": "Approved House",
                "category": "Buildings",
                "file": "presets/approved-house.ptpreset",
                "size": len(blob),
                "sha256": digest,
            }
        ]
    }
    fetcher = _FakeFetcher({cm.RAW_BASE + "index.json": (json.dumps(index_doc).encode("utf-8"), False)})
    c = cm.Community(fetcher, folder)
    c.save_local(blob, {"kind": "design", "name": "My Local Copy", "category": "Buildings"}, state="pending")
    assert len(c.local_entries()) == 1

    seen = []
    c.refresh(lambda entries, status: seen.append((entries, status)), force=True)
    assert seen and seen[0][1] == "online"
    assert [e.id for e in seen[0][0]] == ["approved-house"]
    assert c.local_entries() == []


def test_export_base_rgba_accepts_rgba_four_tuple_and_unicode_geojson(tmp_path):
    obj = exp.SceneObject(
        name="Roof Trim",
        vertices=np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        faces=np.array([[0, 1, 2]]),
        color=(120, 180, 240, 200),
        opacity=0.5,
    )
    assert exp.base_rgba(obj) == (120, 180, 240, 128)

    prj = proj_mod.Project()
    b = prj.add_building(Polygon([(0, 0), (6, 0), (6, 5), (0, 5)]), height=3.0)
    prj.buildings = [b.__class__(**{**b.__dict__, "name": "Rumah Panjang · 2×4"})]
    out = tmp_path / "outlines.geojson"
    exp.export_geojson_3d(prj.buildings, out)
    doc = json.loads(out.read_text(encoding="utf-8"))
    assert doc["features"][0]["properties"]["name"] == "Rumah Panjang · 2×4"


def test_loaders_xyz_text_rejects_empty_and_narrow_files(tmp_path):
    empty = tmp_path / "empty.xyz"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(ValueError):
        loaders.load_xyz_text(empty)

    two_col = tmp_path / "two_col.xyz"
    two_col.write_text("1.0 2.0\n3.0 4.0\n", encoding="utf-8")
    with pytest.raises(ValueError):
        loaders.load_xyz_text(two_col)


def test_present_studio_full_24h_cycle_mask_and_theme_switch(qapp):
    from postterra_sketchmapper.ui.present import PresentOverlay

    host = QtWidgets.QWidget()
    host.resize(1100, 720)
    view = QtWidgets.QWidget(host)
    view.setGeometry(0, 0, 1100, 720)
    ov = PresentOverlay(host, view, sun_range=(0, 95))
    ov.set_title("Sarawak Heritage Showcase")
    ov.show()
    qapp.processEvents()

    for theme_name in ("dark", "light"):
        ov.retint(theme_name)
        for q, expected_preset in ((32, "Morning"), (52, "Noon"), (72, "Sunset"), (86, "Night")):
            ov.set_sun(q)
            assert ov.bar.active_preset() == expected_preset
            assert ov.bar.sun_label.text() == f"{q // 4:02d}:{q % 4 * 15:02d}"

    # Floating card is included in mask only while visible
    card = QtWidgets.QFrame()
    card.resize(260, 180)
    ov.register_floating_widget(card, anchor="top_right")
    card.show()
    qapp.processEvents()
    center_pt = QtCore.QPoint(view.width() // 2, view.height() // 2)
    assert not ov.mask().contains(center_pt)
    assert ov.mask().contains(card.geometry().center())

    card.hide()
    qapp.processEvents()
    assert not ov.mask().contains(card.geometry().center())
    host.close()
    host.deleteLater()


def test_esdeath_and_classic_pets_render_cleanly_in_light_and_dark(qapp):
    from PySide6 import QtGui
    from postterra_sketchmapper.ui import pet_art

    rect = QtCore.QRectF(0.0, 0.0, 128.0, 96.0)
    for kind in ("waifu", "wolf", "cat", "dog"):
        for dark in (False, True):
            for pose in ("sit", "walk", "run", "play", "sleep", "hop"):
                pm = QtGui.QPixmap(128, 96)
                pm.fill(QtCore.Qt.transparent)
                p = QtGui.QPainter(pm)
                pet_art.paint(p, kind, rect, pose, 0.0, 1, dark=dark)
                p.end()
                img = pm.toImage()
                has_px = any(
                    img.pixelColor(x, y).alpha() > 0
                    for x in range(0, 128, 4)
                    for y in range(0, 96, 4)
                )
                assert has_px, f"{kind}/{pose}/dark={dark} painted nothing"


def test_designs_panel_tile_text_wraps_all_registered_designs():
    from postterra_sketchmapper.ui.designs_panel import TILE_LINE, tile_text

    for d in ds.DESIGNS:
        wrapped = tile_text(d.name)
        lines = wrapped.split("\n")
        assert all(lines), f"Empty wrapped line for {d.key}: {wrapped!r}"
        if " " in d.name:
            assert max(len(line) for line in lines) <= TILE_LINE, f"{d.key}: {wrapped!r}"
