"""Tests for Copy (Ctrl+C), Paste (Ctrl+V), Duplicate (Ctrl+D) and DesignsPanel '&' mnemonic escaping."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets
from shapely.geometry import box

from postterra_sketchmapper import designs as ds
from postterra_sketchmapper import features
from postterra_sketchmapper.project import Project
from postterra_sketchmapper.ui.clipboard_tools import (
    ClipboardTools,
    add_clipboard_menu_actions,
    default_offset,
    duplicate_items,
    paste_snapshot,
    snapshot_selection,
)


def _dummy_rgba(w=16, h=16, color=(200, 80, 40, 255)) -> np.ndarray:
    img = np.zeros((h, w, 4), np.uint8)
    img[:, :] = color
    return img


def _make_harness(qapp):
    """Lightweight QMainWindow mixing in ClipboardTools for fast, isolated offscreen UI tests."""

    class _FakePasteBox:
        def __init__(self):
            self._mime = QtCore.QMimeData()

        def mime_source(self):
            return self._mime

    class _FakeLibraryPanel:
        def __init__(self):
            self.paste_box = _FakePasteBox()

    class _Harness(ClipboardTools, QtWidgets.QMainWindow):
        def __init__(self):
            super().__init__()
            self.project = Project()
            self.project.new_scene()
            self.is_presenting = False
            self.edit_context = None
            self.selected_bids: set[int] = set()
            self.selected_models: set[int] = set()
            self.model_change_calls: int = 0
            self.sticker_paste_calls: int = 0

            self.tabs = QtWidgets.QTabWidget(self)
            for label in ("Start", "Model", "Stickers", "Export"):
                self.tabs.addTab(QtWidgets.QWidget(), label)
            self.setCentralWidget(self.tabs)
            self.library_panel = _FakeLibraryPanel()

            self.paste_sticker_act = QtGui.QAction("Paste picture as sticker", self, shortcut=QtGui.QKeySequence.Paste)
            self.paste_sticker_act.triggered.connect(lambda: self.paste_sticker())
            self.addAction(self.paste_sticker_act)

            self.main_menu = QtWidgets.QMenu("Menu", self)
            edit = self.main_menu.addMenu("&Edit")
            self.undo_act = QtGui.QAction("Undo", self)
            self.redo_act = QtGui.QAction("Redo", self)
            self.delete_act = QtGui.QAction("Delete", self)
            edit.addAction(self.undo_act)
            edit.addAction(self.redo_act)
            edit.addSeparator()
            edit.addAction(self.delete_act)

            self._init_clipboard_tools()

        def _selection(self):
            return sorted(self.selected_bids), sorted(self.selected_models)

        def _set_selection(self, bids, mids):
            self.selected_bids = set(bids)
            self.selected_models = set(mids)

        def _after_model_change(self, select=None):
            self.model_change_calls += 1
            if select is not None:
                self.selected_bids = set(select)

        def paste_sticker(self) -> bool:
            self.sticker_paste_calls += 1
            return self.tabs.currentIndex() == 2

    h = _Harness()
    return h


# =========================================================================== 1. A-Frame & steel design models
@pytest.mark.parametrize("key,elev_z,turn", [
    ("aframe_cabin", 0.0, 0.0),
    ("aframe_truss", 2.4, 15.0),
    ("steel_cpurlin", 3.6, 30.0),
    ("steel_hollow", 1.8, 45.0),
])
def test_duplicate_and_copy_paste_placed_designs(key, elev_z, turn):
    prj = Project()
    prj.new_scene()
    g, m = ds.place_model(prj, key, position=(2.0, 3.0, elev_z), turn_deg=turn)
    orig_def = g.definition
    orig_mat = m.matrix.copy()
    orig_lo, orig_hi = m.bounds()
    undo_before = len(prj._undo)

    # Duplicate in one step
    nb, nm = duplicate_items(prj, [], [m.id])
    assert nb == []
    assert len(nm) == 1
    assert nm[0] != m.id
    assert len(prj._undo) == undo_before + 1

    dup = prj.model(nm[0])
    assert dup is not None
    assert dup.source == m.source
    assert dup.layer == m.layer
    # Exact Z elevation and rotation preserved
    assert np.allclose(dup.matrix[:3, :3], orig_mat[:3, :3], atol=1e-6)
    assert np.isclose(dup.matrix[2, 3], orig_mat[2, 3], atol=1e-6)
    # Offset clearly away from original (not stacked on top)
    shift_xy = np.hypot(dup.matrix[0, 3] - orig_mat[0, 3], dup.matrix[1, 3] - orig_mat[1, 3])
    assert shift_xy >= 0.5
    dup_lo, dup_hi = dup.bounds()
    assert np.isclose(dup_lo[2], orig_lo[2], atol=1e-6)
    assert np.isclose(dup_hi[2], orig_hi[2], atol=1e-6)

    # Component definition instancing preserved & geometry arrays shared for speed instancing
    instances = prj.instances(orig_def)
    assert len(instances) == 2
    assert {g.id for g in instances} == {prj.owner_of("model", m.id), prj.owner_of("model", dup.id)}
    assert all(p1 is p2 for p1, p2 in zip(m.parts, dup.parts))
    if features.enabled("speed"):
        objs = [o for o in prj.model_objects() if o.model_id in (m.id, dup.id)]
        assert objs and all(o.instance is not None for o in objs)

    # Single-step Undo removes the duplicate & its group cleanly
    assert prj.undo() is True
    assert len(prj.models) == 1
    assert len(prj.instances(orig_def)) == 1


def test_copy_paste_preserves_nested_groups_and_restores_purged_definition():
    prj = Project()
    prj.new_scene()
    _g1, m1 = ds.place_model(prj, "aframe_truss", position=(0.0, 0.0, 2.0))
    _g2, m2 = ds.place_model(prj, "steel_cpurlin", position=(0.0, 1.2, 4.5))
    outer = prj.make_group([], [m1.id, m2.id], name="Roof Bay")

    snap = snapshot_selection(prj, [], [m1.id, m2.id])
    assert len(snap["models"]) == 2
    assert len(snap["groups"]) == 3  # outer group + 2 component groups

    # Delete originals and purge definitions — snapshot must still restore everything!
    prj.remove_items([], [m1.id, m2.id])
    prj.purge_definitions()
    assert prj.models == []
    assert prj.groups == []
    assert prj.definitions == []

    nb, nm = paste_snapshot(prj, snap, offset=(5.0, 0.0, 0.0))
    assert nb == []
    assert len(nm) == 2
    assert len(prj.groups) == 3
    assert len(prj.definitions) == 2
    # Outer group contains the 2 nested component groups
    top_groups = [g for g in prj.groups if g.parent is None]
    assert len(top_groups) == 1
    assert top_groups[0].name == "Roof Bay"
    kids = prj.children(top_groups[0].id)
    assert len(kids) == 2
    assert all(k.is_component for k in kids)
    # Relative Z spacing (4.5 - 2.0 = 2.5 m) preserved
    pasted = {prj.model(i).source: prj.model(i) for i in nm}
    assert np.isclose(pasted["design:aframe_truss"].matrix[2, 3], 2.0, atol=1e-6)
    assert np.isclose(pasted["design:steel_cpurlin"].matrix[2, 3], 4.5, atol=1e-6)


# =========================================================================== 2. Buildings (flat, shaped, roof) & mixed
def test_copy_paste_and_duplicate_buildings_flat_shaped_and_pitched_roof():
    prj = Project()
    prj.new_scene()
    prj.add_layer("Cabins", (180, 90, 40))
    prj.set_current_layer("Cabins")

    # Flat building with custom texture & sticker
    b_flat = prj.add_building(box(0, 0, 4, 3), height=3.5)
    prj.rename_building(b_flat.id, "Workshop")
    prj.set_surface_texture("walls", _dummy_rgba(), 2.0, 2.0, name="Timber", building_ids=[b_flat.id])
    prj.add_sticker(_dummy_rgba(8, 8, (10, 20, 200, 255)), center=(2.0, 0.0, 1.5), normal=(0.0, -1.0, 0.0),
                    width=1.0, height=1.0, name="Logo")

    # Shaped building (solid != None via face push/pull)
    b_shaped = prj.add_building(box(6, 0, 10, 4), height=4.0)
    prj.rename_building(b_shaped.id, "Shaped")
    prj.push_pull_face(b_shaped.id, (8.0, 2.0, 4.0), (0.0, 0.0, 1.0), 1.5)
    assert prj.building(b_shaped.id).solid is not None

    # Building with pitched gable roof (roof != None)
    b_roof = prj.add_building(box(12, 0, 18, 5), height=3.0)
    prj.rename_building(b_roof.id, "Gable House")
    ds.apply_roof(prj, "roof_gable", b_roof.id, {"pitch": 30.0})
    b_roof_now = prj.building(b_roof.id)
    assert b_roof_now.roof is not None
    orig_top_z = b_roof_now.top_z

    undo_before = len(prj._undo)
    nb, nm = duplicate_items(prj, [b_flat.id, b_shaped.id, b_roof.id], [], offset=(0.0, 10.0, 0.0))
    assert nm == []
    assert len(nb) == 3
    assert set(nb).isdisjoint({b_flat.id, b_shaped.id, b_roof.id})
    assert len(prj._undo) == undo_before + 1  # single undo step for all 3 buildings

    nf, ns, nr = (prj.building(i) for i in nb)
    # Flat building keeps name, layer, texture, sticker, and shifts +10 Y
    assert nf.name == "Workshop"
    assert nf.layer == "Cabins"
    assert "walls" in prj.building_textures.get(nf.id, {})
    assert prj.building_textures[nf.id]["walls"].name == "Timber"
    assert np.isclose(nf.polygon.bounds[1], 10.0, atol=1e-6)
    copied_stickers = [st for st in prj.stickers if st.building_id == nf.id]
    assert len(copied_stickers) == 1
    assert np.allclose(copied_stickers[0].center, (2.0, 10.0, 1.5), atol=1e-5)

    # Shaped building keeps solid geometry shifted +10 Y
    assert ns.solid is not None
    assert np.isclose(ns.solid.vertices[:, 1].min(), 10.0, atol=1e-5)
    assert np.isclose(ns.height, prj.building(b_shaped.id).height, atol=1e-5)

    # Roofed building keeps RoofPiece intact, shifted +10 Y, with same top_z
    assert nr.roof is not None
    assert np.isclose(nr.top_z, orig_top_z, atol=1e-4)
    assert np.isclose(nr.roof.solid.vertices[:, 1].min(), b_roof_now.roof.solid.vertices[:, 1].min() + 10.0, atol=1e-4)

    # Single Undo removes all 3 duplicated buildings, textures & copied sticker
    assert prj.undo() is True
    assert len(prj.buildings) == 3
    assert len(prj.stickers) == 1


def test_mixed_selection_preserves_relative_spacing_with_target_pos():
    prj = Project()
    prj.new_scene()
    b = prj.add_building(box(0, 0, 4, 4), height=3.0)
    prj.rename_building(b.id, "Base")
    _g, m = ds.place_model(prj, "steel_cpurlin", position=(6.0, 2.0, 3.0))

    b_center_0 = np.array([b.polygon.centroid.x, b.polygon.centroid.y, b.base_z])
    m_pos_0 = m.matrix[:3, 3].copy()
    rel_0 = m_pos_0 - b_center_0

    snap = snapshot_selection(prj, [b.id], [m.id])
    # Paste centred at target_pos (20, 15, 2.0) — base shifts to z=2.0, relative delta stays identical!
    nb, nm = paste_snapshot(prj, snap, target_pos=(20.0, 15.0, 2.0))
    assert len(nb) == 1 and len(nm) == 1

    b2 = prj.building(nb[0])
    m2 = prj.model(nm[0])
    b_center_1 = np.array([b2.polygon.centroid.x, b2.polygon.centroid.y, b2.base_z])
    m_pos_1 = m2.matrix[:3, 3].copy()
    assert np.allclose(m_pos_1 - b_center_1, rel_0, atol=1e-5)
    # Selection centre in XY is at (20, 15) and lowest Z is at 2.0
    lo_new = np.minimum([b2.polygon.bounds[0], b2.polygon.bounds[1], b2.base_z], m2.bounds()[0])
    hi_new = np.maximum([b2.polygon.bounds[2], b2.polygon.bounds[3], b2.roof_z], m2.bounds()[1])
    assert np.allclose((lo_new[:2] + hi_new[:2]) / 2.0, (20.0, 15.0), atol=1e-4)
    assert np.isclose(lo_new[2], 2.0, atol=1e-4)
    assert np.isclose(m2.matrix[2, 3], 5.0, atol=1e-4)  # 3.0 + 2.0


# =========================================================================== 3. Repeated Paste & ClipboardTools UI
def test_repeated_paste_increments_offset_and_never_stacks(qapp):
    win = _make_harness(qapp)
    try:
        _g, m = ds.place_model(win.project, "aframe_cabin", position=(0.0, 0.0, 0.0))
        win._set_selection(set(), {m.id})

        assert win.copy_selection() is True
        assert "Copied 1 item" in win.statusBar().currentMessage()
        assert win.has_clipboard() is True

        positions = [m.matrix[:3, 3].copy()]
        for k in range(1, 4):
            assert win.paste_selection() is True
            assert len(win.selected_models) == 1
            pasted_id = next(iter(win.selected_models))
            positions.append(win.project.model(pasted_id).matrix[:3, 3].copy())

        # Consecutive pastes must step evenly along +X with zero overlap and identical Z
        steps = [positions[i + 1] - positions[i] for i in range(3)]
        expected = np.array(default_offset(win._scene_clipboard))
        for step in steps:
            assert np.allclose(step, expected, atol=1e-5)
            assert step[0] > 6.0  # larger than cabin width (6.39 m) so cabins never overlap
            assert np.isclose(step[2], 0.0, atol=1e-6)
    finally:
        win.close()
        win.deleteLater()


def test_duplicate_selection_consecutive_and_text_focus_protection(qapp):
    win = _make_harness(qapp)
    try:
        _g, m = ds.place_model(win.project, "aframe_truss", position=(0.0, 0.0, 2.5))
        win._set_selection(set(), {m.id})

        # Consecutive Ctrl+D steps along +Y cleanly
        assert win.duplicate_selection() is True
        id1 = next(iter(win.selected_models))
        assert win.duplicate_selection() is True
        id2 = next(iter(win.selected_models))
        assert len({m.id, id1, id2}) == 3
        y0, y1, y2 = (win.project.model(i).matrix[1, 3] for i in (m.id, id1, id2))
        assert y1 > y0 and y2 > y1
        assert np.isclose(y1 - y0, y2 - y1, atol=1e-5)

        # Focused text inputs must NOT be hijacked by Ctrl+C / Ctrl+V / Ctrl+D
        win.show()
        for cls in (QtWidgets.QLineEdit, QtWidgets.QTextEdit, QtWidgets.QPlainTextEdit, QtWidgets.QDoubleSpinBox):
            w = cls(win)
            w.show()
            w.setFocus()
            qapp.processEvents()
            assert win.copy_selection() is False
            assert win.paste_selection() is False
            assert win.duplicate_selection() is False
            w.hide()
            w.deleteLater()
    finally:
        win.close()
        win.deleteLater()


def test_paste_respects_sticker_image_on_stickers_tab_and_menu_actions(qapp):
    win = _make_harness(qapp)
    try:
        b = win.project.add_building(box(0, 0, 5, 5), height=4.0)
        win._set_selection({b.id}, set())
        assert win.copy_selection() is True

        # Switch to Stickers tab (index 2) with an IMAGE in the clipboard -> delegates to paste_sticker()
        win.tabs.setCurrentIndex(2)
        img = QtGui.QImage(12, 12, QtGui.QImage.Format_RGBA8888)
        img.fill(QtGui.QColor(255, 0, 0, 255))
        mime = QtCore.QMimeData()
        mime.setImageData(img)
        win.library_panel.paste_box._mime = mime

        assert win.paste_selection() is True
        assert win.sticker_paste_calls == 1
        assert len(win.project.buildings) == 1  # did NOT paste building when image was copied

        # Clear clipboard image -> Ctrl+V pastes the copied building even on Stickers tab
        win.library_panel.paste_box._mime = QtCore.QMimeData()
        assert win.paste_selection() is True
        assert len(win.project.buildings) == 2

        # Menu actions helper populates both Edit menu and a right-click context menu without duplicating shortcuts
        assert win.paste_sticker_act.shortcut().isEmpty()
        edit_menu = next(a.menu() for a in win.main_menu.actions() if a.menu() and a.menu().title() == "&Edit")
        edit_texts = [a.text() for a in edit_menu.actions() if not a.isSeparator()]
        assert "Copy" in edit_texts and "Paste" in edit_texts and "Duplicate" in edit_texts

        ctx = QtWidgets.QMenu(win)
        acts = add_clipboard_menu_actions(ctx, win)
        assert acts == (win.copy_act, win.paste_act, win.duplicate_act)
        assert [a.text() for a in ctx.actions()] == ["Copy", "Paste", "Duplicate"]
    finally:
        win.close()
        win.deleteLater()


# =========================================================================== 4. DesignsPanel '&' mnemonic fix
def test_designs_panel_escapes_ampersand_categories_and_selects_cleanly(qapp):
    from postterra_sketchmapper.ui.designs_panel import DesignsPanel

    panel = DesignsPanel()
    try:
        # Both categories containing '&' must escape '&' as '&&' on the Qt button text so no mnemonic underscore appears
        for cat in ("Mosque & Malay", "A-Frame & Framing"):
            assert cat in panel.kind_buttons
            btn = panel.kind_buttons[cat]
            assert btn.text() == cat.replace("&", "&&")
            assert "&&" in btn.text()
            assert cat in btn.toolTip()

        # Clicking each button selects the exact real category key (unescaped)
        panel.kind_buttons["Mosque & Malay"].click()
        assert panel.kind == "Mosque & Malay"
        assert len(panel.shown()) > 0

        panel.kind_buttons["A-Frame & Framing"].click()
        assert panel.kind == "A-Frame & Framing"
        shown = set(panel.shown())
        assert {"aframe_cabin", "aframe_truss", "steel_cpurlin", "steel_hollow"} <= shown

        # Any design tile whose name contains '&' also escapes it in its button text while preserving tile.name
        for d in ds.DESIGNS:
            if "&" in d.name:
                tile = panel.tiles[d.key]
                assert tile.name == d.name
                assert "&&" in tile.text()
    finally:
        panel.deleteLater()


def test_empty_selection_and_cross_project_layer_and_cursor_paste(qapp):
    # Empty selection produces no checkpoint and returns ([], [])
    p1 = Project()
    p1.new_scene()
    snap_empty = snapshot_selection(p1, [], [])
    assert paste_snapshot(p1, snap_empty) == ([], [])
    assert duplicate_items(p1, [], []) == ([], [])
    assert not p1.can_undo

    # Cross-project copy/paste restores layer (with color) and component definition into a brand-new Project
    p1.add_layer("Steel Framing", (40, 120, 200))
    p1.set_current_layer("Steel Framing")
    _g, m = ds.place_model(p1, "steel_hollow", position=(1.0, 2.0, 3.0))
    snap = snapshot_selection(p1, [], [m.id])

    p2 = Project()
    p2.new_scene()
    nb, nm = paste_snapshot(p2, snap, offset=(0.0, 0.0, 0.0))
    assert nb == [] and len(nm) == 1
    assert p2.layer("Steel Framing") is not None
    assert tuple(p2.layer("Steel Framing").color) == (40, 120, 200)
    assert len(p2.definitions) == 1
    assert np.allclose(p2.model(nm[0]).matrix[:3, 3], (1.0, 2.0, 3.0), atol=1e-6)

    # paste_selection(at_cursor=True) places centred at cursor XY while preserving Z elevation
    win = _make_harness(qapp)
    try:
        _g, m0 = ds.place_model(win.project, "steel_cpurlin", position=(0.0, 0.0, 4.2))
        win._set_selection(set(), {m0.id})
        assert win.copy_selection() is True
        win._cursor_paste_point = lambda: (12.0, -5.0)
        assert win.paste_selection(at_cursor=True) is True
        new_id = next(iter(win.selected_models))
        m_new = win.project.model(new_id)
        lo, hi = m_new.bounds()
        assert np.allclose([(lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0], (12.0, -5.0), atol=1e-4)
        assert np.isclose(m_new.matrix[2, 3], 4.2, atol=1e-6)
    finally:
        win.close()
        win.deleteLater()
