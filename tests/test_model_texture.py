"""Tests for easy Copy & Paste Texture for 3D models (model_texture.py + ui/model_texture_tools.py)."""
from __future__ import annotations

import numpy as np
import pytest
from PySide6 import QtCore, QtGui, QtWidgets

from shapely.geometry import Polygon

from postterra_sketchmapper import design_materials as dm
from postterra_sketchmapper import model_texture as mt
from postterra_sketchmapper.project import MeshPart, ModelObject, Project


def _add_model(prj: Project, name: str, parts: list[MeshPart], layer: str = "0") -> ModelObject:
    m = ModelObject(id=prj._next_model_id(), name=name, parts=list(parts), matrix=np.eye(4), layer=layer)
    prj.models.append(m)
    return m


def _unit_box_part(dx: float = 0.0, color=(180, 150, 120), image=None) -> MeshPart:
    verts = np.array([
        [0 + dx, 0, 0], [1 + dx, 0, 0], [1 + dx, 1, 0], [0 + dx, 1, 0],
        [0 + dx, 0, 1], [1 + dx, 0, 1], [1 + dx, 1, 1], [0 + dx, 1, 1],
    ], dtype=float)
    faces = np.array([
        [0, 1, 2], [0, 2, 3],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ], dtype=np.int64)
    part = MeshPart(vertices=verts, faces=faces, color=color)
    if image is not None:
        return dm.painted(part, image=image, tile=(1.0, 1.0))
    return part


def _pattern_img(seed: int, size: int = 32) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(30, 230, size=(size, size, 3), dtype=np.uint8)


def test_copy_and_paste_textured_model_to_another_model():
    prj = Project()
    tex_img = _pattern_img(1)
    src = _add_model(prj, "Brick Tower", [_unit_box_part(0.0, image=tex_img)])
    dst = _add_model(prj, "Plain Box", [_unit_box_part(3.0, color=(200, 200, 200))])

    copied = mt.extract_model_texture(src)
    assert copied.image is not None
    assert copied.image.shape == tex_img.shape
    assert mt.image_fingerprint(copied.image) == mt.image_fingerprint(tex_img)

    changed = mt.apply_texture_to_models(prj, [dst.id], copied)
    assert changed == 1
    assert dst.parts[0].image is not None
    assert dst.parts[0].uv is not None
    assert mt.image_fingerprint(dst.parts[0].image) == mt.image_fingerprint(tex_img)
    assert dst.color is None

    # Undo cleanly restores Plain Box
    prj.undo()
    dst_after = prj.model(dst.id)
    assert dst_after.parts[0].image is None


def test_per_part_transfer_between_matching_multipart_models_and_fallback_for_different_count():
    prj = Project()
    img_wall = _pattern_img(10)
    img_roof = _pattern_img(20)
    src = _add_model(prj, "House A", [
        _unit_box_part(0.0, image=img_wall),
        _unit_box_part(1.2, image=img_roof),
    ])
    dst_same = _add_model(prj, "House B", [
        _unit_box_part(5.0, color=(150, 150, 150)),
        _unit_box_part(6.2, color=(160, 160, 160)),
    ])
    dst_other = _add_model(prj, "Single Cube", [_unit_box_part(10.0, color=(120, 120, 120))])

    copied = mt.extract_model_texture(src)
    assert copied.per_part is not None and len(copied.per_part) == 2
    assert copied.has_distinct_parts()

    n = mt.apply_texture_to_models(prj, [dst_same.id, dst_other.id], copied)
    assert n == 2
    # Matching 2-part model receives part 0 -> img_wall and part 1 -> img_roof!
    assert mt.image_fingerprint(dst_same.parts[0].image) == mt.image_fingerprint(img_wall)
    assert mt.image_fingerprint(dst_same.parts[1].image) == mt.image_fingerprint(img_roof)
    # Different 1-part model receives the primary texture cleanly
    assert dst_other.parts[0].image is not None
    assert dst_other.parts[0].uv is not None


def test_single_part_paste_only_modifies_target_part():
    prj = Project()
    img_new = _pattern_img(33)
    m = _add_model(prj, "TwoPart", [
        _unit_box_part(0.0, color=(200, 100, 100)),
        _unit_box_part(1.5, color=(100, 100, 200)),
    ])
    tex = mt.texture_from_image(img_new, name="Slate", tile=(0.8, 0.8))

    n = mt.apply_texture_to_models(prj, [m.id], tex, part_index=1)
    assert n == 1
    assert m.parts[0].image is None
    assert m.parts[0].color == (200, 100, 100)
    assert m.parts[1].image is not None
    assert mt.image_fingerprint(m.parts[1].image) == mt.image_fingerprint(img_new)


def test_copy_from_building_and_paste_to_model_respects_locked_layers():
    prj = Project()
    b = prj.add_building(Polygon([(0, 0), (4, 0), (4, 4), (0, 4)]), height=3.0)
    bid = b.id
    brick = _pattern_img(42)
    prj.set_surface_texture("walls", brick, 1.5, 1.2, "Red Brick", building_ids=[bid])

    m_open = _add_model(prj, "Open Model", [_unit_box_part(6.0)])
    prj.add_layer("LockedStuff")
    prj.set_layer_locked("LockedStuff", True)
    m_locked = _add_model(prj, "Locked Model", [_unit_box_part(9.0)], layer="LockedStuff")

    copied = mt.extract_building_texture(prj, bid, "walls")
    assert copied is not None
    assert copied.name == "Red Brick"
    assert copied.tile == (1.5, 1.2)

    n = mt.apply_texture_to_models(prj, [m_open.id, m_locked.id], copied)
    assert n == 1
    assert m_open.parts[0].image is not None
    assert mt.image_fingerprint(m_open.parts[0].image) == mt.image_fingerprint(brick)
    assert m_locked.parts[0].image is None


def test_mainwindow_copy_paste_and_external_clipboard_image():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    try:
        # 1. Add two models: m1 has texture A, m2 is plain
        img_a = _pattern_img(77)
        m1 = _add_model(win.project, "Tower A", [_unit_box_part(0.0, image=img_a)])
        m2 = _add_model(win.project, "Tower B", [_unit_box_part(4.0, color=(190, 190, 190))])

        # Check buttons & shortcuts exist
        assert hasattr(win, "copy_texture_act")
        assert hasattr(win, "paste_texture_act")
        assert hasattr(win, "mdl_copy_tex_btn")
        assert hasattr(win, "mdl_paste_tex_btn")
        assert hasattr(win, "mat_apply_mdl_btn")

        # 2. Select m1, Copy texture -> select m2, Paste texture
        win._select_model(m1.id)
        assert win.copy_model_texture() is True
        assert win._texture_clipboard is not None
        assert "Copied:" in win.mdl_tex_label.text()

        win._select_model(m2.id)
        assert win.paste_model_texture() is True
        assert m2.parts[0].image is not None
        assert mt.image_fingerprint(m2.parts[0].image) == mt.image_fingerprint(img_a)

        # 3. Now simulate user copying a brand-new external image (e.g. browser Copy image / Win+Shift+S)
        img_ext = _pattern_img(99, size=24)
        qimg = QtGui.QImage(
            np.ascontiguousarray(img_ext).data, 24, 24, 24 * 3, QtGui.QImage.Format_RGB888
        ).copy()
        mime = QtCore.QMimeData()
        mime.setImageData(qimg)
        win._clipboard_mime = lambda: mime

        assert win.paste_model_texture([m2.id]) is True
        assert mt.image_fingerprint(m2.parts[0].image) == mt.image_fingerprint(img_ext)

        # 4. Paste into Materials panel + Apply to selected model
        assert win.paste_clipboard_into_materials() is True
        win._select_model(m1.id)
        assert win.apply_current_material_to_selected_models() is True
        assert mt.image_fingerprint(m1.parts[0].image) == mt.image_fingerprint(img_ext)

        # 5. Context menu helper exposes Copy texture & Paste texture
        menu = QtWidgets.QMenu(win)
        from postterra_sketchmapper.ui.model_texture_tools import add_model_texture_context_actions
        add_model_texture_context_actions(menu, win, hit={"mid": m1.id, "part": 0})
        labels = [a.text() for a in menu.actions()]
        assert any("Copy texture" in t for t in labels)
        assert any("Paste texture" in t for t in labels)
    finally:
        win._may_close = lambda: True
        win.close()
        app.processEvents()
