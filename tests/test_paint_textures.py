"""The Paint Bucket's Textures box in the Scene panel, and a map hidden in the Scene never paints a roof (a user's
picture of 18 December: two copies of one GeoTIFF, the hidden one under the round building gave its roof trees)."""
from __future__ import annotations

import numpy as np
import pytest
from shapely.geometry import Point

from test_map_texture_copy import _add_geotiff_ground_model

from postterra_sketchmapper import map_piece as mp
from postterra_sketchmapper import map_texture_copy as mtc

N = 200


def _gradient():
    """Red grows to the East, green to the North: a colour says where on the [-20, 20] map it came from."""
    xs = (np.arange(N) + 0.5) / N
    img = np.zeros((N, N, 3), np.uint8)
    img[..., 0] = (xs[None, :] * 255).astype(np.uint8)
    img[..., 1] = ((1 - xs)[:, None] * 255).astype(np.uint8)
    return img


def _where(rgb):
    return np.array([rgb[0] / 255 * 40 - 20, rgb[1] / 255 * 40 - 20])


@pytest.fixture
def win(qapp):
    from postterra_sketchmapper.gui import MainWindow

    w = MainWindow()
    w.synchronous = True
    qapp.processEvents()
    yield w
    w._may_close = lambda *a: True
    w.close()


def _photo_hit(gm, x, y):
    return {"bid": None, "mid": gm.id, "pos": np.array([x, y, 0.005]), "normal": np.array([0.0, 0.0, 1.0]),
            "part": 0, "roof": False}


def test_a_map_hidden_in_the_scene_never_paints_a_roof(win, tmp_path):
    prj = win.project
    hidden = _add_geotiff_ground_model(prj, tmp_path, name="KU1099.tif", img=_gradient(), lock_group=True)
    M = np.eye(4)
    M[0, 3] = 12.0  # the copy shown was moved 12 m east to line up
    shown = _add_geotiff_ground_model(prj, tmp_path, name="KU1099 2.tif", img=_gradient()[::2, ::2].copy(),
                                      matrix=M, lock_group=True)
    win.set_model_hidden(hidden.id, True)
    assert [m.id for m in mtc.find_ground_map_models(prj)] == [shown.id]
    assert mp._sample_at(prj, 10, 6).model_id == shown.id
    b = prj.add_building(Point(10, 6).buffer(4, 16), height=7.4, base_z=0.0)
    prj.build_3d()
    mtc.apply_sample_to_building(prj, b.id, mtc.sample_from_ground_model(mtc.find_ground_map_models(prj)[0]), "roof")
    got = _where(np.asarray(prj.building_textures[b.id]["roof"].image)[..., :3].reshape(-1, 3).mean(axis=0))
    assert got == pytest.approx((-2.0, 6.0), abs=0.6)  # the shown copy's picture at the roof, 12 m west on it
    win.set_model_hidden(hidden.id, False)
    assert {m.id for m in mtc.find_ground_map_models(prj)} == {hidden.id, shown.id}
    assert len(mtc.find_ground_map_models(prj, include_hidden=True)) == 2


def test_the_textures_box_shows_with_the_paint_bucket_and_keeps_each_copy(win, tmp_path):
    prj = win.project
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_gradient(), lock_group=True)
    b = prj.add_building(Point(10, 6).buffer(4, 16), height=7.4, base_z=0.0)
    prj.build_3d()
    win._after_model_change()
    box, lst = win._ptx_box, win._ptx_list
    assert box is not None and not box.isVisibleTo(win)
    win.set_mode("paint")
    assert box.isVisibleTo(win) and lst.count() == 0
    assert win._ptx_none.isVisibleTo(win) and 'No texture' in win._ptx_none.text()  # beside the pictures
    assert win.scene_tree.parentWidget() is box.parentWidget()  # under the Scene list, in the Scene panel

    assert win.sample_material(_photo_hit(gm, 10, 6))  # Copy from Map: the piece under the click
    assert lst.count() == 1 and win.map_piece_active()
    first = win._ptx_entries[0][1]
    assert win.sample_material(_photo_hit(gm, -10, -10))
    assert lst.count() == 2 and win._ptx_entries[0][1] is not first and lst.currentRow() == 0

    lst.itemClicked.emit(lst.item(1))  # the first copy again: the Paint Bucket holds it, ready to paint
    assert win._map_piece is first and win.map_piece_active()
    assert not getattr(win, "_sample_pick_mode", False)
    assert win._ptx_entries[0][1] is first and lst.count() == 2  # it comes first, no second copy of it

    c = b.polygon.centroid
    fk = prj.face_key_at(b.id, np.array([c.x, c.y, 7.4]), np.array([0.0, 0.0, 1.0]), roof_part=True)
    mp.paste_on_face(prj, b.id, fk, win._map_piece)
    tex = prj.building_face_textures[b.id][fk]
    assert _where(np.asarray(tex.image)[..., :3].reshape(-1, 3).mean(axis=0)) == pytest.approx((10, 6), abs=1.5)

    win._ptx_remove(1)
    assert lst.count() == 1
    win.set_mode("select")
    assert not box.isVisibleTo(win)


def test_a_whole_map_photo_kept_paints_as_a_map_again(win, tmp_path):
    prj = win.project
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_gradient(), lock_group=True)
    win.set_mode("paint")
    win._activate_copied_sample(mtc.sample_from_ground_model(gm), sync_bucket=True)
    win._sync_copied_texture_ui()
    assert win._ptx_list.count() == 1
    win._activate_copied_sample(mtc.MapTextureSample(kind="material", label="Brick", image=_gradient(),
                                                     tile=(2.0, 2.0)), sync_bucket=False)
    win._sync_copied_texture_ui()
    assert win._ptx_list.count() == 2
    assert win._ptx_use(1)
    assert win.is_projected_map_paint_active() and win._copied_texture.is_projected


def _roof_key(prj, b):
    c = b.polygon.centroid
    return prj.face_key_at(b.id, np.array([c.x, c.y, b.roof_z]), np.array([0.0, 0.0, 1.0]), roof_part=True)


def test_a_click_on_the_map_then_on_a_roof_gives_the_roof_its_own_place(win, tmp_path):
    """The owner's picture of 18 December: a block drawn on the photo shows the roofs under it, and keeps them when
    it moves; a turned block too; a wall takes the photo of its building's place."""
    prj = win.project
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_gradient(), lock_group=True)
    b = prj.add_building(Point(10, 6).buffer(4, 16), height=7.4, base_z=0.0)
    prj.build_3d()
    win._after_model_change()
    win.set_mode("paint")
    assert win.sample_material(_photo_hit(gm, -15, 12))  # anywhere on the map: the map itself is copied
    assert win._map_piece.place is not None
    fk = _roof_key(prj, b)
    c = b.polygon.centroid
    assert win.paste_map_piece({"bid": b.id, "mid": None, "pos": np.array([c.x, c.y, 7.4]),
                                "normal": np.array([0.0, 0.0, 1.0]), "roof": True, "face_key": fk})
    img = np.asarray(prj.building_face_textures[b.id][fk].image)[..., :3].astype(float)
    h, w = img.shape[:2]
    assert _where(img[h // 2, w // 2]) == pytest.approx((10, 6), abs=0.5)  # the middle: the place under it
    assert _where(img[0, -1]) == pytest.approx((14, 10), abs=0.5)  # the north-east corner of its box
    assert _where(img[-1, 0]) == pytest.approx((6, 2), abs=0.5)

    prj.rotate_items([b.id], [], 30.0, origin=(10.0, 6.0))  # turned: the picture goes with it
    prj.move_items([b.id], [], -20.0, -14.0)
    win._after_model_change()
    assert np.array_equal(np.asarray(prj.building_face_textures[b.id][fk].image)[..., :3], img.astype(np.uint8))

    b2 = prj.add_building(Point(-8, 8).buffer(3, 4), height=5.0, base_z=0.0)  # a turned square (a diamond)
    prj.build_3d()
    prj.rotate_items([b2.id], [], 0.0, origin=(-8.0, 8.0))
    fk2 = _roof_key(prj, b2)
    from postterra_sketchmapper import map_piece as mp_

    tex2 = mp_.paste_on_face(prj, b2.id, fk2, win._map_piece)
    img2 = np.asarray(tex2.image)[..., :3].astype(float)
    assert _where(img2[img2.shape[0] // 2, img2.shape[1] // 2]) == pytest.approx((-8, 8), abs=0.5)
    # the moved, turned round block takes its new place when pasted again
    prj.build_3d()
    fk = _roof_key(prj, prj.building(b.id))
    tex = mp_.paste_on_face(prj, b.id, fk, win._map_piece)
    img = np.asarray(tex.image)[..., :3].astype(float)
    assert _where(img[img.shape[0] // 2, img.shape[1] // 2]) == pytest.approx((-10, -8), abs=0.6)

    # a wall (the owner, 18 December: "paste the texture on the side faces") takes its building's place too
    walls = [k for k, kind in prj.building_face_keys(b2.id) if kind == "walls"]
    wtex = mp_.paste_on_face(prj, b2.id, walls[0], win._map_piece)
    assert mp_.is_pinned(wtex)
    wimg = np.asarray(wtex.image)[..., :3].astype(float)
    assert _where(wimg[wimg.shape[0] // 2, wimg.shape[1] // 2]) == pytest.approx((-8, 8), abs=0.5)


def test_no_texture_takes_the_paint_off_and_the_building_is_plain_again(win, tmp_path):
    """The owner, 18 December: the Textures box has No texture, to put a painted building back to no texture."""
    prj = win.project
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_gradient(), lock_group=True)
    b = prj.add_building(Point(10, 6).buffer(4, 4), height=7.4, base_z=0.0)
    prj.build_3d()
    win._after_model_change()
    win.set_mode("paint")
    assert win.sample_material(_photo_hit(gm, 10, 6))
    fk = _roof_key(prj, b)
    walls = [k for k, kind in prj.building_face_keys(b.id) if kind == "walls"]
    for k in [fk, *walls]:
        mp.paste_on_face(prj, b.id, k, win._map_piece)
    assert len(prj.building_face_textures[b.id]) == 1 + len(walls)

    lst = win._ptx_list
    win._ptx_none.click()  # No texture (Default), beside the pictures
    assert win._ig_default and win._ptx_none.isChecked() and not lst.selectedItems()
    assert "No texture" in win.statusBar().currentMessage()
    c = b.polygon.centroid
    roof_hit = {"bid": b.id, "mid": None, "pos": np.array([c.x, c.y, 7.4]), "normal": np.array([0.0, 0.0, 1.0]),
                "roof": True, "face_key": fk}
    win._model_hit = lambda x, y: roof_hit
    win._ground_map_hit_at = lambda x, y: None
    win._sticker_at = lambda x, y: None
    steps = len(prj._undo)
    assert win._paint_click(5, 5)
    assert fk not in prj.building_face_textures.get(b.id, {})  # the roof is plain again
    assert len(prj.building_face_textures[b.id]) == len(walls)  # the walls keep theirs
    assert len(prj._undo) == steps + 1

    iren = win.plotter.iren.interactor  # Ctrl+Shift: every face of the building like the clicked wall
    wall_hit = dict(roof_hit, face_key=walls[0], roof=False, normal=np.array([1.0, 0.0, 0.0]))
    win._model_hit = lambda x, y: wall_hit
    iren.GetControlKey, iren.GetShiftKey = (lambda: True), (lambda: True)
    try:
        assert win._paint_click(5, 5)
    finally:
        del iren.GetControlKey, iren.GetShiftKey
    assert not prj.building_face_textures.get(b.id)  # the plain building again
    assert win.project.face_texture_at(b.id, face_key=walls[0]) is None

    win.undo()
    assert len(prj.building_face_textures[b.id]) == len(walls)
    lst.itemClicked.emit(lst.item(0))  # a texture again: it paints, it does not take paint off
    assert not win._ig_default and win.map_piece_active() and not win._ptx_none.isChecked()


def _textured_box_model(prj, x, y):
    """A 3D model of two parts, both wearing a picture."""
    import pyvista as pv

    from postterra_sketchmapper.loaders import MeshPart
    from postterra_sketchmapper.project import ModelObject

    parts = []
    for z in (0.0, 3.0):
        c = pv.Box((x - 2, x + 2, y - 2, y + 2, z, z + 3)).triangulate()
        V = np.asarray(c.points, float)
        F = np.asarray(c.faces).reshape(-1, 4)[:, 1:]
        parts.append(MeshPart(V, F, uv=V[:, :2] / 4.0, image=_gradient(), color=(120, 80, 60)))
    m = ModelObject(id=prj._next_model_id(), name="Kiosk", parts=parts, matrix=np.eye(4))
    prj.models.append(m)
    return m


def test_no_texture_brings_back_a_3d_models_own_texture(win, tmp_path):
    """The owner, 18 December: No texture on a 3D model brings back its own texture (the one from its file): the part
    clicked (Ctrl: the whole model); a model in a group with the group; Save and Open keep what to bring back."""
    from postterra_sketchmapper import design_materials as dm
    from postterra_sketchmapper.project import Project

    prj = win.project
    m = _textured_box_model(prj, 0.0, 0.0)
    own = [p.image for p in m.parts]
    own_uv = [np.asarray(p.uv).copy() for p in m.parts]
    win._after_model_change()
    brick = np.full((8, 8, 3), (160, 60, 40), np.uint8)
    brick[::4] = 200
    dm.paint_part(prj, m.id, 0, brick, (2.0, 2.0))
    dm.paint_part(prj, m.id, 1, brick, (2.0, 2.0))
    assert all(p.image is not own[i] for i, p in enumerate(prj.model(m.id).parts))

    win.set_mode("paint")
    win.use_no_texture()
    hit = {"bid": None, "mid": m.id, "pos": np.array([0.0, -2.0, 1.0]), "normal": np.array([0.0, -1.0, 0.0]),
           "part": 0, "roof": False}
    win._model_hit = lambda x, y: hit
    win._ground_map_hit_at = lambda x, y: None
    win._sticker_at = lambda x, y: None
    iren = win.plotter.iren.interactor
    keys = {"ctrl": False}
    iren.GetControlKey, iren.GetShiftKey = (lambda: keys["ctrl"]), (lambda: False)
    try:
        steps = len(prj._undo)
        assert win._paint_click(5, 5)
        parts = prj.model(m.id).parts
        assert parts[0].image is own[0] and np.allclose(parts[0].uv, own_uv[0])  # its own texture, as from the file
        assert parts[1].image is brick or parts[1].image is not own[1]  # only the part clicked
        assert len(prj._undo) == steps + 1
        assert "own texture back" in win.statusBar().currentMessage()
        assert win._paint_click(5, 5)  # again: nothing more to bring back
        assert len(prj._undo) == steps + 1

        keys["ctrl"] = True  # Ctrl: the whole model
        assert win._paint_click(5, 5)
        assert [p.image for p in prj.model(m.id).parts] == own
        win.undo()
        win.undo()
        assert all(p.image is not own[i] for i, p in enumerate(prj.model(m.id).parts))  # painted again
        keys["ctrl"] = False

        # Save and Open keep the model's own texture to bring back
        path = tmp_path / "kiosk.ptsm"
        prj.save(path)
        back = Project.open(path)
        bm = back.model(m.id)
        assert all(p.orig is not None for p in bm.parts)
        got = [dm.unpainted(p) for p in bm.parts]
        assert all(np.array_equal(np.asarray(g.image)[..., :3], np.asarray(o)[..., :3]) for g, o in zip(got, own))

        # in a group with a painted building: the group as a whole has its own textures back
        b = prj.add_building(Point(10, 0).buffer(3, 4), height=4.0, base_z=0.0)
        prj.build_3d()
        prj.set_surface_texture("walls", _gradient(), 2.0, 2.0, "Grad", building_ids=[b.id])
        prj.make_group([b.id], [m.id], name="Stall")
        win._after_model_change()
        assert win._paint_click(5, 5)
        assert [p.image for p in prj.model(m.id).parts] == own
        assert not prj.building_textures.get(b.id)
    finally:
        del iren.GetControlKey, iren.GetShiftKey


def test_a_part_reshaped_after_painting_goes_plain():
    from postterra_sketchmapper import design_materials as dm

    from postterra_sketchmapper.project import Project

    prj = Project()
    m = _textured_box_model(prj, 0.0, 0.0)
    p = dm.painted(m.parts[0], np.full((4, 4, 3), 90, np.uint8), (1.0, 1.0), remember=True)
    from dataclasses import replace

    moved = replace(p, vertices=np.asarray(p.vertices) + 1.0)  # its shape changed since
    back = dm.unpainted(moved, (250, 250, 250))
    assert back.image is None and tuple(back.color) == (120, 80, 60)  # its own colour, plain
    assert dm.unpainted(m.parts[1]) is m.parts[1]  # never painted: as it is


def test_no_texture_leaves_the_map_alone(win, tmp_path):
    prj = win.project
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_gradient(), lock_group=True)
    win._after_model_change()
    win.set_mode("paint")
    win.use_no_texture()
    win._model_hit = lambda x, y: _photo_hit(gm, 0, 0)
    win._sticker_at = lambda x, y: None
    assert win._paint_click(5, 5)
    assert prj.model(gm.id).parts[0].image is not None
    assert "leaves a map" in (getattr(win, "_last_hint", "") or "")


def test_the_textures_box_has_plain_colours_to_paint_with(win):
    """The owner's sketch of 18 December: colours in the empty space under the pictures."""
    from postterra_sketchmapper.ui.paint_textures import COLOURS

    b = win.project.add_building(Point(0, 0).buffer(4, 16), height=6.0, base_z=0.0)
    win.project.build_3d()
    win._after_model_change()
    win.set_mode("paint")
    assert win._ptx_colours.isVisibleTo(win) and len(win._ptx_swatches) == len(COLOURS) == 20
    rgb, btn = win._ptx_swatches[5]  # Brick red
    btn.click()
    assert btn.isChecked() and win._ptx_colour_now() == rgb
    assert win.click_mode == "paint" and win._custom_texture[0] == "Colour #%02x%02x%02x" % rgb
    assert sum(b.isChecked() for _c, b in win._ptx_swatches) == 1
    win.use_no_texture()  # another paint: no colour pressed
    assert not any(b.isChecked() for _c, b in win._ptx_swatches) and win._ptx_none.isChecked()
    win._ptx_swatches[0][1].click()
    assert not win._ptx_none.isChecked() and win._ptx_swatches[0][1].isChecked()


def test_a_colour_from_the_textures_box_paints_the_wall_clicked(qapp):
    from shapely.geometry import box as rect
    from test_single_face_paint import _make_window, _paint_face

    win = _make_window(qapp)
    b = win.project.add_building(rect(0, 0, 10, 8), 4.0, base_z=0.0)
    win._after_model_change()
    win.set_mode("paint")
    rgb, btn = win._ptx_swatches[14]  # Blue
    btn.click()
    assert _paint_face(win, b.id, (5.0, 0.0, 2.0), (0.0, -1.0, 0.0))
    t = win.project.face_texture_at(b.id, (5.0, 0.0, 2.0), (0.0, -1.0, 0.0))
    assert t is not None and t.name == "Colour #%02x%02x%02x" % rgb
    assert tuple(np.asarray(t.image)[0, 0, :3]) == rgb
