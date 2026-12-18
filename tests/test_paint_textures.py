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
