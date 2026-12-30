"""Your own pictures as textures: added from the Textures box of the Paint tool or with Materials › Image…, kept for
the next time, painted on walls, roofs and 3D models, and never taken away again by the map a roof showed before."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtWidgets
from shapely.geometry import box

from test_paint_textures import _gradient, _photo_hit, win  # noqa: F401
from test_map_texture_copy import _add_geotiff_ground_model

from postterra_sketchmapper import map_texture_copy as mtc
from postterra_sketchmapper.project import MeshPart, ModelObject
from postterra_sketchmapper.ui.tray import USER_MATERIAL_ROLE
from postterra_sketchmapper.user_materials import UserMaterialLibrary


def _file(path, seed=1, size=(40, 20), mode="RGB"):
    """A picture file (*size*: width, height) with its own pattern, and its pixels."""
    w, h = size
    a = np.random.default_rng(seed).integers(0, 255, (h, w, len(mode)), np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a, mode).save(path)
    return a


def _pick(win, *paths):  # noqa: F811
    """The Own picture… button, with *paths* chosen in the file window (none: Cancel)."""
    with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=([str(p) for p in paths], "")):
        win._ptx_own_button.click()


def _tips(win):  # noqa: F811
    return [win._ptx_list.item(i).toolTip().split(" · ")[0] for i in range(win._ptx_list.count())]


def _click(win, hit, ctrl=0, shift=0):  # noqa: F811
    iren = win.plotter.iren.interactor
    with (mock.patch.object(win, "_model_hit", return_value=hit), mock.patch.object(iren, "GetAltKey", return_value=0),
          mock.patch.object(iren, "GetControlKey", return_value=ctrl),
          mock.patch.object(iren, "GetShiftKey", return_value=shift)):
        return win._paint_click(100, 100)


def _house(win, *at):  # noqa: F811
    prj = win.project
    b = prj.add_building(box(*(at or (0, 0, 10, 8))), 4.0, base_z=0.0)
    prj.build_3d()
    win._after_model_change()
    return b


def _wall_hit(b):
    x0, y0, x1, _y1 = b.polygon.bounds
    return {"bid": b.id, "mid": None, "pos": np.array([(x0 + x1) / 2, y0, 2.0]), "normal": np.array([0.0, -1.0, 0.0]),
            "roof": False}


def _roof_hit(b):
    c = b.polygon.centroid
    return {"bid": b.id, "mid": None, "pos": np.array([c.x, c.y, b.roof_z]), "normal": np.array([0.0, 0.0, 1.0]),
            "roof": True}


def _on(win, hit):  # noqa: F811
    """The texture the face under *hit* shows."""
    prj = win.project
    t = prj.face_texture_at(hit["bid"], hit["pos"], hit["normal"], roof_part=hit["roof"])
    return t if t is not None else prj.building_textures.get(hit["bid"], {}).get("roof" if hit["roof"] else "walls")


# ---------------------------------------------------------------------------------------------- the kept pictures
def test_picture_files_are_kept_in_their_own_shape(tmp_path):
    lib = UserMaterialLibrary(tmp_path / "lib")
    wide, high = tmp_path / "in" / "Wide wall.png", tmp_path / "in" / "tall.jpg"
    _file(wide, 1, (60, 20))
    _file(high, 2, (20, 40))
    _file(tmp_path / "in" / "not chosen.png", 3)
    got = lib.import_files([wide, high])
    assert (got.added, got.skipped, got.failed) == (2, 0, 0)
    assert [i.name for i in got.items] == ["Wide wall", "tall"]
    assert [(i.tile_w, i.tile_h) for i in got.items] == [(3.0, 1.0), (3.0, 6.0)]  # not squeezed into a square
    assert wide.is_file() and high.is_file()
    again = UserMaterialLibrary(tmp_path / "lib")
    assert [i.name for i in again.list_materials()] == ["Wide wall", "tall"]
    # only the pictures chosen: the folder they came from is never searched for more
    assert again.list_folders() == [] and again.refresh_folders().added == 0
    assert len(again.list_materials()) == 2


def test_a_picture_added_twice_is_kept_once(tmp_path):
    lib = UserMaterialLibrary(tmp_path / "lib")
    p = tmp_path / "a.png"
    _file(p)
    key = lib.import_files([p]).items[0].key
    got = lib.import_files([p])
    assert (got.added, got.skipped) == (0, 1) and [i.key for i in got.items] == [key]
    assert len(lib.list_materials()) == 1


def test_a_file_that_is_no_picture_is_left_out(tmp_path):
    lib = UserMaterialLibrary(tmp_path / "lib")
    bad, good = tmp_path / "bad.png", tmp_path / "good.png"
    bad.write_bytes(b"not a picture")
    _file(good)
    got = lib.import_files([bad, tmp_path / "gone.png", good])
    assert (got.added, got.failed) == (1, 2) and [i.name for i in got.items] == ["good"]


def test_small_pictures_for_the_list_do_not_need_the_big_file_again(tmp_path):
    lib = UserMaterialLibrary(tmp_path / "lib")
    p = tmp_path / "big.png"
    a = _file(p, 1, (900, 300))
    key = lib.import_files([p]).items[0].key
    again = UserMaterialLibrary(tmp_path / "lib")
    with mock.patch.object(again, "load_image", side_effect=AssertionError("read whole")):
        t = again.load_thumb(key)
    assert t.shape == (43, 128, 3)
    assert np.allclose(t.reshape(-1, 3).mean(0), a.reshape(-1, 3).mean(0), atol=4)
    for f in (tmp_path / "lib").rglob("*.*"):  # lost small pictures are made again
        if f.parent.name == "thumbs":
            f.unlink()
    assert again.load_thumb(key).shape == t.shape
    again.remove_material(key)
    assert not [f for f in (tmp_path / "lib").rglob("*") if f.is_file() and f.name != "index.json"]


def test_a_size_given_to_a_picture_is_kept(tmp_path):
    lib = UserMaterialLibrary(tmp_path / "lib")
    p = tmp_path / "a.png"
    _file(p)
    key = lib.import_files([p]).items[0].key
    lib.set_size(key, 1.2, 0.6)
    it = UserMaterialLibrary(tmp_path / "lib").get(key)
    assert (it.tile_w, it.tile_h) == (1.2, 0.6)


# ---------------------------------------------------------------------------------------------- the Textures box
def test_own_pictures_are_added_in_the_textures_box_and_paint(win, tmp_path):  # noqa: F811
    a = _file(tmp_path / "facade.png", 1, (40, 20))
    b_px = _file(tmp_path / "door.png", 2, (20, 20))
    house = _house(win)
    win.set_mode("paint")
    assert win._ptx_own_button.isVisibleTo(win) and "wn picture" in win._ptx_own_button.text()
    _pick(win, tmp_path / "facade.png", tmp_path / "door.png")
    assert sorted(_tips(win)) == ["door (your picture)", "facade (your picture)"]
    assert all(not win._ptx_list.item(i).icon().isNull() for i in range(2))
    assert win.click_mode == "paint" and win._custom_texture[0] == "facade"  # the first one chosen is held
    assert _tips(win)[win._ptx_list.currentRow()] == "facade (your picture)"
    assert not win._ptx_note.isVisibleTo(win)

    hit = _wall_hit(house)
    assert _click(win, hit)
    tex = _on(win, hit)
    assert tex.name == "facade" and np.array_equal(np.asarray(tex.image)[..., :3], a)
    assert (tex.tile_w, tex.tile_h) == (3.0, 1.5)

    win._ptx_list.itemClicked.emit(win._ptx_list.item(_tips(win).index("door (your picture)")))
    assert _click(win, _roof_hit(house))
    assert np.array_equal(np.asarray(_on(win, _roof_hit(house)).image)[..., :3], b_px)
    assert _on(win, hit).name == "facade"


def test_own_pictures_are_there_the_next_time(win, qapp, tmp_path):  # noqa: F811
    from postterra_sketchmapper.gui import MainWindow

    a = _file(tmp_path / "facade.png")
    win.set_mode("paint")
    _pick(win, tmp_path / "facade.png")
    (tmp_path / "facade.png").unlink()  # the app has its own copy
    w = MainWindow()
    w.synchronous = True
    qapp.processEvents()
    try:
        w.set_mode("paint")
        assert _tips(w) == ["facade (your picture)"] and not w._ptx_note.isVisibleTo(w)
        w._ptx_list.itemClicked.emit(w._ptx_list.item(0))
        assert np.array_equal(np.asarray(w._custom_texture[1])[..., :3], a) and w._ptx_list.currentRow() == 0
    finally:
        w._may_close = lambda *a: True
        w.close()


def test_an_own_picture_paints_a_3d_model(win, tmp_path):  # noqa: F811
    a = _file(tmp_path / "skin.png")
    v = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0], [0, 0, 3], [4, 0, 3], [4, 4, 3], [0, 4, 3]], float)
    f = np.array([[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    prj = win.project
    m = ModelObject(id=prj._next_model_id(), name="Box", parts=[MeshPart(vertices=v, faces=f, color=(9, 9, 9))],
                    matrix=np.eye(4))
    prj.models.append(m)
    win._after_model_change()
    win.set_mode("paint")
    _pick(win, tmp_path / "skin.png")
    assert _click(win, {"bid": None, "mid": m.id, "pos": np.array([2.0, 0.0, 1.0]), "roof": False, "part": 0,
                        "normal": np.array([0.0, -1.0, 0.0])})
    shown = [p for p in prj.model(m.id).parts if p.image is not None]
    assert shown and np.array_equal(np.asarray(shown[0].image)[..., :3], a)


def test_cancel_and_a_bad_file_change_nothing(win, tmp_path):  # noqa: F811
    win.set_mode("paint")
    win.use_paint_colour((178, 58, 44))
    held = win._custom_texture
    _pick(win)
    assert win._custom_texture is held and win._ptx_list.count() == 0
    (tmp_path / "bad.png").write_bytes(b"no picture")
    _pick(win, tmp_path / "bad.png")
    assert win._custom_texture is held and win._ptx_list.count() == 0
    assert "bad" in win.statusBar().currentMessage()
    assert win._ptx_colour_now() == (178, 58, 44)


def test_copies_come_before_own_pictures_and_each_is_picked_right(win, tmp_path):  # noqa: F811
    _file(tmp_path / "one.png", 1)
    _file(tmp_path / "two.png", 2)
    gm = _add_geotiff_ground_model(win.project, tmp_path, img=_gradient(), lock_group=True)
    win.set_mode("paint")
    _pick(win, tmp_path / "one.png", tmp_path / "two.png")
    win.set_sample_pick_mode(True)
    assert win.sample_material(_photo_hit(gm, 10, 6))
    assert win._ptx_list.count() == 3 and win._ptx_list.currentRow() == 0 and win.map_piece_active()
    copy = win._ptx_entries[0][1]
    row = _tips(win).index("two (your picture)")
    win._ptx_list.itemClicked.emit(win._ptx_list.item(row))
    assert win._custom_texture[0] == "two" and not win.map_piece_active() and win._ptx_list.currentRow() == row
    win._ptx_list.itemClicked.emit(win._ptx_list.item(0))
    assert win._map_piece is copy and win.map_piece_active() and win._ptx_list.currentRow() == 0


def test_remove_takes_an_own_picture_off_the_list_only(win, tmp_path):  # noqa: F811
    a = _file(tmp_path / "one.png", 1)
    _file(tmp_path / "two.png", 2)
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "one.png", tmp_path / "two.png")
    assert _click(win, _wall_hit(house))
    win._ptx_remove(_tips(win).index("one (your picture)"))
    assert _tips(win) == ["two (your picture)"]
    assert np.array_equal(np.asarray(_on(win, _wall_hit(house)).image)[..., :3], a)  # the wall keeps it
    assert (tmp_path / "one.png").is_file()  # so does the folder it came from
    names = [win.mat_list.item(i).text() for i in range(win.mat_list.count())
             if win.mat_list.item(i).data(USER_MATERIAL_ROLE)]
    assert names == ["two"]


def test_the_box_marks_what_the_materials_panel_picks(win, tmp_path):  # noqa: F811
    _file(tmp_path / "one.png", 1)
    win.set_mode("paint")
    _pick(win, tmp_path / "one.png")
    win.choose_material("Brick")
    assert not win._ptx_list.selectedItems()
    item = next(win.mat_list.item(i) for i in range(win.mat_list.count())
                if win.mat_list.item(i).data(USER_MATERIAL_ROLE))
    win.mat_list.itemClicked.emit(item)
    assert [i.toolTip()[:3] for i in win._ptx_list.selectedItems()] == ["one"]
    win.use_no_texture()
    assert not win._ptx_list.selectedItems() and win._ptx_none.isChecked()


def test_materials_image_button_keeps_the_picture(win, tmp_path):  # noqa: F811
    a = _file(tmp_path / "tiles.png", 1, (30, 30))
    with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=([str(tmp_path / "tiles.png")], "")):
        win._image_material()
    assert win.click_mode == "paint" and np.array_equal(np.asarray(win._custom_texture[1])[..., :3], a)
    names = [win.mat_list.item(i).text() for i in range(win.mat_list.count())
             if win.mat_list.item(i).data(USER_MATERIAL_ROLE)]
    assert names == ["tiles"] and _tips(win) == ["tiles (your picture)"]


def test_a_see_through_picture_stays_see_through(win, tmp_path):  # noqa: F811
    a = _file(tmp_path / "fence.png", 1, mode="RGBA")
    win.set_mode("paint")
    _pick(win, tmp_path / "fence.png")
    assert np.array_equal(np.asarray(win._custom_texture[1]), a)


def test_a_new_size_reaches_the_walls_painted_before(win, tmp_path):  # noqa: F811
    _file(tmp_path / "brick wall.png", 1, (40, 20))
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "brick wall.png")
    hit = _wall_hit(house)
    assert _click(win, hit) and _on(win, hit).tile_w == 3.0
    win.set_own_picture_size(win._ptx_own[0], 0.8)
    assert (_on(win, hit).tile_w, _on(win, hit).tile_h) == pytest.approx((0.8, 0.4))
    assert _click(win, _roof_hit(house))
    assert _on(win, _roof_hit(house)).tile_w == pytest.approx(0.8)
    win.project.undo()  # the roof
    win.project.undo()  # the size
    assert _on(win, hit).tile_w == 3.0


# ---------------------------------------------------------------------------------------------- it stays on the roof
@pytest.mark.parametrize("keys", ["click", "ctrl", "shift", "both", "group"])
@pytest.mark.parametrize("paint", ["own picture", "no texture"])
def test_a_roof_that_showed_the_map_keeps_your_paint(win, tmp_path, keys, paint):  # noqa: F811
    prj = win.project
    a = _file(tmp_path / "shingles.png")
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_gradient(), lock_group=True)
    house = _house(win, -5, -5, 5, 5)
    mtc.apply_sample_to_building(prj, house.id, mtc.sample_from_ground_model(gm), "roof")
    assert prj.is_geotiff_following(house.id, "roof")
    win.set_mode("paint")
    if paint == "own picture":
        _pick(win, tmp_path / "shingles.png")
    else:
        win.use_no_texture()
    if keys == "group":
        assert win._paint_group([house.id], [], _roof_hit(house))
    else:
        assert _click(win, _roof_hit(house), ctrl=int(keys in ("ctrl", "both")), shift=int(keys in ("shift", "both")))

    def right():
        t = _on(win, _roof_hit(prj.building(house.id)))
        if paint == "no texture":
            return t is None
        return t is not None and np.array_equal(np.asarray(t.image)[..., :3], a)

    assert right()
    prj.move_items([house.id], [], 1.0, 0.0)
    assert right()  # not the map's photo again
    prj.undo()  # the move
    prj.undo()  # the paint
    prj._rebuild()
    assert prj.is_geotiff_following(house.id, "roof") and not right()
