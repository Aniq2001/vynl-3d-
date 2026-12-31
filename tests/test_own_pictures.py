"""Your own pictures as textures: added from the Textures box of the Paint tool or with Materials › Image…, kept for
the next time, painted on walls, roofs and 3D models, and never taken away again by the map a roof showed before."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
from PIL import Image
from PySide6 import QtGui, QtWidgets
from shapely.geometry import Polygon, box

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


# --------------------------------------------------------------------------------------------- Size… reaches everything
def _block(win, x=20.0, matrix=None):  # noqa: F811
    """A 3D model: a block of 4 x 4 x 3 m with its corner at (x, 0)."""
    v = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [0, 4, 0], [0, 0, 3], [4, 0, 3], [4, 4, 3], [0, 4, 3]], float)
    f = np.array([[0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7], [0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5],
                  [2, 3, 7], [2, 7, 6], [3, 0, 4], [3, 4, 7]])
    m = np.eye(4) if matrix is None else np.array(matrix, float)
    m[0, 3] += x
    prj = win.project
    mo = ModelObject(id=prj._next_model_id(), name="Block", parts=[MeshPart(vertices=v, faces=f, color=(9, 9, 9))],
                     matrix=m)
    prj.models.append(mo)
    win._after_model_change()
    win.set_mode("paint")
    return mo.id


def _block_hit(mid, x=20.0):
    return {"bid": None, "mid": mid, "pos": np.array([x + 2.0, 0.0, 1.0]), "roof": False, "part": 0,
            "normal": np.array([0.0, -1.0, 0.0])}


def _shown_size(win, mid):  # noqa: F811
    """How wide and high (metres in the design) the picture is on the front (south side) of a block."""
    _n, v, f, uv, _img, _c = win.project.model(mid).world_parts()[0]
    t = np.asarray(v)[np.asarray(f)]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    front = np.asarray(f)[n[:, 1] < -0.99 * np.linalg.norm(n, axis=1)].ravel()
    p, q = np.asarray(v)[front], np.asarray(uv)[front]
    return float(np.ptp(p[:, 0]) / np.ptp(q[:, 0])), float(np.ptp(p[:, 2]) / np.ptp(q[:, 1]))


def _size(tex):
    return tex.tile_w, tex.tile_h


def _key(win, name):  # noqa: F811
    return next(i.key for i in win._user_material_library().list_materials() if i.name == name)


def _click_in_box(win, name):  # noqa: F811
    win._ptx_list.itemClicked.emit(win._ptx_list.item(_tips(win).index(f"{name} (your picture)")))


@pytest.mark.parametrize("size", [(480, 270), (270, 480), (500, 333), (400, 300)])
def test_a_new_size_reaches_pictures_of_every_shape(win, tmp_path, size):  # noqa: F811
    _file(tmp_path / "photo.png", 1, size)
    house = _house(win)
    mid = _block(win)
    _pick(win, tmp_path / "photo.png")
    for hit in (_wall_hit(house), _roof_hit(house), _block_hit(mid)):
        assert _click(win, hit)
    for width in (1.2, 0.7):
        assert win.set_own_picture_size(_key(win, "photo"), width)
        want = pytest.approx((width, width * size[1] / size[0]), rel=1e-6)
        assert _size(_on(win, _wall_hit(house))) == want and _size(_on(win, _roof_hit(house))) == want
        assert _shown_size(win, mid) == want
        assert "0.7" in win.statusBar().currentMessage() or width == 1.2


def test_a_new_size_reaches_walls_of_any_size_and_name(win, tmp_path):  # noqa: F811
    a = _file(tmp_path / "tiles.png", 1, (30, 30))
    house = _house(win)
    prj = win.project
    win.set_mode("paint")
    _pick(win, tmp_path / "tiles.png")
    key, south = _key(win, "tiles"), _wall_hit(house)
    assert _click(win, south)
    win.set_own_picture_size(key, 1.0)
    win.project.undo()
    assert _size(_on(win, south)) == (3.0, 3.0)
    win.set_own_picture_size(key, 2.0)  # tried, taken back, tried again
    assert _size(_on(win, south)) == (2.0, 2.0)
    walls = [fk for fk, kind in prj.building_face_keys(house.id) if kind == "walls"]
    rgba = np.dstack([a, np.full(a.shape[:2], 255, np.uint8)])  # as a saved design has it
    prj.set_face_texture(house.id, walls[1], rgba, 0.5, 0.7, "Another name")
    prj.set_face_texture(house.id, walls[2], np.roll(a, 1, axis=0), 5.0, 5.0, "tiles")  # another picture
    before, steps = dict(prj.building_face_textures[house.id]), len(prj._undo)
    win.set_own_picture_size(key, 0.4)
    now = prj.building_face_textures[house.id]
    assert _size(_on(win, south)) == (0.4, 0.4) and _size(now[walls[1]]) == (0.4, 0.4)
    assert now[walls[1]].name == "Another name" and _size(now[walls[2]]) == (5.0, 5.0)
    assert len(prj._undo) == steps + 1
    prj.undo()
    assert prj.building_face_textures[house.id] == before


def test_a_new_size_leaves_a_picture_placed_by_hand(win, tmp_path):  # noqa: F811
    from dataclasses import replace

    _file(tmp_path / "front.png", 1, (40, 20))
    house = _house(win)
    prj = win.project
    win.set_mode("paint")
    _pick(win, tmp_path / "front.png")
    south = _wall_hit(house)
    assert _click(win, south)
    slot = prj.building_face_textures[house.id]
    for k, t in list(slot.items()):
        slot[k] = replace(t, pinned=(0.1, 0.0, 0.0, 0.0, 0.25, 0.0))
    steps, by_hand = len(prj._undo), dict(slot)
    assert win.set_own_picture_size(_key(win, "front"), 1.0)
    assert prj.building_face_textures[house.id] == by_hand and len(prj._undo) == steps
    assert "undo" not in win.statusBar().currentMessage()
    assert _click(win, _roof_hit(house))
    win.set_own_picture_size(_key(win, "front"), 2.0)
    assert _size(_on(win, _roof_hit(house))) == (2.0, 1.0)
    assert all(prj.building_face_textures[house.id][k] is t for k, t in by_hand.items())


def test_a_new_size_with_nothing_painted_is_no_undo_step(win, tmp_path):  # noqa: F811
    _file(tmp_path / "a.png", 1, (40, 20))
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "a.png")
    steps = len(win.project._undo)
    assert win.set_own_picture_size(_key(win, "a"), 1.0)
    assert len(win.project._undo) == steps
    assert "1 × 0.5 m" in win.statusBar().currentMessage() and "undo" not in win.statusBar().currentMessage()
    assert _click(win, _wall_hit(house))
    steps = len(win.project._undo)
    assert win.set_own_picture_size(_key(win, "a"), 1.0)  # OK with the same number
    assert len(win.project._undo) == steps and "undo" not in win.statusBar().currentMessage()


def test_a_new_size_reaches_a_3d_model_alone(win, tmp_path):  # noqa: F811
    _file(tmp_path / "skin.png", 1, (40, 20))
    turned = [[0.0, -1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]
    mid, big, side = _block(win), _block(win, 40.0, np.diag([2.0, 2.0, 2.0, 1.0])), _block(win, 60.0, turned)
    prj = win.project
    _pick(win, tmp_path / "skin.png")
    for i, x in ((mid, 20.0), (big, 40.0), (side, 60.0)):
        assert _click(win, _block_hit(i, x))
    was = {i: prj.model(i).parts[0].uv.copy() for i in (mid, big, side)}
    assert _shown_size(win, mid) == pytest.approx((3.0, 1.5)) and _shown_size(win, big) == pytest.approx((6.0, 3.0))
    steps = len(prj._undo)
    win.set_own_picture_size(_key(win, "skin"), 0.8)
    assert _shown_size(win, mid) == _shown_size(win, side) == pytest.approx((0.8, 0.4))
    assert _shown_size(win, big) == pytest.approx((1.6, 0.8))  # as the paint is on a model made bigger
    assert len(prj._undo) == steps + 1 and "3 faces" in win.statusBar().currentMessage()
    now = {i: prj.model(i).parts[0].uv for i in (mid, big, side)}
    for i, x in ((mid, 20.0), (big, 40.0), (side, 60.0)):  # painted again: the same
        assert _click(win, _block_hit(i, x)) and np.allclose(prj.model(i).parts[0].uv, now[i])
        prj.undo()
    prj.undo()
    assert all(np.array_equal(prj.model(i).parts[0].uv, was[i]) for i in was)


def test_a_file_s_own_texture_can_come_back_after_a_new_size(win, tmp_path):  # noqa: F811
    from postterra_sketchmapper import texturing

    a = _file(tmp_path / "skin.png", 1, (40, 20))
    mid = _block(win)  # a 3D file that has this very picture
    prj = win.project
    b = prj.model(mid).parts[0]
    V, F, uv = texturing.box_uv(b.vertices, b.faces, 2.0, 1.0)
    prj.model(mid).parts = [MeshPart(vertices=V, faces=F, uv=uv, image=a, color=(9, 9, 9))]
    win.set_mode("paint")
    _pick(win, tmp_path / "skin.png")
    win.set_own_picture_size(_key(win, "skin"), 0.5)
    assert _shown_size(win, mid) == pytest.approx((0.5, 0.25))
    assert win.use_no_texture() and _click(win, _block_hit(mid))
    assert np.array_equal(prj.model(mid).parts[0].uv, uv)


def test_a_new_size_on_a_slope_of_a_model_is_that_of_new_paint(win, tmp_path):  # noqa: F811
    from postterra_sketchmapper import design_materials as dm

    a = _file(tmp_path / "shingles.png", 1, (40, 20))
    v = np.array([[0, 0, 0], [6, 0, 0], [6, 3, 2.5], [0, 3, 2.5]], float)  # a roof plane of 40 degrees
    prj = win.project
    m = ModelObject(id=prj._next_model_id(), name="Roof", matrix=np.eye(4),
                    parts=[MeshPart(vertices=v, faces=np.array([[0, 1, 2], [0, 2, 3]]), color=(9, 9, 9))])
    prj.models.append(m)
    win._after_model_change()
    win.set_mode("paint")
    _pick(win, tmp_path / "shingles.png")
    dm.paint_models(prj, [m.id], a, (3.0, 1.5))
    steps = len(prj._undo)
    win.set_own_picture_size(_key(win, "shingles"), 3.0)
    assert len(prj._undo) == steps  # it has that size already
    win.set_own_picture_size(_key(win, "shingles"), 1.0)
    again = dm.painted(MeshPart(vertices=v, faces=m.parts[0].faces.copy() % 4, color=(9, 9, 9)), a, (1.0, 0.5))
    assert np.ptp(prj.model(m.id).parts[0].uv, axis=0) == pytest.approx(np.ptp(again.uv, axis=0))


def test_a_part_whose_picture_cannot_be_measured_stays(win, tmp_path):  # noqa: F811
    from dataclasses import replace

    _file(tmp_path / "skin.png", 1, (40, 20))
    mid, other = _block(win), _block(win, 40.0)
    prj = win.project
    _pick(win, tmp_path / "skin.png")
    for i, x in ((mid, 20.0), (other, 40.0)):
        assert _click(win, _block_hit(i, x))
    p = prj.model(mid).parts[0]
    flat = prj.model(mid).parts[0] = replace(p, uv=np.full_like(p.uv, 0.5))
    win.set_own_picture_size(_key(win, "skin"), 1.0)
    assert prj.model(mid).parts[0] is flat and _shown_size(win, other) == pytest.approx((1.0, 0.5))


def test_a_new_size_leaves_a_photo_on_the_ground(win, tmp_path):  # noqa: F811
    """The same photo as a map on the ground: a picture of its own size and place, not paint."""
    a = _file(tmp_path / "site.png", 1, (40, 40))
    prj = win.project
    gm = _add_geotiff_ground_model(prj, tmp_path, img=a, lock_group=False)
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "site.png")
    assert _click(win, _wall_hit(house))
    ground = prj.model(gm.id).parts[0]
    win.set_own_picture_size(_key(win, "site"), 1.0)
    assert _size(_on(win, _wall_hit(house))) == (1.0, 1.0) and prj.model(gm.id).parts[0] is ground


def test_copies_of_a_component_take_the_new_size_together(win, tmp_path):  # noqa: F811
    _file(tmp_path / "skin.png", 1, (40, 20))
    mid = _block(win)
    prj = win.project
    _pick(win, tmp_path / "skin.png")
    assert _click(win, _block_hit(mid))
    d, first = prj.make_component([], [mid], name="Kiosk")
    at = np.eye(4)
    at[:3, 3] = 40.0, 0.0, 0.0
    prj.place_component("Kiosk", at)
    win.set_own_picture_size(_key(win, "skin"), 1.0)
    parts = [m.parts[0] for m in [*prj.models, *prj.definition("Kiosk").content["models"]]]
    assert len(parts) == 3 and all(p is parts[0] for p in parts)
    assert _shown_size(win, prj.models[0].id) == pytest.approx((1.0, 0.5))
    assert not prj.sync_definition(first.id)  # nothing left to pass on


def test_a_component_made_bigger_agrees_with_new_paint(win, tmp_path):  # noqa: F811
    _file(tmp_path / "skin.png", 1, (40, 20))
    mid = _block(win)
    prj = win.project
    _d, first = prj.make_component([], [mid], name="Kiosk")
    at = np.diag([2.0, 2.0, 2.0, 1.0])
    at[:3, 3] = 40.0, 0.0, 0.0
    big = prj.place_component("Kiosk", at)
    big, small = (next(iter(prj.group_items(g.id)[1])) for g in (big, first))
    _pick(win, tmp_path / "skin.png")
    for i in (small, big):
        assert _click(win, _block_hit(i))
    win.set_own_picture_size(_key(win, "skin"), 0.5)
    was = _shown_size(win, small), _shown_size(win, big)
    assert was == (pytest.approx((0.5, 0.25)), pytest.approx((1.0, 0.5)))
    for i in (small, big):
        assert _click(win, _block_hit(i))
    assert (_shown_size(win, small), _shown_size(win, big)) == (pytest.approx(was[0]), pytest.approx(was[1]))


def test_sizes_one_after_another_leave_one_material(win, tmp_path):  # noqa: F811
    from postterra_sketchmapper import materials as mats

    _file(tmp_path / "tiles.png", 1, (300, 200))
    house = _house(win)
    mid = _block(win)
    prj = win.project
    others = [mats.add(prj, n, np.full((4, 4, 3), c, np.uint8)) for n, c in (("Zinc", 90), ("Ash", 200))]
    _pick(win, tmp_path / "tiles.png")
    assert _click(win, _wall_hit(house)) and _click(win, _block_hit(mid))
    others.append(mats.add(prj, "Moss", np.full((4, 4, 3), 40, np.uint8)))
    for width in (2.0, 1.5, 1.0):
        win.set_own_picture_size(_key(win, "tiles"), width)
        tiles, = [m for m in mats.materials_in(prj) if m.name.startswith("tiles")]
        assert tiles.tile == pytest.approx((width, width * 2 / 3)) and tiles.models and tiles.buildings
        kept = [mats.key_of(t) for t in prj.materials]
        assert [k for k in kept if k in others] == others and set(kept) <= {*others, tiles.key}
    win.mt_edit(tiles.key, tile=(1.5, 1.0))
    assert _shown_size(win, mid) == pytest.approx((1.5, 1.0)) == _size(_on(win, _wall_hit(house)))
    prj.undo()
    prj.undo()
    assert [m.tile[0] for m in mats.materials_in(prj) if m.models] == [1.5] == [_size(_on(win, _wall_hit(house)))[0]]


def _place(win, hit, *moves):  # noqa: F811
    """Texture > Position: the pins moved by hand (pin, its way in metres)."""
    assert win.begin_texture_position(hit)
    for i, (dx, dy) in moves:
        x, y = win._texpos_state["pin_state"].pins_2d[i]
        assert win.drag_texture_pin(i, (x + dx, y + dy))
    assert win.finish_texture_position()
    win.set_mode("paint")


def _panel(win, y, thick=0.0):  # noqa: F811
    """A 3D model that is one flat face of 4 x 3 m to the south, or a thin panel."""
    mid = _block(win)
    part = win.project.model(mid).parts[0]
    v = np.array(part.vertices) * (1.0, thick / 4.0, 1.0) - (2.0, 0.0, 0.0)
    f = part.faces if thick else part.faces[4:6]
    win.project.model(mid).parts = [MeshPart(vertices=v, faces=f, color=(9, 9, 9))]
    win.project.model(mid).matrix[:3, 3] = 22.0, y, 0.0
    win._after_model_change()
    return mid


PINS = {"moved": [(0, (0.7, 0.4))], "turned": [(0, (0.7, 0.4)), (1, (-0.5, 0.3))]}


@pytest.mark.parametrize("shape", ["block", "face", "panel"])
@pytest.mark.parametrize("pins", PINS)
def test_a_new_size_leaves_a_picture_placed_by_hand_on_a_model(win, tmp_path, shape, pins):  # noqa: F811
    _file(tmp_path / "door.png", 1, (100, 100))
    make = {"block": lambda y: _block(win), "face": lambda y: _panel(win, y), "panel": lambda y: _panel(win, y, 0.01)}
    prj = win.project
    mid, other = make[shape](0.0), make[shape](9.0)
    house = _house(win)
    _pick(win, tmp_path / "door.png")
    for hit in (_block_hit(mid), _block_hit(other), _wall_hit(house)):
        assert _click(win, hit)
    _place(win, _block_hit(mid), *PINS[pins])
    by_hand = prj.model(mid).parts[0]
    for width in (1.0, 2.0):
        win.set_own_picture_size(_key(win, "door"), width)
        assert prj.model(mid).parts[0] is by_hand
        assert _shown_size(win, other) == pytest.approx((width, width)) == _size(_on(win, _wall_hit(house)))


@pytest.mark.parametrize("shape", ["block", "face"])
def test_a_new_size_leaves_a_photo_fitted_to_a_model(win, tmp_path, shape):  # noqa: F811
    from postterra_sketchmapper import design_materials as dm

    a = _file(tmp_path / "door.png", 1, (100, 100))
    prj = win.project
    mid = _block(win) if shape == "block" else _panel(win, 0.0)
    if shape == "face":  # its corner is where the Paint Bucket starts too
        prj.model(mid).parts[0].vertices[:, 0] += 2.0
    win.set_mode("paint")
    _pick(win, tmp_path / "door.png")
    dm.paint_models(prj, [mid], a, fit=True)
    fitted, steps = prj.model(mid).parts[0], len(prj._undo)
    win.set_own_picture_size(_key(win, "door"), 0.5)
    assert prj.model(mid).parts[0] is fitted and len(prj._undo) == steps


def test_a_new_size_reaches_painted_models_changed_since(win, tmp_path):  # noqa: F811
    """Turned, mirrored, merged, saved and opened again: the Paint Bucket laid it all the same."""
    from postterra_sketchmapper import design_materials as dm
    from postterra_sketchmapper import materials as mats
    from postterra_sketchmapper.project import Project

    _file(tmp_path / "skin.png", 1, (40, 20))
    prj = win.project
    ids = [_block(win, x) for x in (20.0, 30.0, 40.0, 50.0, 60.0, 70.0)]
    alone, turned, mirrored, *merge = ids
    _pick(win, tmp_path / "skin.png")
    for k, i in enumerate(ids):
        assert _click(win, _block_hit(i, 20.0 + 10 * k))
    prj.rotate_items([], [turned, merge[0]], 30.0)
    prj.mirror_items([], [mirrored, merge[1]], (0, 0), (0, 1), keep_original=False)
    one = prj.merge_items([], merge)[0].id
    key = _key(win, "skin")
    win.set_own_picture_size(key, 1.0)
    models = [prj.model(i) for i in (alone, turned, mirrored, one)]
    assert [dm.picture_size(m.parts[0]) for m in models] == [pytest.approx((1.0, 0.5))] * 4
    looks = win._own_picture_looks(win._user_material_library().get(key))[0]
    for compact in (None, {"lock_textures": True, "texture_size": 1024}):
        prj.compact = compact
        prj.save(tmp_path / "design.ptsm")
        again = Project.open(tmp_path / "design.ptsm")
        assert mats.resize_picture(again, looks, (2.0, 1.0), "skin") == 4
        assert [dm.picture_size(m.parts[0]) for m in again.models] == [pytest.approx((2.0, 1.0), rel=1e-3)] * 4


def _changed(win, mid, how):  # noqa: F811
    """The drawn face *mid* cut by a line, cut twice, or given a thickness: the models it is now."""
    from postterra_sketchmapper import face_make

    prj = win.project
    before = {m.id for m in prj.models} - {mid}
    if how == "thick":
        win._set_selection(set(), {mid})
        win._md_thicken("0.3")
    else:
        lo, hi = (f(prj.model(mid).world_mesh()[0], axis=0) for f in (np.min, np.max))
        for x in (1.5, 2.5)[:1 if how == "cut" else 2]:
            assert face_make.auto_face(prj, np.array([(lo[0] + x, lo[1], lo[2]), (lo[0] + x, hi[1], hi[2])]))
    win._after_model_change()
    win.set_mode("paint")
    return [m.id for m in prj.models if m.id not in before]


def _picture_part(win, mid):  # noqa: F811
    part, = [p for p in win.project.model(mid).parts if p.image is not None]
    return part


def _drawn_width(win, mid):  # noqa: F811
    """How wide (metres) the picture lies on the triangles of a drawn face, from their longest side along x."""
    p = _picture_part(win, mid)
    v, uv = np.asarray(p.vertices)[np.asarray(p.faces)], np.asarray(p.uv)[np.asarray(p.faces)]
    x, u = np.abs(v - np.roll(v, 1, axis=1))[..., 0], np.abs(uv - np.roll(uv, 1, axis=1))[..., 0]
    return float(x.max() / u.ravel()[x.argmax()])


def _drawn(win, up):  # noqa: F811
    """A face of 4 x 3 m drawn upright, or (*up*: its normal) flat on the ground."""
    from postterra_sketchmapper import face_make

    flat = up[2] > 0.5
    at = np.array([(20.0, 0.0, 0.0), (24.0, 0.0, 0.0), (24.0, 3.0 * flat, 3.0 * (not flat)),
                   (20.0, 3.0 * flat, 3.0 * (not flat))])
    plane = face_make.Plane.of(at[0], up)
    m = face_make.add_face(win.project, plane, Polygon(plane.flat(at)))
    win._after_model_change()
    return m.id


@pytest.mark.parametrize("how", ["cut", "cut twice", "thick"])
@pytest.mark.parametrize("lies", ["upright", "on the ground"])
def test_a_new_size_reaches_a_painted_face_that_was_cut_or_made_thick(win, tmp_path, lies, how):  # noqa: F811
    _file(tmp_path / "tiles.png", 1, (30, 20))
    up = np.array([0.0, -1.0, 0.0] if lies == "upright" else [0.0, 0.0, 1.0])
    mid = _drawn(win, up)
    win.set_mode("paint")
    _pick(win, tmp_path / "tiles.png")
    assert _click(win, dict(_block_hit(mid), normal=up))
    now = _changed(win, mid, how)
    assert len(now) == {"cut": 2, "cut twice": 3, "thick": 1}[how]
    assert [_drawn_width(win, m) for m in now] == pytest.approx([3.0] * len(now))
    win.set_own_picture_size(_key(win, "tiles"), 1.0)
    assert [_drawn_width(win, m) for m in now] == pytest.approx([1.0] * len(now))
    win.project.undo()
    assert [_drawn_width(win, m) for m in now] == pytest.approx([3.0] * len(now))


@pytest.mark.parametrize("how", ["cut", "thick"])
@pytest.mark.parametrize("pins", PINS)
def test_a_picture_placed_by_hand_stays_so_on_a_face_that_was_cut_or_made_thick(win, tmp_path, pins, how):  # noqa: F811
    _file(tmp_path / "door.png", 1, (100, 100))
    mid = _drawn(win, np.array([0.0, -1.0, 0.0]))
    win.set_mode("paint")
    _pick(win, tmp_path / "door.png")
    assert _click(win, _block_hit(mid))
    _place(win, _block_hit(mid), *PINS[pins])
    now = _changed(win, mid, how)
    by_hand = [_picture_part(win, m) for m in now]
    win.set_own_picture_size(_key(win, "door"), 1.0)
    assert all(_picture_part(win, m) is p for m, p in zip(now, by_hand))


def test_a_new_size_reaches_a_building_that_became_a_model(win, tmp_path):  # noqa: F811
    from postterra_sketchmapper import design_materials as dm
    from postterra_sketchmapper import editable

    _file(tmp_path / "skin.png", 1, (40, 20))
    house = _house(win, 103, 201, 113, 209)
    win.set_mode("paint")
    _pick(win, tmp_path / "skin.png")
    assert _click(win, _wall_hit(house)) and _click(win, _roof_hit(house))
    mid, = editable.to_model(win.project, [house.id])
    win._after_model_change()
    for width in (1.0, 2.5):
        win.set_own_picture_size(_key(win, "skin"), width)
        walls = [i for i, p in enumerate(win.project.model(mid).parts) if p.image is not None]
        parts = [win.project.model(mid).parts[i] for i in walls]
        assert [dm.picture_size(p) for p in parts] == [pytest.approx((width, width / 2))] * 2
    south = next(i for i, p in zip(walls, parts) if np.ptp(p.vertices[:, 1]) < 1e-6)
    hit = dict(_block_hit(mid), part=south, pos=np.array([108.0, 201.0, 2.0]))
    _place(win, hit, (0, (0.7, 0.4)))
    by_hand = win.project.model(mid).parts[south]
    win.set_own_picture_size(_key(win, "skin"), 1.0)
    assert win.project.model(mid).parts[south] is by_hand


# ---------------------------------------------------------------------------------------------- two windows, one list
def test_two_windows_keep_each_others_pictures(tmp_path):
    root = tmp_path / "lib"
    one, two = UserMaterialLibrary(root), UserMaterialLibrary(root)  # both open before anything is added
    for i, n in enumerate(("brick", "tiles", "a/brick", "wood", "tex/slate")):
        _file(tmp_path / f"{n}.png", i + 1)
    brick, tiles = one.import_files([tmp_path / "brick.png", tmp_path / "tiles.png"]).items
    other = two.import_files([tmp_path / "a" / "brick.png"]).items[0]
    assert other.key != brick.key
    names = ["brick", "brick (2)", "tiles"]
    assert sorted(i.name for i in UserMaterialLibrary(root).list_materials()) == names
    one.set_size(tiles.key, 1.0, 0.5)
    two.set_size(brick.key, 2.0, 1.0)
    one.import_from_folder(tmp_path / "tex")
    two.remove_material(other.key)
    two.import_files([tmp_path / "wood.png"])
    now = UserMaterialLibrary(root)
    assert sorted(i.name for i in now.list_materials()) == ["brick", "slate", "tiles", "wood"]
    assert now.get(tiles.key).tile_w == 1.0 and now.get(brick.key).tile_w == 2.0 and len(now.list_folders()) == 1
    assert one.remove_material(other.key) is False and one.set_size(other.key, 1.0, 1.0) is None  # gone meanwhile


def test_a_picture_added_while_a_folder_is_copied_stays(tmp_path, monkeypatch):
    from postterra_sketchmapper import user_materials as um

    (tmp_path / "folder").mkdir()
    for i, name in enumerate(("brick.png", "wood.png")):
        _file(tmp_path / "folder" / name, i + 1)
    _file(tmp_path / "wood.bmp", 7)
    one, two = UserMaterialLibrary(tmp_path / "lib"), UserMaterialLibrary(tmp_path / "lib")
    read = um.load_rgb_image

    def slow(path, **k):  # the other window adds one of the same name after the first of the folder
        if path.name == "wood.png" and not two.list_materials():
            two.import_files([tmp_path / "wood.bmp"])
        return read(path, **k)

    monkeypatch.setattr(um, "load_rgb_image", slow)
    assert one.import_from_folder(tmp_path / "folder").added == 2
    after = UserMaterialLibrary(tmp_path / "lib").list_materials()
    assert sorted(it.name for it in after) == ["brick", "wood", "wood"] and len({it.key for it in after}) == 3


def test_a_list_that_cannot_be_read_now_is_not_forgotten(tmp_path):
    root = tmp_path / "lib"
    _file(tmp_path / "a.png", 1)
    _file(tmp_path / "b.png", 2)
    lib = UserMaterialLibrary(root)
    lib.import_files([tmp_path / "a.png"])
    for spoil in (lambda p: p.unlink(), lambda p: p.write_text("{", encoding="utf-8")):
        spoil(root / "index.json")
        lib.import_files([tmp_path / "b.png"])
        assert [i.name for i in UserMaterialLibrary(root).list_materials()] == ["a", "b"]


def test_the_box_shows_what_another_window_added(win, qapp, tmp_path):  # noqa: F811
    from postterra_sketchmapper.gui import MainWindow

    for i, n in enumerate(("brick", "tiles", "wood", "late")):
        _file(tmp_path / f"{n}.png", i + 1)
    win.set_mode("paint")
    w = MainWindow()
    w.synchronous = True
    qapp.processEvents()
    try:
        w.set_mode("paint")
        _pick(w, tmp_path / "brick.png", tmp_path / "tiles.png")
        assert not _tips(win)
        win.set_mode("select")
        win.set_mode("paint")
        names = ["brick (your picture)", "tiles (your picture)"]
        assert sorted(_tips(win)) == names
        in_panel = [win.mat_list.item(i).text() for i in range(win.mat_list.count())
                    if win.mat_list.item(i).data(USER_MATERIAL_ROLE)]
        assert sorted(in_panel) == ["brick", "tiles"]
        _pick(win, tmp_path / "wood.png")
        w.remove_user_material(_key(w, "tiles"))
        assert sorted(_tips(w)) == ["brick (your picture)", "wood (your picture)"]
        win.set_mode("select")
        _pick(w, tmp_path / "late.png")
        win.set_own_picture_size(_key(win, "brick"), 1.0)  # reads the list again
        win.set_mode("paint")
        assert "late (your picture)" in _tips(win)
        assert "late" in [win.mat_list.item(i).text() for i in range(win.mat_list.count())
                          if win.mat_list.item(i).data(USER_MATERIAL_ROLE)]
    finally:
        w._may_close = lambda *a: True
        w.close()


# ---------------------------------------------------------------------------------------------- a picture of a folder
def test_a_folders_picture_picked_by_itself_is_see_through_in_its_own_shape(win, tmp_path):  # noqa: F811
    a = _file(tmp_path / "tex" / "fence.png", 1, (40, 10), "RGBA")
    win.import_user_material_folder(str(tmp_path / "tex"))
    assert np.asarray(win._custom_texture[1]).shape == (10, 40, 3)  # Folder…: on white, as it was
    house = _house(win)
    win.set_mode("paint")
    assert _click(win, _wall_hit(house))
    key = _key(win, "fence")
    _pick(win, tmp_path / "tex" / "fence.png")
    assert np.array_equal(np.asarray(win._custom_texture[1]), a)
    assert _click(win, _roof_hit(house)) and _size(_on(win, _roof_hit(house))) == (3.0, 0.75)
    win.use_paint_colour((178, 58, 44))
    _click_in_box(win, "fence")
    assert np.array_equal(np.asarray(win._custom_texture[1]), a)  # and the next time
    it = UserMaterialLibrary(win._user_material_library().root).get(key)
    assert it.source_folder and len(win._user_material_library().list_materials()) == 1  # still the folder's picture
    win.set_own_picture_size(key, 2.0)
    assert _size(_on(win, _wall_hit(house))) == _size(_on(win, _roof_hit(house))) == (2.0, 0.5)  # painted on white too


def test_size_gives_a_folders_picture_its_own_shape(win, tmp_path):  # noqa: F811
    _file(tmp_path / "tex" / "plank.png", 1, (40, 10))
    win.import_user_material_folder(str(tmp_path / "tex"))
    house = _house(win)
    win.set_mode("paint")
    assert _click(win, _wall_hit(house)) and _size(_on(win, _wall_hit(house))) == (3.0, 3.0)
    win.set_own_picture_size(_key(win, "plank"), 2.0)
    assert _size(_on(win, _wall_hit(house))) == (2.0, 0.5)
    it = win._user_material_library().get(_key(win, "plank"))
    assert (it.tile_w, it.tile_h) == (2.0, 0.5)


# ---------------------------------------------------------------------------------------------- the exact size
@pytest.mark.parametrize("size, width", [((400, 200), 0.08), ((600, 200), 150.0), ((2000, 40), None),
                                         ((20, 1200), None), ((480, 270), None)])
def test_the_paint_has_the_exact_size_of_the_list(win, tmp_path, size, width):  # noqa: F811
    _file(tmp_path / "a.png", 1, size)
    house = _house(win)
    mid = _block(win)
    _pick(win, tmp_path / "a.png")
    if width is not None:
        assert win.set_own_picture_size(_key(win, "a"), width)
    want = pytest.approx((width or 3.0, (width or 3.0) * size[1] / size[0]), rel=1e-6)
    for hit in (_wall_hit(house), _roof_hit(house)):
        assert _click(win, hit) and _size(_on(win, hit)) == want
    assert _click(win, _roof_hit(house), ctrl=1, shift=1) and _size(_on(win, _roof_hit(house))) == want
    assert _click(win, _block_hit(mid)) and _shown_size(win, mid) == want
    win.use_paint_colour((178, 58, 44))
    assert win.sample_material(_wall_hit(house))  # Alt+click takes it with that size
    assert _click(win, _roof_hit(house)) and _size(_on(win, _roof_hit(house))) == want


def test_numbers_typed_in_the_tile_boxes_count(win, tmp_path):  # noqa: F811
    _file(tmp_path / "mosaic.png", 1, (400, 200))
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "mosaic.png")
    win.set_own_picture_size(_key(win, "mosaic"), 0.08)
    assert (win.mat_w.value(), win.mat_h.value()) == (0.1, 0.1)  # all the boxes can show
    win.mat_w.setValue(0.5)
    assert _click(win, _wall_hit(house)) and _size(_on(win, _wall_hit(house))) == (0.5, 0.1)
    win.mat_w.setValue(0.1)
    assert _click(win, _wall_hit(house)) and _size(_on(win, _wall_hit(house))) == (0.1, 0.1)
    _click_in_box(win, "mosaic")
    assert _click(win, _wall_hit(house)) and _size(_on(win, _wall_hit(house))) == (0.08, 0.04)
    win.choose_material("Brick")
    brick = win.t_w.value(), win.t_h.value()
    assert brick == (win.mat_w.value(), win.mat_h.value()) != (0.08, 0.04)


def test_the_number_the_box_shows_can_be_typed(win, tmp_path):  # noqa: F811
    from PySide6.QtTest import QTest

    _file(tmp_path / "mosaic.png", 1, (400, 400))
    win.set_mode("paint")
    _pick(win, tmp_path / "mosaic.png")
    win.set_own_picture_size(_key(win, "mosaic"), 0.08)
    for side in (win.mat_w, win.t_w):
        _click_in_box(win, "mosaic")
        assert (win.t_w.value(), win.t_h.value()) == (0.08, 0.08)
        side.selectAll()
        QTest.keyClicks(side, "0.10")  # it said so already, but now it is what the person wants
        assert (win.t_w.value(), win.t_h.value()) == (0.1, 0.1)


def test_a_damaged_size_in_the_list_is_not_painted(win, tmp_path):  # noqa: F811
    import json

    _file(tmp_path / "a.png", 1)
    win.set_mode("paint")
    _pick(win, tmp_path / "a.png")
    lib = win._user_material_library()
    index = lib.root / "index.json"
    data = json.loads(index.read_text(encoding="utf-8"))
    for bad in (float("nan"), float("inf"), 0, -1):
        data["items"][0].update(tile_w=bad, tile_h=bad)
        index.write_text(json.dumps(data), encoding="utf-8")
        lib.reload()
        _click_in_box(win, "a")
        assert (win.t_w.value(), win.t_h.value()) == (3.0, 3.0)


@pytest.mark.parametrize("size, low, high", [((40, 20), 0.01, 10000.0), ((4000, 1), 4.0, 10000.0),
                                             ((1, 4000), 0.01, 2.5)])
def test_size_offers_only_what_can_be_painted(win, tmp_path, size, low, high):  # noqa: F811
    _file(tmp_path / "a.png", 1, size)
    win.set_mode("paint")
    _pick(win, tmp_path / "a.png")
    key = _key(win, "a")
    with mock.patch.object(QtWidgets.QInputDialog, "getDouble", return_value=(0.0, False)) as ask:
        assert win.set_own_picture_size(key) is False
    text, (least, most) = ask.call_args.args[2], ask.call_args.args[4:6]
    assert (least, most) == pytest.approx((low, high)) and f"{low:g}" in text and f"{high:g}" in text.replace(",", "")
    was = win._user_material_library().get(key)
    for bad in (low / 2, high * 2, 0.0, -1.0):
        assert win.set_own_picture_size(key, bad) is False and "between" in win.statusBar().currentMessage()
    assert win._user_material_library().get(key) == was


# --------------------------------------------------------------------------------------------- the mark, the paint held
def _marked(win):  # noqa: F811
    return [i.toolTip().split(" · ")[0] for i in win._ptx_list.selectedItems()]


def test_the_mark_is_on_what_the_bucket_holds(win, tmp_path):  # noqa: F811
    _file(tmp_path / "mine.png", 1)
    prj = win.project
    house = _house(win)
    walls = [fk for fk, kind in prj.building_face_keys(house.id) if kind == "walls"]
    prj.set_face_texture(house.id, walls[0], _gradient(), 2.0, 2.0, "Old wall")
    win.set_mode("paint")
    south = dict(_wall_hit(house), face_key=walls[0])
    win.set_sample_pick_mode(True)
    assert _click(win, south)  # copied
    copy = ["Old wall (texture)"]
    assert _marked(win) == copy
    _pick(win, tmp_path / "mine.png")
    own = ["mine (your picture)"]
    assert _marked(win) == own
    win.set_mode("select")
    win.tool_actions["paint"].trigger()  # the Paint tool again
    assert _marked(win) == own and win._custom_texture[0] == "mine"
    prj.checkpoint()
    win._after_model_change()
    assert _marked(win) == own
    win.use_paint_colour((178, 58, 44))
    win._after_model_change()
    assert _marked(win) == []
    win._ptx_list.itemClicked.emit(win._ptx_list.item(0))
    assert _marked(win) == copy and win._custom_texture[0] == "Old wall"
    win._after_model_change()
    assert _marked(win) == copy
    win.use_no_texture()
    win._after_model_change()
    assert _marked(win) == []
    _click_in_box(win, "mine")
    bare = {"bid": house.id, "mid": None, "pos": np.array([5.0, 8.0, 2.0]), "normal": np.array([0.0, 1.0, 0.0]),
            "roof": False}
    assert win.sample_material(bare) and win._ig_default  # a plain wall copied: No texture is the paint
    assert _marked(win) == [] and win._ptx_none.isChecked()


def test_the_mark_goes_when_materials_colour_paints(win, tmp_path):  # noqa: F811
    _file(tmp_path / "mine.png", 1)
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "mine.png")
    assert _click(win, _wall_hit(house))

    def colour():
        with mock.patch.object(QtWidgets.QColorDialog, "getColor", return_value=QtGui.QColor(9, 8, 7)):
            win._pick_colour_material()
        assert win._ptx_colour_now() == (9, 8, 7)

    colour()
    assert _marked(win) == []
    assert win.sample_material(_wall_hit(house)) and _marked(win) == ["mine (texture)"]
    colour()
    assert _marked(win) == []
    win.use_no_texture()
    colour()
    assert not win._ptx_none.isChecked() and _marked(win) == []


def test_size_reaches_the_copies_of_the_picture(win, tmp_path):  # noqa: F811
    _file(tmp_path / "wide.png", 1, (40, 20), "RGBA")  # the copy has no see-through places
    _file(tmp_path / "other.png", 2, (40, 20))
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "wide.png", tmp_path / "other.png")
    south, roof, key = _wall_hit(house), _roof_hit(house), _key(win, "wide")
    assert _click(win, south) and win.sample_material(south)
    assert _marked(win) == ["wide (texture)"] and win._own_picture_held() is None
    win.set_own_picture_size(key, 1.0)
    assert _marked(win) == ["wide (texture)"]
    assert _click(win, roof) and _size(_on(win, roof)) == _size(_on(win, south)) == (1.0, 0.5)
    assert win._copied_texture.tile == (1.0, 0.5)  # Paste Texture
    _click_in_box(win, "other")
    win.set_own_picture_size(key, 0.04)
    assert (win.t_w.value(), win.t_h.value()) == (3.0, 1.5)  # another picture is held
    win._ptx_list.itemClicked.emit(win._ptx_list.item(_tips(win).index("wide (texture)")))
    assert _click(win, roof) and _size(_on(win, roof)) == (0.04, 0.02)
    win.set_own_picture_size(key, 0.08)  # held again, from the box
    assert _click(win, roof) and _size(_on(win, roof)) == (0.08, 0.04)


def test_size_leaves_a_whole_photo_and_a_map_that_are_held(win, tmp_path):  # noqa: F811
    a = _file(tmp_path / "site.png", 1, (40, 40))
    win.set_mode("paint")
    _pick(win, tmp_path / "site.png")
    key = _key(win, "site")
    whole = mtc.MapTextureSample(kind="material", label="Photo of site", image=a, tile=(2.0, 2.0), fit=True)
    ground = mtc.MapTextureSample(kind="projected_map", label="site.tif", image=a, tile=(5.0, 5.0),
                                  bounds=(0.0, 0.0, 5.0, 5.0))
    for sample in (whole, ground):
        win._activate_copied_sample(sample)
        held, tile = win._ptx_paint(), (win.t_w.value(), win.t_h.value())
        win.set_own_picture_size(key, 1.0 if sample is whole else 0.5)
        assert win._ptx_paint() is held and (win.t_w.value(), win.t_h.value()) == tile == sample.tile


def test_a_list_that_cannot_be_written_says_so(win, tmp_path, monkeypatch):  # noqa: F811
    from postterra_sketchmapper import user_materials as um

    _file(tmp_path / "brick.png", 1, (40, 20))
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "brick.png")
    assert _click(win, _wall_hit(house))
    lib, key, steps = win._user_material_library(), _key(win, "brick"), len(win.project._undo)
    was = lib.get(key)

    def locked(*_a):
        raise PermissionError(13, "Access is denied")

    with monkeypatch.context() as m:
        m.setattr(um.os, "replace", locked)
        for change in (lambda: win.set_own_picture_size(key, 1.0), lambda: win.remove_user_material(key)):
            win.statusBar().clearMessage()
            assert change() is False and "cannot be written" in win.statusBar().currentMessage()
            assert lib.get(key) == was and lib.item_path(key).is_file() and _tips(win) == ["brick (your picture)"]
    assert (win.t_w.value(), win.t_h.value()) == (3.0, 1.5) and len(win.project._undo) == steps
    assert win.set_own_picture_size(key, 1.0) and _size(_on(win, _wall_hit(house))) == (1.0, 0.5)
    assert win.remove_user_material(key) and not _tips(win)


@pytest.mark.parametrize("locked", ["list", "folder"])
@pytest.mark.parametrize("button", ["Own picture…", "Image…"])
def test_a_picture_that_cannot_be_kept_paints_all_the_same(win, tmp_path, monkeypatch, button, locked):  # noqa: F811
    from postterra_sketchmapper import user_materials as um

    _file(tmp_path / "brick.png", 1, (40, 20))
    house = _house(win)
    win.set_mode("paint")
    win.mat_w.setValue(1.2)
    win.mat_h.setValue(0.9)

    def no(*_a, **_k):
        raise PermissionError(13, "Access is denied")

    with monkeypatch.context() as m:
        m.setattr(um.os, "replace", no) if locked == "list" else m.setattr(um.shutil, "copy2", no)
        (_pick if button == "Own picture…" else _image_button)(win, tmp_path / "brick.png")
    said = win.statusBar().currentMessage()
    assert "Painting with brick" in said and "could not be kept for the next time" in said and "WinError" not in said
    assert "Errno" not in said and "choose a picture file" not in said
    assert _click(win, _wall_hit(house))
    shown = _on(win, _wall_hit(house))
    assert shown.name == "brick" and _size(shown) == ((3.0, 1.5) if button == "Own picture…" else (1.2, 0.9))
    assert not _tips(win) and _marked(win) == []
    assert not list(win._user_material_library().root.glob("brick*"))  # nothing half kept
    _pick(win, tmp_path / "brick.png")
    assert _tips(win) == ["brick (your picture)"]
    with monkeypatch.context() as m:  # it is there already: nothing has to be written
        m.setattr(um.os, "replace", no) if locked == "list" else m.setattr(um.shutil, "copy2", no)
        _pick(win, tmp_path / "brick.png")
    assert "could not be kept" not in win.statusBar().currentMessage() and _marked(win) == ["brick (your picture)"]


def test_size_says_when_nothing_painted_was_changed(win, tmp_path):  # noqa: F811
    _file(tmp_path / "a.png", 1, (40, 20))
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "a.png")
    win.set_own_picture_size(_key(win, "a"), 1.0)
    assert win.statusBar().currentMessage() == "a is now 1 × 0.5 m for what you paint next: nothing painted has changed"
    assert _click(win, _wall_hit(house))
    win.set_own_picture_size(_key(win, "a"), 2.0)
    assert win.statusBar().currentMessage() == "a is now 2 × 1 m on 1 face (Ctrl+Z to undo)"


def test_the_size_window_shows_the_name_as_it_is(win, tmp_path):  # noqa: F811
    _file(tmp_path / "brick & stone.png", 1, (40, 20))
    win.set_mode("paint")
    _pick(win, tmp_path / "brick & stone.png")
    with mock.patch.object(QtWidgets.QInputDialog, "getDouble", return_value=(1.0, False)) as asked:
        win.set_own_picture_size(_key(win, "brick & stone"))
    assert "“brick && stone”" in asked.call_args.args[2]  # a single & would be left out by Qt


def test_a_removed_copy_does_not_come_back(win, tmp_path):  # noqa: F811
    _file(tmp_path / "mine.png", 1)
    prj = win.project
    house = _house(win)
    walls = [fk for fk, kind in prj.building_face_keys(house.id) if kind == "walls"]
    prj.set_face_texture(house.id, walls[0], _gradient(), 2.0, 2.0, "Old wall")
    win.set_mode("paint")
    assert win.sample_material(dict(_wall_hit(house), face_key=walls[0]))
    _pick(win, tmp_path / "mine.png")
    win._ptx_remove(0)
    prj.checkpoint()
    win._after_model_change()
    win.tool_actions["paint"].trigger()
    assert _tips(win) == ["mine (your picture)"] == _marked(win)
    assert win.sample_material(dict(_wall_hit(house), face_key=walls[0]))  # copied again: there it is
    assert _tips(win) == ["Old wall (texture)", "mine (your picture)"] and win._ptx_list.currentRow() == 0


def test_picking_the_same_picture_again_shares_it(win, tmp_path):  # noqa: F811
    _file(tmp_path / "one.png", 1)
    _file(tmp_path / "two.png", 2)
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "one.png", tmp_path / "two.png")
    assert _click(win, _wall_hit(house))
    _click_in_box(win, "two")
    _click_in_box(win, "one")
    assert _click(win, _roof_hit(house))
    assert _on(win, _roof_hit(house)).image is _on(win, _wall_hit(house)).image


def test_a_picture_nothing_uses_is_let_go(tmp_path):
    import gc
    import weakref

    _file(tmp_path / "one.png", 1)
    lib = UserMaterialLibrary(tmp_path / "lib")
    key = lib.import_files([tmp_path / "one.png"]).items[0].key
    image = lib.load_picture(key)
    assert lib.load_picture(key) is image
    gone = weakref.ref(image)
    del image
    gc.collect()
    assert gone() is None and lib.load_picture(key).shape == (20, 40, 3)


def test_size_leaves_the_paint_held_and_the_tool(win, tmp_path):  # noqa: F811
    _file(tmp_path / "one.png", 1)
    _file(tmp_path / "two.png", 2)
    house = _house(win)
    win.set_mode("paint")
    _pick(win, tmp_path / "one.png", tmp_path / "two.png")
    assert _click(win, _wall_hit(house))
    one, two = _key(win, "one"), _key(win, "two")
    win.use_paint_colour((178, 58, 44))
    held = win._custom_texture
    win.set_own_picture_size(one, 1.0)
    assert win._custom_texture is held and win._ptx_colour_now() == (178, 58, 44) and _marked(win) == []
    assert _size(_on(win, _wall_hit(house))) == (1.0, 0.5)
    win.use_no_texture()
    win.set_own_picture_size(one, 1.5)
    assert win._ig_default and win._ptx_none.isChecked()
    win.choose_material("Brick")
    size = win.t_w.value(), win.t_h.value()
    win.set_own_picture_size(one, 1.6)
    assert win._current_material()[0] == "Brick" and (win.t_w.value(), win.t_h.value()) == size
    _click_in_box(win, "one")
    win.set_own_picture_size(two, 0.3)
    assert win._custom_texture[0] == "one" and win.t_w.value() == pytest.approx(1.6) and _marked(win)[0][:3] == "one"
    win.set_mode("select")
    win.set_own_picture_size(one, 1.7)
    assert win.click_mode == "select" and win.t_w.value() == pytest.approx(1.7)  # still held: at its new size


def _image_button(win, *paths):  # noqa: F811
    with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileNames", return_value=([str(p) for p in paths], "")):
        win._image_material()


def test_materials_image_paints_with_the_size_in_the_panel(win, tmp_path):  # noqa: F811
    _file(tmp_path / "brick.png", 1, (40, 20))
    _file(tmp_path / "other.png", 2, (40, 20))
    house = _house(win)
    win.set_mode("paint")
    win.mat_w.setValue(1.2)
    win.mat_h.setValue(0.9)
    _image_button(win, tmp_path / "brick.png")
    lib = win._user_material_library()
    assert (win.mat_w.value(), win.mat_h.value()) == (1.2, 0.9) and win._custom_texture[0] == "brick"
    assert _click(win, _wall_hit(house)) and _size(_on(win, _wall_hit(house))) == (1.2, 0.9)
    it = lib.get(_key(win, "brick"))
    assert (it.tile_w, it.tile_h) == (1.2, 0.9) and _marked(win) == ["brick (your picture)"]
    win.mat_w.setValue(2.0)
    _image_button(win, tmp_path / "brick.png")  # there already: its own size stays in the list
    assert _click(win, _wall_hit(house)) and _size(_on(win, _wall_hit(house))) == (2.0, 0.9)
    assert lib.get(_key(win, "brick")) == it
    _pick(win, tmp_path / "other.png")  # Own picture… starts at 3 m in its own shape
    assert (win.mat_w.value(), win.mat_h.value()) == (3.0, 1.5)
    win.set_own_picture_size(_key(win, "other"), 0.04)
    _image_button(win, tmp_path / "brick.png")  # what the panel shows counts
    assert _click(win, _wall_hit(house)) and _size(_on(win, _wall_hit(house))) == (0.1, 0.1)


def test_a_right_click_does_not_move_the_mark(win, tmp_path, monkeypatch):  # noqa: F811
    _file(tmp_path / "one.png", 1)
    _file(tmp_path / "two.png", 2)
    win.set_mode("paint")
    _pick(win, tmp_path / "one.png", tmp_path / "two.png")
    lst = win._ptx_list
    row = _tips(win).index("two (your picture)")
    choice = []

    class Menu(QtWidgets.QMenu):
        def exec(self, *_a):
            return next((x for x in self.actions() if x.text() == choice[-1]), None)

    monkeypatch.setattr(QtWidgets, "QMenu", Menu)
    monkeypatch.setattr(lst, "itemAt", lambda _pos: lst.item(row), raising=False)

    def right_click(chosen):
        choice.append(chosen)
        lst.setCurrentRow(row)  # Qt marks the picture under the mouse
        win._ptx_menu(lst.rect().center())

    right_click(None)
    assert _marked(win) == ["one (your picture)"] and win._custom_texture[0] == "one"
    monkeypatch.setattr(QtWidgets.QInputDialog, "getDouble", lambda *a, **k: (1.0, True))
    right_click("Size…")
    assert _marked(win) == ["one (your picture)"] and win._user_material_library().get(_key(win, "two")).tile_w == 1.0
    right_click("Paint with it")
    assert _marked(win) == ["two (your picture)"] and win._custom_texture[0] == "two"


def test_a_picture_that_is_too_large_says_so(win, tmp_path, monkeypatch):  # noqa: F811
    _file(tmp_path / "huge.png", 1, (60, 50))
    _file(tmp_path / "fine.png", 2, (10, 10))
    (tmp_path / "bad.png").write_bytes(b"no picture")
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)  # read up to twice this
    win.set_mode("paint")
    _pick(win, tmp_path / "huge.png")
    said = win.statusBar().currentMessage()
    assert "huge.png is too large" in said and "choose a picture file" not in said and win._ptx_list.count() == 0
    _pick(win, tmp_path / "bad.png")
    said = win.statusBar().currentMessage()
    assert "bad.png" in said and "choose a picture file" in said and "too large" not in said
    _pick(win, tmp_path / "huge.png", tmp_path / "fine.png", tmp_path / "bad.png")
    said = win.statusBar().currentMessage()
    assert "Painting with fine" in said and "huge.png is too large" in said and "1 unreadable" in said
    got = UserMaterialLibrary(tmp_path / "lib").import_files([tmp_path / "huge.png", tmp_path / "bad.png"])
    assert (got.added, got.failed, got.too_large) == (0, 2, ["huge.png"])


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
