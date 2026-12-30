"""A user, 29 December: "only the roof can take a texture": the photo of the map goes on walls again, whichever way it
is put there. Paint on a wall did it, for a map taken with a click; Paste Texture (Ctrl+Shift+V), a map taken with
Ctrl+Shift+C, the Satellite photo material and Surface: Walls all gave it to the roof, and a 3D model's walls got
stripes."""
from __future__ import annotations

from unittest import mock

import numpy as np
import pytest
from shapely.geometry import box

from test_map_texture_copy import _add_geotiff_ground_model, _box_part
from test_model_texture import _add_model

from postterra_sketchmapper import map_piece as mp
from postterra_sketchmapper import map_texture_copy as mtc
from postterra_sketchmapper import mapphoto
from postterra_sketchmapper.loaders import MeshPart

SOUTH, EAST, NORTH, WEST = (0.0, -1.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)
KUCHING = dict(lat=1.5533, lon=110.3592)


@pytest.fixture
def win(qapp, tmp_path):
    from postterra_sketchmapper.gui import MainWindow

    w = MainWindow()
    w.synchronous = True
    w._may_close = lambda *a: True
    w.gm = _add_geotiff_ground_model(w.project, tmp_path, lock_group=True)  # 40 x 40 m, four colours
    w.b = w.project.add_building(box(-8, -5, 8, 5), height=6.0, base_z=0.0)
    w.c = w.project.add_building(box(-8, 9, 8, 15), height=4.0, base_z=0.0)
    w.project.build_3d()
    w._after_model_change()
    w.bld_list.clearSelection()
    qapp.processEvents()
    yield w
    w.close()


def _on(b, normal=SOUTH):
    x0, y0, x1, y1 = b.polygon.bounds
    n = np.array(normal)
    mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2, b.base_z + 2.0])
    pos = mid + n * [(x1 - x0) / 2, (y1 - y0) / 2, 0.0]
    if n[2] > 0.5:
        pos[2] = b.roof_z
    return {"bid": b.id, "mid": None, "pos": pos, "normal": n, "obj": None, "cell": None, "part": None, "roof": False}


ROOF = (0.0, 0.0, 1.0)


def _map(w):
    return {"bid": None, "mid": w.gm.id, "pos": np.array([15.0, 15.0, 0.0]), "normal": np.array(ROOF), "obj": None,
            "cell": None, "part": 0, "roof": False, "face_key": None}


def _click(w, hit):
    iren = w.plotter.iren.interactor
    with mock.patch.object(w, "_model_hit", return_value=hit), mock.patch.object(w, "_alt_held", return_value=False), \
            mock.patch.object(iren, "GetControlKey", return_value=0), \
            mock.patch.object(iren, "GetShiftKey", return_value=0):
        return w._paint_click(100, 100)


def _paste(w, hit, over=True, **kw):
    """Ctrl+Shift+V with the mouse at *hit* (over: on the 3D view, else on a panel)."""
    w._last_mouse = (100, 100)
    with mock.patch.object(w, "_model_hit", return_value=hit), \
            mock.patch.object(w, "_mouse_over_view", return_value=over):
        return w.paste_texture_to_selection(**kw)


def _take_with_a_click(w):
    w.set_mode("select")
    w.tool_actions["paint"].trigger()
    assert _click(w, _map(w)) and w.map_piece_active()
    w.set_mode("select")


def _take_with_ctrl_shift_c(w):
    w.selected_models = {w.gm.id}
    assert w.copy_texture_from_selection()
    w.selected_models = set()


def _worn(w, b, kind=None) -> dict:
    """{face key: its own or its surface's texture} of building *b*'s faces that wear one."""
    prj = w.project
    out = {}
    for fk, k in prj.building_face_keys(b.id):
        tex = prj.face_texture_at(b.id, face_key=fk)
        if tex is not None and kind in (None, k):
            out[fk] = tex
    return out


def _is_a_picture(tex) -> bool:
    """Does the texture change both along the wall and up it (the four colours of the photo, not stripes)?"""
    img = np.asarray(tex.image)[..., :3].astype(int)
    h, w = img.shape[:2]
    a, b, c = img[h // 4, w // 4], img[h // 4, 3 * w // 4], img[3 * h // 4, w // 4]
    return bool(np.abs(a - b).max() > 40 and np.abs(a - c).max() > 40)


def _walls(w, b) -> list:
    return [fk for fk, k in w.project.building_face_keys(b.id) if k == "walls"]


# --------------------------------------------------------------------------- Paste Texture (Ctrl+Shift+V)
@pytest.mark.parametrize("take", [_take_with_a_click, _take_with_ctrl_shift_c])
def test_paste_with_nothing_chosen_goes_on_the_wall_under_the_mouse(win, take):
    take(win)
    win.bld_list.clearSelection()
    steps = len(win.project._undo)
    assert _paste(win, _on(win.b))
    worn = _worn(win, win.b)
    fk = win.project.face_key_at(win.b.id, _on(win.b)["pos"], np.array(SOUTH))
    assert list(worn) == [fk] and mp.is_pinned(worn[fk]) and _is_a_picture(worn[fk])
    assert not _worn(win, win.c) and len(win.project._undo) == steps + 1
    assert "wall" in win.statusBar().currentMessage()
    win.undo()
    assert not _worn(win, win.b)


@pytest.mark.parametrize("take", [_take_with_a_click, _take_with_ctrl_shift_c])
def test_paste_on_chosen_houses_goes_on_all_their_walls_when_the_mouse_is_on_a_wall_of_one(win, take):
    take(win)
    win._set_selection({win.b.id, win.c.id}, set())
    steps = len(win.project._undo)
    assert _paste(win, _on(win.b, EAST))
    for b in (win.b, win.c):
        worn = _worn(win, b)
        assert sorted(worn) == sorted(_walls(win, b))
        assert len({id(np.asarray(t.image)) for t in worn.values()}) == 1  # one picture for all walls of a house
    assert all(_is_a_picture(t) for t in _worn(win, win.b).values()) and len(win.project._undo) == steps + 1
    win.undo()
    assert not _worn(win, win.b) and not _worn(win, win.c)


@pytest.mark.parametrize("where, over", [(ROOF, True), (SOUTH, False)])
def test_paste_still_goes_on_the_roof_with_the_mouse_on_the_roof_or_on_a_panel(win, where, over):
    _take_with_a_click(win)
    win._set_selection({win.b.id}, set())
    assert _paste(win, _on(win.b, where), over=over)
    assert _worn(win, win.b, "roof") and not _worn(win, win.b, "walls")


def test_paste_on_a_chosen_house_does_not_mind_a_wall_of_another_one(win):
    _take_with_a_click(win)
    win._set_selection({win.b.id}, set())
    assert _paste(win, _on(win.c))
    assert _worn(win, win.b, "roof") and not _worn(win, win.b, "walls") and not _worn(win, win.c)


def test_a_material_is_pasted_on_the_wall_too(win):
    win.choose_material("Brick")
    size = win.t_w.value(), win.t_h.value()
    win._copied_texture = win._sample_from_current_bucket("Brick")
    win.bld_list.clearSelection()
    assert _paste(win, _on(win.b))
    (tex,) = _worn(win, win.b).values()
    assert tex.name == "Brick" and (tex.tile_w, tex.tile_h) == pytest.approx(size)
    win._set_selection({win.b.id}, set())
    assert _paste(win, _on(win.b))
    assert sorted(_worn(win, win.b)) == sorted(_walls(win, win.b))


@pytest.mark.parametrize("arg, kind", [("roof", "roof"), ("wall", "walls"), ("walls", "walls")])
def test_the_typed_command_does_as_it_says(win, arg, kind):
    _take_with_a_click(win)
    win._set_selection({win.b.id}, set())
    win._last_mouse = (100, 100)
    here = _on(win.b, SOUTH if kind == "roof" else ROOF)  # the mouse is on the other one
    with mock.patch.object(win, "_model_hit", return_value=here), \
            mock.patch.object(win, "_mouse_over_view", return_value=True):
        win._cmd_pastetex(arg)
    assert {win.project._face_key_kind(win.b.id, fk) for fk in _worn(win, win.b)} == {kind}


def test_with_nothing_copied_the_satellite_photo_chosen_goes_on_the_wall(win):
    win.choose_material("Satellite photo")
    win.set_mode("select")
    win.bld_list.clearSelection()
    assert _paste(win, _on(win.b))
    (tex,) = _worn(win, win.b).values()
    assert _is_a_picture(tex)


def test_3d_models_chosen_with_the_house_take_it_too(win):
    m = _model(win, [_box_part(10, -4, 16, 4)])
    for take in (_take_with_a_click, _take_with_ctrl_shift_c, lambda w: w.choose_material("Brick")):
        take(win)
        if win.t_source.currentText() == "Brick":
            win._copied_texture = win._sample_from_current_bucket("Brick")
        win._set_selection({win.b.id}, {m.id})
        steps = len(win.project._undo)
        assert _paste(win, _on(win.b))
        assert len(_worn(win, win.b, "walls")) == 4 and win.project.model(m.id).parts[0].image is not None
        assert len(win.project._undo) == steps + 1
        win.undo()
        assert not _worn(win, win.b) and win.project.model(m.id).parts[0].image is None


def test_a_locked_house_keeps_its_walls_and_no_undo_step_is_left(win):
    _take_with_a_click(win)
    g = win.project.make_group([win.b.id], [], name="held")
    win.project.set_group_locked(g.id, True)
    win._set_selection({win.b.id}, set())
    steps = len(win.project._undo)
    assert not _paste(win, _on(win.b))
    assert not _worn(win, win.b) and len(win.project._undo) == steps
    assert "locked" in win.statusBar().currentMessage()


# --------------------------------------------------------------------------- the Paint Bucket
def test_paint_on_a_wall_with_a_map_taken_with_ctrl_shift_c(win):
    _take_with_ctrl_shift_c(win)
    win.set_mode("paint")
    steps = len(win.project._undo)
    assert _click(win, _on(win.b, WEST))
    worn = _worn(win, win.b)
    assert len(worn) == 1 and _is_a_picture(*worn.values()) and len(win.project._undo) == steps + 1
    assert _click(win, _on(win.b, ROOF))  # and the roof as before
    assert _worn(win, win.b, "roof") and len(_worn(win, win.b, "walls")) == 1


def _satellite(w, plate):
    """The Satellite photo of the place: laid on the ground (*plate*), else only to be had from the internet."""
    prj = w.project
    prj.models.remove(w.gm)
    prj.set_location(**KUCHING)
    img = np.full((200, 200, 3), 90, np.uint8)
    img[:, 100:, 0], img[100:, :, 1] = 220, 220  # another colour east of 0,0, and another one south of it
    photo = mapphoto.MapPhoto(img, (-50.0, -50.0, 50.0, 50.0), "satellite")
    asked = []

    def fetch(bounds, source, done, what=""):
        asked.append((bounds, source))
        done(photo)

    w.fetch_map_photo = fetch
    if plate:
        mapphoto.apply_map_photo(prj, {}, "Satellite photo", (photo, 0.0))
        w._after_model_change()
    return asked


@pytest.mark.parametrize("plate", [True, False])
def test_the_satellite_photo_material_goes_on_the_wall_clicked(win, plate):
    asked = _satellite(win, plate)
    win.choose_material("Satellite photo")
    win.set_mode("paint")
    steps = len(win.project._undo)
    assert _click(win, _on(win.b))
    (tex,) = _worn(win, win.b).values()
    assert _is_a_picture(tex) and not _worn(win, win.b, "roof") and len(win.project._undo) == steps + 1
    assert len(asked) == (0 if plate else 1)


@pytest.mark.parametrize("target, kinds", [("walls", {"walls"}), ("roof", {"roof"}), ("all", {"walls", "roof"})])
@pytest.mark.parametrize("photo", ["tif", "plate", "internet"])
def test_surface_material_puts_the_map_where_it_says(win, target, kinds, photo):
    if photo != "tif":
        _satellite(win, photo == "plate")
    win.choose_material("Satellite photo")
    win.t_scope.setCurrentIndex(win.t_scope.findData("all"))
    win.t_target.setCurrentIndex(win.t_target.findData(target))
    steps = len(win.project._undo)
    win.apply_surface_from_ui()
    for b in (win.b, win.c):
        assert {win.project._face_key_kind(b.id, fk) for fk in _worn(win, b)} == kinds
        assert len(_worn(win, b, "walls")) == (4 if "walls" in kinds else 0)
    assert len(win.project._undo) == steps + 1
    win.undo()
    assert not _worn(win, win.b) and not _worn(win, win.c)


def test_a_closed_group_takes_it_on_its_walls(win):
    _take_with_ctrl_shift_c(win)
    prj = win.project
    prj.make_group([win.b.id, win.c.id], [], name="yard")
    mine = prj.set_face_texture(win.c.id, _walls(win, win.c)[0], np.full((4, 4, 3), 90, np.uint8), 1.0, 1.0, "Mine")
    win._after_model_change()
    win.set_mode("paint")
    steps = len(prj._undo)
    assert _click(win, _on(win.b))
    assert sorted(_worn(win, win.b)) == sorted(_walls(win, win.b)) and len(prj._undo) == steps + 1
    worn = _worn(win, win.c)
    assert sorted(worn) == sorted(_walls(win, win.c)) and worn[_walls(win, win.c)[0]] is mine  # its own paint stays


# --------------------------------------------------------------------------- walls with nothing over them
def test_a_house_without_a_roof_or_a_floor_takes_it_on_a_wall(win):
    prj = win.project
    T = mp.face_triangles(prj, win.b.id, _walls(win, win.b))
    sample = mtc.sample_from_ground_model(win.gm)
    with mock.patch.object(prj, "building_face_keys", return_value=[(k, "walls") for k in _walls(win, win.b)]):
        piece = mp.piece_for_face(prj, win.b.id, _walls(win, win.b)[:1], sample)
    assert len(T) == 8 and _is_a_picture(piece)


# --------------------------------------------------------------------------- 3D models
def _sides(part, W):
    """The normals (n, 3) and the uv (n, 3, 2) of the triangles of *part* that stand up, at world points *W*."""
    T = W[part.faces]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n /= np.linalg.norm(n, axis=1)[:, None]
    up = np.abs(n[:, 2]) < 0.4
    return n[up], T[up], np.asarray(part.uv)[part.faces][up]


def _model(w, parts, turn=0.0):
    m = _add_model(w.project, "Crate", parts)
    c, s = np.cos(turn), np.sin(turn)
    m.matrix[:2, :2] = [[c, -s], [s, c]]
    w._after_model_change()
    return m


@pytest.mark.parametrize("turn", [0.0, 0.4, np.pi / 4, 2.0])
def test_the_walls_of_a_3d_model_show_the_photo_and_not_stripes(win, turn):
    m = _model(win, [_box_part(-9, -6, 9, 6, 0.0, 5.0)], turn)
    before = m.parts[0]
    assert mtc.apply_sample_to_model(win.project, m.id, mtc.sample_from_ground_model(win.gm), all_parts=True)
    part, W = m.parts[0], np.asarray(m.world_parts()[0][1])
    n, T, uv = _sides(part, W)
    assert len(n) == 8
    assert np.allclose(uv[..., 1], T[..., 2] / 5.0)  # up the wall, up the photo
    for k in range(8):  # and along the wall, along the photo
        assert np.ptp(uv[k, :, 0]) > 0.3
    x0, y0, x1, y1 = mtc._model_xy_bounds(m)
    flat = W[part.faces[np.abs(np.cross(*(W[part.faces][:, i] - W[part.faces][:, 0] for i in (1, 2)))[:, 2]) > 1]]
    got = np.asarray(part.uv)[part.faces[np.abs(np.cross(*(W[part.faces][:, i] - W[part.faces][:, 0]
                                                           for i in (1, 2)))[:, 2]) > 1]]
    assert np.allclose(got[..., 0], (flat[..., 0] - x0) / (x1 - x0))  # the top: right over its place, as before
    assert np.allclose(got[..., 1], (flat[..., 1] - y0) / (y1 - y0))
    from postterra_sketchmapper import design_materials as dm
    assert dm._same_triangles(part, before) and dm.unpainted(part) is before  # drawn as it was: no triangle less
    size = len(part.vertices)
    assert mtc.apply_sample_to_model(win.project, m.id, mtc.sample_from_ground_model(win.gm), all_parts=True)
    assert len(m.parts[0].vertices) == size  # painted again: it does not grow


def test_a_flat_3d_model_keeps_its_points(win):
    V = np.array([[-5, -5, 1], [5, -5, 1], [5, 5, 1], [-5, 5, 1]], float)
    m = _model(win, [MeshPart(vertices=V, faces=np.array([[0, 1, 2], [0, 2, 3]]), color=(9, 9, 9))])
    assert mtc.apply_sample_to_model(win.project, m.id, mtc.sample_from_ground_model(win.gm), all_parts=True)
    assert m.parts[0].vertices is V and np.allclose(m.parts[0].uv, [[0, 0], [1, 0], [1, 1], [0, 1]])


def _sheet(x0, x1, y, h=4.0):
    V = np.array([[x0, y, 0], [x1, y, 0], [x1, y, h], [x0, y, h]], float)
    return MeshPart(vertices=V, faces=np.array([[0, 1, 2], [0, 2, 3]]), color=(200, 200, 200))


def test_a_part_that_is_one_wall_takes_the_photo_of_the_models_place(win):
    m = _model(win, [_box_part(-9, -6, 9, 6, 0.0, 0.2), _sheet(-9, 9, -6)])
    assert mtc.apply_sample_to_model(win.project, m.id, mtc.sample_from_ground_model(win.gm), part_index=1)
    assert m.parts[0].image is None and _is_a_picture(m.parts[1])
    alone = _model(win, [_sheet(-9, 9, 0.0)])  # nothing else to take the place from: a square round the wall
    assert mtc.apply_sample_to_model(win.project, alone.id, mtc.sample_from_ground_model(win.gm), all_parts=True)
    assert _is_a_picture(alone.parts[0])
