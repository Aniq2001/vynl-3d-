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

    def fetch(bounds, source, done, what="", again=None):
        asked.append((bounds, source))
        w._map_photos[(source, w._map_place_key())] = photo  # (kept, as the real one does)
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


# --------------------------------------------------------------------------- closed groups
def _group(w, mids=()):
    w.project.make_group([w.b.id, w.c.id], list(mids), name="yard")
    w._after_model_change()


def _on_model(m):
    x0, y0, x1, _y1 = mtc._model_xy_bounds(m)
    return {"bid": None, "mid": m.id, "pos": np.array([(x0 + x1) / 2, y0, 2.0]), "normal": np.array(SOUTH),
            "obj": None, "cell": None, "part": 0, "roof": False, "face_key": None}


@pytest.mark.parametrize("way", ["click", "paste", "paste chosen", "surface"])
def test_the_satellite_photo_goes_on_the_walls_of_a_closed_group(win, way):
    _group(win)
    win.choose_material("Satellite photo")
    steps = len(win.project._undo)
    with mock.patch.object(win, "error") as error:
        if way == "click":
            win.set_mode("paint")
            assert _click(win, _on(win.b))
        elif way == "surface":
            win.t_scope.setCurrentIndex(win.t_scope.findData("all"))
            win.t_target.setCurrentIndex(win.t_target.findData("walls"))
            win.apply_surface_from_ui()
        else:
            win.set_mode("select")
            win._set_selection({win.b.id, win.c.id} if way == "paste chosen" else set(), set())
            assert _paste(win, _on(win.b))
    assert not error.called and len(win.project._undo) == steps + 1
    assert _worn(win, win.b, "walls") and not _worn(win, win.b, "roof")
    if way != "paste":
        assert sorted(_worn(win, win.b)) == sorted(_walls(win, win.b)) and _worn(win, win.c, "walls")


@pytest.mark.parametrize("take", [None, _take_with_ctrl_shift_c])
def test_a_model_in_a_closed_group_keeps_its_own_colour(win, take):
    plain, red = (_model(win, [_box_part(x, -4, x + 4, 4, color=None)]) for x in (10, 15))
    red.color = (200, 30, 30)
    if take is None:
        win.choose_material("Satellite photo")
    else:
        take(win)
    _group(win, [plain.id, red.id])
    win.set_mode("paint")
    assert _click(win, _on(win.b))
    assert _worn(win, win.b, "walls") and _worn(win, win.c, "walls")
    plain, red = win.project.model(plain.id), win.project.model(red.id)
    assert plain.parts[0].image is not None and red.parts[0].image is None and tuple(red.color) == (200, 30, 30)


def test_a_group_with_all_its_walls_painted_says_so(win):
    _take_with_ctrl_shift_c(win)
    _group(win)
    win.set_mode("paint")
    assert _click(win, _on(win.b))
    for name in ("copied", "Satellite photo"):
        if name != "copied":
            win.choose_material(name)
            win.set_mode("paint")
        steps, before = len(win.project._undo), _worn(win, win.b)
        win.statusBar().showMessage("")
        with mock.patch.object(win, "error") as error:
            _click(win, _on(win.b))
        assert "own material" in win.statusBar().currentMessage() and not error.called
        assert len(win.project._undo) == steps and _worn(win, win.b) == before


@pytest.mark.parametrize("copied", ["map", "piece", "Brick", "Satellite photo"])
def test_a_3d_model_chosen_with_a_locked_house_takes_it_alone(win, copied):
    m = _model(win, [_box_part(10, -4, 16, 4)])
    if copied == "map":
        _take_with_a_click(win)
    elif copied == "piece":
        win.take_map_piece(mp.MapPiece(np.full((6, 6, 3), 90, np.uint8), (0.0, 0.0, 6.0, 6.0), "Map piece", "the map"))
    else:
        win.choose_material(copied)
        if copied == "Brick":
            win._copied_texture = win._sample_from_current_bucket("Brick")
    win.project.set_group_locked(win.project.make_group([win.b.id], [], name="held").id, True)
    win._after_model_change()
    win.set_mode("select")
    win._set_selection({win.b.id}, {m.id})
    steps = len(win.project._undo)
    assert _paste(win, _on(win.b))
    assert not _worn(win, win.b) and win.project.model(m.id).parts[0].image is not None
    assert len(win.project._undo) == steps + 1


def test_really_locked_walls_are_refused(win):
    g = win.project.make_group([win.b.id], [], name="held")
    win.project.set_group_locked(g.id, True)
    with mock.patch.object(win, "error") as error:
        assert not win.paint_walls_from_map({win.b.id: _walls(win, win.b)}, "satellite")
    assert "lock" in error.call_args[0][0] and not _worn(win, win.b)


# --------------------------------------------------------------------------- each house the photo of its own place
def _two_photos(w, tmp_path):
    """The photo of w.b's and w.c's place gone; one TIF south of y = 7 (red with a dark half), one north of it."""
    prj = w.project
    prj.models.remove(w.gm)
    for name, y0, y1, rgb in (("south", -20, 7, (200, 30, 30)), ("north", 7, 40, (30, 30, 200))):
        img = np.full((80, 80, 3), rgb, np.uint8)
        img[:, 40:] //= 2
        _add_geotiff_ground_model(prj, tmp_path, name=f"{name}.tif", img=img, lock_group=True,
                                  corners=np.array([[-20, y1], [20, y1], [20, y0], [-20, y0]], float))
    w._after_model_change()


def _colour(tex) -> str:
    r, _g, b = np.asarray(tex.image)[..., :3].reshape(-1, 3).mean(axis=0)
    return "south" if r > 2 * b else "north" if b > 2 * r else "neither"


@pytest.mark.parametrize("way", ["walls", "all", "paste"])
def test_houses_on_two_photos_each_take_their_own(win, tmp_path, way):
    _two_photos(win, tmp_path)
    win.choose_material("Satellite photo")
    steps = len(win.project._undo)
    if way == "paste":
        win.set_mode("select")
        win._set_selection({win.b.id, win.c.id}, set())
        assert _paste(win, _on(win.b))
    else:
        win.t_scope.setCurrentIndex(win.t_scope.findData("all"))
        win.t_target.setCurrentIndex(win.t_target.findData(way))
        win.apply_surface_from_ui()
    assert {_colour(t) for t in _worn(win, win.b, "walls").values()} == {"south"}
    assert {_colour(t) for t in _worn(win, win.c, "walls").values()} == {"north"}
    assert len(_worn(win, win.b, "walls")) == len(_worn(win, win.c, "walls")) == 4
    assert len(win.project._undo) == steps + 1


def test_a_house_beside_the_photo_takes_the_satellite_photo_as_its_roof_does(win, tmp_path):
    asked = _satellite(win, plate=False)
    img = np.full((40, 40, 3), (200, 30, 30), np.uint8)
    _add_geotiff_ground_model(win.project, tmp_path, name="south.tif", img=img, lock_group=True,
                              corners=np.array([[-20, 7], [20, 7], [20, -20], [-20, -20]], float))
    win._after_model_change()
    walls = {b.id: _walls(win, b) for b in (win.b, win.c)}
    assert win.paint_walls_from_map(walls, "satellite") and len(asked) == 1
    for b in (win.b, win.c):
        assert {t.name.split(" of its")[0] for t in _worn(win, b).values()} == {"Satellite photo"}


# --------------------------------------------------------------------------- the internet's photo
class _Tiles:
    """Stands in for the map servers; *hold*: the tiles come when send() is called."""

    def __init__(self, hold=False):
        self.hold, self.waiting, self.keys = hold, [], []

    def tile(self, key, url, done):
        import io

        from PIL import Image

        self.keys.append(key)
        c, r = np.meshgrid(np.arange(256), np.arange(256))
        img = np.dstack([c, r, np.full((256, 256), 90)]).astype(np.uint8)
        buf = io.BytesIO()
        Image.fromarray(img).save(buf, format="PNG")
        if self.hold:
            self.waiting.append(lambda: done(buf.getvalue(), False))
        else:
            done(buf.getvalue(), False)

    def send(self):
        while self.waiting:
            self.waiting.pop(0)()

    def get(self, url, done):
        done(None, True)

    def keep_only(self, keys):
        return []

    def stop(self):
        pass


def _online(w, hold=False):
    w.project.models.remove(w.gm)
    w.project.set_location(**KUCHING)
    w._after_model_change()
    w.map_fetcher = _Tiles(hold)
    w.choose_material("Satellite photo")
    w.set_mode("paint")
    return w.map_fetcher


def _plain_share(w, tex) -> float:
    img = np.asarray(tex.image)[..., :3].astype(int)
    return float((np.abs(img - np.array(mtc.plain_colour(w.project, "roof"))).max(axis=-1) <= 1).mean())


def test_a_house_with_wide_eaves_gets_a_photo_without_a_white_frame_and_asks_once(win):
    from postterra_sketchmapper.roofs import RoofSpec

    win.project.set_roof(win.b.id, RoofSpec("hip", overhang=2.5))
    tiles = _online(win)
    assert _click(win, _on(win.b))
    n = len(tiles.keys)
    (tex,) = _worn(win, win.b, "walls").values()
    assert n and _plain_share(win, tex) == 0.0
    assert _click(win, _on(win.b, WEST)) and len(tiles.keys) == n
    assert len([1 for t in _worn(win, win.b).values() if "Satellite" in t.name]) == 2


def test_walls_and_roof_with_wide_eaves_is_one_step_from_one_photo(win):
    from postterra_sketchmapper.roofs import RoofSpec

    win.project.set_roof(win.b.id, RoofSpec("hip", overhang=2.5))
    tiles = _online(win, hold=True)
    win.t_scope.setCurrentIndex(win.t_scope.findData("all"))
    win.t_target.setCurrentIndex(win.t_target.findData("all"))
    steps = len(win.project._undo)
    win.apply_surface_from_ui()
    tiles.send()
    assert not win.map_paint_busy and not tiles.waiting and len(win.project._undo) == steps + 1
    for b in (win.b, win.c):
        assert _worn(win, b, "roof") and len(_worn(win, b, "walls")) >= 4
        assert all(_plain_share(win, t) == 0.0 for t in _worn(win, b, "walls").values())
    win.undo()
    assert not _worn(win, win.b) and not _worn(win, win.c)


@pytest.mark.parametrize("second", ["wall", "roof"])
def test_a_click_before_the_tiles_of_the_last_one_have_come_loses_neither(win, second):
    tiles = _online(win, hold=True)
    assert _click(win, _on(win.b)) and _click(win, _on(win.b, WEST if second == "wall" else ROOF))
    assert _click(win, _on(win.c, EAST))
    assert not _worn(win, win.b) and not _worn(win, win.c)
    for _ in range(6):
        tiles.send()
    assert not win.map_paint_busy
    assert len(_worn(win, win.b, "walls")) == (2 if second == "wall" else 1) and len(_worn(win, win.c, "walls")) == 1
    assert bool(_worn(win, win.b, "roof")) == (second == "roof")


def test_the_same_wall_clicked_twice_while_waiting_is_painted_once(win):
    tiles = _online(win, hold=True)
    steps = len(win.project._undo)
    assert _click(win, _on(win.b)) and _click(win, _on(win.b))
    for _ in range(3):
        tiles.send()
    assert len(_worn(win, win.b)) == 1 and len(win.project._undo) == steps + 1


def test_the_map_under_the_design_may_come_between_two_clicks(win):
    """Both kept a note called _map_again on the window: "'bool' object is not subscriptable"."""
    tiles = _online(win, hold=True)
    assert _click(win, _on(win.b))
    win.map_wanted, win._map_job = True, True  # it is on its way as well,
    win._map_check()  # and is asked for once more
    win._map_job = None
    assert _click(win, _on(win.b, WEST))
    for _ in range(4):
        tiles.send()
    assert len(_worn(win, win.b, "walls")) == 2 and not win.map_paint_busy


@pytest.mark.parametrize("first", ["model", "match", "roofs"])
def test_no_way_to_ask_for_the_photo_is_dropped_by_the_next_click(win, first):
    m = _model(win, [_box_part(10, -4, 16, 4)])
    tiles = _online(win, hold=True)
    steps = len(win.project._undo)
    if first == "model":
        assert _click(win, _on_model(m))
    else:
        win._set_selection({win.b.id}, set())
        assert (win.retexture_selected_from_map if first == "match" else win.paint_roofs_from_map)()
    if first == "roofs":
        win._set_selection({win.c.id}, set())
        assert win.paint_roofs_from_map()
    assert _click(win, _on(win.c))
    for _ in range(4):
        tiles.send()
    assert not win.map_paint_busy and len(win.project._undo) == steps + (3 if first == "roofs" else 2)
    assert _worn(win, win.c, "walls") and bool(_worn(win, win.c, "roof")) == (first == "roofs")
    assert bool(_worn(win, win.b, "roof")) == (first != "model")
    assert (win.project.model(m.id).parts[0].image is not None) == (first == "model")


def test_the_map_the_last_click_laid_on_the_ground_stays(win):
    """It is what the roofs over it show: a click that had to wait would leave the last one's roof without a photo."""
    far = win.project.add_building(box(60, -5, 76, 5), height=6.0, base_z=0.0)
    win.project.build_3d()
    tiles = _online(win, hold=True)
    for b in (win.b, far):
        win._set_selection({b.id}, set())
        assert win.paint_roofs_from_map(ground=True)
    for _ in range(4):
        tiles.send()
    for b in (win.b, far):
        ((_fk, tex),) = _worn(win, b, "roof").items()
        assert _plain_share(win, tex) == 0.0
    (plate,) = [m for m in win.project.models if str(m.source).startswith(mapphoto.SOURCE_PREFIX)]
    x0, _y0, x1, _y1 = mtc._model_xy_bounds(plate)
    assert x0 < 60 and x1 > 76


def test_a_house_deleted_while_its_roof_waits_for_the_photo_is_not_called_locked(win):
    tiles = _online(win, hold=True)
    assert _click(win, _on(win.b, ROOF)) and _click(win, _on(win.c, ROOF))
    win.project.remove_buildings([win.b.id])
    win._after_model_change()
    with mock.patch.object(win, "error") as error:
        for _ in range(4):
            tiles.send()
    assert not error.called and _worn(win, win.c, "roof") and not win.map_paint_busy


@pytest.mark.parametrize("first", ["model", "match", "wall"])
def test_opening_another_file_forgets_the_photos_still_on_their_way(win, first, tmp_path):
    m = _model(win, [_box_part(10, -4, 16, 4)])
    tiles = _online(win, hold=True)
    win.project.save(tmp_path / "other.ptsm")
    if first == "match":
        win._set_selection({win.b.id}, {m.id})
        assert win.retexture_selected_from_map()
    else:
        assert _click(win, _on_model(m) if first == "model" else _on(win.b))
    win.open_project(str(tmp_path / "other.ptsm"))
    prj = win.project
    for _ in range(4):
        tiles.send()
    assert not win.map_paint_busy and not prj._undo
    assert not prj.building_textures.get(win.b.id) and not prj.building_face_textures.get(win.b.id)
    assert prj.model(m.id).parts[0].image is None


def test_new_scene_forgets_the_photos_still_on_their_way(win):
    tiles = _online(win, hold=True)
    assert _click(win, _on(win.b)) and _click(win, _on(win.c))
    win.new_scene()
    b = win.project.add_building(box(-8, -5, 8, 5), height=6.0, base_z=0.0)
    win.project.build_3d()
    win._after_model_change()
    steps = len(win.project._undo)
    with mock.patch.object(win, "error") as error:
        for _ in range(4):
            tiles.send()
    assert not error.called and not win.map_paint_busy and not _worn(win, b) and len(win.project._undo) == steps
    win.project.set_location(**KUCHING)
    win.choose_material("Satellite photo")
    win.set_mode("paint")
    assert _click(win, _on(b))
    tiles.send()
    assert len(_worn(win, b, "walls")) == 1


def test_a_photo_that_comes_after_another_design_was_opened_paints_nothing_there(win):
    from postterra_sketchmapper.project import Project

    tiles = _online(win, hold=True)
    assert _click(win, _on(win.b))
    other = Project()
    b = other.add_building(box(50, 50, 60, 60), height=5.0, base_z=0.0)
    other.build_3d()
    win.project, steps = other, len(other._undo)
    tiles.send()
    assert not other.building_face_textures and not other.building_textures and len(other._undo) == steps
    assert b.id == win.b.id


def test_a_house_moved_away_before_the_photo_came_gets_no_empty_picture(win):
    tiles = _online(win, hold=True)
    assert _click(win, _on(win.b))
    win.project.move_items([win.b.id], [], 300.0, 0.0)
    steps = len(win.project._undo)
    tiles.send()
    assert not _worn(win, win.b) and len(win.project._undo) == steps
    assert "moved" in win.statusBar().currentMessage()


@pytest.mark.parametrize("photo", ["tif", "internet"])
def test_a_3d_model_chosen_with_the_house_takes_the_satellite_photo_too(win, photo):
    m = _model(win, [_box_part(10, -4, 16, 4)])
    if photo == "internet":
        _online(win)
    win.choose_material("Satellite photo")
    win.set_mode("select")
    win._set_selection({win.b.id}, {m.id})
    steps = len(win.project._undo)
    assert _paste(win, _on(win.b))
    assert len(_worn(win, win.b, "walls")) == 4 and win.project.model(m.id).parts[0].image is not None
    assert len(win.project._undo) == steps + 1 and "3D model" in win.statusBar().currentMessage()


# --------------------------------------------------------------------------- what was copied stays what it is
@pytest.mark.parametrize("where", [SOUTH, ROOF])
def test_a_copied_map_is_still_the_map_after_another_material_was_chosen(win, where):
    _take_with_a_click(win)
    win._set_selection({win.b.id}, set())
    kind = "walls" if where == SOUTH else "roof"
    assert _paste(win, _on(win.b, where))
    want = _worn(win, win.b, kind)
    win.undo()
    win.choose_material("Brick")
    win.set_mode("select")
    win._set_selection({win.b.id}, set())
    assert _paste(win, _on(win.b, where))
    got = _worn(win, win.b, kind)
    assert got.keys() == want.keys()
    for fk, tex in got.items():
        assert np.array_equal(tex.image, want[fk].image) and tex.pinned == want[fk].pinned


@pytest.mark.parametrize("where", [SOUTH, ROOF])
@pytest.mark.parametrize("other", [True, False])
def test_a_piece_cut_out_of_the_map_goes_on_the_house_and_the_3d_model_chosen(win, where, other):
    m = _model(win, [_box_part(10, -4, 16, 4)])
    held = _model(win, [_box_part(10, 6, 16, 12)])
    held.locked = True
    img = np.zeros((6, 6, 3), np.uint8)
    img[:, 3:] = 220
    assert win.take_map_piece(mp.MapPiece(img, (0.0, 0.0, 6.0, 6.0), "Map piece", "the map"))
    if other:
        win.choose_material("Brick")
    win.set_mode("select")
    win._set_selection({win.b.id}, {m.id, held.id})
    steps = len(win.project._undo)
    assert _paste(win, _on(win.b, where))
    assert len(win.project._undo) == steps + 1
    assert _worn(win, win.b, "walls" if where == SOUTH else "roof")
    assert "1 3D model " in win.statusBar().currentMessage()
    assert win.project.model(m.id).parts[0].image is not None
    assert win.project.model(held.id).parts[0].image is None
    win.undo()
    assert not _worn(win, win.b) and win.project.model(m.id).parts[0].image is None


def test_a_click_on_the_photo_after_a_wall_leaves_the_other_roof_alone(win):
    _take_with_ctrl_shift_c(win)
    win.set_mode("paint")
    assert _click(win, _on(win.b, ROOF))
    roof = _worn(win, win.b, "roof")
    assert _click(win, _on(win.c)) and _click(win, _map(win))
    assert _worn(win, win.b, "roof") == roof


def test_the_message_does_not_call_the_sides_of_a_roof_walls(win):
    from postterra_sketchmapper.roofs import RoofSpec

    _take_with_a_click(win)
    win.project.set_roof(win.b.id, RoofSpec("gable"))
    win._after_model_change()
    win._set_selection({win.b.id}, set())
    assert _paste(win, _on(win.b))
    said = win.statusBar().currentMessage()
    n = len(_worn(win, win.b))
    assert n > 4 and f"{n} walls" not in said and "wall" in said


def test_many_painted_walls_are_drawn_as_one_by_one(win):
    """Each painted wall is an object of its own; the drawing time must not grow with the square of their number."""
    prj = win.project
    look = prj.set_face_texture(win.b.id, _walls(win, win.b)[0], np.full((4, 4, 3), 90, np.uint8), 1.0, 1.0, "Mine")
    prj.building_textures.setdefault(win.b.id, {})["walls"] = look  # the same picture on the house and on one wall
    for i, fk in enumerate(_walls(win, win.c)):
        prj.set_face_texture(win.c.id, fk, np.full((4, 4, 3), i, np.uint8), 1.0, 1.0, f"W{i}")
    objs = prj._mesh_objects(prj.building_mesh)
    assert sum(len(o.building_ids) for o in objs) == len(prj.building_mesh.faces)  # each triangle once
    by = {o.name: sorted(set(o.face_keys)) for o in objs}
    assert by["walls_Mine"] == sorted(_walls(win, win.b))
    assert [by[f"walls_W{i}"] for i in range(4)] == [[fk] for fk in _walls(win, win.c)]


# --------------------------------------------------------------------------- 3D models that are not boxes
def _part(mesh, **kw):
    return MeshPart(vertices=np.asarray(mesh.vertices, float), faces=np.asarray(mesh.faces, np.int64),
                    color=(200, 200, 200), **kw)


def _photo_from_above(part, W, bounds) -> np.ndarray:
    x0, y0, x1, y1 = bounds
    return np.clip(np.column_stack([(W[:, 0] - x0) / (x1 - x0), (W[:, 1] - y0) / (y1 - y0)]), 0, 1)


def _terrain():
    """20 x 20 m of ground with a pad 6 m up, a steep bank (80 degrees) round it."""
    g = np.array([-10, -4, -3, 3, 4, 10], float)
    X, Y = np.meshgrid(g, g)
    Z = np.where((np.abs(X) <= 3) & (np.abs(Y) <= 3), 6.0, 0.0)
    V = np.column_stack([X.ravel(), Y.ravel(), Z.ravel()])
    F = [t for r in range(5) for c in range(5) for i in [r * 6 + c]
         for t in ([i, i + 1, i + 7], [i, i + 7, i + 6])]
    return MeshPart(vertices=V, faces=np.array(F, np.int64), color=(120, 140, 90))


def test_ground_with_a_steep_bank_keeps_the_photo_as_seen_from_above(win):
    from postterra_sketchmapper import sandbox

    m = _model(win, [_terrain()])
    V, F = m.world_mesh()
    before = sandbox.heights(V, F, [(0.0, 0.0), (8.0, 8.0), (3.5, 0.0)])
    sample = mtc.sample_from_ground_model(win.gm)
    assert mtc.apply_sample_to_model(win.project, m.id, sample, all_parts=True)
    part, W = m.parts[0], np.asarray(m.world_parts()[0][1])
    assert len(part.vertices) == 36
    assert np.allclose(part.uv, _photo_from_above(part, W, mtc._model_xy_bounds(m)))
    assert np.allclose(sandbox.heights(*m.world_mesh(), [(0.0, 0.0), (8.0, 8.0), (3.5, 0.0)]), before)


def test_the_height_of_ground_is_known_with_its_points_there_twice():
    """A picture laid on a model doubles points; Drape and Stamp stopped with 'Triangulation is invalid'."""
    from postterra_sketchmapper import sandbox

    p = _terrain()
    V, F = p.vertices[p.faces].reshape(-1, 3), np.arange(3 * len(p.faces)).reshape(-1, 3)
    at = [(0.0, 0.0), (3.5, 0.0), (50.0, 0.0)]
    assert np.allclose(sandbox.heights(V, F, at), sandbox.heights(p.vertices, p.faces, at), equal_nan=True)


def test_a_ball_shows_the_photo_without_a_tear(win):
    import trimesh

    m = _model(win, [_part(trimesh.creation.icosphere(subdivisions=3, radius=6.0))])
    n = len(m.parts[0].vertices)
    assert mtc.apply_sample_to_model(win.project, m.id, mtc.sample_from_ground_model(win.gm), all_parts=True)
    part, W = m.parts[0], np.asarray(m.world_parts()[0][1])
    assert len(part.vertices) == n and np.allclose(part.uv, _photo_from_above(part, W, mtc._model_xy_bounds(m)))


@pytest.mark.parametrize("how", ["as it is", "mirrored", "inside out", "south inside out", "every other", "a room"])
def test_the_photo_reads_the_right_way_round_on_each_wall_of_a_model(win, how):
    p = _box_part(-9, -6, 9, 6, 0.0, 5.0)
    V, F = p.vertices, np.array(p.faces)
    turned = {"inside out": F[:, 0] >= 0, "every other": np.arange(len(F)) % 2 == 0,
              "south inside out": np.all(V[F][..., 1] < -5.9, axis=1)}.get(how)
    if turned is not None:
        assert turned.any()
        F[turned] = F[turned][:, ::-1]
    if how == "a room":  # walls 1 m thick: the inner ones look into it
        q = _box_part(-8, -5, 8, 5, 0.5, 4.5)
        V, F = np.vstack([V, q.vertices]), np.vstack([F, np.asarray(q.faces)[:, ::-1] + len(V)])
    m = _model(win, [MeshPart(vertices=V, faces=F, color=p.color)])
    if how == "mirrored":
        m.matrix[0, 0] = -1.0
    assert mtc.apply_sample_to_model(win.project, m.id, mtc.sample_from_ground_model(win.gm), all_parts=True)
    _name, W, F, uv, *_ = m.world_parts()[0]
    T = np.asarray(W)[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    seen = 0
    for k in np.nonzero(np.abs(n[:, 2]) < 1e-9)[0]:
        mid = T[k].mean(axis=0) * [1, 1, 0]
        inner = np.all(np.abs(T[k][:, :2]) < [8.5, 5.5])
        front = mid * (np.abs(n[k]) > 1e-9) * (-1 if inner else 1)
        right = np.cross([0, 0, 1.0], front)  # to the right, for someone who stands in front of the wall
        along, u = T[k] @ right, np.asarray(uv)[F[k], 0]
        assert np.polyfit(along, u, 1)[0] > 0, (n[k], inner)
        seen += 1
    assert seen == (16 if how == "a room" else 8)


def _along(part, W, n) -> np.ndarray:
    """For each triangle that looks towards *n*: does the photo run to the right, seen by someone in front of it?"""
    T, uv = W[part.faces], np.asarray(part.uv)[part.faces][..., 0]
    m = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    m /= np.linalg.norm(m, axis=1)[:, None]
    right = np.cross([0, 0, 1.0], n)
    return np.array([np.polyfit(T[k] @ right, uv[k], 1)[0] > 0 for k in np.nonzero(m @ n > 0.99)[0]])


@pytest.mark.parametrize("shape", ["wall", "wall with a window", "yard"])
@pytest.mark.parametrize("way", [SOUTH, EAST, NORTH, WEST])
def test_a_wall_that_is_a_3d_model_reads_right_wherever_it_stands(win, shape, way):
    """What holds nothing (a flat wall) or is open has no inside: only its own faces say which side is the front."""
    if shape == "wall":
        V, F = [[-4, 0, 0], [4, 0, 0], [4, 0, 3], [-4, 0, 3]], [[0, 1, 2], [0, 2, 3]]
    elif shape == "yard":  # four walls that look at each other
        V = [[x, y, z] for z in (0, 3) for x, y in ((-4, -3), (4, -3), (4, 3), (-4, 3))]
        F = [t for i in range(4) for j in [(i + 1) % 4] for t in ([j, i, i + 4], [j, i + 4, j + 4])]
    else:  # a window 1 m deep in the middle: its sides and its glass
        V = [[x, y, z] for y, a, lo, hi in ((0, 4, 0, 3), (0, 2, 1, 2), (1, 2, 1, 2))
             for x, z in ((-a, lo), (a, lo), (a, hi), (-a, hi))]
        F = [t for o in (0, 4) for i in range(4) for j in [(i + 1) % 4]
             for t in ([o + i, o + j, o + j + 4], [o + i, o + j + 4, o + i + 4])] + [[8, 9, 10], [8, 10, 11]]
    V, F = np.array(V, float), np.array(F, np.int64)
    k = [SOUTH, EAST, NORTH, WEST].index(way)
    c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
    V = V @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float).T
    m = _model(win, [MeshPart(vertices=V, faces=F, color=(200, 200, 200))])
    sample = mtc.sample_from_ground_model(win.gm)
    for step in range(8):
        m.matrix[:2, 3] = [0.37 * step - 1.0, 0.21 * step - 4.1]
        assert mtc.apply_sample_to_model(win.project, m.id, sample, all_parts=True)
        reads = _along(m.parts[0], np.asarray(m.world_parts()[0][1]), np.array(way))
        assert len(reads) and reads.all(), step


@pytest.mark.parametrize("foot", [True, False])
def test_a_tower_that_gets_narrower_has_walls_with_or_without_a_bottom(win, foot):
    p = _box_part(-8, -8, 8, 8, 0.0, 14.0)
    V, F = np.array(p.vertices), np.asarray(p.faces)
    V[V[:, 2] > 7, :2] *= 7 / 8
    if not foot:
        F = F[~np.all(V[F][..., 2] < 1e-9, axis=1)]
    m = _model(win, [MeshPart(vertices=V, faces=F, color=p.color)])
    assert mtc.apply_sample_to_model(win.project, m.id, mtc.sample_from_ground_model(win.gm), all_parts=True)
    part, W = m.parts[0], np.asarray(m.world_parts()[0][1])
    side = np.ptp(W[part.faces][..., 2], axis=1) > 1
    assert side.sum() == 8
    assert np.allclose(np.asarray(part.uv)[part.faces[side]][..., 1], W[part.faces[side]][..., 2] / 14.0)


def test_faces_turned_this_way_and_that_do_not_break_the_photo_up(win):
    p = _box_part(-9, -6, 9, 6, 0.0, 5.0)
    F = np.array(p.faces)
    F[::2] = F[::2, ::-1]  # every other triangle inside out, as some files have them
    m = _model(win, [MeshPart(vertices=p.vertices, faces=F, color=p.color)])
    assert mtc.apply_sample_to_model(win.project, m.id, mtc.sample_from_ground_model(win.gm), all_parts=True)
    part, W = m.parts[0], np.asarray(m.world_parts()[0][1])
    at = {}
    for i, f in enumerate(part.faces):
        T = W[f]
        c = np.abs(np.cross(T[1] - T[0], T[2] - T[0]))
        if c[2] < 1e-9:
            for v, uv in zip(np.round(T, 6), np.asarray(part.uv)[f]):
                at.setdefault((c[0] > c[1], *v), set()).add(tuple(np.round(uv, 6)))
    assert at and all(len(s) == 1 for s in at.values())  # the two halves of a wall meet in the photo


@pytest.mark.parametrize("paint", ["photo", "Brick"])
def test_painting_a_round_model_draws_no_new_lines_on_it(win, paint):
    import trimesh

    m = _model(win, [_part(trimesh.creation.cylinder(radius=4.0, height=5.0, sections=48))])
    win._edge_cache.clear()
    ((_m, lines),) = win._model_edges(lambda x: x is m)
    before = lines.n_cells
    if paint == "photo":
        assert mtc.apply_sample_to_model(win.project, m.id, mtc.sample_from_ground_model(win.gm), all_parts=True)
        assert len(m.parts[0].vertices) > 98
    else:
        win.choose_material("Brick")
        assert mtc.apply_sample_to_model(win.project, m.id, win._sample_from_current_bucket("Brick"), all_parts=True)
    win._edge_cache.clear()  # as after a move or a reopened file
    ((_m, lines),) = win._model_edges(lambda x: x is m)
    assert lines.n_cells == before == 96
