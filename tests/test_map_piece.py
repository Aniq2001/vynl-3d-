"""Copy a piece of the map, paste it on a face, move the building: the face keeps the same picture (map_piece.py).

The map is a 40 x 40 m picture in four colours (NW red, NE green, SW blue, SE yellow), so where a piece came from and
which way round it lies on a face can be read off the colours.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import map_piece as mp
from postterra_sketchmapper.project import Project

from test_map_texture_copy import BLUE, GREEN, RED, YELLOW, _add_geotiff_ground_model, _assert_close_rgb

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _drawn(prj: Project, bid: int, kind: str = "roof"):
    """[(world corners (n, 3), uv (n, 2), image)] of the faces of building *bid* as the model draws them."""
    out = []
    for obj in prj.model_objects():
        if not obj.name.startswith(kind) or obj.uv is None or obj.image is None:
            continue
        ids = np.asarray(getattr(obj, "building_ids", ()))
        if not len(ids):
            continue
        F = np.asarray(obj.faces).reshape(-1, 3)[ids == bid]
        if not len(F):
            continue
        out.append((np.asarray(obj.vertices)[F.ravel()], np.asarray(obj.uv)[F.ravel()], np.asarray(obj.image)))
    return out


def _colour_at(img, uv) -> np.ndarray:
    """The picture's colour at *uv* (wrapping, v up), as the 3D view shows it."""
    h, w = img.shape[:2]
    u, v = float(uv[0]) % 1.0, float(uv[1]) % 1.0
    return img[min(h - 1, int((1.0 - v) * h)), min(w - 1, int(u * w))][:3].astype(float)


def _corner_colours(prj: Project, bid: int) -> dict:
    """The colour drawn just inside each corner of building *bid*'s roof, named after where that corner is in the
    building (its own NW, NE, SW, SE as it was drawn), found from the uv round each corner."""
    got = _drawn(prj, bid)
    assert got, "the roof is not drawn with a picture"
    P, UV, img = got[0]
    centre = P.mean(axis=0)
    out = {}
    for name, ux, vy in (("NW", 0.1, 0.9), ("NE", 0.9, 0.9), ("SW", 0.1, 0.1), ("SE", 0.9, 0.1)):
        out[name] = _colour_at(img, (ux, vy))
    out["uv_span"] = (UV.min(axis=0), UV.max(axis=0))
    out["centre"] = centre
    return out


def _sorted_uv(prj: Project, bid: int, kind: str = "roof") -> np.ndarray:
    got = _drawn(prj, bid, kind)
    UV = np.round(np.vstack([g[1] for g in got]), 6) + 0.0  # -0.0 and 1e-16 sort as 0
    return UV[np.lexsort((UV[:, 1], UV[:, 0]))]


@pytest.fixture()
def site(tmp_path):
    prj = Project()
    gm = _add_geotiff_ground_model(prj, tmp_path)
    b = prj.add_building(box(-8.0, -5.0, 8.0, 5.0), height=6.0, base_z=0.0)
    prj.build_3d()
    return prj, gm, b


def _roof_key(prj, bid):
    return next(fk for fk, kind in prj.building_face_keys(bid) if kind == "roof")


# --------------------------------------------------------------------------- copy
def test_copy_a_rectangle_of_the_map(site):
    prj, gm, _b = site
    piece = mp.copy_piece(gm, (2.0, 2.0, 18.0, 12.0), project=prj)
    assert piece is not None
    assert piece.size == pytest.approx((16.0, 10.0))
    assert piece.image.dtype == np.uint8 and piece.image.ndim == 3
    _assert_close_rgb(piece.image.reshape(-1, 3).mean(axis=0), GREEN, label="NE piece")
    # any two opposite corners
    again = mp.copy_piece(gm, (18.0, 12.0, 2.0, 2.0), project=prj)
    assert again.bounds == piece.bounds


def test_a_click_copies_the_patch_of_one_colour(site):
    prj, gm, _b = site
    sample = mp.map_sample(prj, gm)
    x0, y0, x1, y1 = mp.region_at(sample, -10.0, -10.0)  # in the blue quadrant
    assert x0 == pytest.approx(-20.0, abs=0.8) and y0 == pytest.approx(-20.0, abs=0.8)
    assert x1 == pytest.approx(0.0, abs=0.8) and y1 == pytest.approx(0.0, abs=0.8)
    piece = mp.copy_piece_at(prj, -10.0, -10.0, gm)
    _assert_close_rgb(piece.image.reshape(-1, 3).mean(axis=0), BLUE, tol=20.0, label="clicked patch")


def test_no_map_no_piece():
    prj = Project()
    assert mp.copy_piece_at(prj, 0.0, 0.0) is None
    assert mp.copy_piece(None, (0, 0, 5, 5), project=prj) is None


# --------------------------------------------------------------------------- paste, move, same picture
def _pasted(site):
    prj, gm, b = site
    piece = mp.copy_piece(gm, (-20.0, -20.0, 20.0, 20.0), project=prj)  # the whole map: four colours
    fk = _roof_key(prj, b.id)
    tex = mp.paste_on_face(prj, b.id, fk, piece)
    assert mp.is_pinned(tex)
    return prj, b, fk


def test_paste_fits_the_picture_on_the_face(site):
    prj, b, fk = _pasted(site)
    c = _corner_colours(prj, b.id)
    lo, hi = c["uv_span"]
    assert lo == pytest.approx((0.0, 0.0), abs=1e-6) and hi == pytest.approx((1.0, 1.0), abs=1e-6)
    _assert_close_rgb(c["NW"], RED, label="NW")
    _assert_close_rgb(c["NE"], GREEN, label="NE")
    _assert_close_rgb(c["SW"], BLUE, label="SW")
    _assert_close_rgb(c["SE"], YELLOW, label="SE")
    # the roof's NW corner shows red: north of the picture is north of the roof
    got = _drawn(prj, b.id)[0]
    P, UV, img = got
    nw = np.argmin(P[:, 0] - P[:, 1])
    assert UV[nw] == pytest.approx((0.0, 1.0), abs=1e-6)


def test_move_turn_and_copy_keep_the_same_picture(site):
    prj, b, fk = _pasted(site)
    before = _sorted_uv(prj, b.id)
    img = _drawn(prj, b.id)[0][2]
    steps = len(prj._undo)

    prj.move_items([b.id], [], 57.0, -31.0)  # far off the map
    assert prj.building(b.id).tex_frame is not None
    assert np.allclose(_sorted_uv(prj, b.id), before, atol=1e-6)
    assert _drawn(prj, b.id)[0][2] is img

    prj.rotate_items([b.id], [], 90.0)
    assert np.allclose(_sorted_uv(prj, b.id), before, atol=1e-6)

    prj.move_buildings([b.id], -12.0, 4.0)  # the other way of moving
    prj.rotate_buildings([b.id], 33.0)
    assert np.allclose(_sorted_uv(prj, b.id), before, atol=1e-6)

    new_b, _ = prj.copy_items([b.id], [], 100.0, 0.0)
    assert np.allclose(_sorted_uv(prj, new_b[0]), before, atol=1e-6)

    prj.scale_items([b.id], [], 2.0)  # the picture grows with the building
    assert np.allclose(_sorted_uv(prj, b.id), before, atol=1e-6)

    # undo puts the building back where it was, still with the same picture
    while len(prj._undo) > steps:
        prj.undo()
    assert np.allclose(prj.building(b.id).tex_frame, np.eye(4).ravel())
    assert prj.building(b.id).polygon.bounds == pytest.approx((-8.0, -5.0, 8.0, 5.0))
    assert np.allclose(_sorted_uv(prj, b.id), before, atol=1e-6)


def test_the_turned_picture_turns_with_the_building(site):
    prj, b, fk = _pasted(site)
    prj.rotate_items([b.id], [], 180.0)
    got = _drawn(prj, b.id)[0]
    P, UV, _img = got
    se = np.argmax(P[:, 0] - P[:, 1])  # the roof's SE corner now is the corner that was NW
    assert UV[se] == pytest.approx((0.0, 1.0), abs=1e-6)


def test_mirror_keeps_the_picture_on_the_face(site):
    prj, b, fk = _pasted(site)
    before = _sorted_uv(prj, b.id)
    prj.mirror_items([b.id], [], (0.0, -50.0), (0.0, 50.0), keep_original=False)
    after = _sorted_uv(prj, b.id)
    assert after.min(axis=0) == pytest.approx(before.min(axis=0), abs=1e-6)
    assert after.max(axis=0) == pytest.approx(before.max(axis=0), abs=1e-6)


def test_a_wall_takes_a_piece_too(site):
    prj, gm, b = site
    piece = mp.copy_piece(gm, (0.0, 0.0, 20.0, 20.0), project=prj)
    wall = next(fk for fk, kind in prj.building_face_keys(b.id) if kind == "walls")
    mp.paste_on_face(prj, b.id, wall, piece)
    walls = [g for g in _drawn(prj, b.id, "walls") if g[2] is piece.image or np.shares_memory(g[2], piece.image)]
    assert walls, "the wall is not drawn with the piece"
    uv0 = walls[0][1].copy()
    assert uv0.min(axis=0) == pytest.approx((0.0, 0.0), abs=1e-6)
    assert uv0.max(axis=0) == pytest.approx((1.0, 1.0), abs=1e-6)
    prj.move_items([b.id], [], 9.0, 9.0, 2.0)
    prj.rotate_items([b.id], [], 45.0)
    walls = [g for g in _drawn(prj, b.id, "walls") if g[2] is piece.image or np.shares_memory(g[2], piece.image)]
    assert np.allclose(walls[0][1], uv0, atol=1e-6)


def test_no_frame_without_a_glued_picture(site):
    """Buildings never given a piece get no frame, so files without pieces are written as before."""
    prj, _gm, b = site
    prj.move_items([b.id], [], 3.0, 4.0)
    prj.rotate_items([b.id], [], 20.0)
    new_b, _ = prj.copy_items([b.id], [], 50.0, 0.0)
    assert prj.building(b.id).tex_frame is None and prj.building(new_b[0]).tex_frame is None


def test_unglued_textures_are_as_before(site):
    """A face painted the old way (tiled in world metres) is drawn exactly as before a move would draw it."""
    prj, gm, b = site
    img = np.full((8, 8, 3), 90, np.uint8)
    prj.set_face_texture(b.id, _roof_key(prj, b.id), img, 2.0, 2.0, "Tiles")
    prj.move_items([b.id], [], 1.0, 0.0)
    P, UV, _ = _drawn(prj, b.id)[0]
    assert np.allclose(UV, P[:, :2] / 2.0)


def test_save_and_open_keep_the_pasted_piece(site, tmp_path):
    prj, b, fk = _pasted(site)
    prj.move_items([b.id], [], 40.0, 25.0)
    prj.rotate_items([b.id], [], 30.0)
    before = _sorted_uv(prj, b.id)
    img = _drawn(prj, b.id)[0][2]
    path = tmp_path / "piece.ptsm"
    prj.save(path)
    back = Project.open(path)
    back.build_3d()
    tex = back.building_face_textures[b.id][fk]
    assert mp.is_pinned(tex)
    assert back.building(b.id).tex_frame == pytest.approx(prj.building(b.id).tex_frame)
    assert np.allclose(_sorted_uv(back, b.id), before, atol=1e-6)
    assert np.array_equal(np.asarray(_drawn(back, b.id)[0][2])[..., :3], np.asarray(img)[..., :3])
    # and it still stays when moved after opening
    back.move_items([b.id], [], -70.0, 3.0)
    assert np.allclose(_sorted_uv(back, b.id), before, atol=1e-6)


# --------------------------------------------------------------------------- the window (offscreen)
def _map_hit(gm, x, y):
    return {"bid": None, "mid": gm.id, "pos": np.array([x, y, 0.005]), "normal": np.array([0.0, 0.0, 1.0]),
            "obj": None, "part": 0, "roof": False}


def _roof_hit(b):
    x0, y0, x1, y1 = b.polygon.bounds
    return {"bid": b.id, "mid": None, "pos": np.array([(x0 + x1) / 2, (y0 + y1) / 2, b.roof_z]),
            "normal": np.array([0.0, 0.0, 1.0]), "roof": False}


@pytest.fixture()
def window(qapp, tmp_path):
    from postterra_sketchmapper.gui import MainWindow

    win = MainWindow()
    win.synchronous = True
    win._may_close = lambda: True
    gm = _add_geotiff_ground_model(win.project, tmp_path, lock_group=True)
    b = win.project.add_building(box(-8.0, -5.0, 8.0, 5.0), height=6.0, base_z=0.0)
    win.project.build_3d()
    win._after_model_change()
    yield win, gm, b
    win.close()


def test_window_alt_click_on_the_map_then_click_a_roof(window):
    win, gm, b = window
    win.set_mode("paint")
    assert win.sample_material(_map_hit(gm, 10.0, 10.0)) is True  # a click on the map copies the map itself
    assert win.map_piece_active() and win._map_piece.place is not None
    assert win.click_mode == "paint"
    assert "photo of its own place" in win.statusBar().currentMessage()
    steps = len(win.project._undo)
    assert win.paste_map_piece(_roof_hit(b)) is True
    assert len(win.project._undo) == steps + 1
    fk = _roof_key(win.project, b.id)
    tex = win.project.building_face_textures[b.id][fk]
    assert mp.is_pinned(tex)
    img = np.asarray(tex.image)[..., :3]  # the roof shows what lies under it (the owner's picture of 18 December)
    h, w = img.shape[:2]
    _assert_close_rgb(img[: h // 3, -w // 3:].reshape(-1, 3).mean(axis=0), GREEN, tol=20.0, label="north-east")
    _assert_close_rgb(img[-h // 3:, : w // 3].reshape(-1, 3).mean(axis=0), BLUE, tol=20.0, label="south-west")
    assert tex.tile_w == pytest.approx(16.0) and tex.tile_h == pytest.approx(10.0)
    before = _sorted_uv(win.project, b.id)
    win.project.move_items([b.id], [], 25.0, 30.0)
    win._after_model_change()
    assert np.allclose(_sorted_uv(win.project, b.id), before, atol=1e-6)
    assert np.array_equal(np.asarray(win.project.building_face_textures[b.id][fk].image)[..., :3], img)
    win.undo()
    win.undo()
    assert fk not in win.project.building_face_textures.get(b.id, {})


def test_window_tool_two_corners_and_ctrl_shift_v(window):
    win, gm, b = window
    assert win.run_command("MAPPIECE") is True
    assert win.click_mode == "mappiece"
    assert win.copy_map_piece((-18.0, -2.0, 0.0), (-2.0, -18.0, 0.0), gm) is True  # the blue quarter
    assert win.map_piece_active() and win.click_mode == "paint"
    assert win._map_piece.size == pytest.approx((16.0, 16.0))
    _assert_close_rgb(win._map_piece.image.reshape(-1, 3).mean(axis=0), BLUE, label="rectangle")
    win._select_building(b.id)
    assert win.paste_texture_to_selection() is True
    fk = _roof_key(win.project, b.id)
    assert mp.is_pinned(win.project.building_face_textures[b.id][fk])
    # choosing another material: the Paint Bucket no longer holds the piece, and paints as before
    win._set_material("Brick")
    assert not win.map_piece_active()


def test_window_paint_click_on_the_map_only_hints(window):
    win, gm, b = window
    win.set_mode("paint")
    win.copy_map_piece_at((10.0, 10.0), gm)
    win._model_hit = lambda x, y: None
    win._ground_map_hit_at = lambda x, y: _map_hit(gm, 0.0, 0.0)
    steps = len(win.project._undo)
    assert win._paint_map_piece(5, 5) is True
    assert len(win.project._undo) == steps


# --------------------------------------------------------------------------- as IngeTrazo's Paint (the owner, 12-18)
def _wall_hit(b):
    x0, y0, x1, y1 = b.polygon.bounds
    return {"bid": b.id, "mid": None, "pos": np.array([(x0 + x1) / 2, y0, 2.0]), "normal": np.array([0.0, -1.0, 0.0]),
            "roof": False}


def _click(win, hit, keys=(False, False)):
    win._model_hit = lambda x, y: hit
    win._ground_map_hit_at = lambda x, y: None
    win._sticker_at = lambda x, y: None
    win._mpc_keys = lambda: keys
    return win._paint_click(10, 10)


def _glued(prj, bid, kind=None):
    return sorted(fk for fk, t in prj.building_face_textures.get(bid, {}).items()
                  if mp.is_pinned(t) and (kind is None or prj._face_key_kind(bid, fk) == kind))


def test_ingetrazo_paint_first_click_copies_the_map_next_click_pastes(window):
    win, gm, b = window
    win.set_mode("paint")
    win.tool_actions["paint"].trigger()  # the Paint tool opens with Copy from Map / Face on
    assert win._sample_pick_mode
    assert _click(win, _map_hit(gm, 10.0, 10.0))  # first click: the map
    assert win.map_piece_active() and not win._sample_pick_mode
    assert _click(win, _roof_hit(b))  # next click: a face
    assert _glued(win.project, b.id) == [_roof_key(win.project, b.id)]
    before = _sorted_uv(win.project, b.id)
    win.project.move_items([b.id], [], 30.0, -12.0)
    assert np.allclose(_sorted_uv(win.project, b.id), before, atol=1e-6)


def test_copying_a_face_with_a_piece_takes_that_piece(window):
    win, gm, b = window
    win.set_mode("paint")
    win.copy_map_piece((-18.0, -2.0, 0.0), (-2.0, -18.0, 0.0), gm)  # blue
    assert win.paste_map_piece(_roof_hit(b))
    win._set_material("Brick")
    assert not win.map_piece_active()
    assert win.sample_material(_roof_hit(b))  # Alt+click the roof: the piece on it
    assert win.map_piece_active()
    assert win._map_piece.size == pytest.approx((16.0, 10.0))  # the roof it was fitted to
    assert _click(win, _wall_hit(b))
    assert len(_glued(win.project, b.id, "walls")) == 1
    wall_tex = win.project.building_face_textures[b.id][_glued(win.project, b.id, "walls")[0]]
    _assert_close_rgb(np.asarray(wall_tex.image).reshape(-1, 3).mean(axis=0), BLUE, label="wall")


def test_ctrl_shift_pastes_on_every_matching_face_of_the_object(window):
    win, gm, b = window
    win.set_mode("paint")
    win.copy_map_piece((0.0, 0.0, 0.0), (20.0, 20.0, 0.0), gm)
    steps = len(win.project._undo)
    assert _click(win, _wall_hit(b), keys=(True, True))  # Ctrl+Shift: every wall like this one
    walls = [fk for fk, k in win.project.building_face_keys(b.id) if k == "walls"]
    assert _glued(win.project, b.id, "walls") == sorted(walls)
    assert not _glued(win.project, b.id, "roof")
    assert len(win.project._undo) == steps + 1
    win.undo()
    assert not _glued(win.project, b.id)


def test_a_closed_group_takes_the_piece_on_its_plain_faces(window):
    win, gm, b = window
    prj = win.project
    other = prj.add_building(box(20.0, -5.0, 30.0, 5.0), height=4.0)
    prj.build_3d()
    brick = np.full((4, 4, 3), 150, np.uint8)
    prj.set_face_texture(b.id, _roof_key(prj, b.id), brick, 1.0, 1.0, "Brick")  # keeps its own material
    prj.make_group([b.id, other.id], [], name="Block")
    win._after_model_change()
    win.set_mode("paint")
    win.copy_map_piece((0.0, 0.0, 0.0), (20.0, 20.0, 0.0), gm)
    assert _click(win, _wall_hit(b))
    assert not mp.is_pinned(prj.building_face_textures[b.id][_roof_key(prj, b.id)])
    assert len(_glued(prj, b.id)) == len(prj.building_face_keys(b.id)) - 1
    assert len(_glued(prj, other.id)) == len(prj.building_face_keys(other.id))


# --------------------------------------------------------------------------- Position Texture keeps the piece glued
_BARY = np.array([[2 / 3, 1 / 6, 1 / 6], [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3], [1 / 3, 1 / 3, 1 / 3]])


def _face_colours(prj, bid, kind, image_of=None) -> np.ndarray:
    """The colours drawn at a few points inside each triangle of *kind* faces of building *bid* (in mesh order)."""
    out = []
    for P, UV, img in _drawn(prj, bid, kind):
        if image_of is not None and not image_of(img):
            continue
        for k in range(0, len(UV), 3):
            for w in _BARY:
                out.append(_colour_at(img, w @ UV[k:k + 3]))
    return np.array(out)


def _face_hit(prj, bid, fk, kind):
    T = mp.face_triangles(prj, bid, [fk])
    n = np.cross(T[0, 1] - T[0, 0], T[0, 2] - T[0, 0])
    return {"bid": bid, "mid": None, "pos": T[0].mean(axis=0), "normal": n / np.linalg.norm(n), "face_key": fk,
            "roof": False}


@pytest.mark.parametrize("kind", ["roof", "walls"])
def test_position_texture_keeps_the_piece_glued(window, kind):
    win, gm, b = window
    prj = win.project
    piece = mp.copy_piece(gm, (-20.0, -20.0, 20.0, 20.0), project=prj)  # four colours: where it lies shows
    fk = next(k for k, kd in prj.building_face_keys(b.id) if kd == kind)
    mp.paste_on_face(prj, b.id, fk, piece)
    prj.move_items([b.id], [], 31.0, -17.0)
    prj.rotate_items([b.id], [], 40.0)
    win._after_model_change()
    is_piece = (lambda img: img.shape == piece.image.shape) if kind == "walls" else None
    before = _face_colours(prj, b.id, kind, is_piece)

    assert win.begin_texture_position(_face_hit(prj, b.id, fk, kind)) is True
    st = win._texpos_state
    assert st["face_key"] == fk and st.get("glue") is not None
    st["dirty"] = True  # applied as the pins stand: the same picture in the same place
    assert win.finish_texture_position() is True
    tex = prj.building_face_textures[b.id][fk]
    assert mp.is_pinned(tex) and tex.image is not piece.image
    is_new = (lambda img: img is tex.image or np.shares_memory(img, tex.image))
    after = _face_colours(prj, b.id, kind, is_new)
    assert len(after) == len(before)
    assert np.mean(np.abs(after - before).max(axis=1) < 40) > 0.9  # the same colours (bar a seam pixel)

    # a pin moved: the picture moves on the face, and the face keeps it when the building moves again
    assert win.begin_texture_position(_face_hit(prj, b.id, fk, kind)) is True
    p0 = win._texpos_state["pin_state"].pins_2d[0]
    assert win.drag_texture_pin(0, (p0[0] + 1.5, p0[1] + 0.5)) is True
    assert win.finish_texture_position() is True
    tex2 = prj.building_face_textures[b.id][fk]
    assert mp.is_pinned(tex2)
    uv_before = _sorted_uv(prj, b.id, kind)
    prj.move_items([b.id], [], -50.0, 8.0)
    prj.rotate_items([b.id], [], -75.0)
    assert np.allclose(_sorted_uv(prj, b.id, kind), uv_before, atol=1e-6)
    win.undo()
    win.undo()
    win.undo()  # the pin move, then the first apply: the piece as it was pasted
    assert prj.building_face_textures[b.id][fk].image is tex.image
