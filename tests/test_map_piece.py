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


def _sorted_uv(prj: Project, bid: int) -> np.ndarray:
    got = _drawn(prj, bid)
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
    assert prj.building(b.id).tex_frame is None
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
