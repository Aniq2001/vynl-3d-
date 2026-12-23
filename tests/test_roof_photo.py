"""The TIF on a roof stays in its place when the roof's lines are put on the ridges the photo shows ("the image on the
roof didn't align with the roof", the owner, 23 December)."""
import time
from dataclasses import replace

import numpy as np
import pytest
import shapely
from shapely.geometry import Polygon, box
from test_map_texture_copy import _add_geotiff_ground_model

from postterra_sketchmapper import map_piece as mp
from postterra_sketchmapper import map_texture_copy as mtc
from postterra_sketchmapper import roof_photo
from postterra_sketchmapper import roof_points as rp
from postterra_sketchmapper.project import Project, SurfaceTexture
from postterra_sketchmapper.roofs import RoofSpec

HALF, PX = 30.0, 900  # the photo: 60 m across, 15 pixels a metre
WEST, EAST = np.array([-9.0, -2.0]), np.array([6.0, 3.0])  # the ends of the ridge in the photo
CORNERS = np.array([[-18, -18.5], [18, -18.5], [18, 18.5], [-18, 18.5]])


def _photo():
    """Red tells x, green y (4 a metre), and blue the slope of the real roof (60, 120, 180, 240)."""
    g = (np.arange(PX) + 0.5) / PX * 2 * HALF
    X, Y = np.meshgrid(g, g[::-1])
    img = np.stack([X * 4, Y * 4, 0 * X], axis=2).astype(np.uint8)
    a, b, c, d = CORNERS
    for k, s in enumerate(([a, b, EAST, WEST], [b, c, EAST], [c, d, WEST, EAST], [d, a, WEST])):
        img[shapely.contains_xy(Polygon(s), X - HALF, Y - HALF), 2] = 60 * (k + 1)
    return img


@pytest.fixture
def house(tmp_path):
    """A hip roof with its ridge in the middle, each slope painted with the TIF of its place."""
    prj = Project()
    at = np.array([[-HALF, HALF], [HALF, HALF], [HALF, -HALF], [-HALF, -HALF]])
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_photo(), corners=at, lock_group=True)
    b = prj.add_building(box(-17.6, -18.1, 17.6, 18.1), 6.0)
    prj.set_roof(b.id, RoofSpec("hip"))
    piece = mp.copy_whole(prj, gm)
    for r in prj._face_records(prj.building(b.id)):
        if r[6] and r[2][2] > 0.05:
            mp.paste_on_face(prj, b.id, r[0], piece)
    return prj, b.id, gm


def _ends(prj, bid):
    return sorted(sorted(rp.handles(prj.building(bid).roof)[0], key=lambda p: -p[2])[:2], key=lambda p: (p[0], p[1]))


def _drag(prj, bid, p, q, steps=4):
    base = prj.building_pose([bid])
    for k in range(1, steps + 1):
        prj.move_roof_line(bid, p, p, tuple((np.asarray(q, float) - p) * k / steps), checkpoint=False, base=base)


def _to_the_photo(prj, bid):
    a, b = _ends(prj, bid)
    _drag(prj, bid, a, (*WEST, a[2]))
    _drag(prj, bid, b, (*EAST, b[2]))


def _drawn(prj, back=None):
    """Points all over the slopes as the model draws them: (how far the photo there is from its place, the slope of
    the photo it shows, which of the model's slopes it is on). *back*: the 4x4 back to where it was painted."""
    off, shows, on = [], [], []
    rng = np.random.default_rng(1)
    for o in prj._building_mesh_objects():
        if o.uv is None or o.image is None:
            continue
        T, UV = np.asarray(o.vertices)[o.faces], np.asarray(o.uv)[o.faces]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        area = np.linalg.norm(n, axis=1) / 2
        for t, uv, m, a in zip(T, UV, n / (2 * area[:, None] + 1e-12), area):
            if m[2] < 0.05:
                continue
            w = rng.dirichlet([1, 1, 1], int(np.ceil(3 * a)))  # as many as it is big
            p, q = w @ t, (w @ uv) % 1.0
            if back is not None:
                p = p @ back[:3, :3].T + back[:3, 3]
            h, wd = o.image.shape[:2]
            c = np.asarray(o.image)[((1 - q[:, 1]) * h).astype(int) % h, (q[:, 0] * wd).astype(int) % wd].astype(float)
            off.append(np.hypot(c[:, 0] / 4 - HALF - p[:, 0], c[:, 1] / 4 - HALF - p[:, 1]))
            shows.append(np.round(c[:, 2] / 60).astype(int))
            on.append(np.full(len(p), int(np.argmax([-m[1], m[0], m[1], -m[0]])) + 1))
    return np.concatenate(off), np.concatenate(shows), np.concatenate(on)


def test_the_ridge_put_on_the_photos_ridge_every_slope_shows_its_own_part(house):
    prj, bid, _gm = house
    off, shows, on = _drawn(prj)
    assert off.max() < 0.6 and (shows == on).mean() < 0.85  # in its place, and the lines are not on the photo's
    _to_the_photo(prj, bid)
    off, shows, on = _drawn(prj)
    assert off.max() < 0.6  # it was 18 m off on a fifth of a slope
    assert (shows == on).mean() > 0.97


def test_without_the_tif_it_is_put_together_from_the_slopes(house):
    prj, bid, gm = house
    prj.groups = []
    prj.models = [m for m in prj.models if m.id != gm.id]
    _to_the_photo(prj, bid)
    off, shows, on = _drawn(prj)
    assert off.max() < 0.8 and (shows == on).mean() > 0.97


@pytest.mark.parametrize("mirrored", [False, True])
def test_moved_turned_and_mirrored_the_photo_stays_on_the_building(house, mirrored):
    """It stands on another part of the TIF now: that must not come on the roof."""
    prj, bid, _gm = house
    if mirrored:
        prj.mirror_items([bid], [], (0.0, -1.0), (0.0, 1.0), keep_original=False)
    prj.rotate_items([bid], [], 30.0)
    prj.move_items([bid], [], 9.0, -7.0)
    frame = mp.frame_of(prj.building(bid))
    assert np.degrees(np.arctan2(frame[1, 1], frame[0, 1])) - 90 == pytest.approx(30.0)
    assert (np.linalg.det(frame[:3, :3]) < 0) == mirrored
    before = _drawn(prj, np.linalg.inv(frame))[0].max()
    p, q = _ends(prj, bid)
    _drag(prj, bid, p, p + (p - q) * 8 + (1.0, 2.0, 0.0))
    assert before < 0.6 and _drawn(prj, np.linalg.inv(frame))[0].max() < 0.8


def test_a_corner_of_the_eaves_pulled_out_shows_the_tif_there(house):
    prj, bid, _gm = house
    p = min(rp.handles(prj.building(bid).roof)[0], key=lambda p: p[0] + p[1])
    _drag(prj, bid, p, p + (-3.0, -2.0, 0.0), steps=6)
    assert prj.building(bid).roof.solid.vertices[:, 0].min() < -20
    assert _drawn(prj)[0].max() < 0.7


def test_the_whole_tif_laid_over_the_roof_stays_too(tmp_path):
    prj = Project()
    at = np.array([[-HALF, HALF], [HALF, HALF], [HALF, -HALF], [-HALF, -HALF]])
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_photo(), corners=at)
    b = prj.add_building(box(-17.6, -18.1, 17.6, 18.1), 6.0)
    prj.set_roof(b.id, RoofSpec("hip"))
    mtc.apply_sample_to_building(prj, b.id, mtc.sample_from_ground_model(gm))
    _to_the_photo(prj, b.id)
    p = min(rp.handles(prj.building(b.id).roof)[0], key=lambda p: p[0] + p[1])
    _drag(prj, b.id, p, p + (-3.0, -2.0, 0.0))
    off, _shows, _on = _drawn(prj)
    assert off.max() < 0.8


def test_a_slope_made_steep_keeps_the_photo_from_above_and_back(house):
    """Steeper than 60 degrees a face takes pictures as a wall does: the photo was squeezed over it."""
    prj, bid, _gm = house
    a, b = _ends(prj, bid)
    _drag(prj, bid, a, (-16.5, 0.0, a[2] + 2.0))
    s = prj.building(bid).roof.solid
    steep = [f for f in range(len(s.faces)) if 0.05 < s.normal(f)[2] < 0.5 and s.normal(f)[0] < -0.5]
    assert steep and prj.building_face_textures[bid][f"roof_solid:{steep[0]}"].name.endswith(roof_photo.FROM_ABOVE)
    assert _drawn(prj)[0].max() < 0.7
    a = _ends(prj, bid)[0]
    _drag(prj, bid, a, (-6.0, 0.0, a[2] - 2.0))
    assert _drawn(prj)[0].max() < 0.7
    assert all(t.name.endswith(mp.OF_ITS_PLACE) for t in prj.building_face_textures[bid].values())


def test_a_drag_makes_one_picture_and_undo_brings_back_the_old_ones(house, monkeypatch):
    prj, bid, _gm = house
    before, made = dict(prj.building_face_textures[bid]), []
    real = roof_photo._from_map
    monkeypatch.setattr(roof_photo, "_from_map", lambda *a: made.append(1) or real(*a))
    a, _b = _ends(prj, bid)
    prj.checkpoint()
    _drag(prj, bid, a, (*WEST, a[2]), steps=12)
    assert len(made) == 1
    new = {id(t.image) for t in prj.building_face_textures[bid].values()} - {id(t.image) for t in before.values()}
    assert len(new) == 1  # (the slopes that grew share it)
    b = _ends(prj, bid)[1]
    _drag(prj, bid, b, (*EAST, b[2]))
    assert len(made) == 1  # (it covers the whole roof: no other for the next drag)
    prj.undo()
    assert {k: id(t.image) for k, t in prj.building_face_textures[bid].items()} == {
        k: id(t.image) for k, t in before.items()}


def test_saved_opened_and_moved_again(house, tmp_path):
    prj, bid, _gm = house
    a, _b = _ends(prj, bid)
    _drag(prj, bid, a, (*WEST, a[2]))
    prj.save(tmp_path / "a.ptsm")
    prj = Project.open(tmp_path / "a.ptsm")
    b = _ends(prj, bid)[1]
    _drag(prj, bid, b, (*EAST, b[2]))
    off, shows, on = _drawn(prj)
    assert off.max() < 0.8 and (shows == on).mean() > 0.97


def test_a_picture_moved_by_hand_and_a_material_are_left_alone(house):
    prj, bid, _gm = house
    slot = prj.building_face_textures[bid]
    keys = sorted(slot)
    turned = replace(slot[keys[0]], pinned=(0.02, 0.01, 0.5, -0.01, 0.02, 0.5))
    brick = SurfaceTexture(np.zeros((8, 8, 3), np.uint8), 2.0, 2.0, "Brick")
    prj.building_face_textures[bid] = {**slot, keys[0]: turned, keys[1]: brick}
    _to_the_photo(prj, bid)
    after = list(prj.building_face_textures[bid].values())
    assert any(t is turned for t in after) and any(t is brick for t in after)


def test_a_step_of_the_drag_stays_quick(house):
    prj, bid, _gm = house
    a, _b = _ends(prj, bid)
    base, took = prj.building_pose([bid]), []
    for k in range(1, 13):
        t = time.perf_counter()
        prj.move_roof_line(bid, a, a, (-0.7 * k, -0.1 * k, 0.0), checkpoint=False, base=base)
        took.append(time.perf_counter() - t)
    assert np.median(took) < 0.15


# ---------------------------------------------------------------------------- what the reviews found
def _old_file(prj, bid):
    """As a file of before 23 December opens: nobody wrote down where the pictures were cut."""
    prj.building_face_textures[bid] = {k: replace(t, cut=None) for k, t in prj.building_face_textures[bid].items()}


@pytest.mark.parametrize("old", [False, True], ids=["new", "old file"])
def test_a_house_moved_a_metre_keeps_the_photo_of_where_it_was_painted(house, old):
    prj, bid, _gm = house
    if old:
        _old_file(prj, bid)
    prj.move_items([bid], [], 1.5, -1.0)
    frame = mp.frame_of(prj.building(bid))
    p, q = _ends(prj, bid)
    _drag(prj, bid, p, p + (p - q) * 8 + (1.0, 2.0, 0.0))
    assert _drawn(prj, np.linalg.inv(frame))[0].max() < 0.8


def test_a_tif_moved_after_the_painting_does_not_mix_two_places(house):
    prj, bid, gm = house
    gm.matrix = np.array([[1.0, 0, 0, 1.5], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]]) @ gm.matrix
    _to_the_photo(prj, bid)
    assert _drawn(prj)[0].max() < 0.8


def test_an_old_file_still_gets_the_tif_past_its_pictures(house):
    prj, bid, _gm = house
    _old_file(prj, bid)
    p = min(rp.handles(prj.building(bid).roof)[0], key=lambda p: p[0] + p[1])
    _drag(prj, bid, p, p + (-3.0, -2.0, 0.0))
    assert _drawn(prj)[0].max() < 0.8


def _south(prj, bid):
    s = prj.building(bid).roof.solid
    return f"roof_solid:{min(range(len(s.faces)), key=lambda f: s.normal(f)[1] + 9 * (s.normal(f)[2] < 0.05))}"


@pytest.mark.parametrize("old", [False, True], ids=["new", "old file"])
def test_a_slope_lined_up_by_hand_is_not_used_for_the_others(house, old):
    """Position Texture makes a picture over the whole roof's box, sharper than the TIF."""
    prj, bid, _gm = house
    slot, key = prj.building_face_textures[bid], _south(prj, bid)
    img = np.repeat(np.repeat(np.roll(_photo(), (40, 60), axis=(0, 1)), 2, axis=0), 2, axis=1)
    name = slot[key].name if old else mp.named_by_hand(slot[key].name)
    hand = SurfaceTexture(img, 60.0, 60.0, name, (1 / 60, 0.0, 0.5, 0.0, 1 / 60, 0.5))
    if old:
        _old_file(prj, bid)
    prj.building_face_textures[bid][key] = hand
    _to_the_photo(prj, bid)
    after = prj.building_face_textures[bid]
    assert sum(t.image is img for t in after.values()) == 1 and after[_south(prj, bid)].image is img
    off, _shows, on = _drawn(prj)
    assert off[on != 1].max() < 0.8


def test_a_slope_placed_by_hand_gets_another_name():
    assert {mp.named_by_hand("site" + end) for end in (mp.OF_ITS_PLACE, mp.FROM_ABOVE)} == {"site" + mp.BY_HAND}
    assert mp.named_by_hand("Brick") == "Brick"


def test_a_pitch_typed_after_a_steep_drag_puts_the_photo_right(house):
    prj, bid, _gm = house
    prj.change_roof(bid, pitch=52.0)  # (much steeper in one go: the photo was gone from it)
    assert len(prj.building_face_textures[bid]) == 4 and _drawn(prj)[0].max() < 0.8
    base = prj.building_pose([bid])
    prj.change_roof(bid, pitch=64.0, checkpoint=False, base=base)
    assert _drawn(prj)[0].max() < 0.8
    prj.change_roof(bid, pitch=55.0, checkpoint=False, base=base)
    assert _drawn(prj)[0].max() < 0.8


def _bare(prj, bid):
    slot = prj.building_face_textures.get(bid, {})
    return [r[0] for r in prj._face_records(prj.building(bid)) if r[6] and r[2][2] > 0.05 and r[0] not in slot]


@pytest.mark.parametrize("pitches", [(60,), (60, 40), (75, 50), (66, 50), (62, 75, 50), (30, 75, 30)], ids=str)
@pytest.mark.parametrize("kind", ["hip", "pyramid", "gable"])
def test_any_pitch_typed_one_after_the_other_keeps_the_photo(house, kind, pitches):
    """60 degrees is just where a roof begins for the photo: half of the slope was a wall, and it lost the photo. And
    from 75 degrees the upright edge beside a slope took its photo from it."""
    prj, bid, gm = house
    prj.set_roof(bid, RoofSpec(kind))
    piece = mp.copy_whole(prj, gm)
    for key in _bare(prj, bid):
        mp.paste_on_face(prj, bid, key, piece)
    for pitch in pitches:
        prj.change_roof(bid, pitch=float(pitch))
        assert not _bare(prj, bid), pitch
        assert _drawn(prj)[0].max() < 0.8, pitch


def test_a_steep_slope_made_less_steep_shows_its_place(tmp_path):
    """The lower slopes of a mansard take the photo as a wall does."""
    prj = Project()
    at = np.array([[-HALF, HALF], [HALF, HALF], [HALF, -HALF], [-HALF, -HALF]])
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_photo(), corners=at)
    b = prj.add_building(box(-17.6, -18.1, 17.6, 18.1), 6.0)
    prj.set_roof(b.id, RoofSpec("mansard"))
    piece = mp.copy_whole(prj, gm)
    for r in prj._face_records(prj.building(b.id)):
        if r[6] and r[2][2] > 0.05:
            mp.paste_on_face(prj, b.id, r[0], piece)
    p = min(rp.handles(prj.building(b.id).roof)[0], key=lambda p: p[0] + p[1])
    _drag(prj, b.id, p, p + (-6.0, -6.0, 0.0))
    s, slot, seen = prj.building(b.id).roof.solid, prj.building_face_textures[b.id], 0
    for o in prj._building_mesh_objects():
        if o.uv is None or o.image is None:
            continue
        T, UV = np.asarray(o.vertices)[o.faces], np.asarray(o.uv)[o.faces]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        n /= np.linalg.norm(n, axis=1)[:, None] + 1e-12
        for t, uv, m in zip(T, UV, n):
            if 0.55 < m[2] < 0.95 and np.linalg.norm(np.cross(t[1] - t[0], t[2] - t[0])) > 2.0:
                q, h, wd = uv.mean(axis=0) % 1.0, *o.image.shape[:2]
                c = np.asarray(o.image)[int((1 - q[1]) * h) % h, int(q[0] * wd) % wd].astype(float)
                assert np.hypot(c[0] / 4 - HALF - t[:, 0].mean(), c[1] / 4 - HALF - t[:, 1].mean()) < 0.8
                seen += 1
    assert seen >= 2 and slot and s.is_closed()


def test_a_roof_over_two_tifs_takes_each_ones_part(tmp_path):
    prj, img = Project(), _photo()
    maps = []
    for name, part, x0, x1 in (("west.tif", img[:, :PX // 2], -HALF, 0.0), ("east.tif", img[:, PX // 2:], 0.0, HALF)):
        at = np.array([[x0, HALF], [x1, HALF], [x1, -HALF], [x0, -HALF]])
        maps.append(_add_geotiff_ground_model(prj, tmp_path, name=name, img=part, corners=at))
    b = prj.add_building(box(-12.0, -18.1, 12.0, 18.1), 6.0)
    prj.set_roof(b.id, RoofSpec("gable", overhang=0.0))
    for r in prj._face_records(prj.building(b.id)):
        if r[6] and r[2][2] > 0.05:
            mp.paste_on_face(prj, b.id, r[0], mp.copy_whole(prj, maps[int(r[2][0] > 0)]))
    top = max(p[2] for p in rp.handles(prj.building(b.id).roof)[0])
    a, c = sorted((p for p in rp.handles(prj.building(b.id).roof)[0] if p[2] > top - 0.01), key=lambda p: p[1])
    prj.move_roof_line(b.id, a, c, (3.0, 0.0, 0.0))
    assert _drawn(prj)[0].max() < 0.8


def test_past_the_edge_of_the_tif_the_part_on_it_is_still_right(tmp_path):
    prj = Project()
    at = np.array([[-HALF, HALF], [-4.0, HALF], [-4.0, -HALF], [-HALF, -HALF]])  # it ends 4 m west of the middle
    gm = _add_geotiff_ground_model(prj, tmp_path, img=_photo()[:, :int(26 * 15)], corners=at)
    b = prj.add_building(box(-17.6, -18.1, 17.6, 18.1), 6.0)
    prj.set_roof(b.id, RoofSpec("hip", overhang=0.0))
    piece = mp.copy_whole(prj, gm)
    for r in prj._face_records(prj.building(b.id)):
        if r[6] and r[2][2] > 0.05 and r[2][0] < 0.3:
            mp.paste_on_face(prj, b.id, r[0], piece)
    for old in (False, True):
        if old:
            _old_file(prj, b.id)
        prj.change_roof(b.id, overhang=1.0 + old)
        off = []
        for o in prj._building_mesh_objects():
            if o.uv is None or o.image is None:
                continue
            for t, uv in zip(np.asarray(o.vertices)[o.faces], np.asarray(o.uv)[o.faces]):
                if np.cross(t[1] - t[0], t[2] - t[0])[2] < 0.05:
                    continue
                w = np.random.default_rng(2).dirichlet([1, 1, 1], 400)
                p, q = w @ t, (w @ uv) % 1.0
                h, wd = o.image.shape[:2]
                rows, cols = ((1 - q[:, 1]) * h).astype(int) % h, (q[:, 0] * wd).astype(int) % wd
                c = np.asarray(o.image)[rows, cols].astype(float)
                d = np.hypot(c[:, 0] / 4 - HALF - p[:, 0], c[:, 1] / 4 - HALF - p[:, 1])
                off.append(d[p[:, 0] < -4.3])
        assert np.concatenate(off).max() < 0.8, old


@pytest.mark.parametrize("way", ["wall", "roof moved", "roof scaled"])
def test_the_photo_stays_when_the_roof_changes_another_way(house, way):
    prj, bid, _gm = house
    if way == "wall":
        prj.set_roof_locked(bid, True)
        prj.push_pull_face(bid, (17.6, 0.0, 3.0), (1.0, 0.0, 0.0), 3.0)
    else:
        prj.set_roof_locked(bid, False)
        base = prj.roof_pose(bid)
        for k in (0.5, 1.0):
            if way == "roof moved":
                prj.move_items([bid], [], 3.0 * k, 0.0, base=base)
            else:
                prj.scale_items([bid], [], 1.0 + 0.2 * k, base=base)
    V = prj.building(bid).roof.solid.vertices
    assert max(np.abs(V[:, 0]).max(), np.abs(V[:, 1]).max()) > 19.0
    assert _drawn(prj)[0].max() < 0.8


def test_a_look_at_a_few_points_does_not_copy_the_whole_tif():
    import tracemalloc
    from types import SimpleNamespace

    sample = SimpleNamespace(image=np.zeros((2000, 2000, 3), np.uint8), bounds=None,
                             world_to_uv=np.array([[1.0, 0, 0], [0, 1.0, 0]]))
    X, Y = np.meshgrid(np.linspace(0, 1, 16), np.linspace(0, 1, 16))
    tracemalloc.start()
    mp._sample_points(sample, X, Y, (0, 0, 0))
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 4e6
