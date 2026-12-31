"""A roof keeps its photo when the photo is gone ("Roofs from the map" on one house and then on another further away
turned the roof of the first one plain).

The photos here tell their place: red goes east and green goes north, one for each half metre from (-64, -64). So what a
roof shows says where on the ground it was taken, and `off` says how far that is from where it should be."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import map_texture_copy as mtc
from postterra_sketchmapper import mapphoto, roofs, stretch
from postterra_sketchmapper.loaders import MeshPart
from postterra_sketchmapper.outlines import ROOF
from postterra_sketchmapper.project import ModelObject, Project

N = 1024  # pixels: a few cm each, so the seam of a picture is not seen at the edge of a roof


def _picture(x0, y0, x1, y1, blue):
    x, y = (np.arange(N) + 0.5) / N * (x1 - x0) + x0, y1 - (np.arange(N) + 0.5) / N * (y1 - y0)
    red, green = np.meshgrid(np.clip((x + 64) * 2, 0, 255), np.clip((y + 64) * 2, 0, 255))
    return np.dstack([red, green, np.full((N, N), blue)]).round().astype(np.uint8)


def _tif(prj, x0, y0, x1, y1, blue, name="site"):
    """A TIF on the ground (its *blue* tells it from another one)."""
    part = MeshPart(vertices=np.array([[x0, y0, 0], [x1, y0, 0], [x1, y1, 0], [x0, y1, 0]], float),
                    faces=np.array([[0, 1, 2], [0, 2, 3]]), uv=np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float),
                    image=_picture(x0, y0, x1, y1, blue))
    m = ModelObject(id=prj._next_model_id(), name=name, parts=[part], matrix=np.eye(4), source=f"C:/photos/{name}.tif")
    prj.models.append(m)
    return m


def _from_the_map(prj, b, blue, source="satellite", margin=mapphoto.GROUND_MARGIN):
    """"Roofs from the map" on house *b* alone, with the map laid on the ground."""
    x0, y0, x1, y1 = b.polygon.bounds
    at = (x0 - margin, y0 - margin, x1 + margin, y1 + margin)
    photo = mapphoto.MapPhoto(image=_picture(*at, blue), bounds=at, source=source)
    mapphoto.apply_map_photo(prj, {b.id: photo.roof_texture(b.polygon.bounds)}, photo.name, (photo, 0.01))
    prj._rebuild()


def _same(P):
    return P[:, :2]


def _points(prj, bid):
    """Many points of the roof of *bid*, and the colour it shows at each. (Not at the upright edges of a roof: they
    stand on the picture's own edge.)"""
    at, colour = [], []
    k = np.array([[.7, .15, .15], [.15, .7, .15], [.15, .15, .7], [1 / 3] * 3])
    for o in prj.model_objects():
        if not o.name.startswith("roof") or o.uv is None or o.image is None:
            continue
        img = np.asarray(o.image)[..., :3].astype(float)
        h, w = img.shape[:2]
        f, V = np.asarray(o.faces)[np.asarray(o.building_ids) == bid], np.asarray(o.vertices)
        n = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        f = f[np.abs(n[:, 2]) > 0.05 * np.linalg.norm(n, axis=1)]
        P, uv = (k @ V[f]).reshape(-1, 3), (k @ np.asarray(o.uv)[f]).reshape(-1, 2) % 1.0
        px = img[h - 1 - (uv[:, 1] * h).astype(int) % h, (uv[:, 0] * w).astype(int) % w]
        at.append(P)
        colour.append(px)
    assert at, "the roof has no picture"
    return np.vstack(at), np.vstack(colour)


def _shown(prj, bid, back=_same):
    """(how far from its place what the roof of *bid* shows is, in metres; the blue it shows), at many points of it.
    *back*: from where a point is now to where it was when the photo was laid."""
    P, px = _points(prj, bid)
    return float(np.hypot(*(px[:, :2] / 2.0 - 64.0 - back(P)).T).max()), {int(b) for b in px[:, 2]}


def _follows(prj, bid, x0, x1):
    """The roof of *bid* shows the ground under it where the photo reaches (x0 .. x1), and is plain past its edge."""
    P, px = _points(prj, bid)
    x = P[:, 0]
    on, past = (x > x0 + 0.3) & (x < x1 - 0.3), (x < x0 - 0.3) | (x > x1 + 0.3)
    if on.any():
        off = np.hypot(*(px[on, :2] / 2.0 - 64.0 - P[on, :2]).T).max()
        assert off < 1.0, f"on its photo the roof shows a place {off:.1f} m away"
    if past.any():
        plain = np.abs(px[past] - np.array(mtc.plain_colour(prj, "roof"))).max()
        assert plain <= 2, "past the photo's edge the roof should be plain"


def _shows(prj, bid, blue, back=_same, tol=1.0):
    off, blues = _shown(prj, bid, back)
    assert blues == {blue}, f"the roof should show the photo with blue {blue}, not {sorted(blues)}"
    assert off < tol, f"the roof shows a place {off:.1f} m away"


def _houses(gap=30.0, roof=None):
    prj = Project()
    a = prj.add_building(box(-20, -5, -10, 5), height=4.0)
    b = prj.add_building(box(-10 + gap, -5, gap, 5), height=4.0)
    prj.build_3d()
    return prj, a, b


def _on_a_tif(at=(-45, -30, 15, 30)):
    """(design, house, TIF): the roof has the TIF's photo and follows it."""
    prj = Project()
    a = prj.add_building(box(-20, -5, -10, 5), height=4.0)
    prj.build_3d()
    t = _tif(prj, *at, 100)
    assert mtc.retexture_selection_from_map(prj, bids=[a.id])["buildings"] == 1
    prj._rebuild()
    _follows(prj, a.id, at[0], at[2])
    return prj, a, t


# --------------------------------------------------------------------------- one house after another
@pytest.mark.parametrize("gap", [20.0, 24.0, 30.0, 60.0])
def test_roofs_from_the_map_on_a_second_house_leaves_the_first_ones_photo(gap):
    prj, a, b = _houses(gap)
    _from_the_map(prj, a, 100)
    _shows(prj, a.id, 100)
    _from_the_map(prj, b, 150)
    _shows(prj, b.id, 150)
    _shows(prj, a.id, 100)  # (it was plain, or plain where the new map does not reach)


def test_a_new_map_that_lies_under_the_whole_first_house_is_taken_by_it_as_before():
    prj, a, b = _houses(8.0)
    _from_the_map(prj, a, 100)
    _from_the_map(prj, b, 150)
    _shows(prj, a.id, 150)


def test_three_houses_in_a_row_each_keep_their_own():
    prj, a, b = _houses(40.0)
    c = prj.add_building(box(-20, 40, -10, 50), height=6.0)
    prj._rebuild()
    for house, blue in ((a, 100), (b, 150), (c, 200)):
        _from_the_map(prj, house, blue)
    for house, blue in ((a, 100), (b, 150), (c, 200)):
        _shows(prj, house.id, blue)


def test_undo_and_redo_of_the_second_house():
    prj, a, b = _houses(30.0)
    _from_the_map(prj, a, 100)
    _from_the_map(prj, b, 150)
    prj.undo()
    prj._rebuild()
    _shows(prj, a.id, 100)
    prj.redo()
    prj._rebuild()
    _shows(prj, a.id, 100)
    _shows(prj, b.id, 150)


# --------------------------------------------------------------------------- the photo deleted, hidden, back again
def _delete(prj, t):
    prj.remove_items([], [t.id])


def _delete_with_another_elsewhere(prj, t):
    _tif(prj, 200, -30, 260, 30, 200, "other")
    prj.remove_items([], [t.id])


def _delete_with_another_under_half_of_it(prj, t):
    _tif(prj, -15, -30, 60, 30, 200, "other")
    prj.remove_items([], [t.id])


def _hide(prj, t):  # (nothing is worked out again before the next change)
    prj.view_hidden_models = frozenset({t.id})


def _hide_with_another_elsewhere(prj, t):
    _tif(prj, 200, -30, 260, 30, 200, "other")
    prj.view_hidden_models = frozenset({t.id})


GONE = [_delete, _delete_with_another_elsewhere, _delete_with_another_under_half_of_it, _hide,
        _hide_with_another_elsewhere]


HOW = {
    "still": lambda prj, i: prj._rebuild(),
    "moved": lambda prj, i: prj.move_items([i], [], 4.0, 3.0),
    "moved far": lambda prj, i: prj.move_items([i], [], 100.0, 3.0),
    "turned 30": lambda prj, i: prj.rotate_items([i], [], 30.0, origin=(-15.0, 0.0)),
    "made longer": lambda prj, i: stretch.stretch_items(prj, [i], [], (2.0, 1.0, 1.0), (-20.0, 0.0, 0.0)),
    "made higher": lambda prj, i: prj.set_building_height(i, 6.0),
}


@pytest.mark.parametrize("how", HOW)
@pytest.mark.parametrize("gone", GONE, ids=lambda f: f.__name__.strip("_"))
def test_a_roof_whose_photo_is_gone_keeps_the_very_picture_it_had(gone, how):
    """As it was before with no photo left at all, now also with a photo of another place in the design."""
    prj, a, t = _on_a_tif()
    was = prj.building_textures[a.id]["roof"]
    gone(prj, t)
    HOW[how](prj, a.id)
    prj._rebuild()
    assert prj.building_textures[a.id]["roof"] is was
    if how in ("still", "made higher"):
        _shows(prj, a.id, 100)


@pytest.mark.parametrize("other", [False, True])
def test_the_photo_shown_again_is_followed_again(other):
    prj, a, t = _on_a_tif()
    (_hide_with_another_elsewhere if other else _hide)(prj, t)
    prj.move_items([a.id], [], 4.0, 3.0)
    prj.view_hidden_models = frozenset()
    prj._rebuild()
    _shows(prj, a.id, 100)
    prj.move_items([a.id], [], 5.0, 5.0)
    _shows(prj, a.id, 100)


def test_a_kept_roof_takes_a_new_photo_once_that_is_under_all_of_it():
    prj, a, t = _on_a_tif()
    was = prj.building_textures[a.id]["roof"]
    prj.remove_items([], [t.id])
    _tif(prj, 0, -30, 60, 30, 200, "other")
    prj._rebuild()
    _shows(prj, a.id, 100)
    prj.move_items([a.id], [], 15.0, 0.0)  # half on it
    assert prj.building_textures[a.id]["roof"] is was
    prj.move_items([a.id], [], 15.0, 0.0)
    _shows(prj, a.id, 200)


def test_roofs_from_the_map_gives_a_kept_roof_the_photo_of_its_place_again():
    prj, a, b = _houses(30.0)
    _from_the_map(prj, a, 100)
    _from_the_map(prj, b, 150)
    prj.move_items([a.id], [], 4.0, 3.0)
    _from_the_map(prj, a, 200)
    _shows(prj, a.id, 200)
    _shows(prj, b.id, 150)


def _paste(prj, a, by, into=None):
    from postterra_sketchmapper.ui import clipboard_tools

    into = into or prj
    clipboard_tools.paste_snapshot(into, clipboard_tools.snapshot_selection(prj, [a.id], []), offset=by)
    into._rebuild()
    return max(b.id for b in into.buildings)


def _shared(prj, bid):
    """(the names of the files in, the text of) the community preset of house *bid*."""
    import io
    import zipfile

    from PIL import Image

    from postterra_sketchmapper import preset_use

    thumb = io.BytesIO()
    Image.fromarray(np.full((256, 256, 3), 200, np.uint8)).save(thumb, "PNG")
    info = {"name": "My house", "category": preset_use.ds.CATEGORIES[0], "description": "x", "tags": [], "author": "a"}
    z = zipfile.ZipFile(io.BytesIO(preset_use.make_preset(prj, [bid], [], info, thumb.getvalue())))
    return z.namelist(), "".join(z.read(n).decode() for n in z.namelist() if n.endswith(".json"))


def _pasted(prj, a):
    return [_paste(prj, a, (30.0, 4.0, 0.0))]


def _placed(prj, a):
    from postterra_sketchmapper.project import _translation

    _d, g = prj.make_component([a.id], [], "Hut")
    g = prj.place_component("Hut", _translation(30.0, 4.0) @ g.matrix)
    return list(prj.group_items(g.id)[0])


def _cut_in_two(prj, a):
    from postterra_sketchmapper import wallcut

    return wallcut.slice_building(prj, a.id, (-14.0, -5.0, 0.0), (-14.0, -5.0, 4.0), (0.0, -1.0, 0.0))[1:]


def _split(prj, a):
    from postterra_sketchmapper import batch5

    halves = batch5.split_by_plane(prj, [a.id], [], (-14.0, 0.0, 2.0), (1.0, 0.0, 0.0))["buildings"]
    return [i for i in halves if i != a.id]


@pytest.mark.parametrize("gone", [None, *GONE], ids=lambda f: f.__name__.strip("_") if f else "there")
@pytest.mark.parametrize("how", [_pasted, _placed, _cut_in_two, _split], ids=lambda f: f.__name__.strip("_"))
def test_a_copy_that_does_not_follow_the_photo_keeps_the_very_picture_it_came_with(how, gone):
    """As before this fix: it is not taken for a house on the photo (it stood plain past the photo's edge, and every
    copy had a picture of its own in the file)."""
    prj, a, t = _on_a_tif()
    was = prj.building_textures[a.id]["roof"]
    new = how(prj, a)
    assert new and not set(new) & set(prj.geotiff_follow_surfaces)
    if gone:
        gone(prj, t)
    prj.move_items(new, [], 25.0, 0.0)
    prj._rebuild()
    assert all(prj.building_textures[i]["roof"] is was for i in new)


@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("gone", GONE[:3], ids=lambda f: f.__name__.strip("_"))
def test_a_component_that_only_moved_opened_and_closed_changes_no_other_copy(gone, opened, tmp_path):
    prj, a, t = _on_a_tif()
    _placed(prj, a)
    gone(prj, t)
    if opened:
        prj = _just_opened(prj, tmp_path)
        prj.add_building(box(40, 40, 50, 50), height=4.0)
        prj._rebuild()
    first = next(g for g in prj.groups if a.id in prj.group_items(g.id)[0])
    prj.sync_definition(first.id)
    prj.move_items([a.id], [], 4.0, 3.0)
    was = {i: prj.building_textures[i]["roof"] for i in prj.building_textures}
    assert len(was) == 2 and prj.sync_definition(first.id) is False
    assert all(prj.building_textures[i]["roof"] is x for i, x in was.items())
    prj.set_surface_texture("roof", np.full((8, 8, 3), 90, np.uint8), 1.0, 1.0, "Tiles", building_ids=[a.id])
    assert prj.sync_definition(first.id) is True  # a roof that was painted does reach the others
    assert [prj.building_textures[i]["roof"].name for i in was if prj.building(i) is not None][0] == "Tiles"


@pytest.mark.parametrize("loose", [False, True])
@pytest.mark.parametrize("gone", [False, True])
def test_a_house_shared_with_the_community_does_not_tell_where_the_photo_was(gone, loose):
    from postterra_sketchmapper import loose_faces

    prj, a, t = _on_a_tif()
    if loose:  # a steep roof's faces are walls: taken apart, they keep the roof's photo as their own
        prj.set_roof(a.id, roofs.RoofSpec("gable", pitch=68.0))
    t.source = "C:/Users/Jane Doe/Private client/site.tif"
    mtc.retexture_selection_from_map(prj, bids=[a.id])
    prj._rebuild()
    if gone:
        prj.remove_items([], [t.id])
    if loose:
        loose_faces.explode(prj, [a.id])
        assert any(x.photo for x in prj.building_face_textures[a.id].values())
    names, text = _shared(prj, a.id)
    assert "Jane" not in text and "Private" not in text and '"photo"' not in text  # presets stay as they were
    assert len([n for n in names if "images/texture" in n]) == 1


def test_no_file_tells_where_the_photo_of_a_roof_was(tmp_path):
    import zipfile

    prj, a, t = _on_a_tif()
    t.source = "C:/Users/Jane Doe/Private client/site.tif"
    mtc.retexture_selection_from_map(prj, bids=[a.id])
    prj.remove_items([], [t.id])
    prj.save(tmp_path / "d.ptsm")
    with zipfile.ZipFile(tmp_path / "d.ptsm") as z:
        assert not any(b"Jane" in z.read(n) for n in z.namelist())


# --------------------------------------------------------------------------- its own photo is still there: as it was
def _plain_part(prj, a):
    img = np.asarray(prj.building_textures[a.id]["roof"].image)[..., :3].reshape(-1, 3).astype(int)
    return float((np.abs(img - np.array(mtc.plain_colour(prj, "roof"))).max(axis=1) <= 2).mean())


def _again(prj, tmp_path):
    prj._rebuild()
    return prj


def _undone(prj, tmp_path):
    prj.move_items([prj.buildings[0].id], [], 1.0, 0.0)
    prj.undo()
    prj._rebuild()
    return prj


def _opened(prj, tmp_path):
    prj.save(tmp_path / "x.ptsm")
    out = Project.open(tmp_path / "x.ptsm")
    out._rebuild()
    return out


@pytest.mark.parametrize("then", [_again, _undone, _opened], ids=lambda f: f.__name__.strip("_"))
def test_a_house_half_off_its_own_photo_is_plain_past_the_edge_and_goes_on_following(then, tmp_path):
    prj, a, t = _on_a_tif((-30, -30, 30, 30))
    prj.move_items([a.id], [], -15.0, 0.0)  # x -35 .. -25: half of it past the edge at -30
    assert _plain_part(prj, a) == pytest.approx(0.5, abs=0.03)
    prj = then(prj, tmp_path)
    a = prj.buildings[0]
    assert _plain_part(prj, a) == pytest.approx(0.5, abs=0.03)
    prj.move_items([a.id], [], 20.0, 0.0)
    _shows(prj, a.id, 100)


def _just_undone(prj, tmp_path):  # (nothing is worked out again before the next change)
    prj.set_building_height(prj.buildings[0].id, 6.0)
    prj.undo()
    return prj


def _just_opened(prj, tmp_path):
    prj.save(tmp_path / "x.ptsm")
    return Project.open(tmp_path / "x.ptsm")


@pytest.mark.parametrize("then", [_just_undone, _just_opened], ids=lambda f: f.__name__.strip("_"))
def test_after_undo_or_opening_a_house_moved_over_the_edge_of_its_photo_still_follows_it(then, tmp_path):
    prj, a, t = _on_a_tif((-30, -30, 30, 30))
    prj = then(prj, tmp_path)
    prj.move_items([prj.buildings[0].id], [], -15.0, 0.0)
    _follows(prj, prj.buildings[0].id, -30, 30)
    prj.move_items([prj.buildings[0].id], [], 3.0, 0.0)
    _follows(prj, prj.buildings[0].id, -30, 30)


def test_across_two_tifs_after_undo():
    prj, a, t = _on_a_tif((-45, -30, -14, 30))
    _tif(prj, -14, -30, 40, 30, 200, "east")
    prj._rebuild()
    _just_undone(prj, None)
    prj.move_items([a.id], [], 0.0, 5.0)
    _follows(prj, a.id, -45, -14)


@pytest.mark.parametrize("dx", [25.5, 30.0, 60.0])  # half a metre over the edge, half off it, wholly off it
@pytest.mark.parametrize("how", ["copied", "a row of copies"])
def test_a_copy_past_the_edge_of_the_photo_follows_the_photo(how, dx):
    prj, a, t = _on_a_tif()
    if how == "copied":
        prj.copy_items([a.id], [], dx, 0.0)
    else:
        prj.array_items([a.id], [], 1, 3, dx / 2, 0.0)
    prj._rebuild()
    assert len(prj.buildings) == (3 if how == "a row of copies" else 2)
    for b in prj.buildings:
        _follows(prj, b.id, -45, 15)


@pytest.mark.parametrize("gone", [_hide, _hide_with_another_elsewhere], ids=lambda f: f.__name__.strip("_"))
def test_a_roof_half_off_its_photo_follows_it_again_when_it_is_shown_again(gone):
    prj, a, t = _on_a_tif((-30, -30, 30, 30))
    prj.move_items([a.id], [], -15.0, 0.0)
    gone(prj, t)
    prj.add_building(box(40, 40, 50, 50), height=4.0)
    prj._rebuild()
    prj.view_hidden_models = frozenset()
    prj.move_items([a.id], [], 3.0, 0.0)
    _follows(prj, a.id, -30, 30)


def test_a_roof_half_off_its_photo_follows_it_after_its_plain_colour_was_changed(tmp_path):
    prj, a, t = _on_a_tif((-30, -30, 30, 30))
    prj.move_items([a.id], [], -15.0, 0.0)
    prj.set_color(ROOF, (90, 60, 200))
    prj = _opened(prj, tmp_path)
    prj.move_items([prj.buildings[0].id], [], 3.0, 0.0)
    _follows(prj, prj.buildings[0].id, -30, 30)


def test_a_photo_moved_away_is_followed_as_before():
    prj, a, t = _on_a_tif()
    prj.move_items([], [t.id], 60.0, 0.0)
    assert _plain_part(prj, a) > 0.99
    prj.move_items([], [t.id], -58.0, 0.0)
    _shows(prj, a.id, 100, lambda P: P[:, :2] - (2.0, 0.0))


def test_a_roof_that_turned_plain_in_an_older_file_takes_the_photo_when_it_stands_on_it(tmp_path):
    prj, a, t = _on_a_tif()
    prj.move_items([a.id], [], 80.0, 0.0)  # off its own photo: plain
    assert _plain_part(prj, a) > 0.99
    prj.save(tmp_path / "x.ptsm")
    prj = Project.open(tmp_path / "x.ptsm")
    prj._rebuild()
    prj.move_items([a.id], [], -78.0, 0.0)
    _shows(prj, a.id, 100)


# --------------------------------------------------------------------------- saved and opened, and other roofs
def _as_before(path):
    """The file at *path* as the version before this one wrote it."""
    import json
    import shutil
    import zipfile

    old = path.with_suffix(".old")
    with zipfile.ZipFile(path) as z, zipfile.ZipFile(old, "w") as w:
        for n in z.namelist():
            data = z.read(n)
            if n == "project.json":
                doc = json.loads(data)
                for d in doc["building_textures"].values():
                    for row in d.values():
                        row.pop("photo", None)
                data = json.dumps(doc).encode()
            w.writestr(n, data)
    shutil.move(old, path)


def test_an_older_file_with_the_house_off_its_photo_follows_it_again_when_it_comes_back(tmp_path):
    prj, a, t = _on_a_tif()
    prj.move_items([a.id], [], 80.0, 0.0)  # wholly off it: plain
    prj.save(tmp_path / "d.ptsm")
    _as_before(tmp_path / "d.ptsm")
    prj = Project.open(tmp_path / "d.ptsm")
    prj._rebuild()
    for dx in (-50.0, -3.0, -25.0):  # x 10..20, 7..17, -18..-8 (the photo ends at 15)
        prj.move_items([a.id], [], dx, 0.0)
        _follows(prj, a.id, -45, 15)


def test_an_older_file_with_the_photo_hidden_follows_it_again_when_it_is_shown(tmp_path):
    prj, a, t = _on_a_tif()
    prj.add_layer("Photos")
    prj.move_to_layer([], [t.id], "Photos")
    prj.move_items([a.id], [], 30.0, 0.0)  # x 10..20, half off it
    prj.set_layer_visible("Photos", False)
    prj.save(tmp_path / "d.ptsm")
    _as_before(tmp_path / "d.ptsm")
    prj = Project.open(tmp_path / "d.ptsm")
    prj._rebuild()
    prj.set_layer_visible("Photos", True)
    prj.move_items([a.id], [], -3.0, 0.0)
    _follows(prj, a.id, -45, 15)


@pytest.mark.parametrize("gap, reach", [(20.0, -14.0), (24.0, -10.0), (60.0, 26.0)])
def test_in_an_older_file_roofs_from_the_map_as_the_first_thing_done_leaves_the_other_house_its_photo(
        gap, reach, tmp_path):
    prj, a, b = _houses(gap)
    _from_the_map(prj, a, 100, margin=4.0)
    prj.save(tmp_path / "d.ptsm")
    _as_before(tmp_path / "d.ptsm")
    prj = Project.open(tmp_path / "d.ptsm")
    a, b = prj.buildings
    _from_the_map(prj, b, 200, margin=gap - 10.0 - reach)  # the new map's west edge is at x = reach
    _shows(prj, a.id, 100)
    _shows(prj, b.id, 200)


def test_in_an_older_file_a_house_moved_off_its_photo_as_the_first_thing_done_is_plain(tmp_path):
    prj, a, t = _on_a_tif()
    prj.save(tmp_path / "d.ptsm")
    _as_before(tmp_path / "d.ptsm")
    prj = Project.open(tmp_path / "d.ptsm")
    prj.move_items([a.id], [], 90.0, 0.0)
    assert _plain_part(prj, a) > 0.99


def test_opening_an_older_file_keeps_the_very_pictures_it_has(tmp_path):
    prj, a, t = _on_a_tif()
    prj.move_items([], [t.id], 3.0, 0.0)
    had = prj.building_textures[a.id]["roof"]
    prj.save(tmp_path / "d.ptsm")
    _as_before(tmp_path / "d.ptsm")
    prj = Project.open(tmp_path / "d.ptsm")
    has = prj.building_textures[a.id]["roof"]
    assert has.photo == had.photo and (has.tile_w, has.tile_h, has.name) == (had.tile_w, had.tile_h, had.name)
    assert np.array_equal(has.image[..., :3], had.image[..., :3])
    assert not prj.has_unsaved_changes and not prj.can_undo


# --------------------------------------------------------------------------- the same photo under another number
def _cut_and_pasted(prj, a, t):
    from postterra_sketchmapper.ui import clipboard_tools

    held = clipboard_tools.snapshot_selection(prj, [], [t.id])
    prj.remove_items([], [t.id])
    clipboard_tools.paste_snapshot(prj, held, offset=(0.0, 0.0, 0.0))
    prj._rebuild()


def _imported_again(prj, a, t):
    prj.remove_items([], [t.id])
    prj._rebuild()
    _tif(prj, -45, -30, -14, 30, 100)
    prj._rebuild()


def _numbered_anew(prj, a, t):  # as a TIF in a component is when another copy of it was edited
    t.id = prj._next_model_id()


@pytest.mark.parametrize("how", [_cut_and_pasted, _imported_again, _numbered_anew], ids=lambda f: f.__name__.strip("_"))
def test_a_photo_that_only_got_another_number_is_still_followed(how):
    prj, a, t = _on_a_tif((-45, -30, -14, 30))  # the house is x -20 .. -10: half past its edge
    _tif(prj, 200, 0, 260, 60, 200, "other")  # so that the photo's number is not given out again
    how(prj, a, t)
    a, t = prj.buildings[-1], next(m for m in prj.models if m.source.endswith("site.tif"))
    prj.move_items([a.id], [], 3.0, 0.0)
    _follows(prj, a.id, -45, -14)
    prj.move_items([a.id], [t.id], 0.0, 20.0)
    P, px = _points(prj, a.id)
    on, past = P[:, 0] < -14.3, P[:, 0] > -13.7
    assert np.hypot(*(px[on, :2] / 2.0 - 64.0 - P[on, :2] + (0.0, 20.0)).T).max() < 1.0
    assert np.abs(px[past] - np.array(mtc.plain_colour(prj, "roof"))).max() <= 2
    prj.move_items([a.id], [], 90.0, 0.0)
    assert _plain_part(prj, a) > 0.99


def test_photos_without_a_file_are_told_apart_by_their_number():
    prj, a, t = _on_a_tif()
    for source in ("", "placed-image:"):  # as a pasted picture has it
        t.source = source
        s = mtc.sample_from_ground_model(t)
        other = replace(s, photo=mtc.photo_of(replace(t, id=t.id + 5)))
        roof = replace(prj.building_textures[a.id]["roof"], photo=s.photo)
        assert not mtc._photo_gone(roof, {s.photo}, s, (-20, -5, -10, 5))
        assert mtc._photo_gone(roof, {other.photo}, other, (-20, -5, -10, 5))


@pytest.mark.parametrize("n, size", [(700, 1024), (1500, 1024), (3000, 1024), (3000, 2048)])
def test_a_map_full_of_fine_detail_is_known_again_in_a_compact_file(n, size):
    import io

    from PIL import Image

    from postterra_sketchmapper import compact

    r = np.random.default_rng(n)
    im = np.repeat(r.normal(0, 25, (n, n, 1)), 3, axis=2)  # grain: tree crowns, gravel
    im += np.kron(r.normal(90, 40, (5, 5, 3)), np.ones((n // 5, n // 5, 1)))  # fields
    for _ in range(n // 3):  # roofs, cars, white lines
        (x, y), (w, h) = r.integers(0, n - 30, 2), r.integers(3, 30, 2)
        im[y:y + h, x:x + w] = r.normal(110, 60, 3)
    im = np.clip(im, 0, 255).astype(np.uint8)
    small = np.asarray(Image.open(io.BytesIO(compact.image_bytes(im, {"lock_textures": False, "texture_size": size})[0])))
    names = []
    for x, image in ((0.0, im), (50.0, small), (90.0, np.roll(im, n // 3, axis=1))):  # (each elsewhere: by its look)
        part = MeshPart(np.array([[x, 0, 0], [x + 60, 0, 0], [x, 60, 0]]), np.array([[0, 1, 2]]), image=image)
        names.append(mtc.photo_of(ModelObject(id=1, name="Map", parts=[part], matrix=np.eye(4),
                                              source="map-photo:satellite")))
    assert mtc._among(names[0], {names[1]})
    assert not mtc._among(names[0], {names[2]}), "another place"


def test_a_compact_file_with_smaller_pictures_goes_on_following_the_map(tmp_path):
    prj, a, b = _houses(30.0)
    _from_the_map(prj, a, 100, margin=6.0)  # the map: x -26 .. -4
    prj.move_items([a.id], [], 10.0, 0.0)  # half off it
    plate = next(m for m in prj.models)
    img = np.asarray(plate.parts[0].image).astype(int)
    noise = np.random.default_rng(1).integers(-6, 7, img.shape)  # what JPEG does to it
    plate.parts = [replace(plate.parts[0], image=np.clip(img + noise, 0, 255).astype(np.uint8)[::2, ::2])]
    prj.save(tmp_path / "d.ptsm")
    prj = Project.open(tmp_path / "d.ptsm")
    prj._rebuild()
    prj.move_items([a.id], [], -3.0, 0.0)  # x -13 .. -3: the east part, plain before, has come on to the map
    P, px = _points(prj, a.id)
    came = (P[:, 0] > -6.8) & (P[:, 0] < -4.2)
    plain = np.abs(px[came] - np.array(mtc.plain_colour(prj, "roof"))).max(axis=1) <= 2
    assert came.any() and not plain.any(), "it is still plain where the map lies under it now"


def _spot(im):  # Tools > Materials and pictures > Paint on a surface
    im[-60:-20, 20:60] = 128
    return im


CHANGED = {"a spot painted on it": _spot, "brighter": lambda im: np.clip(im * 1.2 + 9, 0, 255).astype(np.uint8)}


@pytest.mark.parametrize("change", CHANGED)
def test_a_map_that_was_painted_on_is_still_followed(change, tmp_path):
    """House b stands half past the edge of the map laid for house a, and goes on following it."""
    prj, a, b = _houses(16.0)
    _from_the_map(prj, a, 100)
    (m,) = prj.models
    x0, x1 = (float(f(np.asarray(m.world_parts()[0][1])[:, 0])) for f in (np.min, np.max))
    prj.move_items([b.id], [], x1 - 11.0, 0.0)
    assert mtc.retexture_selection_from_map(prj, bids=[b.id])["buildings"] == 1
    prj._rebuild()
    _follows(prj, b.id, x0, x1)
    m.parts = [replace(m.parts[0], image=CHANGED[change](np.array(m.parts[0].image)))]
    prj._rebuild()
    was = prj.building_textures[b.id]["roof"]
    for prj in (prj, _just_opened(prj, tmp_path)):
        prj.move_items([b.id], [], -1.0, 0.0)
        prj._rebuild()
        now = prj.building_textures[b.id]["roof"]
        assert now is not was and mtc._among(now.photo, {mtc.photo_of(prj.models[0])})
        was = now
        if "spot" in change:
            _follows(prj, b.id, x0, x1)


def test_the_same_map_is_known_again_and_another_one_is_not():
    def name(*shade, number=1, source="map-photo:satellite", at=0.0):
        im = np.clip(_picture(-26, -11, -4, 11, 100).astype(int) + shade, 0, 255).astype(np.uint8)
        part = MeshPart(np.array([[at, 0, 0], [at + 22, 0, 0], [at, 22, 0]], float), np.array([[0, 1, 2]]), image=im)
        return mtc.photo_of(ModelObject(id=number, name="Map", parts=[part], matrix=np.eye(4), source=source))

    here = name(0, 0, 0)
    assert mtc._among(here, {name(1, -1, 2)})  # a little off, as JPEG leaves it
    assert mtc._among(here, {name(0, 0, 0, at=30.0)})  # it was moved
    assert mtc._among(here, {name(80, 0, 0)})  # it was painted on
    assert not mtc._among(here, {name(8, 0, 0, at=30.0), name(0, 0, 0, number=2),
                                 name(0, 0, 0, source="map-photo:street")})
    land = np.full((600, 600, 3), (242, 239, 233), np.uint8)  # two street maps of 60 m, one with a 3 m road in it
    road = land.copy()
    road[290:320] = 255
    parts = [MeshPart(np.array([[x, 0, 0], [x + 60, 0, 0], [x, 60, 0]], float), np.array([[0, 1, 2]]), image=im)
             for x, im in ((0.0, land), (40.0, road))]
    a, b = (mtc.photo_of(ModelObject(id=1, name="Map", parts=[p], matrix=np.eye(4), source="map-photo:streets"))
            for p in parts)
    assert not mtc._among(a, {b})
    there = name(0, 0, 0, at=30.0)
    number, file, look, place = here.split("|")
    assert not mtc._among("1|damaged", {here}) and not mtc._among("1|damaged||", {here})
    for damaged in (look[:-2] + "zz", look[:-2] + "  ", look[:-4] + " \n  ", look[:60] + "    " + look[64:], ""):
        assert not mtc._among("|".join((number, file, damaged, place)), {there})
    for damaged in ("", "x", "nan,nan,nan,nan", "inf,0,1,2", place + ",1", place.replace(",", ";")):
        assert not mtc._among("|".join((number, file, "00" * 192, damaged)), {here, there})


@pytest.mark.parametrize("gone", GONE[:3], ids=lambda f: f.__name__.strip("_"))
def test_a_kept_photo_is_still_kept_after_saving_and_opening(gone, tmp_path):
    prj, a, t = _on_a_tif()
    gone(prj, t)
    prj = _just_opened(prj, tmp_path)
    was = prj.building_textures[a.id]["roof"]
    assert was.photo
    prj._rebuild()
    prj.set_building_height(a.id, 6.0)
    assert prj.building_textures[a.id]["roof"] is was
    _shows(prj, a.id, 100)


@pytest.mark.parametrize("online, pitch", [(True, 25.0), (True, 68.0), (False, 25.0), (False, 55.0)])
def test_a_gable_roof_flat_or_steep(online, pitch):
    prj, a, b = _houses(60.0)
    prj.set_roof(a.id, roofs.RoofSpec("gable", pitch=pitch))
    prj._rebuild()
    if online:
        _from_the_map(prj, a, 100)
        _from_the_map(prj, b, 150)
    else:
        t = _tif(prj, -45, -30, 15, 30, 100)
        mtc.retexture_selection_from_map(prj, bids=[a.id])
        prj._rebuild()
        _delete_with_another_elsewhere(prj, t)
    _shows(prj, a.id, 100)


def test_with_auto_follow_off_nothing_is_changed():
    prj, a, b = _houses(60.0)
    _from_the_map(prj, a, 100)
    prj.auto_geotiff_follow = False
    was = prj.building_textures[a.id]["roof"]
    _from_the_map(prj, b, 150)
    assert prj.building_textures[a.id]["roof"] is was


# --------------------------------------------------------------------------- the tools that change a roof's picture
@pytest.mark.parametrize("gone", GONE[:3], ids=lambda f: f.__name__.strip("_"))
def test_a_kept_photo_renamed_in_the_materials_stays_and_copies_still_share_it(gone):
    from postterra_sketchmapper import materials

    prj, a, t = _on_a_tif()
    _placed(prj, a)
    gone(prj, t)
    m = next(m for m in materials.materials_in(prj) if m.name == "site")
    materials.edit(prj, m.key, name="House photo")
    prj._rebuild()
    _shows(prj, a.id, 100)
    roofs_now = [s["roof"] for s in prj.building_textures.values()]
    assert len(roofs_now) == 2 and roofs_now[0] is roofs_now[1] and roofs_now[0].name == "House photo"


@pytest.mark.parametrize("gone", GONE[:3], ids=lambda f: f.__name__.strip("_"))
def test_brick_put_on_a_kept_roof_in_the_materials_stays_brick_on_every_copy(gone):
    from postterra_sketchmapper import materials

    prj, a, t = _on_a_tif()
    _placed(prj, a)
    gone(prj, t)
    brick = np.random.default_rng(1).integers(0, 255, (32, 32, 3), np.uint8)
    m = next(m for m in materials.materials_in(prj) if m.name == "site")
    materials.put_in_place(prj, m.key, materials.add(prj, "Brick", brick))
    prj.move_items([a.id], [], 1.0, 0.0)
    assert [s["roof"].name for s in prj.building_textures.values()] == ["Brick", "Brick"]


# --------------------------------------------------------------------------- in the window
@pytest.fixture
def win(qapp):
    from postterra_sketchmapper.gui import MainWindow

    w = MainWindow()
    w.synchronous = True
    w._may_close = lambda *a: True
    w.a = w.project.add_building(box(-20, -5, -10, 5), height=4.0)
    w.b = w.project.add_building(box(30, -5, 40, 5), height=4.0)
    w.project.build_3d()
    w._after_model_change()
    w.bld_list.clearSelection()
    qapp.processEvents()
    yield w
    w.close()


def _on_roof(b):
    x0, y0, x1, y1 = b.polygon.bounds
    return {"bid": b.id, "mid": None, "pos": np.array([(x0 + x1) / 2, (y0 + y1) / 2, b.roof_z]),
            "normal": np.array([0.0, 0.0, 1.0]), "obj": None, "cell": None, "part": None, "roof": False}


def _colours(prj, bid):
    """What the roof of *bid* shows at 100 points of it."""
    o = next(o for o in prj.model_objects() if o.name.startswith("roof") and o.image is not None
             and (np.asarray(o.building_ids) == bid).any())
    f = np.asarray(o.faces)[np.asarray(o.building_ids) == bid]
    k = np.random.default_rng(1).dirichlet((1, 1, 1), 50) * 0.9 + 1 / 30
    uv = (k @ np.asarray(o.uv)[f]).reshape(-1, 2) % 1.0
    img = np.asarray(o.image)[..., :3].astype(int)
    h, w = img.shape[:2]
    return img[h - 1 - (uv[:, 1] * h).astype(int) % h, (uv[:, 0] * w).astype(int) % w]


def test_roofs_from_the_map_on_one_selected_house_and_then_on_the_other(win):
    from test_texture_on_walls import _online

    win.gm = _tif(win.project, 300, 300, 310, 310, 0)
    tiles = _online(win)  # (takes the TIF away and places the design on the map: made-up tiles)
    prj = win.project
    assert win.paint_roofs_from_map([win.a.id], ground=True)
    was = _colours(prj, win.a.id)
    assert len(tiles.keys) and len(np.unique(was, axis=0)) > 3
    assert win.paint_roofs_from_map([win.b.id], ground=True)
    assert len([m for m in prj.models if str(m.source).startswith(mapphoto.SOURCE_PREFIX)]) == 1
    assert np.array_equal(_colours(prj, win.a.id), was)  # it was plain
    assert len(np.unique(_colours(prj, win.b.id), axis=0)) > 3
    win.undo()
    win._after_model_change()
    assert np.array_equal(_colours(prj, win.a.id), was)


@pytest.mark.parametrize("gone", GONE[:3], ids=lambda f: f.__name__.strip("_"))
def test_a_kept_photo_placed_by_hand_stays_as_it_was_placed(win, gone):
    prj = win.project
    t = _tif(prj, -45, -30, 15, 30, 100)
    mtc.retexture_selection_from_map(prj, bids=[win.a.id])
    win._after_model_change()
    gone(prj, t)
    win._after_model_change()
    assert win.begin_texture_position(_on_roof(prj.building(win.a.id)))
    win._texpos_state["dirty"] = True  # Done with the pins as they were
    assert win.finish_texture_position()
    placed = prj.building_textures[win.a.id]["roof"]
    prj.set_building_height(win.a.id, 6.0)
    win._after_model_change()
    assert prj.building_textures[win.a.id]["roof"] is placed
    _shows(prj, win.a.id, 100)
