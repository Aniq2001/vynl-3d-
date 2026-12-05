"""The map's picture on the roofs (mapphoto.py): the right tiles at the right zoom, each roof showing the piece of
the photo under it (also in a drawing turned on the map), the ground plate, and one undo step."""
import io

import numpy as np
import pytest
from shapely.geometry import box

from postterra_sketchmapper import mapphoto
from postterra_sketchmapper.geo import GeoFrame, Location
from postterra_sketchmapper.project import Project

KUCHING = dict(lat=1.5580, lon=110.3440, elevation=12.0)


def frame(north=0.0):
    return GeoFrame(Location(north=north, **KUCHING))


def coded_tile(tx, ty):
    """A tile whose colours say where each pixel is on the map: red = world x, green = world y (mod 256)."""
    c, r = np.meshgrid(np.arange(256), np.arange(256))
    img = np.empty((256, 256, 3), np.uint8)
    img[..., 0] = (tx * 256 + c) % 256
    img[..., 1] = (ty * 256 + r) % 256
    img[..., 2] = (tx * 7 + ty * 13) % 256
    return img


def fetch_all(job, skip=()):
    return {t: (None if t in skip else coded_tile(*t)) for t in job.tiles()}


def expected_world(fr, zoom, xy):
    ll = fr.lonlat([[xy[0], xy[1], 0.0]])[0]
    return mapphoto.lonlat_to_world(ll[0], ll[1], zoom)


def mod_gap(a, b):
    d = abs(float(a) - float(b)) % 256
    return min(d, 256 - d)


def pixel_of(photo, xy):
    x0, _y0, _x1, y1 = photo.bounds
    c = photo.cell
    return photo.image[int((y1 - xy[1]) / c), int((xy[0] - x0) / c)]


def test_the_plan_takes_the_finest_zoom_whose_tiles_fit():
    fr = frame()
    small = mapphoto.plan_photo(fr, (0, 0, 40, 30))
    assert small.zoom == 19 and len(small.tiles()) <= 4
    assert small.cell == pytest.approx(mapphoto.metres_per_pixel(KUCHING["lat"], 19), rel=1e-3)
    big = mapphoto.plan_photo(fr, (-1500, -1500, 1500, 1500))
    assert big.zoom < 19 and len(big.tiles()) <= mapphoto.MAX_TILES
    assert big.cell >= 3000 / mapphoto.MAX_PIXELS
    assert small.url("https://t/{z}/{y}/{x}", small.tx0, small.ty0) == f"https://t/19/{small.ty0}/{small.tx0}"
    with pytest.raises(ValueError):
        mapphoto.plan_photo(fr, (5, 5, 5, 9))


@pytest.mark.parametrize("north", [0.0, 30.0])
def test_the_photo_shows_each_spot_of_the_drawing_where_the_map_has_it(north):
    fr = frame(north)
    job = mapphoto.plan_photo(fr, (-30, -20, 50, 40))
    photo = mapphoto.sample_photo(fr, job, fetch_all(job))
    assert photo.missing == 0.0
    assert photo.image.shape[0] == pytest.approx(60 / job.cell, abs=1.5)
    for xy in [(-20.3, -11.7), (0.0, 0.0), (12.4, 31.9), (44.2, 3.3)]:
        wx, wy = expected_world(fr, job.zoom, xy)
        got = pixel_of(photo, xy)
        assert mod_gap(got[0], np.floor(wx)) <= 1.5 and mod_gap(got[1], np.floor(wy)) <= 1.5, (xy, got, wx, wy)


def test_a_missing_tile_leaves_grey_and_is_counted():
    fr = frame()
    job = mapphoto.plan_photo(fr, (-60, -60, 60, 60))
    assert len(job.tiles()) > 1
    photo = mapphoto.sample_photo(fr, job, fetch_all(job, skip={job.tiles()[0]}))
    assert 0.0 < photo.missing < 1.0
    nothing = mapphoto.sample_photo(fr, job, {})
    assert nothing.missing == 1.0 and np.all(nothing.image == 128)


def roof_colours(prj, bid):
    """For each roof triangle of building *bid*: (its middle, the colour its texture shows there)."""
    out = []
    for obj in prj.model_objects():
        if not obj.name.startswith("roof") or obj.uv is None:
            continue
        mine = np.asarray(obj.building_ids) == bid
        img = np.asarray(obj.image)
        h, w = img.shape[:2]
        for fi in np.nonzero(mine)[0]:
            tri = obj.faces[fi]
            mid = obj.vertices[tri].mean(axis=0)
            u, v = obj.uv[tri].mean(axis=0)
            col = int((u % 1.0) * w) % w
            row = h - 1 - int((v % 1.0) * h) % h  # VTK: v = 0 is the picture's bottom row
            out.append((mid, img[row, col]))
    return out


@pytest.mark.parametrize("north", [0.0, 30.0])
def test_a_painted_roof_shows_the_photo_under_it(north):
    fr = frame(north)
    prj = Project()
    prj.set_location(north=north, **KUCHING)
    a = prj.add_building(box(0, 0, 18, 11), 6.0, base_z=0.0)
    b = prj.add_building(box(30, 5, 42, 25), 9.0, base_z=0.0)
    if prj.building_mesh is None:
        prj.build_3d()
    job = mapphoto.plan_photo(fr, mapphoto.site_bounds([a.polygon, b.polygon], mapphoto.EDGE))
    photo = mapphoto.sample_photo(fr, job, fetch_all(job))
    roofs = {x.id: photo.roof_texture(x.polygon.bounds) for x in (a, b)}
    mapphoto.apply_map_photo(prj, roofs, photo.name)
    for bld in (a, b):
        spots = roof_colours(prj, bld.id)
        assert spots, "no roof faces with the photo"
        for mid, col in spots:
            want = pixel_of(photo, mid[:2])
            assert mod_gap(col[0], want[0]) <= 2 and mod_gap(col[1], want[1]) <= 2, (bld.id, mid, col, want)
    assert prj.building_textures[a.id]["roof"].name == "Satellite photo"
    assert "walls" not in prj.building_textures[a.id]  # only the roofs: a photo from above shows no walls


def test_roofs_and_the_ground_plate_are_one_undo_step_and_the_plate_gives_the_photo_back(tmp_path):
    fr = frame()
    prj = Project()
    prj.set_location(**KUCHING)
    a = prj.add_building(box(0, 0, 10, 10), 5.0, base_z=2.0)
    if prj.building_mesh is None:
        prj.build_3d()
    bounds = mapphoto.site_bounds([a.polygon], mapphoto.GROUND_MARGIN)
    job = mapphoto.plan_photo(fr, bounds)
    photo = mapphoto.sample_photo(fr, job, fetch_all(job))
    res = mapphoto.apply_map_photo(prj, {a.id: photo.roof_texture(a.polygon.bounds)}, photo.name,
                                   plate=(photo, 1.95))
    plate = prj.model(res["plate"])
    assert plate.source == "map-photo:satellite" and plate.layer == mapphoto.PLATE_LAYER
    lo, hi = plate.bounds() if hasattr(plate, "bounds") else plate._bounds_for(plate.matrix)
    assert lo[2] == pytest.approx(1.95) and hi[2] == pytest.approx(1.95)
    back = mapphoto.MapPhoto.from_plate(plate)
    assert back is not None and back.covers(a.polygon.bounds)
    assert np.allclose(back.bounds, photo.bounds) and np.array_equal(back.image, photo.image)
    # again: the old plate is replaced, not stacked
    res2 = mapphoto.apply_map_photo(prj, {}, photo.name, plate=(photo, 1.95))
    assert [m.id for m in prj.models if m.source.startswith("map-photo:")] == [res2["plate"]]
    prj.undo()
    prj.undo()
    assert not any(m.source.startswith("map-photo:") for m in prj.models)
    assert "roof" not in prj.building_textures.get(a.id, {})
    # it is kept in the project file
    prj.redo()
    path = tmp_path / "site.ptsm"
    prj.save(path)
    again = Project.open(path)
    plate2 = next(m for m in again.models if m.source == "map-photo:satellite")
    back2 = mapphoto.MapPhoto.from_plate(plate2)
    assert back2 is not None and np.array_equal(back2.image, photo.image)
    assert again.building_textures[a.id]["roof"].name == "Satellite photo"


def test_tiles_read_from_png_and_jpeg_and_names_say_the_source():
    from PIL import Image

    for fmt in ("PNG", "JPEG"):
        buf = io.BytesIO()
        Image.fromarray(coded_tile(3, 4)).save(buf, format=fmt)
        img = mapphoto.decode_tile(buf.getvalue())
        assert img.shape == (256, 256, 3)
    assert mapphoto.decode_tile(b"not a picture") is None and mapphoto.decode_tile(None) is None
    assert mapphoto.material_source("Satellite photo") == "satellite"
    assert mapphoto.material_source("Street map") == "streets"
    assert mapphoto.material_source("Brick") is None
    assert mapphoto.thumbnail("satellite").shape == (56, 56, 3)
