"""The satellite map under the design: tiles, zoom, the area around the design, the cache, the drape."""
import io
import math
import urllib.error

import numpy as np
import pytest
from PIL import Image

from postterra_sketchmapper.geo import GeoFrame, Location
from postterra_sketchmapper.osm import (CREDIT, MAX_TILES, TILE, TILE_URL, USER_AGENT, MapCancelled, MapOffline,
                                        TileCache,
                                        design_area, drape_mesh, fetch_tile, lonlat_to_pixel, map_area,
                                        map_image, metres_per_pixel, needs_refetch, pick_zoom)


def _png(colour=(10, 200, 30)):
    buf = io.BytesIO()
    Image.new("RGB", (TILE, TILE), colour).save(buf, format="PNG")
    return buf.getvalue()


class _Reply:
    def __init__(self, data):
        self._data = data

    def read(self):
        return self._data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def _never(*_a, **_k):
    raise AssertionError("the network was used")


def _offline(*_a, **_k):
    raise urllib.error.URLError("no network")


def _recording(seen, data=None):
    def opener(req, timeout=None):
        seen.append(req)
        return _Reply(_png() if data is None else data)
    return opener


def _frame():
    return GeoFrame(Location(lat=3.139, lon=101.687))


def _tile_count(z, lon0, lat0, lon1, lat1):
    xa, ya = lonlat_to_pixel(min(lon0, lon1), max(lat0, lat1), z)
    xb, yb = lonlat_to_pixel(max(lon0, lon1), min(lat0, lat1), z)
    return (int(xb // TILE) - int(xa // TILE) + 1) * (int(yb // TILE) - int(ya // TILE) + 1)


def _tiles_needed(m):
    return (m.image.width // TILE) * (m.image.height // TILE)


def test_the_constants():
    assert (TILE, MAX_TILES) == (256, 144)  # 144: a 2.5 km map still gets about a metre a pixel
    # Esri's satellite pictures, as SketchUp's Add Location and the Location window's map use (row before column)
    assert TILE_URL == "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
    assert CREDIT == "Powered by Esri · Esri, Maxar, Earthstar Geographics, GIS community"


def test_web_mercator_pixels_match_known_tiles():
    assert lonlat_to_pixel(0, 0, 1) == pytest.approx((256, 256))
    x, y = lonlat_to_pixel(-0.1276, 51.5072, 10)  # London is in tile 10/511/340
    assert (int(x // 256), int(y // 256)) == (511, 340)


def test_metres_per_pixel():
    assert metres_per_pixel(0, 0) == pytest.approx(156543.03392)
    assert metres_per_pixel(60, 1) == pytest.approx(156543.03392 * 0.5 / 2)


def test_the_zoom_gives_about_half_a_metre_and_at_most_max_tiles():
    assert pick_zoom(101.70, 3.15, 101.7011, 3.1508) == 18  # ~120 x 90 m in Kuala Lumpur: 0.6 m a pixel
    z = pick_zoom(101.6, 3.0, 101.8, 3.2)
    assert _tile_count(z, 101.6, 3.0, 101.8, 3.2) <= MAX_TILES < _tile_count(z + 1, 101.6, 3.0, 101.8, 3.2)


def test_the_area_has_a_margin_of_40m_or_30_percent():
    assert design_area((0, 0, 10, 10)) == (-40, -40, 50, 50)
    assert design_area((0, 0, 1000, 500)) == (-300, -150, 1300, 650)


def test_a_map_size_gives_a_square_round_the_design_middle():
    # round the design, not the drawing's 0,0: a file whose numbers start at its corner (or a design modelled to one
    # side of the pin) still gets a map of that size under it, not a bigger, blurrier one reaching back to 0,0
    assert map_area((0, 0, 0, 0), 2500) == (-1250, -1250, 1250, 1250)  # nothing modelled yet: round the spot clicked
    assert map_area((100, 0, 120, 20), 1000) == (-390, -490, 610, 510)
    assert map_area((3000, 0, 3500, 20), 1000) == (2750, -490, 3750, 510)


def test_no_map_size_is_just_round_the_design():
    b = (0, 0, 10, 10)
    assert map_area(b, 0) == design_area(b)
    assert map_area(b) == design_area(b)


def test_a_design_bigger_than_the_map_size_still_gets_all_its_map():
    assert map_area((0, 0, 3000, 100), 1000) == (-900, -450, 3900, 550)


def test_a_2_5_km_map_in_kuching_is_zoom_17():
    frame = GeoFrame(Location(lat=1.5597561, lon=110.345397))
    x0, y0, x1, y1 = map_area((0, 0, 0, 0), 2500)
    ll = frame.lonlat([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])
    lon0, lat0, lon1, lat1 = ll[:, 0].min(), ll[:, 1].min(), ll[:, 0].max(), ll[:, 1].max()
    assert pick_zoom(lon0, lat0, lon1, lat1) == 17  # about 1.2 m a pixel
    assert _tile_count(17, lon0, lat0, lon1, lat1) <= MAX_TILES


def test_tiles_come_from_the_cache_without_the_network(tmp_path):
    c = TileCache(tmp_path)
    c.put(18, 1, 2, b"png")
    assert c.path(18, 1, 2) == tmp_path / "18" / "1" / "2.png"
    assert fetch_tile(18, 1, 2, c, opener=_never) == b"png"


def test_a_fetch_sends_only_the_app_name_and_keeps_the_tile(tmp_path):
    seen = []
    c = TileCache(tmp_path)
    data = fetch_tile(18, 1, 2, c, opener=_recording(seen))
    req = seen[0]
    assert req.full_url == "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/18/2/1"
    assert dict(req.header_items()) == {"User-agent": USER_AGENT}
    assert USER_AGENT.startswith("PostTerra-SketchMapper/")
    assert c.get(18, 1, 2) == data  # fetched once, kept for next time


def test_a_page_that_is_not_a_picture_is_not_kept(tmp_path):
    """A hotel or airport wifi answers every address with its login page: that must never become a map tile."""
    c = TileCache(tmp_path)
    with pytest.raises(MapOffline):
        fetch_tile(18, 1, 2, c, opener=_recording([], data=b"<html><body>Log in to the wifi</body></html>"))
    assert c.get(18, 1, 2) is None


def test_a_jpeg_tile_is_kept(tmp_path):
    buf = io.BytesIO()
    Image.new("RGB", (TILE, TILE), (90, 120, 60)).save(buf, format="JPEG")
    c = TileCache(tmp_path)
    assert fetch_tile(18, 1, 2, c, opener=_recording([], data=buf.getvalue())) == buf.getvalue()
    assert c.get(18, 1, 2) == buf.getvalue()


def test_a_broken_tile_in_the_cache_is_dropped(tmp_path):
    from postterra_sketchmapper.osm import _corners_lonlat, _tile_range

    frame, area = _frame(), (0, 0, 50, 50)
    ll = _corners_lonlat(frame, area)
    z = pick_zoom(ll[:, 0].min(), ll[:, 1].min(), ll[:, 0].max(), ll[:, 1].max())
    tx0, ty0, tx1, ty1 = _tile_range(ll[:, 0].min(), ll[:, 1].min(), ll[:, 0].max(), ll[:, 1].max(), z)
    c = TileCache(tmp_path)
    c.put(z, tx0, ty0, b"<html>old login page</html>")
    m = map_image(frame, area, c, opener=_offline)
    assert m.missing >= 1 and c.get(z, tx0, ty0) is None  # fetched again next time


def test_offline_raises_map_offline(tmp_path):
    with pytest.raises(MapOffline):
        fetch_tile(18, 1, 2, TileCache(tmp_path), opener=_offline)

    def refused(*_a, **_k):
        raise OSError("connection refused")

    with pytest.raises(MapOffline):
        fetch_tile(18, 1, 3, TileCache(tmp_path), opener=refused)


def test_the_map_is_fetched_again_only_when_the_design_outgrows_it():
    mapped = design_area((0, 0, 20, 10))
    assert needs_refetch(None, (0, 0, 20, 10))
    assert not needs_refetch(mapped, (2, 2, 25, 12))
    assert needs_refetch(mapped, (0, 0, 200, 10))


def test_the_map_is_stitched_from_its_tiles(tmp_path):
    seen = []
    m = map_image(_frame(), (-50, -50, 50, 50), TileCache(tmp_path), opener=_recording(seen))
    assert not m.offline and m.missing == 0 and len(seen) == _tiles_needed(m)
    assert m.image.width % TILE == 0 and m.image.height % TILE == 0
    assert m.image.getpixel((5, 5))[:3] == (10, 200, 30)
    assert m.origin_px == (m.origin_px[0] // TILE * TILE, m.origin_px[1] // TILE * TILE)


def test_offline_with_nothing_cached_gives_no_map(tmp_path):
    m = map_image(_frame(), (0, 0, 50, 50), TileCache(tmp_path), opener=_offline)
    assert m.offline and m.missing == _tiles_needed(m)  # the window shows the message and no map
    assert m.image.getpixel((5, 5))[:3] == (0xDD, 0xDD, 0xDD)


def test_offline_uses_the_tiles_kept_before(tmp_path):
    c = TileCache(tmp_path)
    full = map_image(_frame(), (0, 0, 50, 50), c, opener=_recording([]))
    again = map_image(_frame(), (0, 0, 50, 50), c, opener=_offline)
    assert not again.offline and again.missing == 0 and again.z == full.z


def _drape_uv_matches(frame, area, m, mesh):
    pts = np.asarray(mesh.points)
    ll = frame.lonlat(pts)
    w, h = m.image.size
    want = np.array([[(px - m.origin_px[0]) / w, 1 - (py - m.origin_px[1]) / h]
                     for px, py in (lonlat_to_pixel(lon, lat, m.z) for lon, lat, _ in ll)])
    return np.allclose(np.asarray(mesh.active_texture_coordinates), want, atol=1e-9)


def test_the_drape_covers_the_area_at_its_height(tmp_path):
    frame, area = _frame(), (-30, -20, 70, 40)
    m = map_image(frame, area, TileCache(tmp_path), opener=_recording([]))
    mesh = drape_mesh(frame, area, m, z_height=2.5, n=9)
    assert mesh.n_points == 81
    assert np.allclose(mesh.bounds, (-30, 70, -20, 40, 2.5, 2.5))
    assert _drape_uv_matches(frame, area, m, mesh)
    uv = np.asarray(mesh.active_texture_coordinates)
    assert uv.min() >= 0 and uv.max() <= 1


def test_the_texture_follows_a_turned_map_grid(tmp_path):
    # UTM 47N far from its central meridian (99 E): grid north is not true north, so the map lies turned
    import pyproj

    e, n = pyproj.Transformer.from_crs(4326, 32647, always_xy=True).transform(102.0, 60.0)
    frame = GeoFrame(Location(epsg=32647), offset=(e, n, 0.0))
    area = (0, 0, 100, 100)
    m = map_image(frame, area, TileCache(tmp_path), opener=_recording([]))
    mesh = drape_mesh(frame, area, m, z_height=0.0, n=5)
    assert _drape_uv_matches(frame, area, m, mesh)
    uv = np.asarray(mesh.active_texture_coordinates).reshape(5, 5, 2)
    # the left edge of the area (x = 0) is not a vertical line on the map: its u changes going north
    assert abs(uv[0, 0, 0] - uv[-1, 0, 0]) > 1e-4 or abs(uv[0, 0, 0] - uv[0, -1, 0]) > 1e-4
    assert math.isfinite(uv.sum())


def test_a_turned_2_5_km_map_is_still_zoom_17_and_fetches_only_what_shows(tmp_path):
    frame = GeoFrame(Location(lat=1.5597561, lon=110.345397, north=45.0))
    seen = []
    m = map_image(frame, map_area((0, 0, 0, 0), 2500), TileCache(tmp_path), opener=_recording(seen))
    assert m.z == 17, "a turned design got a blurrier map"
    assert len(seen) == m.needed <= MAX_TILES and m.missing == 0
    assert m.needed < _tiles_needed(m), "tiles outside the turned square were fetched"


def test_a_map_on_its_way_stops_when_cancelled(tmp_path):
    seen = []
    with pytest.raises(MapCancelled):
        map_image(_frame(), (0, 0, 50, 50), TileCache(tmp_path), opener=_recording(seen), cancelled=lambda: True)
    assert not seen, "a cancelled map still fetched tiles"


def test_a_huge_area_picks_its_zoom_without_listing_every_tile():
    import time

    from postterra_sketchmapper.osm import _corners_lonlat, pick_zoom_for, tiles_under

    frame = GeoFrame(Location(lat=1.5597561, lon=110.345397, north=30.0))
    corners = _corners_lonlat(frame, (-150000, -150000, 150000, 150000))  # a 300 km imported file
    t = time.perf_counter()
    z = pick_zoom_for(corners)
    assert time.perf_counter() - t < 0.5, "it counted millions of tiles one by one"
    assert len(tiles_under(corners, z)) <= MAX_TILES


def _tiles_at(frame, z, points_xy):
    ll = frame.lonlat([[x, y, 0.0] for x, y in points_xy])
    return {(int(px // TILE), int(py // TILE)) for px, py in (lonlat_to_pixel(lon, lat, z) for lon, lat, _ in ll)}


def _edge_points(area, n=400, out=0.0):
    x0, y0, x1, y1 = area[0] - out, area[1] - out, area[2] + out, area[3] + out
    t = np.linspace(0.0, 1.0, n)
    return ([(x0 + (x1 - x0) * u, y0) for u in t] + [(x1, y0 + (y1 - y0) * u) for u in t]
            + [(x0 + (x1 - x0) * u, y1) for u in t] + [(x0, y0 + (y1 - y0) * u) for u in t])


def _fetched(seen, z):
    tiles = set()
    for req in seen:
        url = req.full_url if hasattr(req, "full_url") else str(req)
        zz, y, x = (int(v) for v in url.rstrip("/").split("/")[-3:])
        assert zz == z
        tiles.add((x, y))
    return tiles


def test_a_huge_turned_map_misses_no_tile_at_its_edges(tmp_path):
    # far north and very big, the turned square's edges bend on the map (its 4 corners alone miss 13 tiles here)
    frame = GeoFrame(Location(lat=70.0, lon=25.0, north=30.0))
    area = (-1000000, -1000000, 1000000, 1000000)
    seen = []
    m = map_image(frame, area, TileCache(tmp_path), opener=_recording(seen))
    assert _tiles_at(frame, m.z, _edge_points(area)) <= _fetched(seen, m.z)


@pytest.mark.parametrize("lon, north", [(110.3, 45.0), (110.345397, 45.0), (110.37, 45.0), (110.3, 30.0)])
def test_a_turned_map_has_real_map_a_little_past_its_edges(tmp_path, lon, north):
    # seen from far, the picture is blurred (mipmaps): grey tiles right at the edge would show as a grey rim
    frame = GeoFrame(Location(lat=1.5597561, lon=lon, north=north))
    area = map_area((0, 0, 0, 0), 2500)
    seen = []
    m = map_image(frame, area, TileCache(tmp_path), opener=_recording(seen))
    ll = frame.lonlat([[x, y, 0.0] for x, y in _edge_points(area)])
    near = set()  # the tiles of every spot within 30 pixels of the edge, in 16 directions
    for lon, lat, _ in ll:
        px, py = lonlat_to_pixel(lon, lat, m.z)
        for a in np.linspace(0, 2 * np.pi, 16, endpoint=False):
            near.add((int((px + 30 * np.cos(a)) // TILE), int((py + 30 * np.sin(a)) // TILE)))
    assert near <= _fetched(seen, m.z)


def test_a_thin_turned_strip_keeps_its_picture_small(tmp_path):
    frame = GeoFrame(Location(lat=1.5597561, lon=110.345397, north=45.0))
    m = map_image(frame, (-2500, -10, 2500, 10), TileCache(tmp_path), opener=_recording([]))
    assert (m.image.width // TILE) * (m.image.height // TILE) <= 2 * MAX_TILES, "the picture grew too big for memory"
