"""The real height of the ground under a design's map, for Toggle Terrain (ui/maplayer.py).

The heights are the free Terrain Tiles of the AWS Open Data programme (made by Mapzen from SRTM and national height
maps, no key needed): pictures on the same tiles as the satellite map, whose red, green and blue say the height in
metres. SRTM has a height about every 30 m, so hills and valleys show, a kerb or a drain does not."""
from __future__ import annotations

import io
import urllib.request

import numpy as np

from . import osm

TILE_URL = "https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png"
CREDIT = "Heights: Terrain Tiles (Mapzen, AWS Open Data), SRTM"
MAX_ZOOM = 15  # the closest zoom there is
MAX_TILES = 12
STEP = 8.0  # metres between the map's points, if that makes no more of them than MAX_POINTS a side
MIN_POINTS, MAX_POINTS = 33, 193


def decode(data: bytes) -> np.ndarray:
    """(256, 256) heights in metres from a tile's picture."""
    from PIL import Image

    with Image.open(io.BytesIO(data)) as im:
        c = np.asarray(im.convert("RGB"), float)
    return c[:, :, 0] * 256.0 + c[:, :, 1] + c[:, :, 2] / 256.0 - 32768.0


def grid_points(area_xy) -> int:
    """Points a side of the map so it follows the hills."""
    x0, y0, x1, y1 = area_xy
    return int(np.clip(np.ceil(max(x1 - x0, y1 - y0) / STEP) + 1, MIN_POINTS, MAX_POINTS))


class HeightMap:
    """Heights above sea level under an area of the design: ``at(xy)`` for drawing points."""

    def __init__(self, frame, z: int, origin, heights):
        self.frame, self.z, self.origin, self.heights = frame, int(z), origin, np.asarray(heights, float)

    def at(self, xy) -> np.ndarray:
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        ll = self.frame.lonlat(np.column_stack([xy, np.zeros(len(xy))]))
        px = np.array([osm.lonlat_to_pixel(lon, lat, self.z) for lon, lat in ll[:, :2]])
        rows, cols = self.heights.shape
        u = np.clip(px[:, 0] - self.origin[0] - 0.5, 0, cols - 1)  # a pixel's height is that of its middle
        v = np.clip(px[:, 1] - self.origin[1] - 0.5, 0, rows - 1)
        i, j = np.minimum(u.astype(int), cols - 2), np.minimum(v.astype(int), rows - 2)
        s, t = u - i, v - j
        H = self.heights
        return ((H[j, i] * (1 - s) + H[j, i + 1] * s) * (1 - t) + (H[j + 1, i] * (1 - s) + H[j + 1, i + 1] * s) * t)

    def above_origin(self, xy) -> np.ndarray:
        """How much higher (or lower) the ground is than at the drawing's origin, where the design has its place. The
        sea is level: for a place on land, the sea bed's depths are left out."""
        here = float(self.at([[0.0, 0.0]])[0])
        h = self.at(xy)
        return h - here if here < 0 else np.maximum(h, 0.0) - here


def _zoom_for(outline_lonlat) -> int:
    for z in range(MAX_ZOOM, 0, -1):
        if len(osm.tiles_under(outline_lonlat, z)) <= MAX_TILES:
            return z
    return 0


def height_map(frame, area_xy, cache: osm.TileCache, opener=urllib.request.urlopen, cancelled=None) -> HeightMap:
    """The heights under *area_xy* (and at the drawing's origin). Raises osm.MapOffline when any of them can't be
    had, and osm.MapCancelled when *cancelled*() says a newer map is wanted."""
    x0, y0, x1, y1 = area_xy
    ll = osm._outline_lonlat(frame, (min(x0, 0.0), min(y0, 0.0), max(x1, 0.0), max(y1, 0.0)))
    z = _zoom_for(ll)
    wanted = osm.tiles_under(ll, z)
    tx0, ty0 = min(t[0] for t in wanted), min(t[1] for t in wanted)
    tx1, ty1 = max(t[0] for t in wanted), max(t[1] for t in wanted)
    H = np.full(((ty1 - ty0 + 1) * osm.TILE, (tx1 - tx0 + 1) * osm.TILE), np.nan)
    for tx, ty in wanted:
        if cancelled is not None and cancelled():
            raise osm.MapCancelled()
        data = osm.fetch_tile(z, tx, ty, cache, opener, url=TILE_URL)
        try:
            h = decode(data)
            if h.shape != (osm.TILE, osm.TILE):
                raise ValueError("not a height tile")
        except Exception as e:  # a broken tile is not kept
            cache.drop(z, tx, ty)
            raise osm.MapOffline("the height service answered with something that is not a height tile") from e
        r, c = (ty - ty0) * osm.TILE, (tx - tx0) * osm.TILE
        H[r:r + osm.TILE, c:c + osm.TILE] = h
    H[np.isnan(H)] = np.nanmean(H)  # tiles outside a turned area: never shown
    return HeightMap(frame, z, (tx0 * osm.TILE, ty0 * osm.TILE), H)
