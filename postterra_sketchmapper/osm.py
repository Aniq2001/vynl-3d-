"""The satellite map under the design, like SketchUp's Add Location: a picture of the place lying flat under it.

The map is made of Esri's World Imagery tiles (256 x 256 pictures in Web Mercator, the same source as the Location
window's satellite map), fetched for the design's area plus a margin, kept in a cache folder so the same place never
has to be fetched twice, stitched into one picture and laid on the ground as a textured grid. Each grid point's
texture position is computed from its own latitude and longitude, so the map lines up exactly, also in a coordinate
system whose grid north is not true north, and with a design turned on the map.

Fetching is polite: one tile at a time, a User-Agent that names the app (nothing about the user), at most MAX_TILES
tiles for one map, and the cache. Only real pictures (PNG or JPEG) are kept: a wifi login page is not. The map shows
the imagery's credit line.

No Qt here: the window (ui/maplayer.py) fetches in the background and draws the result.
"""
from __future__ import annotations

import io
import math
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TILE = 256
MAX_TILES = 144  # a 2.5 km Map size still gets zoom 17 (about 1.2 m a pixel) near the equator
MAX_ZOOM = 19
MIN_MPP = 0.3  # metres a map pixel: closer than this the tiles only get blurrier
TILE_URL = "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"
CREDIT = "Powered by Esri · Esri, Maxar, Earthstar Geographics, GIS community"
APP_VERSION = "0.1.0"
USER_AGENT = f"PostTerra-SketchMapper/{APP_VERSION} (desktop 3D modeller)"
MISSING = (0xDD, 0xDD, 0xDD)  # a tile that couldn't be had
_MAX_LAT = 85.0511287798


class MapOffline(Exception):
    """The map service could not be reached."""


class MapCancelled(Exception):
    """The map was no longer wanted (its size or place changed while it was on its way)."""


def lonlat_to_pixel(lon: float, lat: float, z: int) -> tuple[float, float]:
    """Where *lon*, *lat* (degrees) is on the whole world's map at zoom *z*, in pixels from its top left."""
    n = TILE * 2 ** int(z)
    lat = max(-_MAX_LAT, min(_MAX_LAT, float(lat)))
    s = math.sin(math.radians(lat))
    x = (float(lon) + 180.0) / 360.0 * n
    y = (0.5 - math.log((1 + s) / (1 - s)) / (4 * math.pi)) * n
    return x, y


def metres_per_pixel(lat: float, z: int) -> float:
    return 156543.03392 * math.cos(math.radians(float(lat))) / 2 ** int(z)


def _tile_range(lon0, lat0, lon1, lat1, z) -> tuple[int, int, int, int]:
    """The tiles (x0, y0, x1, y1, inclusive) covering the box."""
    last = 2 ** int(z) - 1
    xa, ya = lonlat_to_pixel(min(lon0, lon1), max(lat0, lat1), z)
    xb, yb = lonlat_to_pixel(max(lon0, lon1), min(lat0, lat1), z)
    clamp = lambda v: max(0, min(last, int(v // TILE)))  # noqa: E731
    return clamp(xa), clamp(ya), clamp(xb), clamp(yb)


def pick_zoom(lon0: float, lat0: float, lon1: float, lat1: float) -> int:
    """The closest zoom (at most MAX_ZOOM, no closer than MIN_MPP metres a pixel) needing at most MAX_TILES tiles."""
    lat = (float(lat0) + float(lat1)) / 2
    for z in range(MAX_ZOOM, -1, -1):
        if metres_per_pixel(lat, z) < MIN_MPP:
            continue
        x0, y0, x1, y1 = _tile_range(lon0, lat0, lon1, lat1, z)
        if (x1 - x0 + 1) * (y1 - y0 + 1) <= MAX_TILES:
            return z
    return 0


EDGE_PX = 32  # real map kept past the area's edge, in pixels: seen from far the picture is blurred (mipmaps)
EDGE_POINTS = 16  # points along each side of the area: in Web Mercator its edges bend a little (a lot when huge)


def _outline_px(outline_lonlat, z):
    return np.array([lonlat_to_pixel(lon, lat, z) for lon, lat in np.asarray(outline_lonlat, float)[:, :2]])


def _box_tiles(px, z):
    """The tiles (x0, y0, x1, y1, inclusive) round the outline's pixels and their EDGE_PX margin."""
    last = 2 ** int(z) - 1
    clamp = lambda v: max(0, min(last, int(v // TILE)))  # noqa: E731
    (bx0, by0), (bx1, by1) = px.min(axis=0) - EDGE_PX, px.max(axis=0) + EDGE_PX
    return clamp(bx0), clamp(by0), clamp(bx1), clamp(by1)


def tiles_under(outline_lonlat, z: int) -> list[tuple[int, int]]:
    """The tiles (x, y) at zoom *z* under the area with this (lon, lat) outline, and EDGE_PX past it. For a design
    turned on the map that is a diamond: the tiles in the corners of its north-south box are left out (they would
    never show, so they stay grey in the picture)."""
    from shapely.geometry import Polygon, box

    px = _outline_px(outline_lonlat, z)
    tx0, ty0, tx1, ty1 = _box_tiles(px, z)
    if (tx1 - tx0 + 1) * (ty1 - ty0 + 1) > 4 * MAX_TILES:  # far too many to look at one by one: take them all
        return [(x, y) for y in range(ty0, ty1 + 1) for x in range(tx0, tx1 + 1)]
    shape = Polygon(px).buffer(EDGE_PX)
    return [(x, y) for y in range(ty0, ty1 + 1) for x in range(tx0, tx1 + 1)
            if shape.intersects(box(x * TILE, y * TILE, (x + 1) * TILE, (y + 1) * TILE))]


def pick_zoom_for(outline_lonlat) -> int:
    """pick_zoom for an area given by its outline: the closest zoom whose tiles under it are at most MAX_TILES, and
    whose picture (the box round those tiles) is at most twice that, so a thin strip turned on the map doesn't make a
    picture too big for memory."""
    ll = np.asarray(outline_lonlat, float)[:, :2]
    lat = float(ll[:, 1].mean())
    for z in range(MAX_ZOOM, -1, -1):
        if metres_per_pixel(lat, z) < MIN_MPP:
            continue
        x0, y0, x1, y1 = _box_tiles(_outline_px(ll, z), z)
        if (x1 - x0 + 1) * (y1 - y0 + 1) > 2 * MAX_TILES:  # the picture would be too big (or a huge file up close)
            continue
        if len(tiles_under(ll, z)) <= MAX_TILES:
            return z
    return 0


def design_area(bounds_xy) -> tuple[float, float, float, float]:
    """The area to map round the design's (xmin, ymin, xmax, ymax): a margin of 40 m or 30 % of its size."""
    x0, y0, x1, y1 = (float(v) for v in bounds_xy)
    mx = max(40.0, 0.3 * (x1 - x0))
    my = max(40.0, 0.3 * (y1 - y0))
    return x0 - mx, y0 - my, x1 + mx, y1 + my


def map_area(bounds_xy, size: float = 0.0) -> tuple[float, float, float, float]:
    """The area to map with the Map size the user chose (the Location window): a square *size* metres wide round the
    middle of the design's (xmin, ymin, xmax, ymax), but never less than design_area (a design bigger than the
    square still gets a map under all of it). Round the design, not the drawing's 0,0: a file whose numbers start at
    its corner still gets a map of that size under it. (The map made stays put while you model inside it; the
    Location window shows where it is.) A *size* of 0 is just round the design, as before."""
    x0, y0, x1, y1 = design_area(bounds_xy)
    size = float(size or 0.0)
    if not size > 0:  # 0, below 0 or not a number: just round the design
        return x0, y0, x1, y1
    bx0, by0, bx1, by1 = (float(v) for v in bounds_xy)
    cx, cy, half = (bx0 + bx1) / 2, (by0 + by1) / 2, size / 2
    return min(x0, cx - half), min(y0, cy - half), max(x1, cx + half), max(y1, cy + half)


def needs_refetch(mapped_xy, design_xy) -> bool:
    """True when nothing is mapped yet or the design reaches outside the mapped area."""
    if mapped_xy is None:
        return True
    mx0, my0, mx1, my1 = mapped_xy
    x0, y0, x1, y1 = design_xy
    return x0 < mx0 or y0 < my0 or x1 > mx1 or y1 > my1


class TileCache:
    """Fetched tiles, as <root>/<z>/<x>/<y>.png."""

    def __init__(self, root):
        self.root = Path(root)

    def path(self, z: int, x: int, y: int) -> Path:
        return self.root / str(int(z)) / str(int(x)) / f"{int(y)}.png"

    def get(self, z: int, x: int, y: int) -> bytes | None:
        p = self.path(z, x, y)
        try:
            return p.read_bytes() if p.is_file() else None
        except OSError:
            return None

    def drop(self, z: int, x: int, y: int) -> None:
        try:
            self.path(z, x, y).unlink(missing_ok=True)
        except OSError:
            pass

    def put(self, z: int, x: int, y: int, data: bytes) -> None:
        p = self.path(z, x, y)
        try:
            p.parent.mkdir(parents=True, exist_ok=True)
            tmp = p.with_suffix(".part")
            tmp.write_bytes(data)
            tmp.replace(p)
        except OSError:
            pass  # a cache that can't be written: the map still shows, it is just fetched again next time


def is_picture(data: bytes) -> bool:
    """PNG or JPEG, by the first bytes (a login page or an error text is neither)."""
    return data[:8] == b"\x89PNG\r\n\x1a\n" or data[:3] == b"\xff\xd8\xff"



def fetch_tile(z: int, x: int, y: int, cache: TileCache, opener=urllib.request.urlopen, timeout: float = 10,
               url: str = TILE_URL) -> bytes:
    """The tile's picture: from the cache, else from the map service (then kept). Raises MapOffline when it can't be
    had, or when what came back is not a picture (a wifi login page, say: nothing is kept then)."""
    data = cache.get(z, x, y)
    if data is not None:
        return data
    req = urllib.request.Request(url.format(z=int(z), x=int(x), y=int(y)), headers={"User-Agent": USER_AGENT})
    try:
        with opener(req, timeout=timeout) as reply:
            data = reply.read()
    except (urllib.error.URLError, OSError, ValueError) as e:  # HTTPError is a URLError; timeouts are OSErrors
        raise MapOffline(str(e)) from e
    if not is_picture(data):
        raise MapOffline("the map service answered with something that is not a picture")
    cache.put(z, x, y, data)
    return data


@dataclass
class MapImage:
    image: object  # PIL.Image, RGB, whole tiles
    origin_px: tuple[float, float]  # its top left on the world's map at zoom z, in pixels
    z: int
    missing: int  # tiles that couldn't be had (filled grey)
    offline: bool  # the map service couldn't be reached for at least one tile
    needed: int = 0  # tiles under the area (the rest of the picture, outside a turned area, is never shown)


def _corners_lonlat(frame, area_xy) -> np.ndarray:
    x0, y0, x1, y1 = area_xy
    return frame.lonlat([[x0, y0, 0.0], [x1, y0, 0.0], [x1, y1, 0.0], [x0, y1, 0.0]])


def _outline_lonlat(frame, area_xy, n: int = EDGE_POINTS) -> np.ndarray:
    """(lon, lat) of EDGE_POINTS points along each side of *area_xy*, going round."""
    x0, y0, x1, y1 = (float(v) for v in area_xy)
    t = np.linspace(0.0, 1.0, n, endpoint=False)
    xs = np.concatenate([x0 + (x1 - x0) * t, np.full(n, x1), x1 - (x1 - x0) * t, np.full(n, x0)])
    ys = np.concatenate([np.full(n, y0), y0 + (y1 - y0) * t, np.full(n, y1), y1 - (y1 - y0) * t])
    return np.asarray(frame.lonlat(np.column_stack([xs, ys, np.zeros_like(xs)])), float)[:, :2]


def map_image(frame, area_xy, cache: TileCache, opener=urllib.request.urlopen, cancelled=None) -> MapImage:
    """The satellite map under *area_xy* (local xmin, ymin, xmax, ymax of the design placed by *frame*). Only the
    tiles under the area are fetched (fewer for a design turned on the map, which then keeps its zoom). *cancelled*,
    a function, is asked before each tile: when it says True, MapCancelled is raised (a new map is wanted)."""
    from PIL import Image

    ll = _outline_lonlat(frame, area_xy)
    z = pick_zoom_for(ll)
    wanted = tiles_under(ll, z)
    tx0, ty0 = min(t[0] for t in wanted), min(t[1] for t in wanted)
    tx1, ty1 = max(t[0] for t in wanted), max(t[1] for t in wanted)
    out = Image.new("RGB", ((tx1 - tx0 + 1) * TILE, (ty1 - ty0 + 1) * TILE), MISSING)
    missing, offline = 0, False
    for tx, ty in wanted:
        if cancelled is not None and cancelled():
            raise MapCancelled()
        data = cache.get(z, tx, ty)
        if data is not None and not is_picture(data):  # a broken tile kept earlier: fetch it again
            cache.drop(z, tx, ty)
            data = None
        if data is None and not offline:  # once the map service is out of reach, only the cache is used
            try:
                data = fetch_tile(z, tx, ty, cache, opener)
            except MapOffline:
                offline = True
        if data is None:
            missing += 1
            continue
        try:
            with Image.open(io.BytesIO(data)) as tile:
                out.paste(tile.convert("RGB"), ((tx - tx0) * TILE, (ty - ty0) * TILE))
        except Exception:  # a broken tile: grey, and not kept
            cache.drop(z, tx, ty)
            missing += 1
    return MapImage(out, (float(tx0 * TILE), float(ty0 * TILE)), int(z), missing, offline, len(wanted))


def drape_mesh(frame, area_xy, m: MapImage, z_height: float, n: int = 33, rise=None):
    """A flat n x n grid over *area_xy* at height *z_height*, with each point's texture position on *m* computed
    from its own latitude and longitude (rows go north, each row east). *rise*(xy), when given, is how much higher
    each point is (the hills of Toggle Terrain)."""
    import pyvista as pv

    x0, y0, x1, y1 = area_xy
    xs, ys = np.linspace(x0, x1, n), np.linspace(y0, y1, n)
    gx, gy = np.meshgrid(xs, ys)
    pts = np.column_stack([gx.ravel(), gy.ravel(), np.full(n * n, float(z_height))])
    ll = frame.lonlat(pts)
    if rise is not None:
        pts[:, 2] += rise(pts[:, :2])
    w, h = m.image.size
    k = TILE * 2 ** int(m.z)
    lat = np.clip(ll[:, 1], -_MAX_LAT, _MAX_LAT)
    s = np.sin(np.radians(lat))
    px = (ll[:, 0] + 180.0) / 360.0 * k
    py = (0.5 - np.log((1 + s) / (1 - s)) / (4 * np.pi)) * k
    uv = np.column_stack([(px - m.origin_px[0]) / w, 1.0 - (py - m.origin_px[1]) / h])
    j, i = np.meshgrid(np.arange(n - 1), np.arange(n - 1), indexing="ij")
    a = (j * n + i).ravel()
    quads = np.column_stack([np.full(len(a), 4), a, a + 1, a + n + 1, a + n])  # counter-clockwise: facing up
    mesh = pv.PolyData(pts, quads.ravel())
    mesh.active_texture_coordinates = uv
    return mesh
