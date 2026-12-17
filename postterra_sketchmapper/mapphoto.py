"""The map's picture on the design: the satellite photo (or the street map) of the place, cut to each roof, and a
ground plate that shows the map under the site, like SketchUp's Add Location snapshot.

It works like SketchUp's projected texture on that snapshot: the picture stays where it is on Earth and the
roofs take the piece of it that lies under them, seen from straight above. The Paint Bucket paints a roof with it
(the "Satellite photo" or "Street map" material, or Alt+click on the ground plate to take it), and the Roofs from
the map command paints every roof at once.

Plain numpy, no Qt and no network: ``ui/mappaint.py`` fetches the tiles (the map's own disk cache) and hands
them here. Two kinds of coordinates:

* the drawing's metres: x, y as the buildings are drawn (y is the drawing's north, which may be turned from true
  north: the photo is sampled point by point, so it lines up either way);
* the map's Web Mercator world pixels at a zoom (``ui.mappicker.lonlat_to_world``).

Pictures follow the roofs' convention (``automodel.ortho_image``): row 0 is the drawing's north edge, column 0
its west edge, and a roof's UV is x / tile_w, y / tile_h (``texturing.box_uv``), so a picture of a box is rolled
with ``automodel.tiled_for_world_uv`` to show in place.
"""
from __future__ import annotations

import io
import math
from dataclasses import dataclass

import numpy as np

from .automodel import tiled_for_world_uv
from .loaders import MeshPart

TILE = 256
SOURCE_PREFIX = "map-photo:"  # a ground plate model's source: "map-photo:satellite"
NAMES = {"satellite": "Satellite photo", "streets": "Street map"}  # source key -> the material's name
PLATE_LAYER = "Map photo"
MAX_TILES = 160  # tiles for one job at most: a bigger site gets a less detailed zoom
MIN_ZOOM = 12
MAX_PIXELS = 4096  # a picture is at most this wide or high (graphics cards' usual texture limit)
EDGE = 1.0  # metres of photo kept round a roof, so its edges do not fall on the picture's seam
GROUND_MARGIN = 25.0  # metres of map round the site on the ground plate
COARSE = 32  # the drawing -> map conversion is worked out every this many pixels and filled in between


def material_source(name: str) -> str | None:
    """'satellite' or 'streets' for a map material's name (or a texture named after one), else None."""
    for key, label in NAMES.items():
        if str(name or "").startswith(label):
            return key
    return None


def metres_per_pixel(lat: float, zoom: int) -> float:
    return 2.0 * math.pi * 6378137.0 * math.cos(math.radians(lat)) / (TILE * 2.0 ** zoom)


def lonlat_to_world(lon, lat, zoom):
    """Web Mercator world pixels (y grows southwards), as ``ui.mappicker.lonlat_to_world`` (arrays)."""
    w = TILE * 2.0 ** zoom
    lat = np.clip(np.asarray(lat, float), -85.05112878, 85.05112878)
    s = np.sin(np.radians(lat))
    x = (np.asarray(lon, float) + 180.0) / 360.0 * w
    y = (0.5 - np.log((1.0 + s) / (1.0 - s)) / (4.0 * math.pi)) * w
    return x, y


def _lonlat(frame, x, y) -> tuple:
    ll = frame.lonlat(np.column_stack([np.ravel(x), np.ravel(y), np.zeros(np.size(x))]))
    return ll[:, 0].reshape(np.shape(x)), ll[:, 1].reshape(np.shape(x))


@dataclass
class PhotoJob:
    """Which tiles to fetch for the drawing's box *bounds* (x0, y0, x1, y1), and at what detail."""

    source: str
    zoom: int
    tx0: int
    ty0: int
    tx1: int  # inclusive
    ty1: int
    bounds: tuple
    cell: float  # metres per pixel of the picture made

    def tiles(self) -> list:
        return [(x, y) for y in range(self.ty0, self.ty1 + 1) for x in range(self.tx0, self.tx1 + 1)]

    def url(self, template: str, tx: int, ty: int) -> str:
        return template.format(z=self.zoom, x=tx % (2 ** self.zoom), y=ty)


def plan_photo(frame, bounds, source: str = "satellite", max_zoom: int = 19, max_tiles: int = MAX_TILES) -> PhotoJob:
    """The most detailed zoom (up to *max_zoom*) whose tiles over *bounds* number at most *max_tiles*."""
    x0, y0, x1, y1 = (float(v) for v in bounds)
    if not (x1 > x0 and y1 > y0):
        raise ValueError("Nothing to take a map photo of.")
    t = np.linspace(0.0, 1.0, 9)  # the box's edges, so a turned drawing's corners all count
    ex = np.concatenate([x0 + t * (x1 - x0), np.full(9, x1), x1 - t * (x1 - x0), np.full(9, x0)])
    ey = np.concatenate([np.full(9, y0), y0 + t * (y1 - y0), np.full(9, y1), y1 - t * (y1 - y0)])
    lon, lat = _lonlat(frame, ex, ey)
    if not (np.all(np.isfinite(lon)) and np.all(np.isfinite(lat))):
        raise ValueError("The design's place on Earth does not give a map position.")
    zoom = int(max_zoom)
    while True:
        wx, wy = lonlat_to_world(lon, lat, zoom)
        tx0, tx1 = int(math.floor(wx.min() / TILE)), int(math.floor(wx.max() / TILE))
        ty0, ty1 = int(math.floor(wy.min() / TILE)), int(math.floor(wy.max() / TILE))
        count = (tx1 - tx0 + 1) * (ty1 - ty0 + 1)
        if count <= max_tiles or zoom <= MIN_ZOOM:
            break
        zoom -= 1
    mpp = metres_per_pixel(float(np.mean(lat)), zoom)
    cell = max(mpp, (x1 - x0) / MAX_PIXELS, (y1 - y0) / MAX_PIXELS)
    return PhotoJob(source, zoom, tx0, ty0, tx1, ty1, (x0, y0, x1, y1), float(cell))


def decode_tile(data: bytes | None) -> np.ndarray | None:
    """A tile's PNG / JPEG bytes as (256, 256, 3) uint8, or None when there are none or they do not read."""
    if not data:
        return None
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data)) as im:
            img = np.asarray(im.convert("RGB"))
    except Exception:
        return None
    if img.shape[:2] != (TILE, TILE):
        im2 = Image.fromarray(img).resize((TILE, TILE), Image.BILINEAR)
        img = np.asarray(im2)
    return img


def _upsample(coarse: np.ndarray, at: np.ndarray, n: int, axis: int) -> np.ndarray:
    """Linear fill-in along *axis* from samples at pixels *at* (rising, from 0 to n - 1) to all n pixels."""
    at = np.asarray(at, float)
    want = np.arange(n, dtype=float)
    i = np.clip(np.searchsorted(at, want, side="right") - 1, 0, max(len(at) - 2, 0))
    j = np.minimum(i + 1, len(at) - 1)
    span = np.where(at[j] > at[i], at[j] - at[i], 1.0)
    w = np.clip((want - at[i]) / span, 0.0, 1.0)
    a, b = np.take(coarse, i, axis=axis), np.take(coarse, j, axis=axis)
    shape = [1] * coarse.ndim
    shape[axis] = n
    w = w.reshape(shape)
    return a * (1.0 - w) + b * w


@dataclass
class MapPhoto:
    """A picture of the drawing's box *bounds*: row 0 north, column 0 west, *cell* metres a pixel."""

    image: np.ndarray
    bounds: tuple
    source: str = "satellite"
    missing: float = 0.0  # share of the picture where the map had no tile (grey there)

    @property
    def name(self) -> str:
        return NAMES.get(self.source, "Map photo")

    @property
    def cell(self) -> float:
        x0, _y0, x1, _y1 = self.bounds
        return (x1 - x0) / self.image.shape[1]

    def covers(self, bounds) -> bool:
        x0, y0, x1, y1 = bounds
        X0, Y0, X1, Y1 = self.bounds
        return X0 <= x0 and Y0 <= y0 and x1 <= X1 and y1 <= Y1

    def crop(self, bounds) -> tuple:
        """(picture, box) of the part over *bounds*, on this picture's own pixels (the box is snapped out to them)."""
        X0, Y0, X1, Y1 = self.bounds
        h, w = self.image.shape[:2]
        c = self.cell
        x0, y0, x1, y1 = bounds
        i0 = max(0, int(math.floor((x0 - X0) / c)))
        i1 = min(w, max(i0 + 1, int(math.ceil((x1 - X0) / c))))
        r0 = max(0, int(math.floor((Y1 - y1) / c)))  # rows count down from the north edge
        r1 = min(h, max(r0 + 1, int(math.ceil((Y1 - y0) / c))))
        box = (X0 + i0 * c, Y1 - r1 * c, X0 + i1 * c, Y1 - r0 * c)
        return np.ascontiguousarray(self.image[r0:r1, i0:i1]), box

    def roof_texture(self, roof_bounds, edge: float = EDGE) -> tuple:
        """(image, tile_w, tile_h) for a roof inside *roof_bounds*: with the roofs' UVs it shows the photo in place."""
        x0, y0, x1, y1 = roof_bounds
        img, (bx0, by0, bx1, by1) = self.crop((x0 - edge, y0 - edge, x1 + edge, y1 + edge))
        w, h = bx1 - bx0, by1 - by0
        return tiled_for_world_uv(img, bx0, by0, w, h), w, h

    def plate_part(self, z: float) -> tuple:
        """(part in local coordinates, where its local origin goes in the drawing): a flat rectangle at height *z*
        with the photo on it (UV (0, 0) at the south-west corner, as the roofs and Auto 3D model's ground)."""
        x0, y0, x1, y1 = self.bounds
        mid = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0, float(z)])
        hx, hy = (x1 - x0) / 2.0, (y1 - y0) / 2.0
        v = np.array([[-hx, -hy, 0.0], [hx, -hy, 0.0], [hx, hy, 0.0], [-hx, hy, 0.0]])
        f = np.array([[0, 1, 2], [0, 2, 3]], np.int64)
        uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
        return MeshPart(vertices=v, faces=f, uv=uv, image=self.image, name=self.name), mid

    @classmethod
    def from_plate(cls, model) -> MapPhoto | None:
        """The photo on a ground plate model this module made (still flat and not turned), else None."""
        src = str(getattr(model, "source", "") or "")
        if not src.startswith(SOURCE_PREFIX) or len(model.parts) != 1:
            return None
        part = model.parts[0]
        m = np.asarray(model.matrix, float)
        if part.image is None or not np.allclose(m[:3, :3], np.eye(3), atol=1e-9):
            return None
        v = model._to_world(part.vertices)
        lo, hi = v.min(axis=0), v.max(axis=0)
        if hi[0] - lo[0] <= 0 or hi[1] - lo[1] <= 0:
            return None
        return cls(np.asarray(part.image)[..., :3], (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])),
                   src[len(SOURCE_PREFIX):] or "satellite")


def sample_photo(frame, job: PhotoJob, tiles: dict) -> MapPhoto:
    """The picture of ``job.bounds`` from the fetched *tiles* ({(tx, ty): (256, 256, 3) uint8 or None})."""
    from scipy import ndimage

    x0, y0, x1, y1 = job.bounds
    c = job.cell
    w = max(2, int(math.ceil((x1 - x0) / c)))
    h = max(2, int(math.ceil((y1 - y0) / c)))
    x1, y0 = x0 + w * c, y1 - h * c  # the picture is whole pixels: the box grows east and south to fit
    nx, ny = job.tx1 - job.tx0 + 1, job.ty1 - job.ty0 + 1
    mosaic = np.full((ny * TILE, nx * TILE, 3), 128, np.uint8)
    have = np.zeros((ny, nx), bool)
    for (tx, ty), img in tiles.items():
        if img is None or not (job.tx0 <= tx <= job.tx1 and job.ty0 <= ty <= job.ty1):
            continue
        r, col = (ty - job.ty0) * TILE, (tx - job.tx0) * TILE
        mosaic[r:r + TILE, col:col + TILE] = img[..., :3]
        have[ty - job.ty0, tx - job.tx0] = True
    # where each pixel's middle is on the map: worked out on a coarse grid, filled in between (it is smooth)
    cx = np.minimum(np.arange(0, w + COARSE, COARSE), w - 1)
    cy = np.minimum(np.arange(0, h + COARSE, COARSE), h - 1)
    cx, cy = np.unique(cx), np.unique(cy)
    gx, gy = np.meshgrid(x0 + (cx + 0.5) * c, y1 - (cy + 0.5) * c)
    lon, lat = _lonlat(frame, gx, gy)
    wx, wy = lonlat_to_world(lon, lat, job.zoom)
    col = _upsample(_upsample(wx - job.tx0 * TILE - 0.5, cx, w, 1), cy, h, 0)
    row = _upsample(_upsample(wy - job.ty0 * TILE - 0.5, cx, w, 1), cy, h, 0)
    out = np.empty((h, w, 3), np.uint8)
    for k in range(3):
        out[..., k] = np.clip(np.rint(ndimage.map_coordinates(mosaic[..., k].astype(np.float32), [row, col],
                                                              order=1, mode="nearest")), 0, 255)
    ti = np.clip((row // TILE).astype(int), 0, ny - 1)
    tj = np.clip((col // TILE).astype(int), 0, nx - 1)
    missing = float(1.0 - have[ti, tj].mean())
    return MapPhoto(out, (float(x0), float(y0), float(x1), float(y1)), job.source, missing)


def site_bounds(polygons, margin: float) -> tuple | None:
    """The box round the footprints (shapely polygons), *margin* metres bigger each way."""
    boxes = [p.bounds for p in polygons if p is not None and not p.is_empty]
    if not boxes:
        return None
    b = np.asarray(boxes, float)
    return (float(b[:, 0].min() - margin), float(b[:, 1].min() - margin),
            float(b[:, 2].max() + margin), float(b[:, 3].max() + margin))


def apply_map_photo(prj, roofs: dict, name: str, plate: tuple | None = None) -> dict:
    """One undo step: each building id in *roofs* ({id: (image, tile_w, tile_h)}) gets that roof texture, called
    *name*; with *plate* = (MapPhoto, height) a ground plate of the photo is laid too, replacing an earlier plate of
    the same map. Returns {"roofs": n, "plate": the plate's model id or None}."""
    from .project import Layer, ModelObject, SurfaceTexture, _translation

    prj.checkpoint()
    for bid, (img, tw, th) in roofs.items():
        bid_i = int(bid)
        prj.building_textures.setdefault(bid_i, {})["roof"] = SurfaceTexture(img, float(tw), float(th), name)
        if plate is not None and hasattr(prj, "set_geotiff_follow"):
            prj.set_geotiff_follow(bid_i, ["roof"], True)
        elif plate is None and hasattr(prj, "clear_geotiff_follow"):
            prj.clear_geotiff_follow(bid_i, ["roof"])
        fov = getattr(prj, "building_face_textures", {}).get(bid_i)
        if fov and hasattr(prj, "_face_key_kind"):
            for fk in [fk for fk in list(fov) if prj._face_key_kind(bid_i, fk) == "roof"]:
                fov.pop(fk, None)
            if not fov:
                prj.building_face_textures.pop(bid_i, None)
    plate_id = None
    if plate is not None:
        photo, z = plate
        src = SOURCE_PREFIX + photo.source
        old = [m for m in prj.models if str(m.source) == src]
        layer = old[0].layer if old else PLATE_LAYER
        if old:
            prj.models = [m for m in prj.models if m not in old]
            if hasattr(prj, "_tidy_groups"):
                prj._tidy_groups()
        if all(lay.name != layer for lay in prj.layers):
            prj.layers.append(Layer(layer, (110, 150, 110)))
        part, mid = photo.plate_part(z)
        plate_id = prj._next_model_id()
        prj.models.append(ModelObject(id=plate_id, name=prj._unique_model_name(photo.name), parts=[part],
                                      matrix=_translation(*mid), layer=layer, source=src))
    return {"roofs": len(roofs), "plate": plate_id}


def thumbnail(source: str, size: int = 56) -> np.ndarray:
    """A small made-up picture for the material list (an aerial look, or a street map look)."""
    rng = np.random.default_rng(7)
    img = np.empty((size, size, 3), np.uint8)
    if source == "streets":
        img[:] = (242, 239, 233)
        img[size // 3 - 2:size // 3 + 2, :] = (255, 255, 255)
        img[:, size // 2 - 2:size // 2 + 2] = (255, 255, 255)
        img[4:size // 3 - 5, 5:size // 2 - 5] = (217, 208, 201)
        img[size // 3 + 5:size - 6, size // 2 + 5:size - 5] = (217, 208, 201)
        img[size // 3 + 6:size - 8, 4:size // 2 - 7] = (200, 224, 190)
        img[size // 3 - 1:size // 3 + 1, :] = (247, 202, 110)
    else:
        base = np.array([88, 104, 72], float)
        img[:] = np.clip(base + rng.normal(0, 14, (size, size, 3)), 0, 255).astype(np.uint8)
        img[6:24, 8:30] = (150, 140, 132)
        img[30:50, 28:50] = (168, 92, 70)
        img[:, 24:27] = (120, 120, 118)
    return img
