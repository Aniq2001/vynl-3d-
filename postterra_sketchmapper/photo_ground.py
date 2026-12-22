"""Your own aerial or drone photo under the design.

A photo with a world file next to it (a.jpg + a.jgw, a.png + a.pgw, a.tif + a.tfw, or a.wld for any of them) goes in
exactly where the file says: the six numbers A D B E C F give each pixel centre's real-world place as
X = A·col + B·row + C, Y = D·col + E·row + F. A GeoTIFF map (an orthophoto from drone software, GIS or PostTerra
CloudMapper) keeps the same in its own tags, often with its coordinate system too (read_geotiff). A photo without
either is laid under the design for the user to line up.

The photo becomes a flat model on the ground (two triangles), so it is saved in the project and moved, turned,
scaled, layered and locked like any model. No Qt here.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .loaders import MeshPart

WORLD_EXTS = {".jpg": ".jgw", ".jpeg": ".jgw", ".png": ".pgw", ".tif": ".tfw", ".tiff": ".tfw"}
GEOTIFF_EXTS = (".tif", ".tiff")  # maps: they open (and drop) straight onto the ground
PHOTO_FILTER = "Aerial photos and GeoTIFF maps (*.tif *.tiff *.jpg *.jpeg *.png);;GeoTIFF maps (*.tif *.tiff)"
MAX_SIDE = 4096  # pixels: bigger photos are scaled down to this (graphics cards and memory)
MANY_SIDE = 1024  # the least a photo is scaled to when many come at once (tiles of one big map)
NO_DATA = (205, 208, 198)  # where a map is see-through (no data): a soft ground grey instead of black

# GeoTIFF tags and keys (OGC GeoTIFF 1.1)
_PIXEL_SCALE, _TIEPOINT, _TRANSFORM, _GEOKEYS = 33550, 33922, 34264, 34735
_RASTER_TYPE, _GEOGRAPHIC, _PROJECTED = 1025, 2048, 3072
_PIXEL_IS_POINT, _USER_DEFINED = 2, 32767


def side_for_many(count: int) -> int:
    """The longest side each photo is scaled to when *count* come at once: all of them together about what four
    full-size photos take (graphics memory), never under MANY_SIDE."""
    if count <= 4:
        return MAX_SIDE
    return max(MANY_SIDE, int(MAX_SIDE * 2 / count ** 0.5) // 64 * 64)


def _geokeys(values) -> dict[int, int]:
    """The GeoKeys whose value is kept in the directory itself (short numbers, as the coordinate system keys are)."""
    v = [int(x) for x in values or ()]
    if len(v) < 4:
        return {}
    keys = {}
    for i in range(min(v[3], (len(v) - 4) // 4)):
        key, where, count, value = v[4 + 4 * i: 8 + 4 * i]
        if where == 0 and count == 1:
            keys[key] = value
    return keys


def read_geotiff(path) -> tuple[tuple[float, ...] | None, int | None]:
    """The place a GeoTIFF keeps inside: its six world-file numbers (as read_world_file gives them) and the EPSG code
    of its coordinate system when it names one (None for either when it doesn't). Maps placed by many ground control
    points (no scale or transformation) are not read."""
    from PIL import Image

    Image.MAX_IMAGE_PIXELS = None
    try:
        with Image.open(path) as im:
            tags = getattr(im, "tag_v2", None)
            if tags is None:
                return None, None
            scale, tie, matrix, geokeys = (tags.get(t) for t in (_PIXEL_SCALE, _TIEPOINT, _TRANSFORM, _GEOKEYS))
    except Exception:
        return None, None
    keys = _geokeys(geokeys)
    point = keys.get(_RASTER_TYPE) == _PIXEL_IS_POINT  # the numbers are for pixel centres, not their corners
    half = 0.0 if point else 0.5
    wf = None
    try:
        if matrix is not None and len(matrix) >= 8:
            m = [float(x) for x in matrix]
            wf = (m[0], m[4], m[1], m[5], m[3] + half * (m[0] + m[1]), m[7] + half * (m[4] + m[5]))
        elif scale is not None and tie is not None and len(scale) >= 2 and len(tie) >= 6:
            sx, sy = float(scale[0]), float(scale[1])
            i, j, x, y = float(tie[0]), float(tie[1]), float(tie[3]), float(tie[4])
            wf = (sx, 0.0, 0.0, -sy, x + (half - i) * sx, y - (half - j) * sy)
    except (TypeError, ValueError):
        wf = None
    if wf is not None and not (all(np.isfinite(wf)) and wf[0] * wf[3] - wf[1] * wf[2]):
        wf = None
    code = keys.get(_PROJECTED) or keys.get(_GEOGRAPHIC)
    return wf, (int(code) if code and code != _USER_DEFINED else None)


@dataclass
class PhotoPlace:
    """Where a photo goes: its world-file numbers and the coordinate system they are in (None when not said)."""

    wf: tuple[float, ...] | None = None
    epsg: int | None = None
    how: str = ""  # where it was found, for the note


def photo_place(path) -> PhotoPlace:
    """A world file beside the photo first (it is what the user gave), else what a GeoTIFF keeps inside; the system
    from the GeoTIFF's keys, else a .prj beside the photo."""
    path = Path(path)
    place = PhotoPlace(wf=read_world_file(path))
    if place.wf is not None:
        place.how = "its world file"
    tif_wf, code = read_geotiff(path) if path.suffix.lower() in GEOTIFF_EXTS else (None, None)
    if place.wf is None and tif_wf is not None:
        place.wf, place.how = tif_wf, "its GeoTIFF tags"
    if place.wf is None:
        return place
    place.epsg = code
    if code is None:
        from .geodetect import file_geo

        try:
            beside = file_geo(path)
        except Exception:
            beside = None
        if beside is not None and beside.epsg is not None:
            place.epsg = beside.epsg
    if place.epsg is not None:  # any system pyproj knows (degrees and feet too: they are turned into the design's)
        try:
            import pyproj

            pyproj.CRS.from_epsg(int(place.epsg))
        except Exception:
            place.epsg = None
    return place


def has_place(path) -> bool:
    """True when the photo says where it goes (a world file, or a GeoTIFF's own tags)."""
    return photo_place(path).wf is not None


def read_world_file(image_path) -> tuple[float, ...] | None:
    """The world file's six numbers (A, D, B, E, C, F) for *image_path*, or None when there is no usable one."""
    path = Path(image_path)
    sides = [WORLD_EXTS[path.suffix.lower()]] if path.suffix.lower() in WORLD_EXTS else []
    for side in sides + [".wld"]:
        wf = path.with_suffix(side)
        if not wf.is_file():
            continue
        try:
            numbers = [float(v) for v in wf.read_text(encoding="utf-8", errors="replace").split()[:6]]
        except (OSError, ValueError):
            continue
        if len(numbers) == 6 and all(np.isfinite(numbers)) and (numbers[0] * numbers[3] - numbers[1] * numbers[2]):
            return tuple(numbers)
    return None


def world_corners(wf, width: int, height: int) -> np.ndarray:
    """The photo's outer corners in real-world X, Y: upper left, upper right, lower right, lower left (the pixels'
    outer edges, half a pixel beyond the corner pixels' centres)."""
    a, d, b, e, c, f = (float(v) for v in wf)
    cols = np.array([-0.5, width - 0.5, width - 0.5, -0.5])
    rows = np.array([-0.5, -0.5, height - 0.5, height - 0.5])
    return np.column_stack([a * cols + b * rows + c, d * cols + e * rows + f])


def ground_part(image: np.ndarray, corners_local) -> MeshPart:
    """Two triangles lying flat (z = 0) on *corners_local* (UL, UR, LR, LL), facing up, showing *image*."""
    c = np.asarray(corners_local, float)[:, :2]
    v = np.column_stack([c, np.zeros(4)])
    uv = np.array([[0, 1], [1, 1], [1, 0], [0, 0]], float)
    faces = np.array([[0, 3, 2], [0, 2, 1]], np.int64)
    ab, ac = v[3] - v[0], v[2] - v[0]
    if ab[0] * ac[1] - ab[1] * ac[0] < 0:  # a mirrored world file: keep the face looking up
        faces = faces[:, ::-1].copy()
    return MeshPart(vertices=v, faces=faces, uv=uv, image=image, name="photo")


def _as_grey(im):
    """A one-band map of numbers (a height map, a 16-bit scan) as a grey picture: its 2nd..98th percentile spread
    over black..white, no-data (NaN, the lowest float values) left black."""
    from PIL import Image

    a = np.asarray(im, dtype=np.float64)
    ok = np.isfinite(a) & (a > -1e30)
    if not ok.any():
        return Image.fromarray(np.zeros(a.shape, np.uint8))
    lo, hi = np.percentile(a[ok], [2, 98])
    g = np.clip((a - lo) / ((hi - lo) or 1.0), 0.0, 1.0) * 255.0
    g[~ok] = 0.0
    return Image.fromarray(g.astype(np.uint8))


_STRIP = 512  # rows of a big picture unpacked at a time


def _to_rgb(im):
    """*im* in red, green and blue; a map's no-data in soft grey, not black."""
    from PIL import Image

    if im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info:
        im = Image.alpha_composite(Image.new("RGBA", im.size, NO_DATA + (255,)), im.convert("RGBA"))
    return im.convert("RGB")


def _smaller(im, size):
    """*im* (one byte a pixel: a palette, or black and white) in colour at *size*: first each strip less wide, then all
    of it less high, as Pillow itself does. Unpacked whole, a map of 21,000 x 15,000 pixels takes 1.3 GB."""
    from PIL import Image

    tall = Image.new("RGB", (size[0], im.height))
    for y in range(0, im.height, _STRIP):
        strip = _to_rgb(im.crop((0, y, im.width, min(im.height, y + _STRIP))))
        tall.paste(strip.resize((size[0], strip.height), Image.LANCZOS), (0, y))
    return tall.resize(size, Image.LANCZOS)


def load_photo(path, max_side: int = MAX_SIDE) -> np.ndarray:
    """The photo as an (H, W, 3) uint8 array, scaled down to *max_side* pixels at most."""
    from PIL import Image

    from .loaders import lowest_row_first

    Image.MAX_IMAGE_PIXELS = None  # aerial photos are big on purpose
    with Image.open(path) as im:
        factor = max(im.size) // max_side
        if factor >= 2 and im.mode not in ("P", "1"):  # whole steps down first: quick and light on big maps
            im = im.reduce(factor)  # still at least max_side long: the resize below makes it exact
        if im.mode in ("F", "I", "I;16", "I;16B", "I;16L", "I;16N"):
            im = _as_grey(im)
        k = max_side / max(im.size)
        size = (max(1, round(im.width * k)), max(1, round(im.height * k)))
        if k < 1 and im.mode in ("P", "1"):
            im = _smaller(im, size)
        else:
            im = _to_rgb(im)
            im = im.resize(size, Image.LANCZOS) if k < 1 else im
        return lowest_row_first(np.asarray(im))
