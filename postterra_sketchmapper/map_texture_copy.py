"""SketchUp-style projected map texture copy & paste engine (pure Python / NumPy).

Zero Qt, zero AI, 100% offline-capable:
- Detects and samples ANY map or ground-photo model in a project: online map plates
  (``map-photo:*`` / ``mapphoto:*``) AND imported GeoTIFF / aerial ground photos
  (even rotated, scaled, mirrored, or inside locked groups / locked layers).
- Solves the exact 2D affine ``world_to_uv`` transform from world ``(x, y)`` to
  image ``(u, v)`` (``u`` West->East ``[0, 1]``, ``v`` South->North ``[0, 1]``,
  matching ``mapphoto.py``, ``photo_ground.py``, and VTK/PyVista texture UVs).
- Orthographically crops and resamples projected map pixels for any world XY bounds
  with bilinear interpolation and clean edge clamping.
- Applies sampled projected maps, tiled materials, or solid colours onto:
  * ANY building surface (roof or walls, including overhanging ``b.roof`` pieces),
    aligned 1:1 with ``texturing.box_uv`` via ``automodel.tiled_for_world_uv``.
  * ANY 3D model (``ModelObject``) — single part or all parts — with world-aligned
    planar top-down UVs, clearing ``model.color`` so the projected texture renders.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from . import design_materials as dm
from . import mapphoto
from . import model_texture
from .automodel import tiled_for_world_uv
from .photo_ground import NO_DATA

IMAGE_EXTS = frozenset({".tif", ".tiff", ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jp2"})
MAP_SOURCE_PREFIXES = (mapphoto.SOURCE_PREFIX, "mapphoto:")
DEFAULT_MAX_PX = 4096  # a roof copy keeps the photo's own sharpness (1024 halved a 76 m roof on a 25 px/m photo)


@dataclass
class MapTextureSample:
    """A copied texture/material or projected map ready to paste onto buildings or 3D models."""

    kind: str  # "projected_map" | "material" | "color"
    label: str
    image: np.ndarray | None = None  # (H, W, 3) uint8 RGB
    bounds: tuple[float, float, float, float] | None = None  # (minx, miny, maxx, maxy)
    world_to_uv: np.ndarray | None = None  # (3, 3) float64 affine: [x, y, 1]^T -> [u, v, 1]^T
    tile: tuple[float, float] = (2.0, 2.0)
    source_key: str = ""
    fit: bool = False
    color: tuple[int, int, int] | None = None
    model_id: int | None = None
    photo: str | None = None  # which ground photo this is (photo_of)
    _fingerprint: tuple | None = None

    @property
    def is_projected(self) -> bool:
        """True when this sample holds a georeferenced/world-projected map image."""
        return (
            self.kind == "projected_map"
            and self.image is not None
            and (self.world_to_uv is not None or self.bounds is not None)
        )

    def overlap_area(self, bounds_xy: tuple[float, float, float, float]) -> float:
        """XY overlap area (m^2) between this sample's bounds and *bounds_xy*."""
        if self.bounds is None:
            return 0.0
        ax0, ay0, ax1, ay1 = self.bounds
        bx0, by0, bx1, by1 = (float(v) for v in bounds_xy)
        ox = max(0.0, min(ax1, bx1) - max(ax0, bx0))
        oy = max(0.0, min(ay1, by1) - max(ay0, by0))
        return float(ox * oy)

    def covers_xy(self, bounds_xy: tuple[float, float, float, float], eps: float = 1e-6) -> bool:
        """True when this sample's XY bounding box fully covers *bounds_xy*."""
        if self.bounds is None:
            return False
        ax0, ay0, ax1, ay1 = self.bounds
        bx0, by0, bx1, by1 = (float(v) for v in bounds_xy)
        return ax0 <= bx0 + eps and ay0 <= by0 + eps and ax1 >= bx1 - eps and ay1 >= by1 - eps

    def preview_image(self, size: int = 64) -> np.ndarray:
        """Square RGB uint8 thumbnail suitable for UI material swatches."""
        size = max(8, int(size))
        if self.image is not None:
            img = _to_rgb_uint8(self.image)
            h, w = img.shape[:2]
            side = min(h, w)
            r0 = (h - side) // 2
            c0 = (w - side) // 2
            patch = img[r0:r0 + side, c0:c0 + side]
            if side == size:
                return np.ascontiguousarray(patch)
            idx = np.linspace(0, side - 1, size).astype(np.intp)
            return np.ascontiguousarray(patch[np.ix_(idx, idx)])
        rgb = self.color if self.color is not None else (200, 200, 200)
        return np.full((size, size, 3), tuple(int(c) for c in rgb[:3]), dtype=np.uint8)


# --------------------------------------------------------------------------- image helpers
def _to_rgb_uint8(image, bg: tuple[int, int, int] = NO_DATA) -> np.ndarray:
    """Normalize an image array to contiguous (H, W, 3) uint8 RGB.

    Transparent RGBA pixels are alpha-composited over *bg* (neutral ground grey by default)
    so nodata areas never produce black halos.
    """
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)

    if arr.dtype != np.uint8:
        f = arr.astype(np.float32)
        if f.size and np.nanmax(f) <= 1.0 and np.nanmin(f) >= 0.0:
            f = f * 255.0
        arr = np.clip(np.nan_to_num(f, nan=0.0), 0.0, 255.0).astype(np.uint8)

    if arr.ndim == 3 and arr.shape[2] == 4:
        if np.all(arr[..., 3] == 255):
            arr = arr[..., :3]
        else:
            alpha = arr[..., 3:4].astype(np.float32) / 255.0
            bg_arr = np.asarray(bg, dtype=np.float32).reshape(1, 1, 3)
            rgb = arr[..., :3].astype(np.float32) * alpha + bg_arr * (1.0 - alpha)
            arr = np.clip(np.rint(rgb), 0, 255).astype(np.uint8)
    elif arr.ndim == 3 and arr.shape[2] > 3:
        arr = arr[..., :3]
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _mean_rgb(img: np.ndarray) -> tuple[int, int, int]:
    """Mean RGB colour of an (H, W, 3) uint8 image."""
    m = img.reshape(-1, 3).mean(axis=0)
    return (int(round(float(m[0]))), int(round(float(m[1]))), int(round(float(m[2]))))


def _is_map_source(source: str) -> str | None:
    """Return map source key ('satellite', 'streets', ...) if *source* is a map plate source."""
    src = str(source or "")
    for prefix in MAP_SOURCE_PREFIXES:
        if src.startswith(prefix):
            return src[len(prefix):] or "satellite"
    return None


def _normalize_surfaces(surface: str) -> list[str]:
    """Normalize surface name(s): 'wall'/'walls' -> ['walls'], 'roof' -> ['roof'], 'all' -> ['walls', 'roof']."""
    s = str(surface or "roof").strip().lower()
    if s in ("wall", "walls"):
        return ["walls"]
    if s == "roof":
        return ["roof"]
    if s == "floor":
        return ["floor"]
    if s == "all":
        return ["walls", "roof"]
    return []


# --------------------------------------------------------------------------- affine UV solving
def _solve_world_to_uv(xy: np.ndarray, uv: np.ndarray) -> np.ndarray | None:
    """Solve the 3x3 affine matrix mapping [x, y, 1]^T -> [u, v, 1]^T by least squares.

    Works accurately for axis-aligned, rotated, scaled, sheared, and mirrored ground quads.
    Returns None if the vertices are collinear or degenerate.
    """
    xy = np.asarray(xy, dtype=np.float64)
    uv = np.asarray(uv, dtype=np.float64)
    if xy.ndim != 2 or uv.ndim != 2 or len(xy) < 3 or len(xy) != len(uv):
        return None
    if not (np.all(np.isfinite(xy[:, :2])) and np.all(np.isfinite(uv[:, :2]))):
        return None

    A = np.column_stack([xy[:, 0], xy[:, 1], np.ones(len(xy), dtype=np.float64)])
    coef, _res, rank, _s = np.linalg.lstsq(A, uv[:, :2], rcond=None)
    if rank < 3:
        return None

    M = np.eye(3, dtype=np.float64)
    M[:2, :] = coef.T
    det = abs(float(np.linalg.det(M[:2, :2])))
    if not math.isfinite(det) or det <= 1e-18:
        return None
    return M


def _bounds_to_world_to_uv(bounds: tuple[float, float, float, float]) -> np.ndarray | None:
    """Axis-aligned 3x3 world_to_uv matrix for (x0, y0, x1, y1) -> u in [0,1], v in [0,1]."""
    x0, y0, x1, y1 = (float(v) for v in bounds)
    dx, dy = x1 - x0, y1 - y0
    if not (math.isfinite(dx) and math.isfinite(dy) and dx > 1e-12 and dy > 1e-12):
        return None
    return np.array(
        [
            [1.0 / dx, 0.0, -x0 / dx],
            [0.0, 1.0 / dy, -y0 / dy],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )


# --------------------------------------------------------------------------- ground map detection & sampling
def is_ground_map_model(model) -> bool:
    """True for BOTH online map plates (map-photo:*) AND imported GeoTIFF / ground-photo quads.

    Works regardless of whether the model is rotated, scaled, on a locked layer, or inside a
    locked group.
    """
    if model is None:
        return False
    parts = getattr(model, "parts", None)
    if not parts or len(parts) != 1:
        return False
    part = parts[0]
    if getattr(part, "image", None) is None or getattr(part, "uv", None) is None:
        return False
    img = np.asarray(part.image)
    if img.ndim < 2 or img.size == 0:
        return False
    verts = np.asarray(part.vertices, dtype=np.float64)
    uv = np.asarray(part.uv, dtype=np.float64)
    faces = np.asarray(part.faces, dtype=np.int64)
    if len(verts) < 3 or len(faces) < 1 or len(uv) != len(verts):
        return False

    src = str(getattr(model, "source", "") or "")
    if src.startswith("design:"):
        return False

    # World-space flatness & non-degenerate XY footprint check
    try:
        wparts = model.world_parts()
        V = np.asarray(wparts[0][1], dtype=np.float64)
    except Exception:
        return False
    if len(V) < 3 or not np.all(np.isfinite(V)):
        return False

    lo, hi = V.min(axis=0), V.max(axis=0)
    dx, dy, dz = float(hi[0] - lo[0]), float(hi[1] - lo[1]), float(hi[2] - lo[2])
    max_xy = max(dx, dy)
    if dx <= 1e-6 or dy <= 1e-6:
        return False
    if dz > max(0.05, 0.01 * max_xy):
        return False

    # Must have a valid non-degenerate affine XY -> UV mapping
    if _solve_world_to_uv(V[:, :2], uv) is None:
        return False

    # Explicit markers: online map plates, photo_ground quads, or image/GeoTIFF file sources
    if _is_map_source(src) is not None:
        return True
    if str(getattr(part, "name", "") or "").strip().lower() == "photo":
        return True
    if src:
        try:
            if Path(src).suffix.lower() in IMAGE_EXTS:
                return True
        except Exception:
            pass

    # Generic horizontally flat single-part textured quad (e.g. synthetic or custom ground photo)
    return len(faces) <= 4 and len(verts) <= 8 and max_xy >= 0.5


def is_local_geotiff_model(model) -> bool:
    """True for imported local GeoTIFF / TIFF / aerial ground photos (excludes online map-photo:* plates)."""
    return is_ground_map_model(model) and _is_map_source(getattr(model, "source", "")) is None


def _model_fingerprint(model) -> tuple:
    """Fast geometry + pixel-content fingerprint for a ground map / GeoTIFF model (~15 us)."""
    mid = int(getattr(model, "id", 0) or 0)
    src = str(getattr(model, "source", "") or "")
    mat_bytes = np.asarray(model.matrix, dtype=np.float64).tobytes()
    parts = getattr(model, "parts", None) or ()
    if not parts:
        return (mid, src, mat_bytes, None)
    part = parts[0]
    v = np.asarray(part.vertices, dtype=np.float64)
    uv = np.asarray(part.uv, dtype=np.float64) if getattr(part, "uv", None) is not None else None
    raw_img = getattr(part, "image", None)
    if raw_img is not None:
        img = np.asarray(raw_img)
        if img.ndim >= 2 and img.size > 0:
            h, w = img.shape[:2]
            sh = max(1, h // 16)
            sw = max(1, w // 16)
            sample_bytes = (
                np.ascontiguousarray(img[::sh, ::sw]).tobytes()
                + np.ascontiguousarray(img[-1:, -1:]).tobytes()
            )
            img_key = (id(raw_img), img.shape, str(img.dtype), hash(sample_bytes))
        else:
            img_key = (id(raw_img), img.shape, str(img.dtype), 0)
    else:
        img_key = None
    v_key = v.tobytes() if v.size <= 256 else (id(part.vertices), v.shape, v[:4].tobytes())
    uv_key = None if uv is None else (uv.tobytes() if uv.size <= 256 else (id(part.uv), uv.shape))
    return (mid, src, mat_bytes, v.shape, v_key, uv_key, img_key)


def photo_of(model, rgb=None) -> str:
    """Which photo the ground map / GeoTIFF *model* is, as "number|file" (no file: a pasted picture): the same one after
    it was moved, saved and opened or (a TIF) had its colours changed. The map laid for the next house takes the place
    of the last one, number and all, but it is another photo: for a map, "|look|place" comes after that (the mean colours
    of 8 x 8 parts of it, and where in the design it lies, see _among). Where the photo came from on this PC is not
    told: textures are shared. *rgb*: its picture, if that was read already."""
    from PIL import Image

    src = str(getattr(model, "source", "") or "")
    file = "" if not src or src.endswith(":") else hashlib.sha1(src.encode("utf-8", "replace")).hexdigest()[:16]
    name = f"{int(getattr(model, 'id', 0) or 0)}|{file}"
    if _is_map_source(src) is None:
        return name
    rgb = _to_rgb_uint8(model.parts[0].image) if rgb is None else rgb
    look = Image.fromarray(rgb).resize((8, 8), Image.BOX).tobytes().hex()
    at = np.asarray(model.world_parts()[0][1], float)[:, :2]
    return f"{name}|{look}|{','.join(f'{v:.2f}' for v in (*at.min(axis=0), *at.max(axis=0)))}"


def name_photos(project) -> None:
    """A file from before roofs said which photo they were cut from: say it, as long as nothing has moved since."""
    todo = [(bid, t) for bid, surfs in project.geotiff_follow_surfaces.items()
            for t in (project.building_textures.get(bid, {}).get(s) for s in surfs) if t is not None and t.photo is None]
    samples = []
    for m in find_ground_map_models(project) if todo else ():
        at = np.asarray(m.world_parts()[0][1], float)[:, :2]
        samples.append(MapTextureSample("projected_map", "", bounds=(*at.min(axis=0), *at.max(axis=0)),
                                        photo=photo_of(m)))
    for bid, t in todo if samples else ():
        b = project.building(bid)
        bounds = _building_roof_bounds(b) if b is not None else None
        chosen = _best_sample_for_bounds(samples, bounds)
        if bounds is not None and chosen.overlap_area(bounds) > 0.0:
            t.photo = chosen.photo  # (the same texture: copies go on sharing it)


def _among(photo: str, photos) -> bool:
    """Is *photo* one of *photos* (names that photo_of gave)? A map is still the same one after it was moved or kept
    smaller in a compact file (it looks the same), and after it was painted on (it lies in the same place)."""
    if photo in photos:
        return True
    said = photo.split("|")
    for p in photos:
        other = p.split("|")
        if len(said) != len(other) or len(said) < 3 or said[:-2] != other[:-2]:
            continue
        for i, read, n, near in ((-2, bytes.fromhex, 192, 4.0), (-1, lambda s: s.split(","), 4, 0.02)):
            try:
                a, b = (np.array(list(read(t[i])), float) for t in (said, other))
            except ValueError:  # a damaged file
                continue
            if len(a) == len(b) == n and np.isfinite(a).all() and np.abs(a - b).max() <= near:
                return True
    return False


def find_ground_map_models(project, *, include_hidden: bool = False) -> list:
    """Return all ground map / GeoTIFF models in *project.models*, local GeoTIFFs first, then highest-res / newest.

    Locked layers and locked groups are ALWAYS included so users can sample locked ground maps.
    """
    models = getattr(project, "models", None) or ()
    hidden = set()
    if not include_hidden and hasattr(project, "hidden_items"):
        try:
            hidden = set(project.hidden_items()[1])
        except Exception:
            hidden = set()
    if not include_hidden:  # hidden with its tick box in the Scene panel (the window's hidden_models)
        hidden |= set(getattr(project, "view_hidden_models", ()) or ())

    found = []
    for m in models:
        if not include_hidden and getattr(m, "id", None) in hidden:
            continue
        if is_ground_map_model(m):
            found.append(m)

    def _sort_key(m):
        is_local = 1 if _is_map_source(getattr(m, "source", "")) is None else 0
        img = np.asarray(m.parts[0].image)
        pixels = int(img.shape[0]) * int(img.shape[1]) if img.ndim >= 2 else 0
        mid = int(getattr(m, "id", 0) or 0)
        return (is_local, pixels, mid)

    found.sort(key=_sort_key, reverse=True)
    return found


find_map_models = find_ground_map_models


def ground_model_key(model) -> str:
    """The ``source_key`` that :func:`sample_from_ground_model` gives the copy of ground photo *model*."""
    src = str(getattr(model, "source", "") or "")
    return _is_map_source(src) or src or f"model:{getattr(model, 'id', '')}"


def sample_from_ground_model(model) -> MapTextureSample | None:
    """Extract a full-resolution ``MapTextureSample(kind='projected_map')`` from a ground map/GeoTIFF model.

    Computes the exact 2D affine ``world_to_uv`` transform from world-space vertices so both
    axis-aligned and rotated/scaled GeoTIFFs project with sub-pixel accuracy.
    """
    if model is None:
        return None
    parts = getattr(model, "parts", None)
    if not parts:
        return None
    part = parts[0]
    if getattr(part, "image", None) is None or getattr(part, "uv", None) is None:
        return None

    try:
        wparts = model.world_parts()
        V = np.asarray(wparts[0][1], dtype=np.float64)
        uv = np.asarray(wparts[0][3], dtype=np.float64)
    except Exception:
        return None

    M = _solve_world_to_uv(V[:, :2], uv)
    if M is None:
        return None

    rgb = _to_rgb_uint8(part.image, bg=NO_DATA)
    if rgb.ndim != 3 or rgb.shape[0] < 1 or rgb.shape[1] < 1:
        return None

    lo = V[:, :2].min(axis=0)
    hi = V[:, :2].max(axis=0)
    bounds = (float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))

    source_key = ground_model_key(model)
    map_key = _is_map_source(str(getattr(model, "source", "") or ""))
    if map_key is not None:
        label = mapphoto.NAMES.get(map_key, str(getattr(model, "name", "") or "Map photo").strip())
    else:
        label = str(getattr(model, "name", "") or "").strip() or "Map photo"

    return MapTextureSample(
        kind="projected_map",
        label=label,
        image=rgb,
        bounds=bounds,
        world_to_uv=M,
        tile=(bounds[2] - bounds[0], bounds[3] - bounds[1]),
        source_key=source_key,
        fit=False,
        color=_mean_rgb(rgb),
        model_id=int(getattr(model, "id", 0) or 0) or None,
        photo=photo_of(model, rgb),
        _fingerprint=_model_fingerprint(model),
    )


def sample_from_map_photo(photo: mapphoto.MapPhoto) -> MapTextureSample | None:
    """Wrap an online ``mapphoto.MapPhoto`` into a projected ``MapTextureSample``."""
    if photo is None or getattr(photo, "image", None) is None or getattr(photo, "bounds", None) is None:
        return None
    bounds = tuple(float(v) for v in photo.bounds)
    M = _bounds_to_world_to_uv(bounds)
    if M is None:
        return None
    rgb = _to_rgb_uint8(photo.image, bg=NO_DATA)
    return MapTextureSample(
        kind="projected_map",
        label=photo.name,
        image=rgb,
        bounds=bounds,
        world_to_uv=M,
        tile=(bounds[2] - bounds[0], bounds[3] - bounds[1]),
        source_key=str(getattr(photo, "source", "") or "satellite"),
        fit=False,
        color=_mean_rgb(rgb),
    )


def sample_from_model(model, part_index: int | None = None) -> MapTextureSample | None:
    """Sample a ``MapTextureSample`` from ANY 3D model (ground map OR regular 3D model)."""
    if model is None:
        return None
    if is_ground_map_model(model):
        return sample_from_ground_model(model)
    try:
        ct = model_texture.extract_model_texture(model, part_index=part_index)
    except Exception:
        return None
    if ct.image is not None:
        img = _to_rgb_uint8(ct.image)
        return MapTextureSample(
            kind="material",
            label=ct.name,
            image=img,
            tile=(float(ct.tile[0]), float(ct.tile[1])),
            source_key=f"model:{getattr(model, 'id', '')}",
            fit=bool(ct.fit),
            color=ct.color or _mean_rgb(img),
        )
    rgb = ct.color if ct.color is not None else (200, 200, 200)
    return MapTextureSample(
        kind="color",
        label=ct.name,
        image=None,
        tile=(float(ct.tile[0]), float(ct.tile[1])),
        source_key=f"model:{getattr(model, 'id', '')}",
        fit=False,
        color=tuple(int(c) for c in rgb[:3]),
    )


def sample_from_building(project, bid: int, surface: str = "roof") -> MapTextureSample | None:
    """Sample a ``MapTextureSample`` from building *bid*'s surface ('roof' or 'wall'/'walls')."""
    surfs = _normalize_surfaces(surface)
    kind = surfs[0] if surfs else "roof"
    ct = model_texture.extract_building_texture(project, int(bid), kind=kind)
    if ct is None:
        return None
    if ct.image is not None:
        img = _to_rgb_uint8(ct.image)
        map_key = mapphoto.material_source(ct.name) or ""
        return MapTextureSample(
            kind="material",
            label=ct.name,
            image=img,
            tile=(float(ct.tile[0]), float(ct.tile[1])),
            source_key=map_key or f"building:{int(bid)}:{kind}",
            fit=False,
            color=ct.color or _mean_rgb(img),
        )
    rgb = ct.color if ct.color is not None else (200, 200, 200)
    return MapTextureSample(
        kind="color",
        label=ct.name,
        image=None,
        tile=(float(ct.tile[0]), float(ct.tile[1])),
        source_key=f"building:{int(bid)}:{kind}",
        fit=False,
        color=tuple(int(c) for c in rgb[:3]),
    )


# --------------------------------------------------------------------------- projected cropping
def project_crop_for_bounds(
    sample: MapTextureSample,
    bounds_xy: tuple[float, float, float, float],
    max_px: int = DEFAULT_MAX_PX,
    outside: tuple[int, int, int] | None = None,
) -> np.ndarray | None:
    """Resample the exact orthographic RGB pixels for world *bounds_xy* ``(x0, y0, x1, y1)``.

    Output convention matches ``mapphoto.MapPhoto`` and ``automodel.ortho_image``:
    - row ``0`` is the North edge (``y1``), row ``H-1`` is the South edge (``y0``)
    - col ``0`` is the West edge (``x0``), col ``W-1`` is the East edge (``x1``)

    Works identically for axis-aligned and rotated/sheared/mirrored GeoTIFFs via
    ``sample.world_to_uv``, using bilinear interpolation with clean edge clamping.
    With *outside* (an RGB colour), the part of *bounds_xy* past the photo's edge takes that colour instead of the
    photo's edge pixels drawn out into streaks.
    """
    if sample is None or sample.image is None:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in bounds_xy)
    except (TypeError, ValueError):
        return None
    dx, dy = x1 - x0, y1 - y0
    if not (math.isfinite(dx) and math.isfinite(dy) and dx > 1e-9 and dy > 1e-9):
        return None

    M = sample.world_to_uv
    if M is None:
        if sample.bounds is None:
            return None
        M = _bounds_to_world_to_uv(sample.bounds)
        if M is None:
            return None
    M = np.asarray(M, dtype=np.float64)
    if M.shape != (3, 3) or not np.all(np.isfinite(M)):
        return None

    src = _to_rgb_uint8(sample.image, bg=NO_DATA)
    if src.ndim != 3 or src.shape[0] < 1 or src.shape[1] < 1:
        return None
    src_h, src_w = src.shape[:2]

    # Native pixel density (source pixels per world metre along X and Y)
    ppm_x = math.hypot(float(M[0, 0]) * src_w, float(M[1, 0]) * src_h)
    ppm_y = math.hypot(float(M[0, 1]) * src_w, float(M[1, 1]) * src_h)
    if not (math.isfinite(ppm_x) and math.isfinite(ppm_y) and ppm_x > 0 and ppm_y > 0):
        return None

    raw_w = max(2, int(math.ceil(dx * ppm_x - 1e-6)))
    raw_h = max(2, int(math.ceil(dy * ppm_y - 1e-6)))
    cap = max(2, int(max_px))
    if max(raw_w, raw_h) > cap:
        scale = cap / float(max(raw_w, raw_h))
        out_w = max(2, int(round(raw_w * scale)))
        out_h = max(2, int(round(raw_h * scale)))
    else:
        out_w, out_h = raw_w, raw_h

    # Output pixel centres in world XY (row 0 = North y1, col 0 = West x0)
    wx = x0 + (np.arange(out_w, dtype=np.float64) + 0.5) * (dx / out_w)
    wy = y1 - (np.arange(out_h, dtype=np.float64) + 0.5) * (dy / out_h)

    u = M[0, 0] * wx[None, :] + M[0, 1] * wy[:, None] + M[0, 2]
    v = M[1, 0] * wx[None, :] + M[1, 1] * wy[:, None] + M[1, 2]

    # Map UV (u: 0..1 West->East, v: 0..1 South->North) to source pixel centres with edge clamp
    sc = np.clip(u * src_w - 0.5, 0.0, float(src_w - 1))
    sr = np.clip((1.0 - v) * src_h - 0.5, 0.0, float(src_h - 1))

    c0 = np.floor(sc).astype(np.intp)
    r0 = np.floor(sr).astype(np.intp)
    c1 = np.minimum(c0 + 1, src_w - 1)
    r1 = np.minimum(r0 + 1, src_h - 1)
    fc = (sc - c0).astype(np.float32)[..., None]
    fr = (sr - r0).astype(np.float32)[..., None]

    p00 = src[r0, c0].astype(np.float32)
    p01 = src[r0, c1].astype(np.float32)
    p10 = src[r1, c0].astype(np.float32)
    p11 = src[r1, c1].astype(np.float32)

    top = p00 * (1.0 - fc) + p01 * fc
    bot = p10 * (1.0 - fc) + p11 * fc
    out = np.clip(np.rint(top * (1.0 - fr) + bot * fr), 0.0, 255.0).astype(np.uint8)
    if outside is not None:  # half a source pixel of slack: a crop to the photo's own edge keeps its last pixels
        eu, ev = 0.5 / src_w, 0.5 / src_h
        off = (u < -eu) | (u > 1.0 + eu) | (v < -ev) | (v > 1.0 + ev)
        out[off] = np.asarray(outside, dtype=np.uint8)[:3]
    return np.ascontiguousarray(out)


def plain_colour(project, kind: str) -> tuple[int, int, int]:
    """The colour a building's *kind* of surface ('roof', 'walls', 'floor') has with no material on it."""
    from .project import NAME_KINDS

    code = NAME_KINDS.get("walls" if kind == "wall" else kind)
    rgb = getattr(project, "colors", {}).get(code, (200, 200, 200))
    return tuple(int(c) for c in rgb[:3])


# --------------------------------------------------------------------------- bounds helpers
def _building_roof_bounds(b) -> tuple[float, float, float, float] | None:
    """Enclosing world XY bounds of building *b*, including overhanging roof pieces and solid edits."""
    if b is None or getattr(b, "polygon", None) is None or b.polygon.is_empty:
        return None
    x0, y0, x1, y1 = (float(v) for v in b.polygon.bounds)
    for geom_owner in (getattr(b, "roof", None), b):
        solid = getattr(geom_owner, "solid", None)
        if solid is not None and len(getattr(solid, "vertices", ())):
            v = np.asarray(solid.vertices, dtype=np.float64)
            x0 = min(x0, float(v[:, 0].min()))
            y0 = min(y0, float(v[:, 1].min()))
            x1 = max(x1, float(v[:, 0].max()))
            y1 = max(y1, float(v[:, 1].max()))
    if not (x1 > x0 and y1 > y0):
        return None
    return (x0, y0, x1, y1)


def _model_xy_bounds(model, indices: list[int] | None = None) -> tuple[float, float, float, float] | None:
    """Enclosing world XY bounds of *model*'s target parts."""
    if model is None or not getattr(model, "parts", None):
        return None
    wparts = model.world_parts()
    if indices is None:
        indices = list(range(len(wparts)))
    pts = [np.asarray(wparts[i][1], dtype=np.float64)[:, :2] for i in indices if 0 <= i < len(wparts) and len(wparts[i][1])]
    if not pts:
        return None
    all_xy = np.vstack(pts)
    x0, y0 = float(all_xy[:, 0].min()), float(all_xy[:, 1].min())
    x1, y1 = float(all_xy[:, 0].max()), float(all_xy[:, 1].max())
    if x1 - x0 < 1e-6:
        x0 -= 0.05
        x1 += 0.05
    if y1 - y0 < 1e-6:
        y0 -= 0.05
        y1 += 0.05
    return (x0, y0, x1, y1)


def not_a_line(bounds) -> tuple:
    """Plan box *bounds*; that of a wall standing alone, which has no width seen from above, grown to a square."""
    x0, y0, x1, y1 = (float(v) for v in bounds)
    w, h = x1 - x0, y1 - y0
    if w < 0.05 * h:
        x0, x1 = (x0 + x1 - h) / 2.0, (x0 + x1 + h) / 2.0
    elif h < 0.05 * w:
        y0, y1 = (y0 + y1 - w) / 2.0, (y0 + y1 + w) / 2.0
    return x0, y0, x1, y1


FOLD = np.cos(np.radians(30.0))  # as Soften / Smooth: triangles that meet at less than 30 degrees are one surface


def _standing(W: np.ndarray, F: np.ndarray) -> np.ndarray:
    """The way each triangle *F* of the world points *W* looks when it is a wall: 0 south, 1 north, 2 east, 3 west; -1
    when it is none. A steep bank in ground (nothing in it upright) is no wall, nor is what bends into a top without a
    fold, as the side of a ball does: the photo lies over those in one piece. Faces that are inside out look the way
    their neighbours say."""
    from .map_piece import WALL_LIMIT

    none = np.full(len(F), -1)
    if not len(F):
        return none
    T = W[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    size = np.linalg.norm(n, axis=1)
    real = size > 1e-12
    n[real] /= size[real, None]
    wall = np.abs(n[:, 2]) <= WALL_LIMIT  # (a triangle without any size goes with the walls)
    z = n[real, 2]
    ground = np.all(z > 1e-3) or np.all(z < -1e-3)  # (or a tower without a bottom whose walls lean in: mostly wall)
    if not wall.any() or ground and size[wall].sum() < size[~wall].sum():
        return none
    a, b, against, closed = _neighbours(W, F)
    smooth = np.abs(np.einsum("ij,ij->i", n[a], n[b])) > FOLD
    if np.any(smooth & (wall[a] != wall[b])):
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        pairs = coo_matrix((np.ones(int(smooth.sum()), np.int8), (a[smooth], b[smooth])), shape=(len(F), len(F)))
        count, piece = connected_components(pairs, directed=False)
        wall &= ~(np.bincount(piece[~wall], minlength=count) > 0)[piece]
    n[_inside_out(T, size, a, b, against, closed)] *= -1
    way = np.where(np.abs(n[:, 0]) > np.abs(n[:, 1]) + 1e-3, 2, 0)  # (a wall at 45 degrees: all of it the same way)
    way += np.where(way == 2, n[:, 0] < 0, n[:, 1] > 0)
    return np.where(wall, way, -1)


def _inside_out(T: np.ndarray, size: np.ndarray, a: np.ndarray, b: np.ndarray, against: np.ndarray,
                closed: bool) -> np.ndarray:
    """Which of the triangles *T* (their areas: *size*; the others: _neighbours) are inside out, as some files have
    them: those that differ from most of the piece they are in, or all the others when the whole is closed and holds
    less than nothing. (A flat wall or an open front has no inside: which way it looks is all there is to know.)"""
    N = len(T)
    turned = np.zeros(N, bool)
    if against.any():
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        # Each triangle twice, as it is and turned (+ N); joined to its neighbour the way the two agree.
        i, j = np.r_[a, a + N], np.r_[b + N * against, b + N * ~against]
        pairs = coo_matrix((np.ones(len(i), np.int8), (i, j)), shape=(2 * N, 2 * N))
        count, piece = connected_components(pairs, directed=False)
        own, other = piece[:N], piece[N:]
        as_is = np.bincount(own, weights=size, minlength=count)
        turned = (as_is[own] < as_is[other]) | (as_is[own] == as_is[other]) & (own > other)
    if not closed:
        return turned
    C = T - T.reshape(-1, 3).mean(axis=0)
    holds = np.einsum("ij,ij->i", C[:, 0], np.cross(C[:, 1], C[:, 2])) * np.where(turned, -1, 1)
    return ~turned if holds.sum() < -1e-6 * np.abs(holds).sum() else turned


def _neighbours(W: np.ndarray, F: np.ndarray) -> tuple:
    """(a, b, against, closed): the pairs of triangles *F* that share an edge, whether one of the two is inside out
    (they go along that edge the same way, and no third one is there), and whether no edge is an open one."""
    from .solid_ops import _welded

    _V, F = _welded(W, F)
    A, B = F.reshape(-1), F[:, [1, 2, 0]].reshape(-1)
    key = np.minimum(A, B) * (int(F.max()) + 1) + np.maximum(A, B)
    order = np.argsort(key, kind="stable")
    key = key[order]
    same = key[1:] == key[:-1]
    two = np.nonzero(same & (A[order][1:] != B[order][1:]))[0]
    i, j = order[two], order[two + 1]
    more = np.r_[False, same, False]  # (more[k]: edge k - 1 is edge k)
    first = np.flatnonzero(~more)  # (where each edge begins, and the end)
    closed = not np.any(np.diff(first)[(A != B)[order][first[:-1]]] % 2)
    return i // 3, j // 3, (A[i] == A[j]) & ~more[two] & ~more[two + 2], closed


def _photo_on_part(part, W: np.ndarray, way: np.ndarray, box, low: float, high: float) -> tuple:
    """(vertices, faces, uv) of model *part* (its points in the world: *W*) under a photo of plan box *box*: what looks
    up shows what lies under it. A wall (*way*: _standing) would show stripes so: it takes the whole photo, as a
    building's wall does (map_piece.piece_for_face), from its left to its right and from *low* up to *high*. The same
    triangles; the points on the edge of a wall are there twice."""
    V, F = part.vertices, np.asarray(part.faces, np.int64)
    x0, y0, x1, y1 = box
    u = np.clip((W[:, 0] - x0) / max(x1 - x0, 1e-9), 0.0, 1.0)
    v = np.clip((W[:, 1] - y0) / max(y1 - y0, 1e-9), 0.0, 1.0)
    if not np.any(way >= 0):
        return V, part.faces, np.column_stack([u, v])
    up = np.clip((W[:, 2] - low) / max(high - low, 1e-9), 0.0, 1.0)
    points, uvs, faces, n = [], [], np.empty_like(F), 0
    for k, uv in ((-1, (u, v)), (0, (u, up)), (1, (1.0 - u, up)), (2, (v, up)), (3, (1.0 - v, up))):
        mask = way == k
        used, at = np.unique(F[mask], return_inverse=True)
        faces[mask] = at.reshape(-1, 3) + n
        points.append(np.asarray(V)[used])
        uvs.append(np.column_stack(uv)[used])
        n += len(used)
    return np.concatenate(points), faces, np.ascontiguousarray(np.concatenate(uvs), dtype=np.float64)


# --------------------------------------------------------------------------- apply to buildings & models
def surface_of(sample: MapTextureSample):
    """The SurfaceTexture a copied material or colour gives a building's face; None when there is nothing in it."""
    from .project import SurfaceTexture

    if sample.kind == "material" and sample.image is not None:
        return SurfaceTexture(_to_rgb_uint8(sample.image), max(float(sample.tile[0]), 1e-3),
                              max(float(sample.tile[1]), 1e-3), sample.label or "Sampled")
    if sample.color is not None:
        rgb = tuple(int(c) for c in sample.color[:3])
        return SurfaceTexture(np.full((8, 8, 3), rgb, dtype=np.uint8), 1.0, 1.0,
                              sample.label or ("Colour #%02x%02x%02x" % rgb))
    return None


def apply_sample_to_building(
    project,
    bid: int,
    sample: MapTextureSample,
    surface: str = "roof",
    *,
    checkpoint: bool = True,
    max_px: int = DEFAULT_MAX_PX,
    follow: bool | None = None,
    offset: tuple[float, float] | None = None,
) -> bool:
    """Apply *sample* to building *bid*'s *surface* ('roof', 'wall'/'walls', 'floor', or 'all').

    With *offset* ``(dx, dy)`` in metres a projected map shows the photo that far away instead of the part right under
    the building (the photo's own roof, when the drawn building stands beside it); the surface then keeps that part
    and stops following the photo.

    - For ``sample.kind == "projected_map"``: crops the exact orthographic pixels for the
      building's roof XY bounds (including overhanging ``b.roof``), rolls with
      ``automodel.tiled_for_world_uv`` for exact 1:1 world-UV alignment, assigns a
      ``SurfaceTexture``, and marks ``(bid, surface)`` for live GeoTIFF tracking (unless
      *follow* is False). Works 100% offline!
    - For ``sample.kind == "material"``: assigns tiled ``SurfaceTexture`` and clears GeoTIFF tracking.
    - For ``sample.kind == "color"``: assigns a per-building solid-colour ``SurfaceTexture`` and clears tracking.

    Respects locked buildings (returns False). Creates one undo checkpoint when *checkpoint* is True.
    """
    from .project import SurfaceTexture

    if project is None or sample is None:
        return False
    surfs = _normalize_surfaces(surface)
    if not surfs:
        return False
    b = project.building(int(bid))
    if b is None:
        return False
    if hasattr(project, "locked_items") and b.id in project.locked_items()[0]:
        return False

    bounds = None
    if sample.kind == "projected_map":
        bounds = _building_roof_bounds(b)
        if bounds is None:
            return False
        x0, y0, x1, y1 = bounds
        dx, dy = (float(offset[0]), float(offset[1])) if offset is not None else (0.0, 0.0)
        if offset is not None:
            follow = False  # a part chosen by hand: following the photo would put the part under it back
        crop = project_crop_for_bounds(sample, (x0 + dx, y0 + dy, x1 + dx, y1 + dy), max_px=max_px,
                                       outside=plain_colour(project, "roof" if "roof" in surfs else surfs[0]))
        if crop is None:
            return False
        w, h = x1 - x0, y1 - y0
        rolled = tiled_for_world_uv(crop, x0, y0, w, h)
        tex_name = (
            mapphoto.NAMES[sample.source_key]
            if sample.source_key in mapphoto.NAMES
            else (sample.label or "Projected map")
        )
        tex = SurfaceTexture(rolled, float(w), float(h), tex_name, photo=getattr(sample, "photo", None))
    else:
        tex = surface_of(sample)
        if tex is None:
            return False

    if checkpoint:
        project.checkpoint()
    bid_i = int(b.id)
    slot = project.building_textures.setdefault(bid_i, {})
    for k in surfs:
        slot[k] = tex
    if sample.kind == "projected_map":
        if follow is not False and hasattr(project, "set_geotiff_follow"):
            project.set_geotiff_follow(bid_i, surfs, True)
            if sample._fingerprint is not None and bounds is not None:
                tex_cache = project.__dict__.setdefault("_geotiff_tex_cache", {})
                bounds_key = tuple(round(float(v), 6) for v in bounds)
                for k in surfs:
                    tex_cache[(bid_i, k)] = (sample._fingerprint, bounds_key, id(tex))
        elif follow is False and hasattr(project, "clear_geotiff_follow"):
            project.clear_geotiff_follow(bid_i, surfs)
    elif hasattr(project, "clear_geotiff_follow"):
        project.clear_geotiff_follow(bid_i, surfs)
    fov = getattr(project, "building_face_textures", {}).get(bid_i)
    if fov and hasattr(project, "_face_key_kind"):
        surf_set = set(surfs)
        for fk in [fk for fk in list(fov) if project._face_key_kind(bid_i, fk) in surf_set]:
            fov.pop(fk, None)
        if not fov:
            project.building_face_textures.pop(bid_i, None)
    return True


def apply_sample_to_model(
    project,
    mid: int,
    sample: MapTextureSample,
    part_index: int | None = None,
    all_parts: bool = False,
    *,
    checkpoint: bool = True,
    max_px: int = DEFAULT_MAX_PX,
) -> bool:
    """Apply *sample* onto 3D model *mid* (specific *part_index* or all parts).

    - For ``sample.kind == "projected_map"``: computes the world XY footprint of the target
      part(s), crops the exact projected pixels via ``project_crop_for_bounds``, assigns planar
      top-down world-aligned UVs ``u = (wx - x0)/(x1 - x0)``, ``v = (wy - y0)/(y1 - y0)``
      matching SketchMapper/VTK's UV convention, and clears ``model.color = None`` so the
      projected texture renders cleanly. Walls take the whole crop (``_photo_on_part``); parts that
      are walls only take the photo of the whole model's place.
    - For ``sample.kind == "material"``: applies tiled/fitted UVs + image via ``design_materials.painted``.
    - For ``sample.kind == "color"``: applies solid colour to target part(s).

    Respects locked models (returns False). Creates one undo checkpoint when *checkpoint* is True.
    """
    if project is None or sample is None:
        return False
    m = project.model(int(mid))
    if m is None or not getattr(m, "parts", None):
        return False
    if hasattr(project, "locked_items") and m.id in project.locked_items()[1]:
        return False

    if all_parts or part_index is None:
        indices = list(range(len(m.parts)))
    else:
        idx = int(part_index)
        if not (0 <= idx < len(m.parts)):
            return False
        indices = [idx]

    if sample.kind == "projected_map":
        wparts = m.world_parts()
        bounds = _model_xy_bounds(m, indices)
        if bounds is None:
            return False
        world = {i: np.asarray(wparts[i][1], dtype=np.float64) for i in indices if len(wparts[i][1])}
        ways = {i: _standing(W, np.asarray(wparts[i][2], np.int64)) for i, W in world.items()}
        if all(np.all(way >= 0) for way in ways.values()):
            bounds = not_a_line(_model_xy_bounds(m))
        low, high = min(W[:, 2].min() for W in world.values()), max(W[:, 2].max() for W in world.values())
        crop = project_crop_for_bounds(sample, bounds, max_px=max_px)
        if crop is None:
            return False
        mean_rgb = _mean_rgb(crop)

        base = list(m.parts) if m.color is None else [dm.painted(p, colour=m.color, remember=True) for p in m.parts]
        for i, W in world.items():
            V, F, uv = _photo_on_part(base[i], W, ways[i], bounds, low, high)
            base[i] = dm.remembered(replace(base[i], vertices=V, faces=F, uv=uv, image=crop, color=mean_rgb), base[i])

        if checkpoint:
            project.checkpoint()
        m.parts = base
        m.color = None
        m._bounds_cache = None
        return True

    if sample.kind == "material" and sample.image is not None:
        img = _to_rgb_uint8(sample.image)
        tile = (max(float(sample.tile[0]), 1e-3), max(float(sample.tile[1]), 1e-3))
        base = list(m.parts) if m.color is None else [dm.painted(p, colour=m.color, remember=True) for p in m.parts]
        for i in indices:
            base[i] = dm.painted(base[i], image=img, tile=tile, colour=sample.color, fit=bool(sample.fit),
                                 remember=True)
        if checkpoint:
            project.checkpoint()
        m.parts = base
        m.color = None
        m._bounds_cache = None
        return True

    if sample.color is not None:
        rgb = tuple(int(c) for c in sample.color[:3])
        base = list(m.parts) if m.color is None else [dm.painted(p, colour=m.color, remember=True) for p in m.parts]
        for i in indices:
            base[i] = dm.painted(base[i], colour=rgb, remember=True)
        if checkpoint:
            project.checkpoint()
        m.parts = base
        m.color = None
        m._bounds_cache = None
        return True

    return False


# --------------------------------------------------------------------------- batch / 1-click helpers
def apply_sample_to_selection(
    project,
    bids=(),
    mids=(),
    sample: MapTextureSample | None = None,
    surface: str = "roof",
    *,
    checkpoint: bool = True,
    max_px: int = DEFAULT_MAX_PX,
) -> dict:
    """Apply *sample* to all selected unlocked buildings and 3D models in ONE undo step.

    Skips ground map models when pasting a projected map so the map plate itself is not overwritten.
    Returns ``{"buildings": n_buildings, "models": n_models}``.
    """
    if project is None or sample is None:
        return {"buildings": 0, "models": 0}

    locked_b, locked_m = project.locked_items() if hasattr(project, "locked_items") else (set(), set())
    valid_bids = [int(i) for i in (bids or ()) if project.building(int(i)) is not None and int(i) not in locked_b]
    valid_mids = []
    for i in (mids or ()):
        mid = int(i)
        m = project.model(mid)
        if m is None or mid in locked_m or not m.parts:
            continue
        if sample.kind == "projected_map" and is_ground_map_model(m):
            continue
        valid_mids.append(mid)

    if not valid_bids and not valid_mids:
        return {"buildings": 0, "models": 0}

    did_checkpoint = False
    n_b = 0
    n_m = 0
    for bid in valid_bids:
        if not did_checkpoint and checkpoint:
            project.checkpoint()
            did_checkpoint = True
        if apply_sample_to_building(project, bid, sample, surface=surface, checkpoint=False, max_px=max_px):
            n_b += 1
    for mid in valid_mids:
        if not did_checkpoint and checkpoint:
            project.checkpoint()
            did_checkpoint = True
        if apply_sample_to_model(project, mid, sample, all_parts=True, checkpoint=False, max_px=max_px):
            n_m += 1
    return {"buildings": n_b, "models": n_m}


def _best_sample_for_bounds(samples: list[MapTextureSample], bounds_xy) -> MapTextureSample:
    """Choose the projected map sample with greatest XY overlap over *bounds_xy* (else samples[0])."""
    if len(samples) == 1 or bounds_xy is None:
        return samples[0]
    best = samples[0]
    best_area = best.overlap_area(bounds_xy)
    for s in samples[1:]:
        area = s.overlap_area(bounds_xy)
        if area > best_area:
            best, best_area = s, area
    return best


def retexture_selection_from_map(
    project,
    bids=(),
    mids=(),
    surface: str = "roof",
    *,
    checkpoint: bool = True,
    max_px: int = DEFAULT_MAX_PX,
) -> dict:
    """1-click shortcut: find ground map / GeoTIFF model(s) in *project* and project onto selection.

    When multiple GeoTIFF tiles are present, automatically selects the best overlapping tile
    for each building/model. Uses one single undo step.
    Returns ``{"buildings": n_b, "models": n_m, "source": label}``.
    """
    ground_models = find_ground_map_models(project)
    samples = [s for s in (sample_from_ground_model(m) for m in ground_models) if s is not None]
    if not samples:
        return {"buildings": 0, "models": 0, "source": ""}

    locked_b, locked_m = project.locked_items() if hasattr(project, "locked_items") else (set(), set())
    valid_bids = [int(i) for i in (bids or ()) if project.building(int(i)) is not None and int(i) not in locked_b]
    valid_mids = []
    for i in (mids or ()):
        mid = int(i)
        m = project.model(mid)
        if m is None or mid in locked_m or not m.parts or is_ground_map_model(m):
            continue
        valid_mids.append(mid)

    if not valid_bids and not valid_mids:
        return {"buildings": 0, "models": 0, "source": samples[0].label}

    did_checkpoint = False
    n_b = 0
    n_m = 0
    used_labels: list[str] = []
    for bid in valid_bids:
        b = project.building(bid)
        chosen = _best_sample_for_bounds(samples, _building_roof_bounds(b))
        if not did_checkpoint and checkpoint:
            project.checkpoint()
            did_checkpoint = True
        if apply_sample_to_building(project, bid, chosen, surface=surface, checkpoint=False, max_px=max_px):
            n_b += 1
            if chosen.label not in used_labels:
                used_labels.append(chosen.label)
    for mid in valid_mids:
        m = project.model(mid)
        chosen = _best_sample_for_bounds(samples, _model_xy_bounds(m))
        if not did_checkpoint and checkpoint:
            project.checkpoint()
            did_checkpoint = True
        if apply_sample_to_model(project, mid, chosen, all_parts=True, checkpoint=False, max_px=max_px):
            n_m += 1
            if chosen.label not in used_labels:
                used_labels.append(chosen.label)

    source_label = ", ".join(used_labels) if used_labels else samples[0].label
    return {"buildings": n_b, "models": n_m, "source": source_label}


# --------------------------------------------------------------------------- live GeoTIFF texture follow
def _covers(sample: MapTextureSample, bounds_xy, slack: float = 0.02) -> bool:
    """Does the photo *sample* lie under all of *bounds_xy* (to *slack* metres)?"""
    M = sample.world_to_uv if sample.world_to_uv is not None else _bounds_to_world_to_uv(sample.bounds)
    if M is None:
        return False
    M = np.asarray(M, float)
    x0, y0, x1, y1 = bounds_xy
    uv = np.array([(x, y, 1.0) for x in (x0, x1) for y in (y0, y1)]) @ M[:2].T
    eps = slack * np.linalg.norm(M[:2, :2], axis=1)
    return bool(((uv >= -eps) & (uv <= 1.0 + eps)).all())


def _photo_gone(tex, photos, chosen: MapTextureSample, bounds) -> bool:
    """Is the photo that the roof picture *tex* was cut from no longer among *photos* (deleted, hidden, or replaced by
    the map of another place)? Not when *chosen*, the one under the roof, is the same file under another number (cut and
    pasted, imported again), or when the picture doesn't say its photo."""
    if tex is None or tex.photo is not None and _among(tex.photo, photos):
        return False
    if chosen.overlap_area(bounds) <= 0.0:
        return True
    file = (tex.photo or "").partition("|")[2]
    return tex.photo is not None and not (file and _among(file, {chosen.photo.partition("|")[2]}))


def refresh_geotiff_textures(
    project,
    bids=None,
    *,
    force: bool = False,
    max_px: int = DEFAULT_MAX_PX,
) -> int:
    """Keep all tracked GeoTIFF-following building surfaces aligned 1:1 with the GeoTIFF/map underneath.

    A surface whose own photo is gone keeps the picture it has until a photo lies under all of it again; as long as its
    photo is there it shows what is under it, plain past the photo's edge.

    Fast & cached: idle calls with unchanged GeoTIFF models and unchanged building XY bounds cost ~0 ms.
    Never creates undo checkpoints and never clobbers wall textures or per-face overrides.
    Returns the number of ``(bid, surface)`` texture slots updated.
    """
    from .project import SurfaceTexture

    if project is None:
        return 0
    if not force and not getattr(project, "auto_geotiff_follow", True):
        return 0
    follow_map = getattr(project, "geotiff_follow_surfaces", None)
    if not follow_map:
        return 0

    if bids is None:
        target_bids = list(follow_map.keys())
    else:
        target_bids = [int(i) for i in bids if int(i) in follow_map]
    if not target_bids:
        return 0

    ground_models = find_ground_map_models(project)
    if not ground_models:
        return 0

    tex_cache = project.__dict__.setdefault("_geotiff_tex_cache", {})
    sample_cache = project.__dict__.setdefault("_geotiff_sample_cache", {})

    # Build/reuse cached MapTextureSamples keyed by (model.id, fingerprint)
    active_mids = {int(getattr(m, "id", 0) or 0) for m in ground_models}
    for k in [k for k in sample_cache if k[0] not in active_mids]:
        sample_cache.pop(k, None)

    entries: list[tuple[tuple, MapTextureSample]] = []
    for m in ground_models:
        mid = int(getattr(m, "id", 0) or 0)
        fp = _model_fingerprint(m)
        skey = (mid, fp)
        sample = sample_cache.get(skey)
        if sample is None:
            # Drop older fingerprints for the same model id
            for old_k in [k for k in sample_cache if k[0] == mid]:
                sample_cache.pop(old_k, None)
            sample = sample_from_ground_model(m)
            if sample is not None:
                sample._fingerprint = fp
                sample_cache[skey] = sample
        if sample is not None:
            entries.append((fp, sample))
    if not entries:
        return 0

    samples_only = [s for _fp, s in entries]
    fp_by_sample = {id(s): fp for fp, s in entries}
    photos = {s.photo for s in samples_only}

    updated = 0
    for bid in target_bids:
        surfs = follow_map.get(bid)
        if not surfs:
            continue
        b = project.building(bid)
        if b is None:
            follow_map.pop(bid, None)
            for ck in [k for k in tex_cache if k[0] == bid]:
                tex_cache.pop(ck, None)
            continue
        bounds = _building_roof_bounds(b)
        if bounds is None:
            continue
        chosen = _best_sample_for_bounds(samples_only, bounds)
        chosen_fp = fp_by_sample[id(chosen)]
        bounds_key = tuple(round(float(v), 6) for v in bounds)

        b_slot = project.building_textures.get(bid, {})
        dirty_surfs = []
        for surf in sorted(surfs):
            existing = b_slot.get(surf)
            cache_key = (bid, surf)
            if not force and existing is not None and tex_cache.get(cache_key) == (chosen_fp, bounds_key, id(existing)):
                continue
            dirty_surfs.append(surf)
        if dirty_surfs and not _covers(chosen, bounds):  # another photo, under a part of it or elsewhere, is not for it
            dirty_surfs = [s for s in dirty_surfs if not _photo_gone(b_slot.get(s), photos, chosen, bounds)]
        if not dirty_surfs:
            continue

        crop = project_crop_for_bounds(chosen, bounds, max_px=max_px, outside=plain_colour(project, sorted(surfs)[0]))
        if crop is None:
            continue
        x0, y0, x1, y1 = bounds
        w, h = x1 - x0, y1 - y0
        rolled = tiled_for_world_uv(crop, x0, y0, w, h)
        tex_name = (
            mapphoto.NAMES[chosen.source_key]
            if chosen.source_key in mapphoto.NAMES
            else (chosen.label or "Projected map")
        )
        tex = SurfaceTexture(rolled, float(w), float(h), tex_name, photo=chosen.photo)
        slot = project.building_textures.setdefault(bid, {})
        for surf in dirty_surfs:
            slot[surf] = tex
            tex_cache[(bid, surf)] = (chosen_fp, bounds_key, id(tex))
            updated += 1
    return updated
