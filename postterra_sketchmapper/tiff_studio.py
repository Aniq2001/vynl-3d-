"""Offline GeoTIFF Cut, Pixel Enhancement & Location-Lock engine.

100% offline, zero-AI, pure NumPy / SciPy / Pillow / pyproj image processing and
OGC GeoTIFF 1.1 georeference preservation tailored to PostTerra SketchMapper.

Follows ``photo_ground``'s exact world-file convention:
    wf = (A, D, B, E, C, F)
    X = A * col + B * row + C
    Y = D * col + E * row + F
with PixelIsArea outer corners at col = -0.5 .. W - 0.5, row = -0.5 .. H - 0.5.
No Qt dependency.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, TiffImagePlugin
from scipy.ndimage import gaussian_filter

from . import photo_ground

# OGC GeoTIFF 1.1 TIFF tag IDs
_TAG_PIXEL_SCALE = 33550      # ModelPixelScaleTag (DOUBLE[3])
_TAG_TIEPOINT = 33922         # ModelTiepointTag (DOUBLE[6*N])
_TAG_TRANSFORM = 34264        # ModelTransformationTag (DOUBLE[16])
_TAG_GEOKEYS = 34735          # GeoKeyDirectoryTag (SHORT[4*(N+1)])
_TAG_DOUBLE_PARAMS = 34736    # GeoDoubleParamsTag (DOUBLE[])
_TAG_ASCII_PARAMS = 34737     # GeoAsciiParamsTag (ASCII)

# TIFF IFD field types
_TIFF_ASCII = 2
_TIFF_SHORT = 3
_TIFF_DOUBLE = 12

# GeoKey IDs
_KEY_MODEL_TYPE = 1024        # GTModelTypeGeoKey (1=Projected, 2=Geographic)
_KEY_RASTER_TYPE = 1025       # GTRasterTypeGeoKey (1=PixelIsArea, 2=PixelIsPoint)
_KEY_GEOGRAPHIC = 2048        # GeographicTypeGeoKey
_KEY_PROJECTED = 3072         # ProjectedCSTypeGeoKey

_MODEL_PROJECTED = 1
_MODEL_GEOGRAPHIC = 2
_RASTER_PIXEL_IS_AREA = 1

_SINGLE_BAND_HIGH_MODES = frozenset({"F", "I", "I;16", "I;16B", "I;16L", "I;16N", "I;16S"})


@dataclass
class GeoRef:
    """Georeference state of a TIFF / GeoTIFF document."""

    wf: tuple[float, float, float, float, float, float] | None = None  # (A, D, B, E, C, F)
    epsg: int | None = None
    raw_geokeys: tuple[int, ...] | None = None
    raw_double_params: tuple[float, ...] | None = None
    raw_ascii_params: str | None = None
    prj_text: str | None = None
    source_path: str = ""
    orig_size: tuple[int, int] = (0, 0)  # (width, height)
    how: str = ""
    locked: bool = True

    @property
    def has_location(self) -> bool:
        return self.wf is not None

    def pixel_size_m(self) -> tuple[float, float] | None:
        """Ground sampling distance (col_step, row_step) in map units, or None."""
        if self.wf is None:
            return None
        a, d, b, e = float(self.wf[0]), float(self.wf[1]), float(self.wf[2]), float(self.wf[3])
        return (math.hypot(a, d), math.hypot(b, e))

    def footprint_size_m(self, width: int, height: int) -> tuple[float, float] | None:
        """Physical (width_m, height_m) footprint for an image of *width* x *height* pixels."""
        px = self.pixel_size_m()
        if px is None:
            return None
        return (px[0] * float(width), px[1] * float(height))


@dataclass
class EditRecipe:
    """Non-destructive edit recipe applied to a GeoTIFF / aerial photo."""

    crop_box: tuple[int, int, int, int] | None = None  # (x0, y0, x1, y1) in source pixel coords
    cut_polygons: list[tuple[str, list[tuple[float, float]]]] = field(default_factory=list)  # [("keep"|"erase", [(x,y),...])]
    feather_px: float = 0.0       # 0..24
    auto_enhance: bool = False    # smart 1-99% stretch + white balance
    brightness: float = 0.0       # -100..+100
    contrast: float = 0.0         # -100..+100
    saturation: float = 0.0       # -100..+100
    gamma: float = 1.0            # 0.40..2.50
    sharpness: float = 0.0        # 0..200 (unsharp mask)
    denoise: float = 0.0          # 0..100 (edge-preserving / bilateral-like smoothing)
    upscale: float = 1.0          # 1.0, 1.5, 2.0 (clamped 0.25..4.0)
    location_locked: bool = True  # lock georeference / world coordinates across all edits
    rotation_deg: float = 0.0     # -180..+180 degrees clockwise (oriented crop angle, or full-image CW rotation)
    scale_x: float = 1.0          # 0.25..4.0 horizontal scale factor
    scale_y: float = 1.0          # 0.25..4.0 vertical scale factor


_MAX_OUTPUT_SIDE = 16384


def normalize_rotation_deg(angle_deg: float) -> float:
    """Normalize *angle_deg* to ``(-180.0, 180.0]`` with exact ``0.0`` snapping."""
    val = float(angle_deg)
    if not math.isfinite(val):
        raise ValueError(f"rotation_deg must be finite, got {angle_deg!r}")
    wrapped = ((val + 180.0) % 360.0) - 180.0
    if abs(wrapped) < 1e-9:
        return 0.0
    if abs(wrapped + 180.0) < 1e-9:
        return 180.0
    return wrapped


def oriented_crop_corners(
    crop_box: tuple[float, float, float, float] | None,
    src_w: int,
    src_h: int,
    rotation_deg: float = 0.0,
) -> np.ndarray:
    """Return ``(4, 2)`` outer corners ``(UL, UR, LR, LL)`` in source edge-origin pixel coords.

    * When ``crop_box`` is set, the crop rectangle is tilted clockwise by ``rotation_deg``
      around its centre so extracting the oriented box straightens tilted features while
      keeping every output corner mapped back to its exact source location.
    * When ``crop_box`` is ``None``, the full image is rotated clockwise by ``rotation_deg``
      inside an expanded bounding box (no corners clipped), and the returned corners are the
      source edge-origin positions corresponding to the output image's outer corners.
    """
    theta = normalize_rotation_deg(rotation_deg)
    rad = math.radians(theta)
    c_val = math.cos(rad)
    s_val = math.sin(rad)

    if crop_box is not None:
        x0, y0, x1, y1 = (float(v) for v in crop_box)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        hw = 0.5 * abs(x1 - x0)
        hh = 0.5 * abs(y1 - y0)
        ux, uy = c_val, s_val
        vx, vy = -s_val, c_val
    else:
        w = float(max(0, int(src_w)))
        h = float(max(0, int(src_h)))
        cx = 0.5 * w
        cy = 0.5 * h
        cw = w * abs(c_val) + h * abs(s_val)
        ch = w * abs(s_val) + h * abs(c_val)
        hw = 0.5 * cw
        hh = 0.5 * ch
        ux, uy = c_val, -s_val
        vx, vy = s_val, c_val

    return np.array(
        [
            [cx - hw * ux - hh * vx, cy - hw * uy - hh * vy],  # UL
            [cx + hw * ux - hh * vx, cy + hw * uy - hh * vy],  # UR
            [cx + hw * ux + hh * vx, cy + hw * uy + hh * vy],  # LR
            [cx - hw * ux + hh * vx, cy - hw * uy + hh * vy],  # LL
        ],
        dtype=np.float64,
    )


@dataclass(frozen=True)
class _OutputGeometry:
    out_w: int
    out_h: int
    cw: float
    ch: float
    kx: float
    ky: float
    affine_edge: tuple[float, float, float, float, float, float]
    corners_src_edge: np.ndarray


def _compute_output_geometry(
    src_w: int,
    src_h: int,
    crop_box: tuple[float, float, float, float] | None,
    *,
    rotation_deg: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    upscale: float = 1.0,
    new_size: tuple[int, int] | None = None,
    max_out_side: int | None = _MAX_OUTPUT_SIDE,
) -> _OutputGeometry:
    """Compute output pixel dimensions and exact edge-origin affine ``out -> src``.

    * Oriented crop (``crop_box is not None``): extracts the rotated crop rectangle
      and resizes it by ``(scale_x * upscale, scale_y * upscale)``.
    * Full-image transform (``crop_box is None``): composes ``R(theta) @ S(scale_x, scale_y)``
      around the image centre inside a tight non-clipping bounding box so exported rasters,
      GeoTIFFs, and 3D quads match the interactive canvas with zero shear.
    """
    sx = float(scale_x)
    sy = float(scale_y)
    up = float(upscale)
    if not math.isfinite(sx) or sx <= 0.0:
        raise ValueError(f"scale_x must be positive and finite, got {scale_x!r}")
    if not math.isfinite(sy) or sy <= 0.0:
        raise ValueError(f"scale_y must be positive and finite, got {scale_y!r}")
    if not math.isfinite(up) or up <= 0.0:
        raise ValueError(f"upscale must be positive and finite, got {upscale!r}")

    theta = normalize_rotation_deg(rotation_deg)
    rad = math.radians(theta)
    c_val = math.cos(rad)
    s_val = math.sin(rad)

    if crop_box is not None:
        x0, y0, x1, y1 = (float(v) for v in crop_box)
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        cw = max(1e-9, abs(x1 - x0))
        ch = max(1e-9, abs(y1 - y0))
        ux, uy = c_val, s_val
        vx, vy = -s_val, c_val

        eff_sx = sx * up
        eff_sy = sy * up
        if new_size is not None:
            out_w = max(1, int(new_size[0]))
            out_h = max(1, int(new_size[1]))
        else:
            out_w = max(1, int(round(cw * eff_sx)))
            out_h = max(1, int(round(ch * eff_sy)))
            if max_out_side is not None and max(out_w, out_h) > max_out_side:
                cap = float(max_out_side) / float(max(out_w, out_h))
                out_w = max(1, int(round(out_w * cap)))
                out_h = max(1, int(round(out_h * cap)))

        kx = float(out_w) / cw
        ky = float(out_h) / ch
        pa = ux / kx
        pb = vx / ky
        pc = cx - 0.5 * cw * ux - 0.5 * ch * vx
        pd = uy / kx
        pe = vy / ky
        pf = cy - 0.5 * cw * uy - 0.5 * ch * vy
    else:
        w = float(max(0, int(src_w)))
        h = float(max(0, int(src_h)))
        cx = 0.5 * w
        cy = 0.5 * h
        ws = w * sx
        hs = h * sy
        cw = max(1e-9, ws * abs(c_val) + hs * abs(s_val))
        ch = max(1e-9, ws * abs(s_val) + hs * abs(c_val))

        if new_size is not None:
            out_w = max(1, int(new_size[0]))
            out_h = max(1, int(new_size[1]))
        else:
            out_w = max(1, int(round(cw * up)))
            out_h = max(1, int(round(ch * up)))
            if max_out_side is not None and max(out_w, out_h) > max_out_side:
                cap = float(max_out_side) / float(max(out_w, out_h))
                out_w = max(1, int(round(out_w * cap)))
                out_h = max(1, int(round(out_h * cap)))

        ax = float(out_w) / cw
        ay = float(out_h) / ch
        kx = sx * ax
        ky = sy * ay
        # Exact inverse of R(theta) @ S(sx, sy) with output pixel density (ax, ay)
        pa = c_val / (sx * ax)
        pb = s_val / (sx * ay)
        pd = -s_val / (sy * ax)
        pe = c_val / (sy * ay)
        pc = cx - 0.5 * float(out_w) * pa - 0.5 * float(out_h) * pb
        pf = cy - 0.5 * float(out_w) * pd - 0.5 * float(out_h) * pe

    corners = np.array(
        [
            [pc, pf],
            [pc + pa * float(out_w), pf + pd * float(out_w)],
            [pc + pa * float(out_w) + pb * float(out_h), pf + pd * float(out_w) + pe * float(out_h)],
            [pc + pb * float(out_h), pf + pe * float(out_h)],
        ],
        dtype=np.float64,
    )
    return _OutputGeometry(
        out_w=out_w,
        out_h=out_h,
        cw=cw,
        ch=ch,
        kx=kx,
        ky=ky,
        affine_edge=(pa, pb, pc, pd, pe, pf),
        corners_src_edge=corners,
    )


def _copy_georef(geo: GeoRef, *, wf=None, orig_size: tuple[int, int] | None = None, locked: bool | None = None) -> GeoRef:
    return GeoRef(
        wf=wf,
        epsg=geo.epsg,
        raw_geokeys=tuple(geo.raw_geokeys) if geo.raw_geokeys is not None else None,
        raw_double_params=tuple(geo.raw_double_params) if geo.raw_double_params is not None else None,
        raw_ascii_params=geo.raw_ascii_params,
        prj_text=geo.prj_text,
        source_path=geo.source_path,
        orig_size=orig_size if orig_size is not None else geo.orig_size,
        how=geo.how,
        locked=geo.locked if locked is None else bool(locked),
    )


def transform_georef(
    geo: GeoRef,
    crop_box: tuple[int, int, int, int] | None,
    upscale: float = 1.0,
    new_size: tuple[int, int] | None = None,
    *,
    rotation_deg: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
) -> GeoRef:
    """Compute the exact outer-corner-preserving georeference after crop + rotate + scale.

    Composes the output-pixel-to-source-pixel affine transform with ``geo.wf`` so all
    four real-world outer corners remain locked to machine precision even under
    arbitrary oriented crops, full-image rotations, and non-uniform scaling.
    """
    k = float(upscale)
    if not math.isfinite(k) or k <= 0.0:
        raise ValueError(f"upscale must be positive and finite, got {upscale!r}")
    sx = float(scale_x)
    if not math.isfinite(sx) or sx <= 0.0:
        raise ValueError(f"scale_x must be positive and finite, got {scale_x!r}")
    sy = float(scale_y)
    if not math.isfinite(sy) or sy <= 0.0:
        raise ValueError(f"scale_y must be positive and finite, got {scale_y!r}")
    theta = normalize_rotation_deg(rotation_deg)

    src_w_int = int(geo.orig_size[0]) if geo.orig_size[0] > 0 else 0
    src_h_int = int(geo.orig_size[1]) if geo.orig_size[1] > 0 else 0
    has_region = crop_box is not None or (src_w_int > 0 and src_h_int > 0)

    if not has_region:
        out_size = (int(new_size[0]), int(new_size[1])) if new_size is not None else geo.orig_size
        if geo.wf is None:
            return _copy_georef(geo, wf=None, orig_size=out_size)
        kx = k * sx
        ky = k * sy
        a, d, b, e, c, f = (float(v) for v in geo.wf)
        dx = -0.5 + 0.5 / kx
        dy = -0.5 + 0.5 / ky
        return _copy_georef(
            geo,
            wf=(a / kx, d / kx, b / ky, e / ky, a * dx + b * dy + c, d * dx + e * dy + f),
            orig_size=out_size,
        )

    # Preserve exact caller-specified scale when new_size matches rounded output,
    # or derive exact per-axis kx/ky from new_size so outer corners stay locked.
    geom = _compute_output_geometry(
        src_w_int,
        src_h_int,
        crop_box,
        rotation_deg=theta,
        scale_x=sx,
        scale_y=sy,
        upscale=k,
        new_size=new_size,
        max_out_side=None,
    )
    out_size = (geom.out_w, geom.out_h)

    if geo.wf is None:
        return _copy_georef(geo, wf=None, orig_size=out_size)

    # If new_size was explicitly passed with a mismatched size (not matching rounding
    # of cw * eff_sx), keep requested scale when rotation == 0 to match legacy behavior;
    # otherwise use geom's exact outer-corner-locking affine.
    use_geom = True
    if new_size is not None and abs(theta) < 1e-9:
        exp_w = geom.cw * (k * sx) if crop_box is not None else geom.cw * k
        exp_h = geom.ch * (k * sy) if crop_box is not None else geom.ch * k
        if abs(out_size[0] - exp_w) > 1.5 or abs(out_size[1] - exp_h) > 1.5:
            use_geom = False

    a, d, b, e, c, f = (float(v) for v in geo.wf)
    if use_geom:
        pa, pb, pc, pd, pe, pf = geom.affine_edge
        m02 = pc + 0.5 * (pa + pb) - 0.5
        m12 = pf + 0.5 * (pd + pe) - 0.5
        a2 = a * pa + b * pd
        d2 = d * pa + e * pd
        b2 = a * pb + b * pe
        e2 = d * pb + e * pe
        c2 = a * m02 + b * m12 + c
        f2 = d * m02 + e * m12 + f
    else:
        x0 = float(crop_box[0]) if crop_box is not None else 0.0
        y0 = float(crop_box[1]) if crop_box is not None else 0.0
        kx = k * sx
        ky = k * sy
        a2 = a / kx
        d2 = d / kx
        b2 = b / ky
        e2 = e / ky
        dx = x0 - 0.5 + 0.5 / kx
        dy = y0 - 0.5 + 0.5 / ky
        c2 = a * dx + b * dy + c
        f2 = d * dx + e * dy + f

    return _copy_georef(geo, wf=(a2, d2, b2, e2, c2, f2), orig_size=out_size)


def crop_model_world_corners(
    model,
    crop_box: tuple[int, int, int, int] | None,
    orig_w: int,
    orig_h: int,
    *,
    rotation_deg: float = 0.0,
    scale_x: float = 1.0,
    scale_y: float = 1.0,
    location_locked: bool = True,
) -> np.ndarray:
    """Return world-space XY corners ``(UL, UR, LR, LL)`` for a ground-photo ModelObject.

    Extracts the photo quad vertices from ``model`` (mapped through ``model.matrix``)
    and bilinearly interpolates the (optionally rotated) ``crop_box`` across
    ``[UL, UR, LR, LL]`` so a cropped/rotated scene photo stays locked in 3D space.
    When ``location_locked`` is ``False``, applies physical ``scale_x`` / ``scale_y``
    (and full-image rotated aspect expansion when uncropped) around the quad centre.
    """
    parts = getattr(model, "parts", None) or []
    part = None
    for p in parts:
        verts = getattr(p, "vertices", None)
        if getattr(p, "image", None) is not None and verts is not None and len(verts) >= 4:
            part = p
            break
    if part is None:
        for p in parts:
            verts = getattr(p, "vertices", None)
            if verts is not None and len(verts) >= 4:
                part = p
                break
    if part is None:
        raise ValueError("Model has no 4-vertex ground-photo MeshPart")

    m = np.asarray(model.matrix, dtype=np.float64).reshape(4, 4)
    local_v = np.asarray(part.vertices[:4], dtype=np.float64)
    if local_v.shape[1] == 2:
        local_v = np.column_stack([local_v, np.zeros(4, dtype=np.float64)])
    world_v = local_v @ m[:3, :3].T + m[:3, 3]
    corners = np.ascontiguousarray(world_v[:, :2], dtype=np.float64)

    raw_sx = float(scale_x)
    raw_sy = float(scale_y)
    if not math.isfinite(raw_sx) or raw_sx <= 0.0:
        raise ValueError(f"scale_x must be positive and finite, got {scale_x!r}")
    if not math.isfinite(raw_sy) or raw_sy <= 0.0:
        raise ValueError(f"scale_y must be positive and finite, got {scale_y!r}")

    theta = normalize_rotation_deg(rotation_deg)
    sx = float(np.clip(raw_sx, 0.25, 4.0))
    sy = float(np.clip(raw_sy, 0.25, 4.0))

    if orig_w <= 0 or orig_h <= 0:
        return corners

    clamped_crop = _clamp_crop_box(crop_box, orig_w, orig_h, rotation_deg=theta)
    ul, ur, lr, ll = corners[0], corners[1], corners[2], corners[3]

    def _bilerp(u: float, v: float) -> np.ndarray:
        return (
            (1.0 - u) * (1.0 - v) * ul
            + u * (1.0 - v) * ur
            + u * v * lr
            + (1.0 - u) * v * ll
        )

    if location_locked:
        if clamped_crop is None and abs(theta) < 1e-9:
            return corners
        if clamped_crop is None:
            geom = _compute_output_geometry(
                orig_w,
                orig_h,
                None,
                rotation_deg=theta,
                scale_x=sx,
                scale_y=sy,
                upscale=1.0,
                max_out_side=None,
            )
            src_corners = geom.corners_src_edge
        else:
            src_corners = oriented_crop_corners(clamped_crop, orig_w, orig_h, rotation_deg=theta)
        inv_w = 1.0 / float(orig_w)
        inv_h = 1.0 / float(orig_h)
        return np.array(
            [_bilerp(float(pt[0]) * inv_w, float(pt[1]) * inv_h) for pt in src_corners],
            dtype=np.float64,
        )

    # Unlocked physical transform in 3D space:
    if clamped_crop is None:
        # The raster itself applies R(theta) @ S(sx, sy) inside a tight (base_w x base_h)
        # frame; size the 3D quad proportionally so pixels stay isotropic with zero shear.
        rad = math.radians(theta)
        base_w = float(orig_w) * sx * abs(math.cos(rad)) + float(orig_h) * sy * abs(math.sin(rad))
        base_h = float(orig_w) * sx * abs(math.sin(rad)) + float(orig_h) * sy * abs(math.cos(rad))
        mid = corners.mean(axis=0)
        eu = 0.5 * ((ur - ul) + (lr - ll))
        ev = 0.5 * ((ll - ul) + (lr - ur))
        hu = 0.5 * eu * (base_w / float(orig_w))
        hv = 0.5 * ev * (base_h / float(orig_h))
        return np.array(
            [mid - hu - hv, mid + hu - hv, mid + hu + hv, mid - hu + hv],
            dtype=np.float64,
        )

    # Oriented crop + physical scale (sx, sy) around the crop's 3D centre
    src_corners = oriented_crop_corners(clamped_crop, orig_w, orig_h, rotation_deg=theta)
    inv_w = 1.0 / float(orig_w)
    inv_h = 1.0 / float(orig_h)
    base = np.array(
        [_bilerp(float(pt[0]) * inv_w, float(pt[1]) * inv_h) for pt in src_corners],
        dtype=np.float64,
    )
    if abs(sx - 1.0) < 1e-6 and abs(sy - 1.0) < 1e-6:
        return base
    mid = base.mean(axis=0)
    eu = 0.5 * ((base[1] - base[0]) + (base[2] - base[3]))
    ev = 0.5 * ((base[3] - base[0]) + (base[2] - base[1]))
    hu = 0.5 * eu * sx
    hv = 0.5 * ev * sy
    return np.array(
        [mid - hu - hv, mid + hu - hv, mid + hu + hv, mid - hu + hv],
        dtype=np.float64,
    )


def _read_prj_text(path: Path) -> str | None:
    for ext in (".prj", ".wkt"):
        side = path.with_suffix(ext)
        if side.is_file():
            try:
                text = side.read_text(encoding="utf-8", errors="replace").strip()
                if text:
                    return text
            except OSError:
                continue
    return None


def _coerce_int_tuple(value) -> tuple[int, ...] | None:
    if value is None:
        return None
    if isinstance(value, (int, np.integer)):
        return (int(value),)
    try:
        return tuple(int(v) for v in value)
    except (TypeError, ValueError):
        return None


def _coerce_float_tuple(value) -> tuple[float, ...] | None:
    if value is None:
        return None
    if isinstance(value, (int, float, np.number)):
        return (float(value),)
    try:
        return tuple(float(v) for v in value)
    except (TypeError, ValueError):
        return None


def _coerce_ascii_str(value) -> str | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        text = value.decode("utf-8", errors="replace")
    elif isinstance(value, str):
        text = value
    elif isinstance(value, (tuple, list)):
        text = "".join(
            v.decode("utf-8", errors="replace") if isinstance(v, bytes) else str(v)
            for v in value
        )
    else:
        text = str(value)
    text = text.rstrip("\x00")
    return text if text else None


def load_tiff_document(path, max_side: int | None = None) -> tuple[np.ndarray, GeoRef]:
    """Load a TIFF / GeoTIFF (or aerial image) as contiguous ``(H, W, 4)`` uint8 RGBA + ``GeoRef``.

    Reads georeferencing via ``photo_ground.photo_place``, preserves raw GeoTIFF tags
    (34735 / 34736 / 34737) and companion ``.prj`` WKT, and keeps exact real-world
    coordinates even when downsampled via ``max_side``.
    """
    p = Path(path)
    Image.MAX_IMAGE_PIXELS = None

    place = photo_ground.photo_place(p)
    prj_text = _read_prj_text(p)

    raw_geokeys: tuple[int, ...] | None = None
    raw_double_params: tuple[float, ...] | None = None
    raw_ascii_params: str | None = None

    with Image.open(p) as im:
        orig_w, orig_h = int(im.width), int(im.height)
        tags = getattr(im, "tag_v2", None)
        if tags is not None:
            raw_geokeys = _coerce_int_tuple(tags.get(_TAG_GEOKEYS))
            raw_double_params = _coerce_float_tuple(tags.get(_TAG_DOUBLE_PARAMS))
            raw_ascii_params = _coerce_ascii_str(tags.get(_TAG_ASCII_PARAMS))

        target_w, target_h = orig_w, orig_h
        if max_side is not None and max_side > 0 and max(orig_w, orig_h) > max_side:
            k = float(max_side) / float(max(orig_w, orig_h))
            target_w = max(1, int(round(orig_w * k)))
            target_h = max(1, int(round(orig_h * k)))
            factor = max(orig_w, orig_h) // int(max_side)
            if factor >= 2 and im.mode not in ("P", "1"):
                im = im.reduce(factor)

        if im.mode in _SINGLE_BAND_HIGH_MODES:
            im = photo_ground._as_grey(im)
        im = im.convert("RGBA")

        if (im.width, im.height) != (target_w, target_h):
            im = im.resize((target_w, target_h), Image.LANCZOS)

        rgba = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))

    wf_tuple = tuple(float(v) for v in place.wf) if place.wf is not None else None
    geo = GeoRef(
        wf=wf_tuple,
        epsg=place.epsg,
        raw_geokeys=raw_geokeys,
        raw_double_params=raw_double_params,
        raw_ascii_params=raw_ascii_params,
        prj_text=prj_text,
        source_path=str(p),
        orig_size=(orig_w, orig_h),
        how=place.how,
        locked=True,
    )

    new_h, new_w = rgba.shape[:2]
    if (new_w, new_h) != (orig_w, orig_h) and orig_w > 0:
        scale_k = float(new_w) / float(orig_w)
        geo = transform_georef(geo, None, upscale=scale_k, new_size=(new_w, new_h))

    return rgba, geo


def _normalize_rgba(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        rgb = np.repeat(arr[..., None], 3, axis=2)
        alpha = np.full(arr.shape + (1,), 255, dtype=np.uint8)
        arr = np.concatenate([_to_uint8(rgb), alpha], axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
        arr = np.concatenate([_to_uint8(arr), alpha], axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = _to_uint8(arr).copy()
    else:
        raise ValueError(f"Expected (H, W), (H, W, 3), or (H, W, 4) image array, got shape {arr.shape}")
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _to_uint8(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint8:
        return arr
    if np.issubdtype(arr.dtype, np.floating):
        a = arr.astype(np.float32, copy=False)
        mx = float(np.nanmax(a)) if a.size else 0.0
        scale = 255.0 if mx <= 1.0 + 1e-6 else 1.0
        return np.clip(np.rint(np.nan_to_num(a, nan=0.0) * scale), 0.0, 255.0).astype(np.uint8)
    return np.clip(arr, 0, 255).astype(np.uint8)


def _clamp_crop_box(
    crop_box: tuple[int, int, int, int] | None,
    width: int,
    height: int,
    *,
    rotation_deg: float = 0.0,
) -> tuple[int, int, int, int] | None:
    if crop_box is None:
        return None
    x0, y0, x1, y1 = (int(round(float(v))) for v in crop_box)
    if x0 > x1:
        x0, x1 = x1, x0
    if y0 > y1:
        y0, y1 = y1, y0
    if abs(normalize_rotation_deg(rotation_deg)) <= 1e-6:
        x0 = max(0, min(width - 1, x0))
        y0 = max(0, min(height - 1, y0))
        x1 = max(x0 + 1, min(width, x1))
        y1 = max(y0 + 1, min(height, y1))
        return (x0, y0, x1, y1)
    # Oriented crop: keep centre inside source bounds and allow rotated extents
    # without squashing wide/tall boxes when rotated 90 degrees.
    max_dim = max(width, height) * 2
    cw = max(1, min(max_dim, x1 - x0))
    ch = max(1, min(max_dim, y1 - y0))
    cx = max(0.0, min(float(width), 0.5 * (x0 + x1)))
    cy = max(0.0, min(float(height), 0.5 * (y0 + y1)))
    nx0 = int(round(cx - 0.5 * cw))
    ny0 = int(round(cy - 0.5 * ch))
    return (nx0, ny0, nx0 + cw, ny0 + ch)


def _apply_polygon_mask_roi(
    alpha: np.ndarray,
    cut_polygons: list[tuple[str, list[tuple[float, float]]]],
    feather_px: float,
    crop_box: tuple[int, int, int, int] | None,
    *,
    rotation_deg: float = 0.0,
) -> np.ndarray:
    """Rasterize keep/erase polygons in source space (cropped to padded ROI for speed)."""
    keep_polys: list[list[tuple[float, float]]] = []
    erase_polys: list[list[tuple[float, float]]] = []
    for mode, pts in cut_polygons:
        if not pts or len(pts) < 3:
            continue
        m = str(mode).strip().lower()
        clean = [(float(p[0]), float(p[1])) for p in pts]
        if m == "keep":
            keep_polys.append(clean)
        elif m == "erase":
            erase_polys.append(clean)

    if not keep_polys and not erase_polys:
        return alpha

    src_h, src_w = alpha.shape
    feather = float(np.clip(feather_px, 0.0, 24.0))
    sigma = feather * 0.5

    if crop_box is not None:
        if abs(normalize_rotation_deg(rotation_deg)) > 1e-6:
            corners = oriented_crop_corners(crop_box, src_w, src_h, rotation_deg=rotation_deg)
            x0 = int(math.floor(float(corners[:, 0].min())))
            y0 = int(math.floor(float(corners[:, 1].min())))
            x1 = int(math.ceil(float(corners[:, 0].max())))
            y1 = int(math.ceil(float(corners[:, 1].max())))
        else:
            x0, y0, x1, y1 = crop_box
        pad = (int(math.ceil(sigma * 3.0)) + 2 if feather > 0.0 else 0) + (2 if abs(rotation_deg) > 1e-6 else 0)
        rx0 = max(0, x0 - pad)
        ry0 = max(0, y0 - pad)
        rx1 = min(src_w, x1 + pad)
        ry1 = min(src_h, y1 + pad)
        if rx1 <= rx0 or ry1 <= ry0:
            return alpha
    else:
        rx0, ry0, rx1, ry1 = 0, 0, src_w, src_h

    rw = rx1 - rx0
    rh = ry1 - ry0

    mask_im = Image.new("L", (rw, rh), 0 if keep_polys else 255)
    draw = ImageDraw.Draw(mask_im)
    for poly in keep_polys:
        shifted = [(px - rx0, py - ry0) for px, py in poly]
        draw.polygon(shifted, fill=255)
    for poly in erase_polys:
        shifted = [(px - rx0, py - ry0) for px, py in poly]
        draw.polygon(shifted, fill=0)

    mask_f = np.asarray(mask_im, dtype=np.float32) * (1.0 / 255.0)
    if feather > 0.0:
        mask_f = gaussian_filter(mask_f, sigma=sigma)
        np.clip(mask_f, 0.0, 1.0, out=mask_f)

    out_alpha = alpha.copy()
    sub = out_alpha[ry0:ry1, rx0:rx1].astype(np.float32)
    out_alpha[ry0:ry1, rx0:rx1] = np.clip(np.rint(sub * mask_f), 0.0, 255.0).astype(np.uint8)
    return out_alpha


def _edge_preserving_denoise(rgb: np.ndarray, strength_0_100: float) -> np.ndarray:
    """Fast edge-preserving (bilateral-like) denoise in float32 [0, 1]."""
    s = float(np.clip(strength_0_100, 0.0, 100.0)) / 100.0
    if s <= 0.0:
        return rgb

    sigma_s = 0.7 + 1.8 * s
    blurred = gaussian_filter(rgb, sigma=(sigma_s, sigma_s, 0.0))

    luma = (
        np.float32(0.2126) * rgb[..., 0]
        + np.float32(0.7152) * rgb[..., 1]
        + np.float32(0.0722) * rgb[..., 2]
    )
    grad_sq = np.zeros_like(luma)
    if luma.shape[1] >= 3:
        gx = luma[:, 2:] - luma[:, :-2]
        grad_sq[:, 1:-1] += np.float32(0.25) * (gx * gx)
    if luma.shape[0] >= 3:
        gy = luma[2:, :] - luma[:-2, :]
        grad_sq[1:-1, :] += np.float32(0.25) * (gy * gy)

    sigma_r = np.float32(0.04 + 0.14 * s)
    inv_sr2 = np.float32(1.0) / (sigma_r * sigma_r)
    diff = rgb - blurred
    diff_sq = np.float32(1.0 / 3.0) * (
        diff[..., 0] * diff[..., 0]
        + diff[..., 1] * diff[..., 1]
        + diff[..., 2] * diff[..., 2]
    )
    edge_weight = np.exp(-grad_sq * inv_sr2 - np.float32(0.5) * diff_sq * inv_sr2)
    blend = (np.float32(0.35 + 0.65 * s) * edge_weight)[..., None]
    # rgb = rgb - blend * (rgb - blurred) in-place on diff
    diff *= blend
    rgb -= diff
    np.clip(rgb, np.float32(0.0), np.float32(1.0), out=rgb)
    return rgb


def _auto_enhance(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """1-99% contrast stretch + gentle white-balance mix on opaque pixels."""
    h, w = alpha.shape
    stride = max(1, int(math.sqrt((h * w) / 65536.0)))
    sub_a = alpha[::stride, ::stride]
    opaque_sub = sub_a > 128
    if np.any(opaque_sub):
        samples = rgb[::stride, ::stride][opaque_sub]
    else:
        opaque_full = alpha > 128
        if not np.any(opaque_full):
            return rgb
        samples = rgb[opaque_full]
        if samples.shape[0] > 65536:
            samples = samples[:: max(1, samples.shape[0] // 65536)]

    lo_c = np.percentile(samples, 1.0, axis=0).astype(np.float32)
    hi_c = np.percentile(samples, 99.0, axis=0).astype(np.float32)
    span_c = np.maximum(hi_c - lo_c, np.float32(1e-4))

    luma_s = (
        np.float32(0.2126) * samples[:, 0]
        + np.float32(0.7152) * samples[:, 1]
        + np.float32(0.0722) * samples[:, 2]
    )
    lo_l, hi_l = np.percentile(luma_s, [1.0, 99.0])
    lo_l = np.float32(lo_l)
    span_l = np.float32(max(float(hi_l) - float(lo_l), 1e-4))

    mean_c = np.mean(samples, axis=0).astype(np.float32)
    mean_gray = np.float32(np.mean(mean_c))
    wb_gain = np.clip(mean_gray / np.maximum(mean_c, np.float32(1e-3)), np.float32(0.85), np.float32(1.18))

    # Fuse 0.70 * (rgb - lo_l)/span_l + 0.30 * ((rgb - lo_c)/span_c) * wb_gain
    # into a single per-channel affine transform: rgb * slope + offset
    slope_l = np.float32(0.70) / span_l
    slope_wb = np.float32(0.30) * wb_gain / span_c
    slope = slope_l + slope_wb
    offset = -(slope_l * lo_l + slope_wb * lo_c)

    rgb *= slope
    rgb += offset
    np.clip(rgb, np.float32(0.0), np.float32(1.0), out=rgb)
    return rgb


def _apply_tone_curve(rgb: np.ndarray, gamma: float, brightness: float, contrast: float) -> np.ndarray:
    """Apply gamma, brightness, and contrast in a single fused pass."""
    has_gamma = abs(gamma - 1.0) > 1e-4
    has_bright = abs(brightness) > 1e-4
    has_contrast = abs(contrast) > 1e-4
    if not (has_gamma or has_bright or has_contrast):
        return rgb

    b_shift = brightness / 200.0 if has_bright else 0.0
    if has_contrast:
        c = contrast / 100.0
        c_factor = (1.0 + c) if c < 0.0 else (1.0 + 1.8 * c)
    else:
        c_factor = 1.0

    if not has_gamma:
        # Pure linear affine in-place: (rgb + b_shift - 0.5) * c_factor + 0.5
        if has_bright and not has_contrast:
            rgb += np.float32(b_shift)
        else:
            rgb *= np.float32(c_factor)
            rgb += np.float32((b_shift - 0.5) * c_factor + 0.5)
        np.clip(rgb, np.float32(0.0), np.float32(1.0), out=rgb)
        return rgb

    # Fused 4096-entry float32 LUT for gamma -> brightness -> contrast (12-bit precision, ~10x faster than np.power)
    x = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
    y = np.power(x, np.float32(1.0 / gamma))
    if has_bright:
        y = np.clip(y + np.float32(b_shift), np.float32(0.0), np.float32(1.0))
    if has_contrast:
        y = np.clip((y - np.float32(0.5)) * np.float32(c_factor) + np.float32(0.5), np.float32(0.0), np.float32(1.0))
    idx = np.clip((rgb * np.float32(4095.0)).astype(np.int32), 0, 4095)
    return y[idx]


def apply_recipe(
    rgba: np.ndarray,
    recipe: EditRecipe,
    geo: GeoRef | None = None,
) -> tuple[np.ndarray, GeoRef | None]:
    """Apply an ``EditRecipe`` to an RGBA image and return ``(out_rgba, out_geo)``.

    Deterministic, pure NumPy / SciPy / Pillow pipeline preserving alpha cleanly and
    maintaining exact real-world coordinates whenever ``recipe.location_locked`` is True.
    """
    arr = _normalize_rgba(rgba)
    src_h, src_w = arr.shape[:2]

    rot = normalize_rotation_deg(recipe.rotation_deg)
    raw_sx = float(recipe.scale_x)
    raw_sy = float(recipe.scale_y)
    raw_up = float(recipe.upscale)
    if not math.isfinite(raw_sx) or raw_sx <= 0.0:
        raise ValueError(f"recipe.scale_x must be positive and finite, got {recipe.scale_x!r}")
    if not math.isfinite(raw_sy) or raw_sy <= 0.0:
        raise ValueError(f"recipe.scale_y must be positive and finite, got {recipe.scale_y!r}")
    if not math.isfinite(raw_up) or raw_up <= 0.0:
        raise ValueError(f"recipe.upscale must be positive and finite, got {recipe.upscale!r}")
    sx = float(np.clip(raw_sx, 0.25, 4.0))
    sy = float(np.clip(raw_sy, 0.25, 4.0))
    up = float(np.clip(raw_up, 0.25, 4.0))

    actual_crop = _clamp_crop_box(recipe.crop_box, src_w, src_h, rotation_deg=rot)

    # 1. Polygon keep/erase mask + optional feather in source pixel space
    if recipe.cut_polygons:
        arr[..., 3] = _apply_polygon_mask_roi(
            arr[..., 3],
            recipe.cut_polygons,
            recipe.feather_px,
            actual_crop,
            rotation_deg=rot,
        )

    # 2 & 3. Crop + Rotate + Scale / Upscale
    geom = _compute_output_geometry(
        src_w,
        src_h,
        actual_crop,
        rotation_deg=rot,
        scale_x=sx,
        scale_y=sy,
        upscale=up,
        max_out_side=_MAX_OUTPUT_SIDE,
    )
    out_w, out_h = geom.out_w, geom.out_h
    actual_k = math.sqrt(geom.kx * geom.ky)
    upscaled_gt_1 = actual_k > 1.0 + 1e-4

    is_axis_aligned = (
        abs(rot) <= 1e-5
        and (
            actual_crop is None
            or (0 <= actual_crop[0] and actual_crop[2] <= src_w and 0 <= actual_crop[1] and actual_crop[3] <= src_h)
        )
    )
    if is_axis_aligned:
        if actual_crop is not None:
            x0, y0, x1, y1 = actual_crop
            arr = np.ascontiguousarray(arr[y0:y1, x0:x1])
        crop_h, crop_w = arr.shape[:2]
        if (out_w, out_h) != (crop_w, crop_h):
            im_resized = Image.fromarray(arr, mode="RGBA").resize((out_w, out_h), Image.LANCZOS)
            arr = np.ascontiguousarray(np.asarray(im_resized, dtype=np.uint8))
    else:
        im_src = Image.fromarray(arr, mode="RGBA")
        im_xform = im_src.transform(
            (out_w, out_h),
            Image.AFFINE,
            geom.affine_edge,
            resample=Image.BICUBIC,
        )
        arr = np.ascontiguousarray(np.asarray(im_xform, dtype=np.uint8))

    # 4. Pixel enhancements (RGB float32, alpha preserved)
    denoise = float(np.clip(recipe.denoise, 0.0, 100.0))
    gamma = float(np.clip(recipe.gamma, 0.40, 2.50))
    brightness = float(np.clip(recipe.brightness, -100.0, 100.0))
    contrast = float(np.clip(recipe.contrast, -100.0, 100.0))
    saturation = float(np.clip(recipe.saturation, -100.0, 100.0))
    sharpness = float(np.clip(recipe.sharpness, 0.0, 200.0))

    needs_float = (
        upscaled_gt_1
        or denoise > 0.0
        or bool(recipe.auto_enhance)
        or abs(gamma - 1.0) > 1e-4
        or abs(brightness) > 1e-4
        or abs(contrast) > 1e-4
        or abs(saturation) > 1e-4
        or sharpness > 0.0
    )

    if needs_float:
        rgb = arr[..., :3].astype(np.float32) * (1.0 / 255.0)
        alpha = arr[..., 3]

        # Subtle crisp detail restore when upscaling > 1.0
        if upscaled_gt_1:
            restore_amt = min(0.35, 0.22 * (actual_k - 1.0))
            if denoise > 0.0:
                restore_amt *= max(0.25, 1.0 - denoise / 120.0)
            if restore_amt > 1e-3:
                soft = gaussian_filter(rgb, sigma=(0.8, 0.8, 0.0))
                rgb = np.clip(rgb + restore_amt * (rgb - soft), 0.0, 1.0)

        # Edge-preserving denoise
        if denoise > 0.0:
            rgb = _edge_preserving_denoise(rgb, denoise)

        # Auto Enhance (1-99% stretch + gentle white balance on opaque pixels)
        if recipe.auto_enhance:
            rgb = _auto_enhance(rgb, alpha)

        # Gamma + Brightness + Contrast (fused)
        rgb = _apply_tone_curve(rgb, gamma, brightness, contrast)

        # Saturation (-100..+100 using Rec.709 luma, in-place)
        if abs(saturation) > 1e-4:
            luma = (
                np.float32(0.2126) * rgb[..., 0]
                + np.float32(0.7152) * rgb[..., 1]
                + np.float32(0.0722) * rgb[..., 2]
            )[..., None]
            sat_factor = np.float32(1.0 + saturation / 100.0)
            rgb -= luma
            rgb *= sat_factor
            rgb += luma
            np.clip(rgb, np.float32(0.0), np.float32(1.0), out=rgb)

        # Unsharp Mask (0..200, in-place)
        if sharpness > 0.0:
            amount = np.float32((sharpness / 100.0) * 1.25)
            blurred = gaussian_filter(rgb, sigma=(1.1, 1.1, 0.0))
            blurred -= rgb
            blurred *= amount
            rgb -= blurred
            np.clip(rgb, np.float32(0.0), np.float32(1.0), out=rgb)

        out = np.empty((out_h, out_w, 4), dtype=np.uint8)
        rgb *= np.float32(255.0)
        np.rint(rgb, out=rgb)
        out[..., :3] = rgb.astype(np.uint8)
        out[..., 3] = alpha
        arr = out

    # 5. Location-locked georeference update
    if geo is not None and recipe.location_locked:
        out_geo = transform_georef(
            geo,
            actual_crop,
            upscale=up,
            new_size=(out_w, out_h),
            rotation_deg=rot,
            scale_x=sx,
            scale_y=sy,
        )
        out_geo.locked = True
    else:
        out_geo = None

    return arr, out_geo


def _is_geographic_epsg(epsg: int) -> bool:
    try:
        import pyproj

        return bool(pyproj.CRS.from_epsg(int(epsg)).is_geographic)
    except Exception:
        return int(epsg) in (4326, 4269, 4267, 4258, 4490)


def _build_geokey_directory(geo: GeoRef) -> tuple[int, ...]:
    """Build a spec-compliant OGC GeoTIFF 1.1 GeoKeyDirectoryTag tuple with PixelIsArea."""
    if geo.raw_geokeys and len(geo.raw_geokeys) >= 4:
        raw = [int(v) for v in geo.raw_geokeys]
        version, revision, minor = raw[0], raw[1], raw[2]
        n_keys = min(raw[3], (len(raw) - 4) // 4)
        entries: dict[int, tuple[int, int, int, int]] = {}
        for i in range(n_keys):
            k_id, loc, cnt, val = raw[4 + 4 * i : 8 + 4 * i]
            entries[k_id] = (k_id, loc, cnt, val)
        # Enforce PixelIsArea (1025 -> 1) so our PixelIsArea tiepoint/transform matches exactly
        entries[_KEY_RASTER_TYPE] = (_KEY_RASTER_TYPE, 0, 1, _RASTER_PIXEL_IS_AREA)
        if geo.epsg is not None and _KEY_PROJECTED not in entries and _KEY_GEOGRAPHIC not in entries:
            is_geo = _is_geographic_epsg(geo.epsg)
            model_type = _MODEL_GEOGRAPHIC if is_geo else _MODEL_PROJECTED
            crs_key = _KEY_GEOGRAPHIC if is_geo else _KEY_PROJECTED
            entries.setdefault(_KEY_MODEL_TYPE, (_KEY_MODEL_TYPE, 0, 1, model_type))
            entries[crs_key] = (crs_key, 0, 1, int(geo.epsg))
        sorted_entries = [entries[k] for k in sorted(entries)]
        out = [version, revision, minor, len(sorted_entries)]
        for entry in sorted_entries:
            out.extend(entry)
        return tuple(out)

    if geo.epsg is not None:
        is_geo = _is_geographic_epsg(geo.epsg)
        model_type = _MODEL_GEOGRAPHIC if is_geo else _MODEL_PROJECTED
        crs_key = _KEY_GEOGRAPHIC if is_geo else _KEY_PROJECTED
        return (
            1, 1, 0, 3,
            _KEY_MODEL_TYPE, 0, 1, model_type,
            _KEY_RASTER_TYPE, 0, 1, _RASTER_PIXEL_IS_AREA,
            crs_key, 0, 1, int(geo.epsg),
        )

    return (
        1, 1, 0, 1,
        _KEY_RASTER_TYPE, 0, 1, _RASTER_PIXEL_IS_AREA,
    )


def _build_geotiff_ifd(geo: GeoRef) -> TiffImagePlugin.ImageFileDirectory_v2:
    """Construct an OGC GeoTIFF 1.1 IFD readable by photo_ground, GDAL, QGIS, and ArcGIS."""
    assert geo.wf is not None
    a, d, b, e, c, f = (float(v) for v in geo.wf)
    ifd = TiffImagePlugin.ImageFileDirectory_v2()

    if abs(b) < 1e-12 and abs(d) < 1e-12 and a > 0.0 and e < 0.0:
        ifd.tagtype[_TAG_PIXEL_SCALE] = _TIFF_DOUBLE
        ifd[_TAG_PIXEL_SCALE] = (a, -e, 0.0)

        ifd.tagtype[_TAG_TIEPOINT] = _TIFF_DOUBLE
        ifd[_TAG_TIEPOINT] = (0.0, 0.0, 0.0, c - 0.5 * a, f - 0.5 * e, 0.0)
    else:
        ul_x = c - 0.5 * (a + b)
        ul_y = f - 0.5 * (d + e)
        ifd.tagtype[_TAG_TRANSFORM] = _TIFF_DOUBLE
        ifd[_TAG_TRANSFORM] = (
            a, b, 0.0, ul_x,
            d, e, 0.0, ul_y,
            0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, 1.0,
        )

    geokeys = _build_geokey_directory(geo)
    ifd.tagtype[_TAG_GEOKEYS] = _TIFF_SHORT
    ifd[_TAG_GEOKEYS] = geokeys

    if geo.raw_double_params:
        ifd.tagtype[_TAG_DOUBLE_PARAMS] = _TIFF_DOUBLE
        ifd[_TAG_DOUBLE_PARAMS] = tuple(float(v) for v in geo.raw_double_params)

    if geo.raw_ascii_params:
        ascii_val = str(geo.raw_ascii_params)
        if ascii_val and not ascii_val.endswith("|"):
            ascii_val += "|"
        ifd.tagtype[_TAG_ASCII_PARAMS] = _TIFF_ASCII
        ifd[_TAG_ASCII_PARAMS] = ascii_val

    return ifd


def _wkt_for_georef(geo: GeoRef) -> str | None:
    if geo.prj_text and geo.prj_text.strip():
        return geo.prj_text.strip()
    if geo.epsg is not None:
        try:
            import pyproj

            crs = pyproj.CRS.from_epsg(int(geo.epsg))
            try:
                return crs.to_wkt("WKT1_ESRI")
            except Exception:
                return crs.to_wkt()
        except Exception:
            return None
    return None


def save_geotiff(
    path,
    rgba: np.ndarray,
    geo: GeoRef | None = None,
    *,
    write_tfw: bool = True,
    write_prj: bool = True,
    flatten_transparent: bool = False,
) -> Path:
    """Write a compressed OGC GeoTIFF 1.1 with optional ``.tfw`` and ``.prj`` sidecars."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    arr = _normalize_rgba(rgba)
    all_opaque = bool(np.all(arr[..., 3] == 255))

    if flatten_transparent or all_opaque:
        if all_opaque:
            im = Image.fromarray(np.ascontiguousarray(arr[..., :3]), mode="RGB")
        else:
            bg = Image.new("RGBA", (arr.shape[1], arr.shape[0]), photo_ground.NO_DATA + (255,))
            fg = Image.fromarray(arr, mode="RGBA")
            im = Image.alpha_composite(bg, fg).convert("RGB")
    else:
        im = Image.fromarray(arr, mode="RGBA")

    has_loc = geo is not None and geo.has_location
    ifd = _build_geotiff_ifd(geo) if has_loc else None

    save_kwargs: dict = {"format": "TIFF"}
    if ifd is not None:
        save_kwargs["tiffinfo"] = ifd

    try:
        im.save(out_path, compression="tiff_lzw", **save_kwargs)
    except Exception:
        im.save(out_path, compression="raw", **save_kwargs)

    if write_tfw and has_loc and geo is not None and geo.wf is not None:
        tfw_ext = photo_ground.WORLD_EXTS.get(out_path.suffix.lower(), ".tfw")
        tfw_path = out_path.with_suffix(tfw_ext)
        tfw_lines = [f"{float(v):.12f}" for v in geo.wf]
        tfw_path.write_text("\n".join(tfw_lines) + "\n", encoding="utf-8")

    if write_prj and geo is not None:
        wkt = _wkt_for_georef(geo)
        if wkt:
            out_path.with_suffix(".prj").write_text(wkt + "\n", encoding="utf-8")

    return out_path
