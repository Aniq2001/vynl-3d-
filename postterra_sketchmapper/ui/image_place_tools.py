"""SketchUp-style Interactive 2-Click On-Face Image Import & Live Scale Placement.

Implements ``File -> Import Image on Face...`` / CAD ``IMPORTIMG``:

* **Pure quad builder** (:func:`build_placed_image_model`): builds a right-handed 2-triangle textured
  ``ModelObject`` quad sitting on any 3D face plane ``(origin_xyz + offset * normal, u_axis,
  v_axis = normal x u_axis)`` with exact VTK-oriented ``[0, 1]`` UVs (``row 0 = top``, ``col 0 = left``),
  ``source = f"placed-image:{source_path}"``, clean ``.ptsm`` round-trip serialization, and immediate
  compatibility with :func:`map_texture_copy.sample_from_ground_model` when placed horizontally.
* **Mixin :class:`ImagePlaceTools`** for :class:`MainWindow`:
  - Stage 1 (Hover + 1st Click): live floating textured preview snapped flat onto any hovered surface
    (ground, GeoTIFF map plate, vertical wall, or sloped roof) with ``"On Face in Image"`` badge.
    Double-click drops immediately at default natural size (4.0 m wide keeping aspect ratio).
  - Stage 2 (Move / Drag to Scale + 2nd Click or VCB Enter): uniform aspect-ratio scaling by default;
    ``Ctrl`` scales **By Center**; ``Shift`` enables **Non-Uniform** scaling; typing ``12`` or ``12,8``
    commits exact dimensions in one undo step, selects the placed image, and returns to Select mode.

Hooks for ``gui.py`` (zero collisions with any other ``MainWindow`` mixin):
``_init_image_place``, ``import_image_on_face``, ``commit_placed_image``, ``is_placing_image``,
``_imgplace_click``, ``_imgplace_move``, ``_imgplace_typed``, ``_imgplace_cancel``,
``_imgplace_mode_changed``.
"""
from __future__ import annotations

import math
import re
import time
from pathlib import Path

import numpy as np
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .. import cad
from ..loaders import MeshPart
from ..project import DEFAULT_LAYER, ModelObject
from ..texturing import load_image

IMAGE_PLACE_MODE = "place_image"
PLACED_IMAGE_SOURCE_PREFIX = "placed-image:"
IMAGE_FILE_FILTER = (
    "Images (*.png *.jpg *.jpeg *.tif *.tiff *.bmp *.webp);;"
    "All files (*.*)"
)
DEFAULT_IMAGE_WIDTH = 4.0  # metres: default natural width for Stage 1 hover preview & double-click drop
MIN_IMAGE_SIZE = 0.05  # metres: smallest allowed width or height
DEFAULT_FACE_OFFSET = 0.015  # metres: lift off the host face to prevent Z-fighting
_DBLCLICK_PX = 8.0
_DBLCLICK_SEC = 0.65

STAGE1_HINT = (
    "Pick first point of image · Double-click = Drop · Ctrl = By Center · "
    "Shift = Non-Uniform · Esc cancels"
)
STAGE2_HINT = (
    "Pick second point of image (drag to scale) · Ctrl = By Center · "
    "Shift = Non-Uniform · or type width (e.g. 12 or 12,8)"
)
ON_FACE_BADGE = "On Face in Image"

_PREVIEW_MESH_ACTOR = "_imgplace_preview_mesh"
_PREVIEW_FRAME_ACTOR = "_imgplace_preview_frame"
_PREVIEW_LABEL_ACTOR = "_imgplace_preview_label"
_PREVIEW_ACTOR_NAMES = (_PREVIEW_MESH_ACTOR, _PREVIEW_FRAME_ACTOR, _PREVIEW_LABEL_ACTOR)

_PAIR_SEP_RE = re.compile(r"\s*[,;xX×]\s*")

# Canonical VTK quad UVs for [UL, UR, LR, LL]:
#   row 0 (top of image)    -> v = 1.0
#   row H-1 (bottom)        -> v = 0.0
#   col 0 (left of image)   -> u = 0.0
#   col W-1 (right)         -> u = 1.0
_QUAD_UV = np.array(
    [
        [0.0, 1.0],  # 0: UL (top-left)
        [1.0, 1.0],  # 1: UR (top-right)
        [1.0, 0.0],  # 2: LR (bottom-right)
        [0.0, 0.0],  # 3: LL (bottom-left)
    ],
    dtype=np.float64,
)
# Two CCW triangles facing +normal (u_hat x v_hat = n_hat): (UL, LL, LR) and (UL, LR, UR)
_QUAD_FACES = np.array([[0, 3, 2], [0, 2, 1]], dtype=np.int64)


# =========================================================================== pure geometry & image helpers (no Qt)
def _as_vec3(v, fallback=(0.0, 0.0, 0.0)) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    if arr.size < 3:
        out = np.asarray(fallback, dtype=np.float64).copy()
        out[: arr.size] = arr
        return out
    return arr[:3].astype(np.float64, copy=True)


def _unit_vec(v, fallback=(0.0, 0.0, 1.0)) -> np.ndarray:
    arr = _as_vec3(v, fallback)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        fb = np.asarray(fallback, dtype=np.float64)
        fbn = float(np.linalg.norm(fb))
        return fb / fbn if fbn > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return arr / norm


def _normalize_image_array(image) -> np.ndarray:
    """Normalize an image array to contiguous uint8 ``(H, W, 3)`` RGB or ``(H, W, 4)`` RGBA."""
    arr = np.asarray(image)
    if arr.ndim == 2:
        arr = np.repeat(arr[..., None], 3, axis=2)
    elif arr.ndim == 3 and arr.shape[2] == 1:
        arr = np.repeat(arr, 3, axis=2)
    elif arr.ndim != 3 or arr.shape[2] < 3:
        raise ValueError("Image must be a 2D grayscale or 3D RGB/RGBA array.")

    if arr.shape[0] < 1 or arr.shape[1] < 1:
        raise ValueError("Image dimensions must be non-empty.")

    if arr.dtype != np.uint8:
        f = arr.astype(np.float32)
        if f.size and float(np.nanmax(f)) <= 1.0 and float(np.nanmin(f)) >= 0.0:
            f = f * 255.0
        arr = np.clip(np.nan_to_num(f, nan=0.0), 0.0, 255.0).astype(np.uint8)

    if arr.shape[2] > 4:
        arr = arr[..., :4]
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _load_image_from_path(path: str | Path) -> np.ndarray:
    """Load an image file via ``texturing.load_image`` with a Pillow fallback."""
    p = Path(path)
    try:
        return _normalize_image_array(load_image(p))
    except Exception:
        from PIL import Image

        Image.MAX_IMAGE_PIXELS = None
        with Image.open(p) as im:
            mode = "RGBA" if (im.mode in ("RGBA", "LA", "PA") or "transparency" in im.info) else "RGB"
            return _normalize_image_array(np.asarray(im.convert(mode)).copy())


def face_frame_from_normal(normal, u_axis=None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a right-handed orthonormal face frame ``(u_hat, v_hat, n_hat)``.

    Guarantees ``v_hat = n_hat x u_hat`` and ``u_hat x v_hat = n_hat`` so quads built in
    ``(u_hat, v_hat)`` face ``+n_hat`` and appear upright without mirroring on horizontal ground,
    vertical walls, ceilings, or sloped roofs.
    """
    n_hat = _unit_vec(normal, (0.0, 0.0, 1.0))

    if u_axis is not None:
        u_raw = _as_vec3(u_axis, (1.0, 0.0, 0.0))
        u_proj = u_raw - float(np.dot(u_raw, n_hat)) * n_hat
        u_norm = float(np.linalg.norm(u_proj))
        if math.isfinite(u_norm) and u_norm > 1e-9:
            u_hat = u_proj / u_norm
            v_hat = _unit_vec(np.cross(n_hat, u_hat))
            return u_hat, v_hat, n_hat

    # Automatic SketchUp-style upright orientation from the surface normal:
    if abs(float(n_hat[2])) >= 0.99:
        # Horizontal floor / roof / map plate (+Z up -> u=+X, v=+Y; -Z ceiling -> u=-X, v=+Y)
        up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
        v_proj = up - float(np.dot(up, n_hat)) * n_hat
        v_hat = _unit_vec(v_proj, (0.0, 1.0, 0.0))
        u_hat = _unit_vec(np.cross(v_hat, n_hat), (1.0, 0.0, 0.0))
        v_hat = _unit_vec(np.cross(n_hat, u_hat), (0.0, 1.0, 0.0))
        return u_hat, v_hat, n_hat

    # Vertical wall or sloped roof: v points straight up / up-slope, u points horizontally right
    world_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    v_proj = world_up - float(np.dot(world_up, n_hat)) * n_hat
    v_hat = _unit_vec(v_proj, (0.0, 0.0, 1.0))
    u_hat = _unit_vec(np.cross(v_hat, n_hat), (1.0, 0.0, 0.0))
    v_hat = _unit_vec(np.cross(n_hat, u_hat), (0.0, 0.0, 1.0))
    return u_hat, v_hat, n_hat


def placed_image_corners(
    origin_xyz,
    normal,
    u_axis,
    width: float,
    height: float,
    *,
    offset: float = DEFAULT_FACE_OFFSET,
) -> np.ndarray:
    """Return the 4 world-space quad corners ``[UL, UR, LR, LL]`` (shape ``(4, 3)``)."""
    origin = _as_vec3(origin_xyz)
    u_hat, v_hat, n_hat = face_frame_from_normal(normal, u_axis)
    w = float(width)
    h = float(height)
    base = origin + float(offset) * n_hat
    p_ll = base
    p_lr = base + w * u_hat
    p_ur = base + w * u_hat + h * v_hat
    p_ul = base + h * v_hat
    return np.vstack([p_ul, p_ur, p_lr, p_ll]).astype(np.float64)


def compute_placed_quad(
    anchor_xyz,
    cursor_xyz,
    normal,
    u_axis,
    aspect_wh: float,
    *,
    by_center: bool = False,
    non_uniform: bool = False,
    snap_step: float = 0.0,
) -> tuple[np.ndarray, float, float, float, float]:
    """Compute ``(quad_origin_xyz, width, height, su, sv)`` for Stage-2 interactive scaling.

    *anchor_xyz* is the 1st-click point; *cursor_xyz* is the current point projected onto the face plane.
    The returned ``quad_origin_xyz`` is ALWAYS the lower-left corner in ``(u_hat, v_hat)`` so the image
    remains upright and un-mirrored regardless of which quadrant the user drags into.
    """
    p0 = _as_vec3(anchor_xyz)
    p1 = _as_vec3(cursor_xyz)
    u_hat, v_hat, _n_hat = face_frame_from_normal(normal, u_axis)
    aspect = max(float(aspect_wh), 1e-4)

    delta = p1 - p0
    du = float(np.dot(delta, u_hat))
    dv = float(np.dot(delta, v_hat))
    su = 1.0 if du >= 0.0 else -1.0
    sv = 1.0 if dv >= 0.0 else -1.0
    mult = 2.0 if by_center else 1.0

    def _snap(val: float) -> float:
        if snap_step and snap_step > 0.0:
            return max(MIN_IMAGE_SIZE, round(val / snap_step) * snap_step)
        return max(MIN_IMAGE_SIZE, val)

    if non_uniform:
        width = _snap(max(MIN_IMAGE_SIZE, mult * abs(du)))
        height = _snap(max(MIN_IMAGE_SIZE, mult * abs(dv)))
    else:
        raw_w = max(MIN_IMAGE_SIZE, mult * abs(du), mult * abs(dv) * aspect)
        width = _snap(raw_w)
        height = max(MIN_IMAGE_SIZE, width / aspect)

    if by_center:
        quad_origin = p0 - (0.5 * width) * u_hat - (0.5 * height) * v_hat
    else:
        u_min = 0.0 if su >= 0.0 else -width
        v_min = 0.0 if sv >= 0.0 else -height
        quad_origin = p0 + u_min * u_hat + v_min * v_hat

    return quad_origin, float(width), float(height), su, sv


def parse_image_place_size(text: str, aspect_wh: float) -> tuple[float, float] | None:
    """Parse VCB size input ``"12"``, ``"12m"``, ``"12,8"``, ``"12 x 8"`` -> ``(width, height)`` in metres."""
    raw = (text or "").strip()
    if not raw:
        return None
    aspect = max(float(aspect_wh), 1e-4)

    if _PAIR_SEP_RE.search(raw):
        parts = _PAIR_SEP_RE.split(raw)
        if len(parts) != 2 or not all(parts):
            return None
        try:
            vals = [cad.parse_length(p) for p in parts]
        except cad.CadInputError:
            return None
    else:
        try:
            vals = [cad.parse_length(raw)]
        except cad.CadInputError:
            parts = raw.split()
            if len(parts) != 2:
                return None
            try:
                vals = [cad.parse_length(p) for p in parts]
            except cad.CadInputError:
                return None

    if any((not math.isfinite(v)) or v <= 0.0 for v in vals):
        return None
    if len(vals) == 1:
        w = max(MIN_IMAGE_SIZE, float(vals[0]))
        return w, max(MIN_IMAGE_SIZE, w / aspect)
    return max(MIN_IMAGE_SIZE, float(vals[0])), max(MIN_IMAGE_SIZE, float(vals[1]))


def _ray_plane_intersect(ray_o, ray_d, plane_pt, plane_n, min_cos: float = 1e-4) -> np.ndarray | None:
    o = _as_vec3(ray_o)
    d = _unit_vec(ray_d)
    p = _as_vec3(plane_pt)
    n = _unit_vec(plane_n)
    denom = float(np.dot(d, n))
    if abs(denom) < min_cos:
        return None
    t = float(np.dot(p - o, n)) / denom
    if not math.isfinite(t) or t <= 0.0:
        return None
    return o + t * d


def build_placed_image_model(
    image: np.ndarray,
    origin_xyz,
    normal,
    u_axis,
    width: float,
    height: float,
    *,
    name: str = "Image",
    source_path: str = "",
    offset: float = DEFAULT_FACE_OFFSET,
    layer: str = DEFAULT_LAYER,
    model_id: int = 0,
) -> ModelObject:
    """Build a 2-triangle textured :class:`ModelObject` quad sitting on a 3D face plane.

    The quad lies on the plane ``(origin_xyz + offset * normal, u_axis, v_axis = normal x u_axis)``
    with width along ``+u_axis`` and height along ``+v_axis``. UVs use exact ``[0, 1]`` VTK
    orientation (``row 0 = top`` at ``v = 1``, ``col 0 = left`` at ``u = 0``), so textures never
    appear upside-down or mirrored.

    ``source`` is set to ``f"placed-image:{source_path}"``. When placed horizontally on the ground
    or map, the resulting :class:`ModelObject` is recognized immediately by
    :func:`map_texture_copy.is_ground_map_model` and :func:`map_texture_copy.sample_from_ground_model`.
    """
    img = _normalize_image_array(image)
    w = float(width)
    h = float(height)
    if not (math.isfinite(w) and math.isfinite(h) and w > 0.0 and h > 0.0):
        raise ValueError("Image width and height must be finite positive numbers.")

    origin = _as_vec3(origin_xyz)
    if not np.all(np.isfinite(origin)):
        raise ValueError("origin_xyz must contain finite numbers.")

    u_hat, v_hat, n_hat = face_frame_from_normal(normal, u_axis)
    base = origin + float(offset) * n_hat
    center = base + (0.5 * w) * u_hat + (0.5 * h) * v_hat

    # Local vertices centred in the quad's own XY plane [UL, UR, LR, LL]
    hw, hh = 0.5 * w, 0.5 * h
    local_verts = np.array(
        [
            [-hw, hh, 0.0],   # 0: UL -> UV (0, 1)
            [hw, hh, 0.0],    # 1: UR -> UV (1, 1)
            [hw, -hh, 0.0],   # 2: LR -> UV (1, 0)
            [-hw, -hh, 0.0],  # 3: LL -> UV (0, 0)
        ],
        dtype=np.float64,
    )

    matrix = np.eye(4, dtype=np.float64)
    matrix[:3, 0] = u_hat
    matrix[:3, 1] = v_hat
    matrix[:3, 2] = n_hat
    matrix[:3, 3] = center

    # Horizontal quads use part name "photo" so map_texture_copy & ground-photo tools recognize them
    # even at small widths or with empty source_path; vertical/sloped face images use "image".
    part_name = "photo" if abs(float(n_hat[2])) >= 0.99 else "image"
    part = MeshPart(
        vertices=local_verts,
        faces=_QUAD_FACES.copy(),
        uv=_QUAD_UV.copy(),
        image=img,
        name=part_name,
    )
    src = f"{PLACED_IMAGE_SOURCE_PREFIX}{source_path or ''}"
    return ModelObject(
        id=int(model_id),
        name=str(name or "Image"),
        parts=[part],
        matrix=matrix,
        layer=str(layer or DEFAULT_LAYER),
        source=src,
    )


# =========================================================================== MainWindow mixin
class ImagePlaceTools:
    """Interactive 2-click On-Face Image Import & Live Scale Placement mixin for MainWindow."""

    def _init_image_place(self) -> None:
        self._imgplace_state: dict | None = None
        self._imgplace_actors: list[str] = []

    def is_placing_image(self) -> bool:
        return getattr(self, "_imgplace_state", None) is not None

    # ------------------------------------------------------------------ public entry points
    def import_image_on_face(self, path: str | None = None) -> bool:
        """Open an image file (via dialog if *path* is None) and enter interactive 2-click on-face placement."""
        if path is None:
            parent = self if isinstance(self, QtWidgets.QWidget) else None
            chosen, _flt = QtWidgets.QFileDialog.getOpenFileName(
                parent,
                "Import Image on Face",
                "",
                IMAGE_FILE_FILTER,
            )
            if not chosen:
                return False
            path = chosen

        src_path = Path(path)
        try:
            img = _load_image_from_path(src_path)
        except Exception as exc:
            msg = f"Could not load image '{src_path.name}': {exc}"
            if hasattr(self, "error"):
                self.error(msg)
            else:
                self._imgplace_show_status(msg)
            return False

        h_px, w_px = img.shape[:2]
        aspect = float(w_px) / max(float(h_px), 1.0)
        default_w = float(DEFAULT_IMAGE_WIDTH)
        default_h = max(MIN_IMAGE_SIZE, default_w / max(aspect, 1e-4))

        self._imgplace_cancel(quiet=True)
        if getattr(self, "is_presenting", False) and hasattr(self, "leave_present"):
            self.leave_present()
        if hasattr(self, "set_mode"):
            self.set_mode(IMAGE_PLACE_MODE)
        else:
            self.click_mode = IMAGE_PLACE_MODE

        self._imgplace_state = {
            "stage": 1,
            "image": img,
            "aspect": aspect,
            "path": str(src_path),
            "name": src_path.stem or "Image",
            "tex": None,
            "hover": None,
            "origin": None,
            "normal": np.array([0.0, 0.0, 1.0], dtype=np.float64),
            "u_axis": np.array([1.0, 0.0, 0.0], dtype=np.float64),
            "v_axis": np.array([0.0, 1.0, 0.0], dtype=np.float64),
            "quad_origin": None,
            "width": default_w,
            "height": default_h,
            "su": 1.0,
            "sv": 1.0,
            "by_center": False,
            "non_uniform": False,
            "stage1_click_xy": None,
            "stage1_time": 0.0,
        }
        self._imgplace_show_hint(STAGE1_HINT)
        self._imgplace_show_status(STAGE1_HINT)
        return True

    def commit_placed_image(
        self,
        image_or_path,
        origin_xyz,
        normal=(0, 0, 1),
        u_axis=(1, 0, 0),
        width: float = DEFAULT_IMAGE_WIDTH,
        height: float | None = None,
        *,
        name: str | None = None,
    ) -> ModelObject | None:
        """Programmatically commit a placed image to ``self.project`` in ONE undo step.

        *image_or_path* may be a file path (``str`` / ``Path``) or an RGB/RGBA ``np.ndarray``.
        When *height* is ``None``, it is computed automatically from *width* and the image's
        natural aspect ratio. Returns the newly added :class:`ModelObject` (or ``None`` on error).
        """
        source_path = ""
        inferred_name = "Image"
        if isinstance(image_or_path, (str, Path)):
            p = Path(image_or_path)
            source_path = str(p)
            inferred_name = p.stem or "Image"
            try:
                img = _load_image_from_path(p)
            except Exception as exc:
                self._imgplace_show_status(f"Could not load image '{p.name}': {exc}")
                return None
        else:
            try:
                img = _normalize_image_array(image_or_path)
            except Exception as exc:
                self._imgplace_show_status(f"Invalid image array: {exc}")
                return None

        h_px, w_px = img.shape[:2]
        aspect = float(w_px) / max(float(h_px), 1.0)
        w = max(MIN_IMAGE_SIZE, float(width))
        h = max(MIN_IMAGE_SIZE, w / max(aspect, 1e-4)) if height is None else max(MIN_IMAGE_SIZE, float(height))

        prj = getattr(self, "project", None)
        if prj is None:
            return None

        base_name = str(name or inferred_name or "Image")
        unique_name = prj._unique_model_name(base_name) if hasattr(prj, "_unique_model_name") else base_name
        next_id = (
            prj._next_model_id()
            if hasattr(prj, "_next_model_id")
            else max((m.id for m in prj.models), default=0) + 1
        )
        layer = str(getattr(prj, "current_layer", DEFAULT_LAYER) or DEFAULT_LAYER)

        model = build_placed_image_model(
            img,
            origin_xyz,
            normal,
            u_axis,
            w,
            h,
            name=unique_name,
            source_path=source_path,
            offset=DEFAULT_FACE_OFFSET,
            layer=layer,
            model_id=next_id,
        )

        if hasattr(prj, "checkpoint"):
            prj.checkpoint()
        prj.models.append(model)

        self._imgplace_select_and_redraw(model)
        return model

    # ------------------------------------------------------------------ gui.py hooks
    def _imgplace_move(self, x, y) -> bool:
        """Handle pointer hover/drag during Stage 1 (surface snap) and Stage 2 (live scale)."""
        state = getattr(self, "_imgplace_state", None)
        if state is None:
            return False

        if state["stage"] == 1:
            surf = self._imgplace_pick_surface(x, y)
            if surf is None:
                return True
            state["hover"] = surf
            w = float(DEFAULT_IMAGE_WIDTH)
            h = max(MIN_IMAGE_SIZE, w / max(state["aspect"], 1e-4))
            ctrl, _shift = self._imgplace_modifiers()
            origin = surf["origin"]
            u_hat, v_hat, n_hat = surf["u_axis"], surf["v_axis"], surf["normal"]
            quad_origin = (origin - 0.5 * w * u_hat - 0.5 * h * v_hat) if ctrl else origin
            state["quad_origin"] = quad_origin
            state["width"] = w
            state["height"] = h
            self._imgplace_render_preview(
                quad_origin,
                n_hat,
                u_hat,
                w,
                h,
                label_text=ON_FACE_BADGE,
                label_pos=origin + (DEFAULT_FACE_OFFSET * 2.0) * n_hat,
            )
            return True

        # Stage 2: intersect ray with locked face plane and scale live
        hit_pt = self._imgplace_plane_point(x, y, state["origin"], state["normal"])
        if hit_pt is None:
            return True
        self._imgplace_update_stage2(hit_pt)
        return True

    def _imgplace_click(self, x, y, *, double: bool = False) -> bool:
        """Handle 1st click (lock face), Stage-1 double-click (drop default), and 2nd click (commit)."""
        state = getattr(self, "_imgplace_state", None)
        if state is None:
            return False

        if state["stage"] == 1:
            surf = self._imgplace_pick_surface(x, y) or state.get("hover")
            if surf is None:
                return True
            origin = surf["origin"]
            n_hat = surf["normal"]
            u_hat = surf["u_axis"]
            v_hat = surf["v_axis"]
            w_def = float(DEFAULT_IMAGE_WIDTH)
            h_def = max(MIN_IMAGE_SIZE, w_def / max(state["aspect"], 1e-4))

            if double:
                ctrl, _shift = self._imgplace_modifiers()
                quad_origin = (origin - 0.5 * w_def * u_hat - 0.5 * h_def * v_hat) if ctrl else origin
                return self._imgplace_finish_commit(quad_origin, n_hat, u_hat, w_def, h_def) is not None

            # Lock face plane and transition to Stage 2
            state["stage"] = 2
            state["origin"] = origin
            state["normal"] = n_hat
            state["u_axis"] = u_hat
            state["v_axis"] = v_hat
            state["quad_origin"] = origin
            state["width"] = w_def
            state["height"] = h_def
            state["su"] = 1.0
            state["sv"] = 1.0
            state["stage1_click_xy"] = (float(x), float(y))
            state["stage1_time"] = time.monotonic()

            self._imgplace_render_preview(
                origin,
                n_hat,
                u_hat,
                w_def,
                h_def,
                label_text=f"{w_def:.2f} m × {h_def:.2f} m",
                label_pos=origin + (0.5 * w_def) * u_hat + (0.5 * h_def) * v_hat + (DEFAULT_FACE_OFFSET * 2.0) * n_hat,
            )
            self._imgplace_show_hint(STAGE2_HINT)
            self._imgplace_show_status(STAGE2_HINT)
            return True

        # Stage 2 click: detect immediate double-click at Stage 1's spot -> natural-size drop
        if double and state.get("stage1_click_xy") is not None:
            px, py = state["stage1_click_xy"]
            dt = time.monotonic() - float(state.get("stage1_time", 0.0))
            if math.hypot(float(x) - px, float(y) - py) <= _DBLCLICK_PX and dt <= _DBLCLICK_SEC:
                w_def = float(DEFAULT_IMAGE_WIDTH)
                h_def = max(MIN_IMAGE_SIZE, w_def / max(state["aspect"], 1e-4))
                ctrl, _shift = self._imgplace_modifiers()
                origin = state["origin"]
                u_hat, v_hat, n_hat = state["u_axis"], state["v_axis"], state["normal"]
                quad_origin = (origin - 0.5 * w_def * u_hat - 0.5 * h_def * v_hat) if ctrl else origin
                return self._imgplace_finish_commit(quad_origin, n_hat, u_hat, w_def, h_def) is not None

        hit_pt = self._imgplace_plane_point(x, y, state["origin"], state["normal"])
        if hit_pt is not None:
            self._imgplace_update_stage2(hit_pt)

        quad_origin = state.get("quad_origin")
        if quad_origin is None:
            quad_origin = state["origin"]
        return (
            self._imgplace_finish_commit(
                quad_origin,
                state["normal"],
                state["u_axis"],
                state["width"],
                state["height"],
            )
            is not None
        )

    def _imgplace_typed(self, text) -> bool:
        """Handle typed VCB dimensions in Stage 2 (e.g. ``12`` or ``12,8``) and commit immediately."""
        state = getattr(self, "_imgplace_state", None)
        if state is None or state.get("stage") != 2:
            return False

        parsed = parse_image_place_size(str(text or ""), state["aspect"])
        if parsed is None:
            return False
        w, h = parsed

        ctrl, _shift = self._imgplace_modifiers()
        by_center = bool(ctrl or state.get("by_center", False))
        p0 = state["origin"]
        u_hat = state["u_axis"]
        v_hat = state["v_axis"]
        n_hat = state["normal"]
        su = float(state.get("su", 1.0))
        sv = float(state.get("sv", 1.0))

        if by_center:
            quad_origin = p0 - (0.5 * w) * u_hat - (0.5 * h) * v_hat
        else:
            u_min = 0.0 if su >= 0.0 else -w
            v_min = 0.0 if sv >= 0.0 else -h
            quad_origin = p0 + u_min * u_hat + v_min * v_hat

        return self._imgplace_finish_commit(quad_origin, n_hat, u_hat, w, h) is not None

    def _imgplace_cancel(self, *, quiet: bool = False) -> bool:
        """Cancel active on-face image placement, remove live previews, and return to Select mode."""
        had = getattr(self, "_imgplace_state", None) is not None
        self._imgplace_state = None
        self._imgplace_clear_preview()
        if had and not quiet:
            if getattr(self, "click_mode", None) == IMAGE_PLACE_MODE:
                if hasattr(self, "set_mode"):
                    self.set_mode("select")
                else:
                    self.click_mode = "select"
            self._imgplace_show_status("Cancelled image placement")
        return had

    def _imgplace_mode_changed(self, mode: str) -> None:
        """Clean up active placement state if the user switches away from ``place_image`` mode."""
        if mode != IMAGE_PLACE_MODE and getattr(self, "_imgplace_state", None) is not None:
            self._imgplace_cancel(quiet=True)

    # ------------------------------------------------------------------ internal helpers (all _imgplace_*)
    def _imgplace_modifiers(self) -> tuple[bool, bool]:
        ctrl = False
        shift = False
        app = QtWidgets.QApplication.instance()
        if app is not None:
            mods = QtWidgets.QApplication.keyboardModifiers()
            ctrl = bool(mods & Qt.ControlModifier)
            shift = bool(mods & Qt.ShiftModifier)
        plotter = getattr(self, "plotter", None)
        iren = getattr(plotter, "interactor", None)
        if iren is not None:
            if not ctrl and hasattr(iren, "GetControlKey"):
                try:
                    ctrl = bool(iren.GetControlKey())
                except Exception:
                    pass
            if not shift and hasattr(iren, "GetShiftKey"):
                try:
                    shift = bool(iren.GetShiftKey())
                except Exception:
                    pass
        return ctrl, shift

    def _imgplace_snap_step(self) -> float:
        fn = getattr(self, "_snap_step", None)
        if callable(fn):
            try:
                return float(fn() or 0.0)
            except Exception:
                return 0.0
        return 0.0

    def _imgplace_pick_surface(self, x, y) -> dict | None:
        """Pick ANY hovered 3D surface (wall, sloped roof, GeoTIFF map plate, model) or fallback ground."""
        in_plan = getattr(self, "_in_plan", None)
        if callable(in_plan):
            try:
                if in_plan(x, y):
                    return self._imgplace_pick_ground(x, y)
            except Exception:
                pass

        surface_hit = getattr(self, "_surface_hit", None)
        if callable(surface_hit):
            try:
                hit = surface_hit(x, y)
            except Exception:
                hit = None
            if hit is not None:
                pos, n, _two_sided = hit
                u_hat, v_hat, n_hat = face_frame_from_normal(n)
                return {
                    "origin": _as_vec3(pos),
                    "normal": n_hat,
                    "u_axis": u_hat,
                    "v_axis": v_hat,
                    "on_face": True,
                }

        return self._imgplace_pick_ground(x, y)

    def _imgplace_pick_ground(self, x, y) -> dict | None:
        ground_pt = getattr(self, "_ground_point", None)
        if not callable(ground_pt):
            return None
        try:
            pt = ground_pt(x, y)
        except Exception:
            return None
        if pt is None:
            return None
        p = _as_vec3(pt)
        snap_xy = getattr(self, "_snap_xy", None)
        if callable(snap_xy):
            try:
                xy = np.asarray(snap_xy(p[:2]), dtype=np.float64)
                p[0], p[1] = float(xy[0]), float(xy[1])
            except Exception:
                pass
        n_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        u_hat, v_hat, n_hat = face_frame_from_normal(n_hat)
        return {
            "origin": p,
            "normal": n_hat,
            "u_axis": u_hat,
            "v_axis": v_hat,
            "on_face": False,
        }

    def _imgplace_plane_point(self, x, y, plane_origin, plane_normal) -> np.ndarray | None:
        display_ray = getattr(self, "_display_ray", None)
        if callable(display_ray):
            try:
                ray_o, ray_d = display_ray(x, y)
                hit = _ray_plane_intersect(ray_o, ray_d, plane_origin, plane_normal)
                if hit is not None:
                    return hit
            except Exception:
                pass

        # Fallback: project any surface/ground pick onto the locked face plane
        surf = self._imgplace_pick_surface(x, y)
        if surf is None:
            return None
        p = surf["origin"]
        p0 = _as_vec3(plane_origin)
        n = _unit_vec(plane_normal)
        return p - float(np.dot(p - p0, n)) * n

    def _imgplace_update_stage2(self, hit_pt: np.ndarray) -> None:
        state = self._imgplace_state
        if state is None or state.get("stage") != 2:
            return
        ctrl, shift = self._imgplace_modifiers()
        quad_origin, width, height, su, sv = compute_placed_quad(
            state["origin"],
            hit_pt,
            state["normal"],
            state["u_axis"],
            state["aspect"],
            by_center=ctrl,
            non_uniform=shift,
            snap_step=self._imgplace_snap_step(),
        )
        state["quad_origin"] = quad_origin
        state["width"] = width
        state["height"] = height
        state["su"] = su
        state["sv"] = sv
        state["by_center"] = ctrl
        state["non_uniform"] = shift

        u_hat = state["u_axis"]
        v_hat = state["v_axis"]
        n_hat = state["normal"]
        center_pos = quad_origin + (0.5 * width) * u_hat + (0.5 * height) * v_hat + (DEFAULT_FACE_OFFSET * 2.0) * n_hat
        size_readout = f"Width: {width:.2f} m × Height: {height:.2f} m"
        self._imgplace_render_preview(
            quad_origin,
            n_hat,
            u_hat,
            width,
            height,
            label_text=f"{width:.2f} m × {height:.2f} m",
            label_pos=center_pos,
        )
        mode_tags = []
        if ctrl:
            mode_tags.append("By Center")
        if shift:
            mode_tags.append("Non-Uniform")
        suffix = f" ({', '.join(mode_tags)})" if mode_tags else ""
        self._imgplace_show_status(f"{size_readout}{suffix}")

    def _imgplace_finish_commit(self, quad_origin, normal, u_axis, width: float, height: float) -> ModelObject | None:
        state = self._imgplace_state
        if state is None:
            return None
        img = state["image"]
        src_path = state["path"]
        base_name = state["name"]

        self._imgplace_state = None
        self._imgplace_clear_preview()

        prj = getattr(self, "project", None)
        if prj is None:
            return None

        w = max(MIN_IMAGE_SIZE, float(width))
        h = max(MIN_IMAGE_SIZE, float(height))
        unique_name = prj._unique_model_name(base_name) if hasattr(prj, "_unique_model_name") else base_name
        next_id = (
            prj._next_model_id()
            if hasattr(prj, "_next_model_id")
            else max((m.id for m in prj.models), default=0) + 1
        )
        layer = str(getattr(prj, "current_layer", DEFAULT_LAYER) or DEFAULT_LAYER)

        model = build_placed_image_model(
            img,
            quad_origin,
            normal,
            u_axis,
            w,
            h,
            name=unique_name,
            source_path=src_path,
            offset=DEFAULT_FACE_OFFSET,
            layer=layer,
            model_id=next_id,
        )

        if hasattr(prj, "checkpoint"):
            prj.checkpoint()
        prj.models.append(model)

        if hasattr(self, "set_mode"):
            self.set_mode("select")
        else:
            self.click_mode = "select"

        self._imgplace_select_and_redraw(model)
        msg = f"Placed '{model.name}' · Width: {w:.2f} m × Height: {h:.2f} m (Ctrl+Z to undo)"
        self._imgplace_show_status(msg)
        cmd_bar = getattr(self, "cmd_bar", None)
        if cmd_bar is not None and hasattr(cmd_bar, "log"):
            try:
                cmd_bar.log(msg)
            except Exception:
                pass
        return model

    def _imgplace_select_and_redraw(self, model: ModelObject) -> None:
        if hasattr(self, "_last_drag"):
            self._last_drag = None
        if hasattr(self, "_after_model_change"):
            self._after_model_change()
        if hasattr(self, "_set_selection"):
            self._set_selection(set(), {model.id})
        else:
            bld_list = getattr(self, "bld_list", None)
            if bld_list is not None and hasattr(bld_list, "clearSelection"):
                bld_list.clearSelection()
            if hasattr(self, "selected_models"):
                self.selected_models = {model.id}
            if hasattr(self, "_model_selection_changed"):
                self._model_selection_changed()

    def _imgplace_clear_preview(self) -> None:
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            self._imgplace_actors = []
            return
        had = bool(getattr(self, "_imgplace_actors", None))
        for actor_name in _PREVIEW_ACTOR_NAMES:
            try:
                plotter.remove_actor(actor_name, render=False)
            except Exception:
                pass
        self._imgplace_actors = []
        if had:
            try:
                plotter.render()
            except Exception:
                pass

    def _imgplace_render_preview(
        self,
        quad_origin,
        normal,
        u_axis,
        width: float,
        height: float,
        *,
        label_text: str = "",
        label_pos=None,
    ) -> None:
        plotter = getattr(self, "plotter", None)
        state = getattr(self, "_imgplace_state", None)
        if plotter is None or state is None:
            return
        try:
            import pyvista as pv
        except Exception:
            return

        corners = placed_image_corners(
            quad_origin,
            normal,
            u_axis,
            width,
            height,
            offset=DEFAULT_FACE_OFFSET,
        )
        mesh = pv.PolyData(corners, np.array([3, 0, 3, 2, 3, 0, 2, 1], dtype=np.int64))
        mesh.active_texture_coordinates = _QUAD_UV.astype(np.float32)

        tex = state.get("tex")
        if tex is None:
            try:
                from ..gui import make_texture

                tex = make_texture(state["image"], repeat=False)
            except Exception:
                tex = pv.numpy_to_texture(np.ascontiguousarray(state["image"]))
            state["tex"] = tex

        active_actors: list[str] = []
        try:
            plotter.add_mesh(
                mesh,
                texture=tex,
                color="white",
                opacity=0.88,
                pickable=False,
                lighting=False,
                name=_PREVIEW_MESH_ACTOR,
                reset_camera=False,
                render=False,
            )
            active_actors.append(_PREVIEW_MESH_ACTOR)
        except Exception:
            pass

        accent = "#00a8e8"
        try:
            from . import theme as th

            accent = th.palette(getattr(self, "theme_name", "dark"))["accent"]
        except Exception:
            pass

        try:
            ring = np.vstack([corners, corners[:1]])
            line_cells = np.concatenate([[len(ring)], np.arange(len(ring), dtype=np.int64)])
            frame = pv.PolyData(ring, lines=line_cells)
            plotter.add_mesh(
                frame,
                color=accent,
                line_width=3,
                pickable=False,
                lighting=False,
                name=_PREVIEW_FRAME_ACTOR,
                reset_camera=False,
                render=False,
            )
            active_actors.append(_PREVIEW_FRAME_ACTOR)
        except Exception:
            pass

        if label_text and label_pos is not None and hasattr(plotter, "add_point_labels"):
            try:
                plotter.add_point_labels(
                    np.asarray([label_pos], dtype=np.float64),
                    [label_text],
                    name=_PREVIEW_LABEL_ACTOR,
                    font_size=12,
                    text_color="white",
                    shape_color="#102a43",
                    shape_opacity=0.86,
                    show_points=False,
                    always_visible=True,
                    reset_camera=False,
                    render=False,
                )
                active_actors.append(_PREVIEW_LABEL_ACTOR)
            except Exception:
                pass

        self._imgplace_actors = active_actors
        try:
            plotter.render()
        except Exception:
            pass

    def _imgplace_show_hint(self, msg: str) -> None:
        hint_fn = getattr(self, "_hint", None)
        if callable(hint_fn):
            try:
                hint_fn(msg)
            except Exception:
                pass

    def _imgplace_show_status(self, msg: str) -> None:
        sb_fn = getattr(self, "statusBar", None)
        if callable(sb_fn):
            try:
                sb = sb_fn()
                if sb is not None:
                    sb.showMessage(msg)
            except Exception:
                pass
