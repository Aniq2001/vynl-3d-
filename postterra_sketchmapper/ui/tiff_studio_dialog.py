"""Photoshop-style TIFF / GeoTIFF Photo Studio dialog (100% offline, Location Locked).

Provides:
- ``TiffCanvasWidget``: interactive zoom/pan viewport with checkerboard transparency,
  draggable Before/After vertical split wipe, glowing crop rectangle with 8 resize handles,
  Keep-Inside (green) and Cut-Out/Erase (coral) polygon mask drawing, and live pixel HUD.
- ``TiffStudioDialog``: sleek 2-column studio with Location Lock card, Cut & Mask controls,
  Pixel Enhance sliders + Auto Enhance + Pixel Upscale, full-resolution GeoTIFF export,
  and Location-Locked 3D scene placement / in-place ground-photo update.
- ``open_tiff_studio_dialog(win, path=None, model=None)``: non-blocking studio entry point.
"""
from __future__ import annotations

import contextlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import map_texture_copy as mtc
from .. import photo_ground
from ..tiff_studio import (
    EditRecipe,
    GeoRef,
    apply_recipe,
    crop_model_world_corners,
    load_tiff_document,
    normalize_rotation_deg,
    oriented_crop_corners,
    save_geotiff,
    transform_georef,
)
from . import theme as th

FOLDER_KEY = "tiff_studio/folder"
TIFF_OPEN_FILTER = (
    "GeoTIFF & TIFF Images (*.tif *.tiff);;"
    "All Supported Images (*.tif *.tiff *.png *.jpg *.jpeg);;"
    "All Files (*.*)"
)
TIFF_SAVE_FILTER = "GeoTIFF Image (*.tif *.tiff)"
_PREVIEW_MAX_SIDE = 1280
_HANDLE_RADIUS = 5.5
_ROTATE_STEM_PX = 28.0
_ROTATE_HANDLE_R = 8.5
_ROTATE_HIT_R = 14.0
_SPLIT_HIT_PX = 10.0
_POLY_CLOSE_PX = 11.0
_ROT_CURSOR_CACHE: QtGui.QCursor | None = None


def _rotate_cursor() -> QtGui.QCursor:
    """Return a crisp cached curved-arrow rotation cursor."""
    global _ROT_CURSOR_CACHE
    if _ROT_CURSOR_CACHE is not None:
        return _ROT_CURSOR_CACHE
    try:
        pm = QtGui.QPixmap(24, 24)
        pm.fill(Qt.transparent)
        p = QtGui.QPainter(pm)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)
        arc_rect = QtCore.QRectF(4.5, 4.5, 15.0, 15.0)
        p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 4.0, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(arc_rect, 35 * 16, 260 * 16)
        p.setPen(QtGui.QPen(QtGui.QColor("#fbbf24"), 2.0, Qt.SolidLine, Qt.RoundCap))
        p.drawArc(arc_rect, 35 * 16, 260 * 16)
        # Arrowhead at top-right of arc
        head = QtGui.QPolygonF(
            [
                QtCore.QPointF(19.5, 8.5),
                QtCore.QPointF(15.2, 4.2),
                QtCore.QPointF(14.5, 9.6),
            ]
        )
        p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 1.2))
        p.setBrush(QtGui.QColor("#fbbf24"))
        p.drawPolygon(head)
        p.end()
        _ROT_CURSOR_CACHE = QtGui.QCursor(pm, 12, 12)
        return _ROT_CURSOR_CACHE
    except Exception:
        return QtGui.QCursor(Qt.CrossCursor)


@contextlib.contextmanager
def _waiting():
    """Show a wait cursor during full-resolution load, export, or scene apply."""
    app = QtWidgets.QApplication.instance()
    if app is not None:
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        yield
    finally:
        if app is not None:
            QtWidgets.QApplication.restoreOverrideCursor()


def _theme_palette(win: Any = None) -> dict[str, str]:
    name = getattr(win, "theme_name", "dark") if win is not None else "dark"
    try:
        return dict(th.palette(name))
    except Exception:
        return {
            "bg": "#16181d",
            "panel": "#1c1f26",
            "field": "#22262e",
            "line": "#2c313a",
            "text": "#e4e6ea",
            "muted": "#8b919a",
            "accent": "#378ADD",
            "accent_hover": "#4a97e6",
            "accent_soft": "#2d3d55",
            "accent_text": "#9cc6f0",
            "on_accent": "#ffffff",
            "chip": "#262b33",
            "ok": "#1f3a24",
            "ok_text": "#97C459",
        }


def _last_folder() -> str:
    try:
        from . import store as ui_store

        val = ui_store.settings().value(FOLDER_KEY, "")
        return val if isinstance(val, str) else ""
    except Exception:
        return ""


def _remember_folder(path: str | Path) -> None:
    try:
        from . import store as ui_store

        s = ui_store.settings()
        s.setValue(FOLDER_KEY, str(Path(path).parent))
        s.sync()
    except Exception:
        pass


def _rgba_to_pixmap(rgba: np.ndarray | None) -> QtGui.QPixmap | None:
    """Fast, memory-safe conversion of an (H, W, 3|4) uint8 array to QPixmap."""
    if rgba is None:
        return None
    arr = np.asarray(rgba)
    if arr.ndim == 2:
        arr = np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1)
    elif arr.ndim == 3 and arr.shape[2] == 3:
        alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
        arr = np.concatenate([arr.astype(np.uint8, copy=False), alpha], axis=-1)
    elif arr.ndim != 3 or arr.shape[2] < 4:
        return None
    buf = np.ascontiguousarray(arr[..., :4], dtype=np.uint8)
    h, w = buf.shape[:2]
    if h <= 0 or w <= 0:
        return None
    qimg = QtGui.QImage(buf.data, w, h, w * 4, QtGui.QImage.Format_RGBA8888).copy()
    return QtGui.QPixmap.fromImage(qimg)


def _normalize_rgba(img: np.ndarray) -> np.ndarray:
    """Ensure contiguous (H, W, 4) uint8 RGBA."""
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating):
            mx = float(np.nanmax(arr)) if arr.size else 1.0
            scale = 255.0 if mx <= 1.0 else 1.0
            arr = np.clip(np.nan_to_num(arr) * scale, 0.0, 255.0).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 2:
        return np.ascontiguousarray(np.stack([arr, arr, arr, np.full_like(arr, 255)], axis=-1))
    if arr.ndim == 3 and arr.shape[2] == 3:
        alpha = np.full(arr.shape[:2] + (1,), 255, dtype=np.uint8)
        return np.ascontiguousarray(np.concatenate([arr, alpha], axis=-1))
    if arr.ndim == 3 and arr.shape[2] >= 4:
        return np.ascontiguousarray(arr[..., :4])
    raise ValueError(f"Unsupported image shape: {arr.shape}")


def _make_translation(dx: float, dy: float, dz: float) -> np.ndarray:
    m = np.eye(4, dtype=float)
    m[0, 3], m[1, 3], m[2, 3] = float(dx), float(dy), float(dz)
    return m


def _checker_pixmap(dark: bool = True) -> QtGui.QPixmap:
    tile = 16
    pm = QtGui.QPixmap(tile * 2, tile * 2)
    c1 = QtGui.QColor("#262b36") if dark else QtGui.QColor("#d4d9e2")
    c2 = QtGui.QColor("#333a48") if dark else QtGui.QColor("#eceff4")
    p = QtGui.QPainter(pm)
    p.fillRect(0, 0, tile * 2, tile * 2, c1)
    p.fillRect(tile, 0, tile, tile, c2)
    p.fillRect(0, tile, tile, tile, c2)
    p.end()
    return pm


def _clamp_crop(
    crop: tuple[float, float, float, float] | None,
    src_w: int,
    src_h: int,
    *,
    rotation_deg: float = 0.0,
) -> tuple[int, int, int, int] | None:
    if crop is None or src_w <= 0 or src_h <= 0:
        return None
    x0, y0, x1, y1 = (float(v) for v in crop)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    if abs(normalize_rotation_deg(rotation_deg)) <= 1e-6:
        ix0 = max(0, min(src_w - 1, int(round(x0))))
        iy0 = max(0, min(src_h - 1, int(round(y0))))
        ix1 = max(ix0 + 1, min(src_w, int(round(x1))))
        iy1 = max(iy0 + 1, min(src_h, int(round(y1))))
        if ix1 - ix0 < 2 or iy1 - iy0 < 2:
            return None
        return (ix0, iy0, ix1, iy1)
    cw = int(round(x1 - x0))
    ch = int(round(y1 - y0))
    if cw < 2 or ch < 2:
        return None
    max_dim = max(src_w, src_h) * 2
    cw = min(max_dim, cw)
    ch = min(max_dim, ch)
    cx = max(0.0, min(float(src_w), 0.5 * (x0 + x1)))
    cy = max(0.0, min(float(src_h), 0.5 * (y0 + y1)))
    ix0 = int(round(cx - 0.5 * cw))
    iy0 = int(round(cy - 0.5 * ch))
    return (ix0, iy0, ix0 + cw, iy0 + ch)


class TiffCanvasWidget(QtWidgets.QWidget):
    """Interactive Photoshop-style preview canvas for TIFF / GeoTIFF editing."""

    cropChanged = QtCore.Signal(object)          # (x0, y0, x1, y1) | None in source pixels
    polygonAdded = QtCore.Signal(str, object)    # ("keep" | "erase", [(x, y), ...])
    zoomChanged = QtCore.Signal(float)
    cursorMoved = QtCore.Signal(int, int)        # (sx, sy) or (-1, -1)
    rotationChanged = QtCore.Signal(float)       # degrees in (-180, 180]
    scaleChanged = QtCore.Signal(float, float)   # (scale_x, scale_y) in [0.25, 4.0]

    def __init__(self, parent: QtWidgets.QWidget | None = None, *, dark: bool = True):
        super().__init__(parent)
        self.setObjectName("TiffCanvasWidget")
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setMinimumSize(420, 340)

        self._dark = bool(dark)
        self._checker = _checker_pixmap(dark=True)

        self._src_w: int = 0
        self._src_h: int = 0
        self._before_pm: QtGui.QPixmap | None = None
        self._after_pm: QtGui.QPixmap | None = None

        self._zoom: float = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        self._fit_pending: bool = False

        self._tool: str = "pan"
        self._split_enabled: bool = False
        self._split_pos: float = 0.5
        self._dragging_split: bool = False

        self._panning: bool = False
        self._pan_start_widget = QtCore.QPointF()
        self._pan_start_offset = QtCore.QPointF()

        self._crop_box: tuple[int, int, int, int] | None = None
        self._crop_drag_mode: str | None = None  # "new", "move", "rotate", or handle ("tl","t","tr","r","br","b","bl","l")
        self._crop_anchor_src = QtCore.QPointF()
        self._crop_draft: tuple[float, float, float, float] | None = None
        self._drag_init: dict[str, Any] | None = None

        # Rotation & Scale transform state
        self._rotation_deg: float = 0.0
        self._scale_x: float = 1.0
        self._scale_y: float = 1.0
        self._lock_aspect: bool = True
        self._xform_drag_mode: str | None = None  # "rotate" or "scale_<handle>"

        self._committed_polys: list[tuple[str, list[tuple[float, float]]]] = []
        self._draft_poly: list[tuple[float, float]] = []
        self._hover_src: tuple[float, float] | None = None
        self._cursor_px: tuple[int, int] = (-1, -1)

    # ------------------------------------------------------------------ public API
    def set_images(
        self,
        before_rgba: np.ndarray | None,
        after_rgba: np.ndarray | None,
        src_size: tuple[int, int] | None = None,
        *,
        fit: bool = False,
    ) -> None:
        self._before_pm = _rgba_to_pixmap(before_rgba)
        self._after_pm = _rgba_to_pixmap(after_rgba)
        if src_size is not None and src_size[0] > 0 and src_size[1] > 0:
            self._src_w, self._src_h = int(src_size[0]), int(src_size[1])
        elif self._after_pm is not None:
            self._src_w, self._src_h = self._after_pm.width(), self._after_pm.height()
        elif self._before_pm is not None:
            self._src_w, self._src_h = self._before_pm.width(), self._before_pm.height()
        else:
            self._src_w, self._src_h = 0, 0
        if fit:
            if self.width() > 20 and self.height() > 20:
                self.fit_view()
                if not self.isVisible():
                    self._fit_pending = True
            else:
                self._fit_pending = True
        self.update()

    def set_after_image(self, after_rgba: np.ndarray | None) -> None:
        self._after_pm = _rgba_to_pixmap(after_rgba)
        self.update()

    def set_tool(self, mode: str) -> None:
        if mode not in ("pan", "crop", "transform", "keep_poly", "erase_poly"):
            return
        if self._tool != mode:
            self._draft_poly.clear()
            self._crop_drag_mode = None
            self._crop_draft = None
            self._xform_drag_mode = None
            self._drag_init = None
        self._tool = mode
        self._refresh_cursor()
        self.update()

    def tool(self) -> str:
        return self._tool

    def set_crop_box(self, crop_box: tuple[int, int, int, int] | None) -> None:
        self._crop_box = _clamp_crop(crop_box, self._src_w, self._src_h, rotation_deg=self._rotation_deg)
        self._crop_draft = None
        self.update()

    def crop_box(self) -> tuple[int, int, int, int] | None:
        return self._crop_box

    def set_rotation_deg(self, deg: float) -> None:
        val = normalize_rotation_deg(deg)
        changed = abs(val - self._rotation_deg) >= 1e-6
        self._rotation_deg = val
        if abs(val) <= 1e-6 and self._crop_box is not None and self._src_w > 0:
            clamped = _clamp_crop(self._crop_box, self._src_w, self._src_h, rotation_deg=0.0)
            if clamped != self._crop_box:
                self._crop_box = clamped
                changed = True
        if changed:
            self.update()

    def rotation_deg(self) -> float:
        return self._rotation_deg

    def set_scale_xy(self, sx: float, sy: float) -> None:
        raw_x = float(sx)
        raw_y = float(sy)
        if not math.isfinite(raw_x) or raw_x <= 0.0:
            raise ValueError(f"scale_x must be positive and finite, got {sx!r}")
        if not math.isfinite(raw_y) or raw_y <= 0.0:
            raise ValueError(f"scale_y must be positive and finite, got {sy!r}")
        nsx = float(max(0.25, min(4.0, raw_x)))
        nsy = float(max(0.25, min(4.0, raw_y)))
        if abs(nsx - self._scale_x) < 1e-6 and abs(nsy - self._scale_y) < 1e-6:
            return
        self._scale_x = nsx
        self._scale_y = nsy
        self.update()

    def scale_xy(self) -> tuple[float, float]:
        return (self._scale_x, self._scale_y)

    def set_lock_aspect(self, locked: bool) -> None:
        self._lock_aspect = bool(locked)

    def set_polygons(self, polygons: list[tuple[str, list[tuple[float, float]]]]) -> None:
        self._committed_polys = [(str(k), [(float(x), float(y)) for x, y in pts]) for k, pts in polygons]
        self.update()

    def clear_draft(self) -> None:
        self._draft_poly.clear()
        self._crop_drag_mode = None
        self._crop_draft = None
        self._xform_drag_mode = None
        self._drag_init = None
        self.update()

    def set_split_enabled(self, enabled: bool) -> None:
        self._split_enabled = bool(enabled)
        self.update()

    def split_enabled(self) -> bool:
        return self._split_enabled

    def set_split_position(self, pos: float) -> None:
        self._split_pos = float(max(0.02, min(0.98, pos)))
        self.update()

    def zoom(self) -> float:
        return self._zoom

    def set_zoom(self, zoom: float, anchor: QtCore.QPointF | None = None) -> None:
        if self._src_w <= 0 or self._src_h <= 0:
            return
        new_z = float(max(0.05, min(32.0, zoom)))
        if abs(new_z - self._zoom) < 1e-6:
            return
        if anchor is None:
            anchor = QtCore.QPointF(self.width() * 0.5, self.height() * 0.5)
        sx, sy = self.widget_to_src(anchor.x(), anchor.y())
        self._zoom = new_z
        p0 = self._src_to_widget_raw(sx, sy, new_z, QtCore.QPointF(0.0, 0.0))
        self._pan = QtCore.QPointF(anchor.x() - p0.x(), anchor.y() - p0.y())
        self.zoomChanged.emit(self._zoom)
        self.update()

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom * 1.25)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom / 1.25)

    def fit_view(self) -> None:
        if self._src_w <= 0 or self._src_h <= 0:
            return
        pad = 36.0 if (self._tool == "transform" or self._crop_box is not None) else 28.0
        avail_w = max(40.0, self.width() - pad * 2.0)
        avail_h = max(40.0, self.height() - pad * 2.0)
        if self._use_full_xform():
            c_pts = [
                self._src_to_widget_raw(x, y, 1.0, QtCore.QPointF(0.0, 0.0))
                for x, y in ((0.0, 0.0), (float(self._src_w), 0.0), (float(self._src_w), float(self._src_h)), (0.0, float(self._src_h)))
            ]
            min_x = min(pt.x() for pt in c_pts)
            max_x = max(pt.x() for pt in c_pts)
            min_y = min(pt.y() for pt in c_pts)
            max_y = max(pt.y() for pt in c_pts)
            bw = max(1.0, max_x - min_x)
            bh = max(1.0, max_y - min_y)
            self._zoom = float(max(0.05, min(32.0, min(avail_w / bw, avail_h / bh))))
            cx_u = 0.5 * (min_x + max_x) * self._zoom
            cy_u = 0.5 * (min_y + max_y) * self._zoom
            self._pan = QtCore.QPointF(self.width() * 0.5 - cx_u, self.height() * 0.5 - cy_u)
        else:
            self._zoom = float(max(0.05, min(32.0, min(avail_w / self._src_w, avail_h / self._src_h))))
            img_w = self._src_w * self._zoom
            img_h = self._src_h * self._zoom
            self._pan = QtCore.QPointF((self.width() - img_w) * 0.5, (self.height() - img_h) * 0.5)
        self._fit_pending = False
        self.zoomChanged.emit(self._zoom)
        self.update()

    def _use_full_xform(self) -> bool:
        return (
            self._crop_box is None
            and self._crop_draft is None
            and (
                abs(self._rotation_deg) > 1e-5
                or abs(self._scale_x - 1.0) > 1e-5
                or abs(self._scale_y - 1.0) > 1e-5
            )
        )

    def _src_to_widget_raw(self, sx: float, sy: float, zoom: float, pan: QtCore.QPointF) -> QtCore.QPointF:
        if not self._use_full_xform():
            return QtCore.QPointF(pan.x() + sx * zoom, pan.y() + sy * zoom)
        cx = 0.5 * float(self._src_w)
        cy = 0.5 * float(self._src_h)
        dx = (sx - cx) * self._scale_x
        dy = (sy - cy) * self._scale_y
        rad = math.radians(self._rotation_deg)
        c_val = math.cos(rad)
        s_val = math.sin(rad)
        rx = dx * c_val - dy * s_val
        ry = dx * s_val + dy * c_val
        return QtCore.QPointF(pan.x() + (cx + rx) * zoom, pan.y() + (cy + ry) * zoom)

    def src_to_widget(self, sx: float, sy: float) -> QtCore.QPointF:
        return self._src_to_widget_raw(sx, sy, self._zoom, self._pan)

    def widget_to_src(self, wx: float, wy: float) -> tuple[float, float]:
        z = self._zoom if self._zoom > 1e-9 else 1.0
        ux = (wx - self._pan.x()) / z
        uy = (wy - self._pan.y()) / z
        if not self._use_full_xform():
            return (ux, uy)
        cx = 0.5 * float(self._src_w)
        cy = 0.5 * float(self._src_h)
        rx = ux - cx
        ry = uy - cy
        rad = math.radians(self._rotation_deg)
        c_val = math.cos(rad)
        s_val = math.sin(rad)
        dx = rx * c_val + ry * s_val
        dy = -rx * s_val + ry * c_val
        return (cx + dx / max(1e-6, self._scale_x), cy + dy / max(1e-6, self._scale_y))

    # ------------------------------------------------------------------ internals
    def _image_rect_widget(self) -> QtCore.QRectF:
        if self._src_w <= 0 or self._src_h <= 0:
            return QtCore.QRectF()
        return QtCore.QRectF(
            self._pan.x(),
            self._pan.y(),
            self._src_w * self._zoom,
            self._src_h * self._zoom,
        )

    def _visual_bounds_widget(self) -> QtCore.QRectF:
        if self._src_w <= 0 or self._src_h <= 0:
            return QtCore.QRectF()
        if not self._use_full_xform():
            return self._image_rect_widget()
        pts = [
            self.src_to_widget(x, y)
            for x, y in ((0.0, 0.0), (float(self._src_w), 0.0), (float(self._src_w), float(self._src_h)), (0.0, float(self._src_h)))
        ]
        xs = [pt.x() for pt in pts]
        ys = [pt.y() for pt in pts]
        return QtCore.QRectF(min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys))

    def _active_crop_rect_src(self) -> tuple[float, float, float, float] | None:
        if self._crop_draft is not None:
            x0, y0, x1, y1 = self._crop_draft
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if self._crop_box is not None:
            return tuple(float(v) for v in self._crop_box)
        return None

    @staticmethod
    def _crop_basis(rot_deg: float) -> tuple[float, float, float, float]:
        rad = math.radians(rot_deg)
        c_val = math.cos(rad)
        s_val = math.sin(rad)
        return (c_val, s_val, -s_val, c_val)

    def _oriented_box_corners_src(
        self,
        box: tuple[float, float, float, float],
        rot_deg: float | None = None,
    ) -> list[tuple[float, float]]:
        x0, y0, x1, y1 = box
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        hw = 0.5 * (x1 - x0)
        hh = 0.5 * (y1 - y0)
        ux, uy, vx, vy = self._crop_basis(self._rotation_deg if rot_deg is None else rot_deg)
        return [
            (cx - hw * ux - hh * vx, cy - hw * uy - hh * vy),  # UL
            (cx + hw * ux - hh * vx, cy + hw * uy - hh * vy),  # UR
            (cx + hw * ux + hh * vx, cy + hw * uy + hh * vy),  # LR
            (cx - hw * ux + hh * vx, cy - hw * uy + hh * vy),  # LL
        ]

    def _crop_handle_points(self, box: tuple[float, float, float, float]) -> dict[str, QtCore.QPointF]:
        x0, y0, x1, y1 = box
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        hw = 0.5 * (x1 - x0)
        hh = 0.5 * (y1 - y0)
        ux, uy, vx, vy = self._crop_basis(self._rotation_deg)

        def _pt(du: float, dv: float) -> QtCore.QPointF:
            return self.src_to_widget(cx + du * ux + dv * vx, cy + du * uy + dv * vy)

        t_pt = _pt(0.0, -hh)
        rot_pt = QtCore.QPointF(t_pt.x() - vx * _ROTATE_STEM_PX, t_pt.y() - vy * _ROTATE_STEM_PX)
        return {
            "tl": _pt(-hw, -hh),
            "t": t_pt,
            "tr": _pt(hw, -hh),
            "r": _pt(hw, 0.0),
            "br": _pt(hw, hh),
            "b": _pt(0.0, hh),
            "bl": _pt(-hw, hh),
            "l": _pt(-hw, 0.0),
            "rotate": rot_pt,
        }

    def _full_xform_handle_points(self) -> dict[str, QtCore.QPointF]:
        w = float(self._src_w)
        h = float(self._src_h)
        t_pt = self.src_to_widget(0.5 * w, 0.0)
        rad = math.radians(self._rotation_deg)
        # Outward normal from rotated top edge in screen coords is (sin(theta), -cos(theta))
        nx, ny = math.sin(rad), -math.cos(rad)
        rot_pt = QtCore.QPointF(t_pt.x() + nx * _ROTATE_STEM_PX, t_pt.y() + ny * _ROTATE_STEM_PX)
        return {
            "tl": self.src_to_widget(0.0, 0.0),
            "t": t_pt,
            "tr": self.src_to_widget(w, 0.0),
            "r": self.src_to_widget(w, 0.5 * h),
            "br": self.src_to_widget(w, h),
            "b": self.src_to_widget(0.5 * w, h),
            "bl": self.src_to_widget(0.0, h),
            "l": self.src_to_widget(0.0, 0.5 * h),
            "rotate": rot_pt,
        }

    def _point_in_oriented_box(self, box: tuple[float, float, float, float], sx: float, sy: float) -> bool:
        x0, y0, x1, y1 = box
        cx = 0.5 * (x0 + x1)
        cy = 0.5 * (y0 + y1)
        hw = 0.5 * (x1 - x0)
        hh = 0.5 * (y1 - y0)
        ux, uy, vx, vy = self._crop_basis(self._rotation_deg)
        dx = sx - cx
        dy = sy - cy
        pu = dx * ux + dy * uy
        pv = dx * vx + dy * vy
        return abs(pu) <= hw and abs(pv) <= hh

    def _hit_crop_handle(self, pos: QtCore.QPointF) -> str | None:
        box = self._active_crop_rect_src()
        if box is None:
            return None
        pts = self._crop_handle_points(box)
        rot_pt = pts["rotate"]
        if math.hypot(pos.x() - rot_pt.x(), pos.y() - rot_pt.y()) <= _ROTATE_HIT_R:
            return "rotate"
        for key in ("tl", "t", "tr", "r", "br", "b", "bl", "l"):
            pt = pts[key]
            if math.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= _HANDLE_RADIUS + 4.5:
                return key
        return None

    def _hit_full_xform_handle(self, pos: QtCore.QPointF) -> str | None:
        if self._src_w <= 0 or self._src_h <= 0:
            return None
        pts = self._full_xform_handle_points()
        rot_pt = pts["rotate"]
        if math.hypot(pos.x() - rot_pt.x(), pos.y() - rot_pt.y()) <= _ROTATE_HIT_R:
            return "rotate"
        for key in ("tl", "t", "tr", "r", "br", "b", "bl", "l"):
            pt = pts[key]
            if math.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= _HANDLE_RADIUS + 5.0:
                return key
        return None

    def _hit_split_line(self, pos: QtCore.QPointF) -> bool:
        if not self._split_enabled or self._src_w <= 0:
            return False
        rect = self._visual_bounds_widget()
        sx = rect.left() + rect.width() * self._split_pos
        return abs(pos.x() - sx) <= _SPLIT_HIT_PX and (rect.top() - 18.0 <= pos.y() <= rect.bottom() + 18.0)

    def _clamp_src(self, sx: float, sy: float) -> tuple[float, float]:
        return (
            float(max(0.0, min(float(self._src_w), sx))),
            float(max(0.0, min(float(self._src_h), sy))),
        )

    @staticmethod
    def _resize_cursor_for_handle(handle: str, rot_deg: float) -> Qt.CursorShape:
        base_deg = {
            "l": 0.0,
            "r": 0.0,
            "tl": 45.0,
            "br": 45.0,
            "t": 90.0,
            "b": 90.0,
            "tr": 135.0,
            "bl": 135.0,
        }.get(handle, 0.0)
        ang = (base_deg + rot_deg) % 180.0
        if ang < 22.5 or ang >= 157.5:
            return Qt.SizeHorCursor
        if ang < 67.5:
            return Qt.SizeFDiagCursor
        if ang < 112.5:
            return Qt.SizeVerCursor
        return Qt.SizeBDiagCursor

    def _refresh_cursor(self, pos: QtCore.QPointF | None = None) -> None:
        if self._panning:
            self.setCursor(Qt.ClosedHandCursor)
            return
        if self._dragging_split or (pos is not None and self._hit_split_line(pos)):
            self.setCursor(Qt.SplitHCursor)
            return
        if self._crop_drag_mode == "rotate" or self._xform_drag_mode == "rotate":
            self.setCursor(_rotate_cursor())
            return
        if self._crop_drag_mode == "move":
            self.setCursor(Qt.SizeAllCursor)
            return
        if self._tool in ("crop", "transform") and pos is not None:
            box = self._active_crop_rect_src()
            if box is not None:
                h = self._hit_crop_handle(pos)
                if h == "rotate":
                    self.setCursor(_rotate_cursor())
                    return
                if h is not None:
                    self.setCursor(self._resize_cursor_for_handle(h, self._rotation_deg))
                    return
                sx, sy = self.widget_to_src(pos.x(), pos.y())
                if self._point_in_oriented_box(box, sx, sy):
                    self.setCursor(Qt.SizeAllCursor)
                    return
                if self._tool == "transform":
                    self.setCursor(_rotate_cursor())
                    return
            elif self._tool == "transform":
                h = self._hit_full_xform_handle(pos)
                if h == "rotate":
                    self.setCursor(_rotate_cursor())
                    return
                if h is not None:
                    self.setCursor(self._resize_cursor_for_handle(h, self._rotation_deg))
                    return
                self.setCursor(_rotate_cursor())
                return
        if self._tool == "pan":
            self.setCursor(Qt.OpenHandCursor)
        elif self._tool == "transform":
            self.setCursor(_rotate_cursor())
        else:
            self.setCursor(Qt.CrossCursor)

    def _finish_draft_polygon(self) -> None:
        if len(self._draft_poly) >= 3:
            kind = "keep" if self._tool == "keep_poly" else "erase"
            pts = [(float(x), float(y)) for x, y in self._draft_poly]
            self._draft_poly.clear()
            self.polygonAdded.emit(kind, pts)
        else:
            self._draft_poly.clear()
        self.update()

    # ------------------------------------------------------------------ Qt events
    def showEvent(self, event: QtGui.QShowEvent) -> None:
        super().showEvent(event)
        if self._fit_pending and self._src_w > 0 and self.width() > 20 and self.height() > 20:
            self.fit_view()

    def resizeEvent(self, event: QtGui.QResizeEvent) -> None:
        super().resizeEvent(event)
        if self._fit_pending and self._src_w > 0 and self.width() > 20 and self.height() > 20:
            self.fit_view()

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self._src_w <= 0:
            return
        delta = event.angleDelta().y()
        if delta == 0:
            return
        factor = 1.18 if delta > 0 else (1.0 / 1.18)
        self.set_zoom(self._zoom * factor, anchor=event.position())
        event.accept()

    def _start_crop_rotate(self, pos: QtCore.QPointF) -> None:
        assert self._crop_box is not None
        x0, y0, x1, y1 = (float(v) for v in self._crop_box)
        cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        c_w = self.src_to_widget(cx, cy)
        ang0 = math.degrees(math.atan2(pos.y() - c_w.y(), pos.x() - c_w.x()))
        self._crop_drag_mode = "rotate"
        self._crop_draft = (x0, y0, x1, y1)
        self._drag_init = {
            "cx_w": c_w.x(),
            "cy_w": c_w.y(),
            "ang0": ang0,
            "rot0": self._rotation_deg,
        }
        self._refresh_cursor(pos)

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.position()
        self.setFocus(Qt.MouseFocusReason)
        if self._src_w <= 0:
            return

        # Right-click closes polygon in polygon tools
        if event.button() == Qt.RightButton:
            if self._tool in ("keep_poly", "erase_poly") and self._draft_poly:
                self._finish_draft_polygon()
                event.accept()
                return
            return

        # Middle-mouse drag pans in any mode
        if event.button() == Qt.MiddleButton:
            self._panning = True
            self._pan_start_widget = pos
            self._pan_start_offset = QtCore.QPointF(self._pan)
            self._refresh_cursor(pos)
            event.accept()
            return

        if event.button() != Qt.LeftButton:
            return

        # Before/After wipe bar has priority when grabbed
        if self._hit_split_line(pos):
            self._dragging_split = True
            self._refresh_cursor(pos)
            event.accept()
            return

        if self._tool == "pan":
            self._panning = True
            self._pan_start_widget = pos
            self._pan_start_offset = QtCore.QPointF(self._pan)
            self._refresh_cursor(pos)
            event.accept()
            return

        raw_sx, raw_sy = self.widget_to_src(pos.x(), pos.y())
        sx, sy = self._clamp_src(raw_sx, raw_sy)

        # ---- Oriented Crop & Rotate/Resize handling (active in BOTH "crop" and "transform" tools when crop exists)
        if self._tool in ("crop", "transform") and self._crop_box is not None:
            h = self._hit_crop_handle(pos)
            x0, y0, x1, y1 = (float(v) for v in self._crop_box)
            cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
            hw, hh = 0.5 * (x1 - x0), 0.5 * (y1 - y0)
            if h == "rotate":
                self._start_crop_rotate(pos)
                self.update()
                event.accept()
                return
            if h is not None:
                ux, uy, vx, vy = self._crop_basis(self._rotation_deg)
                self._crop_drag_mode = h
                self._crop_draft = (x0, y0, x1, y1)
                self._drag_init = {
                    "cx": cx,
                    "cy": cy,
                    "hw": hw,
                    "hh": hh,
                    "ux": ux,
                    "uy": uy,
                    "vx": vx,
                    "vy": vy,
                }
                self._refresh_cursor(pos)
                self.update()
                event.accept()
                return
            if self._point_in_oriented_box((x0, y0, x1, y1), raw_sx, raw_sy):
                self._crop_drag_mode = "move"
                self._crop_draft = (x0, y0, x1, y1)
                self._drag_init = {
                    "box": (x0, y0, x1, y1),
                    "start_sx": raw_sx,
                    "start_sy": raw_sy,
                }
                self._refresh_cursor(pos)
                self.update()
                event.accept()
                return
            if self._tool == "transform":
                # Dragging anywhere outside the crop box in Rotate/Scale tool rotates freely!
                self._start_crop_rotate(pos)
                self.update()
                event.accept()
                return

        if self._tool == "crop":
            ux, uy, vx, vy = self._crop_basis(self._rotation_deg)
            self._crop_drag_mode = "new"
            self._crop_anchor_src = QtCore.QPointF(sx, sy)
            self._crop_draft = (sx, sy, sx, sy)
            self._drag_init = {"ux": ux, "uy": uy, "vx": vx, "vy": vy}
            self.update()
            event.accept()
            return

        # ---- Full-Image Interactive Rotate & Scale (when crop_box is None and tool == "transform")
        if self._tool == "transform" and self._crop_box is None:
            h = self._hit_full_xform_handle(pos)
            center_w = self.src_to_widget(0.5 * float(self._src_w), 0.5 * float(self._src_h))
            if h is not None and h != "rotate":
                self._xform_drag_mode = f"scale_{h}"
                self._drag_init = {
                    "cx_w": center_w.x(),
                    "cy_w": center_w.y(),
                    "rot": self._rotation_deg,
                    "sx0": self._scale_x,
                    "sy0": self._scale_y,
                }
            else:
                ang0 = math.degrees(math.atan2(pos.y() - center_w.y(), pos.x() - center_w.x()))
                self._xform_drag_mode = "rotate"
                self._drag_init = {
                    "cx_w": center_w.x(),
                    "cy_w": center_w.y(),
                    "ang0": ang0,
                    "rot0": self._rotation_deg,
                }
            self._refresh_cursor(pos)
            self.update()
            event.accept()
            return

        if self._tool in ("keep_poly", "erase_poly"):
            # Snap-close if clicking near first vertex with >= 3 points
            if len(self._draft_poly) >= 3:
                p0 = self.src_to_widget(self._draft_poly[0][0], self._draft_poly[0][1])
                if math.hypot(pos.x() - p0.x(), pos.y() - p0.y()) <= _POLY_CLOSE_PX:
                    self._finish_draft_polygon()
                    event.accept()
                    return
            self._draft_poly.append((sx, sy))
            self.update()
            event.accept()

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        pos = event.position()
        if self._src_w > 0:
            raw_sx, raw_sy = self.widget_to_src(pos.x(), pos.y())
            self._hover_src = self._clamp_src(raw_sx, raw_sy)
            if 0.0 <= raw_sx < self._src_w and 0.0 <= raw_sy < self._src_h:
                px = (int(raw_sx), int(raw_sy))
            else:
                px = (-1, -1)
            if px != self._cursor_px:
                self._cursor_px = px
                self.cursorMoved.emit(px[0], px[1])

        if self._dragging_split:
            rect = self._visual_bounds_widget()
            if rect.width() > 1.0:
                self._split_pos = float(max(0.02, min(0.98, (pos.x() - rect.left()) / rect.width())))
            self.update()
            event.accept()
            return

        if self._panning:
            delta = pos - self._pan_start_widget
            self._pan = self._pan_start_offset + delta
            self.update()
            event.accept()
            return

        # ---- Full-Image Transform Drag (Rotate / Scale)
        if self._xform_drag_mode is not None and self._drag_init is not None and self._src_w > 0:
            init = self._drag_init
            if self._xform_drag_mode == "rotate":
                ang = math.degrees(math.atan2(pos.y() - init["cy_w"], pos.x() - init["cx_w"]))
                new_rot = normalize_rotation_deg(init["rot0"] + (ang - init["ang0"]))
                if event.modifiers() & Qt.ShiftModifier:
                    new_rot = normalize_rotation_deg(round(new_rot / 15.0) * 15.0)
                else:
                    new_rot = round(new_rot, 1)
                self._rotation_deg = new_rot
                self.rotationChanged.emit(self._rotation_deg)
            elif self._xform_drag_mode.startswith("scale_"):
                handle = self._xform_drag_mode[6:]
                dx_w = (pos.x() - init["cx_w"]) / max(1e-6, self._zoom)
                dy_w = (pos.y() - init["cy_w"]) / max(1e-6, self._zoom)
                rad = math.radians(init["rot"])
                c_val, s_val = math.cos(rad), math.sin(rad)
                # Project widget offset into the rotated image's local axes
                loc_x = abs(dx_w * c_val + dy_w * s_val)
                loc_y = abs(-dx_w * s_val + dy_w * c_val)
                half_w = max(1.0, 0.5 * float(self._src_w))
                half_h = max(1.0, 0.5 * float(self._src_h))
                cand_x = float(max(0.25, min(4.0, loc_x / half_w)))
                cand_y = float(max(0.25, min(4.0, loc_y / half_h)))
                has_x = "l" in handle or "r" in handle
                has_y = "t" in handle or "b" in handle
                if self._lock_aspect:
                    if has_x and has_y:
                        # Uniform corner scale matched to dominant pointer ratio
                        orig_diag = math.hypot(half_w, half_h)
                        cur_diag = math.hypot(loc_x, loc_y)
                        u_scale = float(max(0.25, min(4.0, cur_diag / max(1.0, orig_diag))))
                    elif has_x:
                        u_scale = cand_x
                    else:
                        u_scale = cand_y
                    nsx = nsy = round(u_scale, 3)
                else:
                    nsx = round(cand_x, 3) if has_x else init["sx0"]
                    nsy = round(cand_y, 3) if has_y else init["sy0"]
                self._scale_x = nsx
                self._scale_y = nsy
                self.scaleChanged.emit(self._scale_x, self._scale_y)
            self.update()
            event.accept()
            return

        # ---- Oriented Crop Drag (New / Move / Rotate / 8 Rotated Resize Handles)
        if self._crop_drag_mode is not None and self._src_w > 0:
            raw_sx, raw_sy = self.widget_to_src(pos.x(), pos.y())
            if self._crop_drag_mode == "rotate" and self._drag_init is not None:
                init = self._drag_init
                ang = math.degrees(math.atan2(pos.y() - init["cy_w"], pos.x() - init["cx_w"]))
                new_rot = normalize_rotation_deg(init["rot0"] + (ang - init["ang0"]))
                if event.modifiers() & Qt.ShiftModifier:
                    new_rot = normalize_rotation_deg(round(new_rot / 15.0) * 15.0)
                else:
                    new_rot = round(new_rot, 1)
                self._rotation_deg = new_rot
                self.rotationChanged.emit(self._rotation_deg)
                self.update()
                event.accept()
                return
            if self._crop_drag_mode == "move" and self._drag_init is not None:
                init = self._drag_init
                x0, y0, x1, y1 = init["box"]
                dx = raw_sx - init["start_sx"]
                dy = raw_sy - init["start_sy"]
                cw, ch = x1 - x0, y1 - y0
                if abs(self._rotation_deg) <= 1e-6:
                    nx0 = max(0.0, min(float(self._src_w) - cw, x0 + dx))
                    ny0 = max(0.0, min(float(self._src_h) - ch, y0 + dy))
                else:
                    cx = max(0.0, min(float(self._src_w), 0.5 * (x0 + x1) + dx))
                    cy = max(0.0, min(float(self._src_h), 0.5 * (y0 + y1) + dy))
                    nx0 = cx - 0.5 * cw
                    ny0 = cy - 0.5 * ch
                self._crop_draft = (nx0, ny0, nx0 + cw, ny0 + ch)
                self.update()
                event.accept()
                return
            if self._crop_drag_mode == "new":
                sx, sy = self._clamp_src(raw_sx, raw_sy)
                ax, ay = self._crop_anchor_src.x(), self._crop_anchor_src.y()
                if abs(self._rotation_deg) <= 1e-6 or self._drag_init is None:
                    self._crop_draft = (min(ax, sx), min(ay, sy), max(ax, sx), max(ay, sy))
                else:
                    init = self._drag_init
                    du = (sx - ax) * init["ux"] + (sy - ay) * init["uy"]
                    dv = (sx - ax) * init["vx"] + (sy - ay) * init["vy"]
                    cx = ax + 0.5 * (du * init["ux"] + dv * init["vx"])
                    cy = ay + 0.5 * (du * init["uy"] + dv * init["vy"])
                    hw = 0.5 * abs(du)
                    hh = 0.5 * abs(dv)
                    self._crop_draft = (cx - hw, cy - hh, cx + hw, cy + hh)
                self.update()
                event.accept()
                return
            if self._drag_init is not None:
                init = self._drag_init
                m = self._crop_drag_mode
                if abs(self._rotation_deg) <= 1e-6:
                    sx, sy = self._clamp_src(raw_sx, raw_sy)
                else:
                    sx, sy = raw_sx, raw_sy
                dx = sx - init["cx"]
                dy = sy - init["cy"]
                pu = dx * init["ux"] + dy * init["uy"]
                pv = dx * init["vx"] + dy * init["vy"]
                u_min, u_max = -init["hw"], init["hw"]
                v_min, v_max = -init["hh"], init["hh"]
                min_span = 4.0
                if "l" in m:
                    u_min = min(pu, u_max - min_span)
                if "r" in m:
                    u_max = max(pu, u_min + min_span)
                if "t" in m:
                    v_min = min(pv, v_max - min_span)
                if "b" in m:
                    v_max = max(pv, v_min + min_span)
                du_c = 0.5 * (u_min + u_max)
                dv_c = 0.5 * (v_min + v_max)
                ncx = init["cx"] + du_c * init["ux"] + dv_c * init["vx"]
                ncy = init["cy"] + du_c * init["uy"] + dv_c * init["vy"]
                nhw = 0.5 * (u_max - u_min)
                nhh = 0.5 * (v_max - v_min)
                self._crop_draft = (ncx - nhw, ncy - nhh, ncx + nhw, ncy + nhh)
            self.update()
            event.accept()
            return

        self._refresh_cursor(pos)
        if self._draft_poly or self._src_w > 0:
            self.update()

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() in (Qt.MiddleButton, Qt.LeftButton) and self._panning:
            self._panning = False
            self._refresh_cursor(event.position())
            event.accept()
            return

        if event.button() == Qt.LeftButton and self._dragging_split:
            self._dragging_split = False
            self._refresh_cursor(event.position())
            event.accept()
            return

        if event.button() == Qt.LeftButton and self._xform_drag_mode is not None:
            self._xform_drag_mode = None
            self._drag_init = None
            self._refresh_cursor(event.position())
            self.update()
            event.accept()
            return

        if event.button() == Qt.LeftButton and self._crop_drag_mode is not None:
            mode = self._crop_drag_mode
            draft = self._crop_draft
            self._crop_drag_mode = None
            self._crop_draft = None
            self._drag_init = None
            if mode != "rotate":
                clamped = _clamp_crop(draft, self._src_w, self._src_h, rotation_deg=self._rotation_deg)
                if clamped is not None:
                    self._crop_box = clamped
                    self.cropChanged.emit(self._crop_box)
            elif abs(self._rotation_deg) <= 1e-6 and self._crop_box is not None:
                clamped = _clamp_crop(self._crop_box, self._src_w, self._src_h, rotation_deg=0.0)
                if clamped is not None and clamped != self._crop_box:
                    self._crop_box = clamped
                    self.cropChanged.emit(self._crop_box)
            self._refresh_cursor(event.position())
            self.update()
            event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton:
            pos = event.position()
            # Double-clicking the rotate handle resets rotation cleanly to 0.0°
            if self._tool in ("crop", "transform"):
                if self._crop_box is not None and self._hit_crop_handle(pos) == "rotate":
                    self._rotation_deg = 0.0
                    clamped = _clamp_crop(self._crop_box, self._src_w, self._src_h, rotation_deg=0.0)
                    crop_changed = clamped is not None and clamped != self._crop_box
                    if crop_changed:
                        self._crop_box = clamped
                    self.rotationChanged.emit(0.0)
                    if crop_changed:
                        self.cropChanged.emit(self._crop_box)
                    self.update()
                    event.accept()
                    return
                if self._crop_box is None and self._tool == "transform" and self._hit_full_xform_handle(pos) == "rotate":
                    self._rotation_deg = 0.0
                    self.rotationChanged.emit(0.0)
                    self.update()
                    event.accept()
                    return
            if self._tool in ("keep_poly", "erase_poly"):
                # Remove duplicate vertex added by the second click of double-click if very close
                if len(self._draft_poly) >= 4:
                    a, b = self._draft_poly[-1], self._draft_poly[-2]
                    if math.hypot(a[0] - b[0], a[1] - b[1]) * self._zoom < 4.0:
                        self._draft_poly.pop()
                if len(self._draft_poly) >= 3:
                    self._finish_draft_polygon()
                    event.accept()
                    return
        super().mouseDoubleClickEvent(event)

    def keyPressEvent(self, event: QtGui.QKeyEvent) -> None:
        if event.key() == Qt.Key_Escape:
            if self._draft_poly or self._crop_drag_mode is not None or self._xform_drag_mode is not None:
                self.clear_draft()
                event.accept()
                return
        elif event.key() in (Qt.Key_Backspace, Qt.Key_Delete):
            if self._draft_poly:
                self._draft_poly.pop()
                self.update()
                event.accept()
                return
        elif event.key() in (Qt.Key_Return, Qt.Key_Enter):
            if self._tool in ("keep_poly", "erase_poly") and len(self._draft_poly) >= 3:
                self._finish_draft_polygon()
                event.accept()
                return
        super().keyPressEvent(event)

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self._cursor_px = (-1, -1)
        self.cursorMoved.emit(-1, -1)
        self.update()
        super().leaveEvent(event)

    # ------------------------------------------------------------------ painting
    def _apply_full_xform_painter(self, p: QtGui.QPainter, img_rect: QtCore.QRectF) -> None:
        if self._use_full_xform():
            c = img_rect.center()
            p.translate(c)
            p.rotate(self._rotation_deg)
            p.scale(self._scale_x, self._scale_y)
            p.translate(-c)

    def paintEvent(self, event: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing, True)

        # Deep Photoshop-style studio viewport backdrop
        p.fillRect(self.rect(), QtGui.QColor("#11141b"))

        # Subtle viewport frame border
        p.setPen(QtGui.QPen(QtGui.QColor("#232936"), 1.0))
        p.drawRect(self.rect().adjusted(0, 0, -1, -1))

        if self._after_pm is None and self._before_pm is None:
            self._paint_empty_state(p)
            return

        img_rect = self._image_rect_widget()
        if img_rect.isEmpty():
            return
        vis_rect = self._visual_bounds_widget()

        # Soft drop shadow + checkerboard transparency clipped to (optionally rotated/scaled) image quad
        p.save()
        self._apply_full_xform_painter(p, img_rect)
        shadow_rect = img_rect.adjusted(-2, -2, 4, 5)
        p.fillRect(shadow_rect, QtGui.QColor(0, 0, 0, 95))
        p.setClipRect(img_rect)
        p.fillRect(img_rect, QtGui.QBrush(self._checker))
        p.restore()

        # Draw image(s): crisp nearest-neighbor when zoomed deep into fine pixels, smooth otherwise
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, self._zoom < 3.5 or self._use_full_xform())
        after_pm = self._after_pm or self._before_pm
        before_pm = self._before_pm or self._after_pm

        if self._split_enabled and before_pm is not None and after_pm is not None:
            split_x = vis_rect.left() + vis_rect.width() * self._split_pos
            left_clip = QtCore.QRectF(vis_rect.left() - 2.0, vis_rect.top() - 2.0, max(0.0, split_x - (vis_rect.left() - 2.0)), vis_rect.height() + 4.0)
            right_clip = QtCore.QRectF(split_x, vis_rect.top() - 2.0, max(0.0, (vis_rect.right() + 2.0) - split_x), vis_rect.height() + 4.0)

            p.save()
            p.setClipRect(left_clip)
            self._apply_full_xform_painter(p, img_rect)
            p.drawPixmap(img_rect, before_pm, QtCore.QRectF(before_pm.rect()))
            p.restore()

            p.save()
            p.setClipRect(right_clip)
            self._apply_full_xform_painter(p, img_rect)
            p.drawPixmap(img_rect, after_pm, QtCore.QRectF(after_pm.rect()))
            p.restore()
        elif after_pm is not None:
            p.save()
            self._apply_full_xform_painter(p, img_rect)
            p.drawPixmap(img_rect, after_pm, QtCore.QRectF(after_pm.rect()))
            p.restore()

        # Subtle crisp image frame
        p.save()
        self._apply_full_xform_painter(p, img_rect)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 36), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawRect(img_rect)
        p.restore()

        # Committed polygon mask outlines
        self._paint_committed_polygons(p)

        # Oriented crop box overlay OR full-image Rotate/Scale transform frame
        crop_src = self._active_crop_rect_src()
        if crop_src is not None:
            self._paint_crop_overlay(p, img_rect, crop_src)
        elif self._tool == "transform":
            self._paint_full_transform_overlay(p)

        # Active draft polygon
        if self._draft_poly:
            self._paint_draft_polygon(p)

        # Before / After vertical wipe bar & labels
        if self._split_enabled and before_pm is not None and after_pm is not None:
            self._paint_split_overlay(p, vis_rect)

        # Floating bottom-left pixel readout & tool hint pill
        self._paint_hud(p)

    def _paint_empty_state(self, p: QtGui.QPainter) -> None:
        r = self.rect()
        card = QtCore.QRectF(r.center().x() - 190, r.center().y() - 56, 380, 112)
        p.setPen(QtGui.QPen(QtGui.QColor("#2c3445"), 1.5, Qt.DashLine))
        p.setBrush(QtGui.QColor(28, 33, 44, 180))
        p.drawRoundedRect(card, 14, 14)

        f1 = p.font()
        f1.setPointSizeF(11.5)
        f1.setBold(True)
        p.setFont(f1)
        p.setPen(QtGui.QColor("#dce4f0"))
        p.drawText(card.adjusted(16, 18, -16, -42), Qt.AlignCenter, "Open or Drop a TIFF / GeoTIFF")

        f2 = p.font()
        f2.setPointSizeF(9.0)
        f2.setBold(False)
        p.setFont(f2)
        p.setPen(QtGui.QColor("#8c98ad"))
        p.drawText(
            card.adjusted(16, 52, -16, -12),
            Qt.AlignCenter | Qt.TextWordWrap,
            "Cut, rotate, scale, mask & enhance while keeping exact real-world GeoTIFF coordinates locked.",
        )

    def _paint_committed_polygons(self, p: QtGui.QPainter) -> None:
        if not self._committed_polys:
            return
        for kind, pts in self._committed_polys:
            if len(pts) < 3:
                continue
            qpoly = QtGui.QPolygonF([self.src_to_widget(x, y) for x, y in pts])
            if kind == "keep":
                col = QtGui.QColor("#34d399")
                fill = QtGui.QColor(16, 185, 129, 20)
            else:
                col = QtGui.QColor("#fb7185")
                fill = QtGui.QColor(244, 63, 94, 24)
            pen = QtGui.QPen(col, 1.5, Qt.DashLine)
            p.setPen(pen)
            p.setBrush(fill)
            p.drawPolygon(qpoly)

    def _paint_rotate_handle(
        self,
        p: QtGui.QPainter,
        stem_start: QtCore.QPointF,
        rot_pt: QtCore.QPointF,
        accent: QtGui.QColor,
    ) -> None:
        # Stem from top-center to rotate knob
        p.setPen(QtGui.QPen(QtGui.QColor(11, 18, 32, 200), 3.6))
        p.drawLine(stem_start, rot_pt)
        p.setPen(QtGui.QPen(accent, 1.8))
        p.drawLine(stem_start, rot_pt)

        # Outer glow ring + crisp circular rotate knob
        p.setPen(Qt.NoPen)
        glow = QtGui.QColor(accent)
        glow.setAlpha(65)
        p.setBrush(glow)
        p.drawEllipse(rot_pt, _ROTATE_HANDLE_R + 3.5, _ROTATE_HANDLE_R + 3.5)

        p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 1.6))
        p.setBrush(QtGui.QColor("#fbbf24"))
        p.drawEllipse(rot_pt, _ROTATE_HANDLE_R, _ROTATE_HANDLE_R)

        # Crisp curved rotation glyph inside handle
        f = p.font()
        f.setPointSizeF(9.0)
        f.setBold(True)
        p.setFont(f)
        p.setPen(QtGui.QColor("#0b1220"))
        knob_rect = QtCore.QRectF(
            rot_pt.x() - _ROTATE_HANDLE_R,
            rot_pt.y() - _ROTATE_HANDLE_R - 0.5,
            _ROTATE_HANDLE_R * 2.0,
            _ROTATE_HANDLE_R * 2.0,
        )
        p.drawText(knob_rect, Qt.AlignCenter, "↻")

    def _paint_crop_overlay(
        self,
        p: QtGui.QPainter,
        img_rect: QtCore.QRectF,
        crop_src: tuple[float, float, float, float],
    ) -> None:
        x0, y0, x1, y1 = crop_src
        corners_src = self._oriented_box_corners_src(crop_src)
        corners_w = [self.src_to_widget(cx, cy) for cx, cy in corners_src]
        quad = QtGui.QPolygonF(corners_w)

        # Dim outside oriented crop quad within image bounds using odd-even path subtraction
        veil = QtGui.QColor(6, 10, 18, 145)
        veil_path = QtGui.QPainterPath()
        veil_path.setFillRule(Qt.OddEvenFill)
        veil_path.addRect(img_rect)
        veil_path.addPolygon(quad)
        veil_path.closeSubpath()
        p.save()
        p.setClipRect(img_rect)
        p.fillPath(veil_path, veil)
        p.restore()

        # Rotated rule-of-thirds guides inside oriented crop box
        ul, ur, lr, ll = corners_w
        w_px = math.hypot(ur.x() - ul.x(), ur.y() - ul.y())
        h_px = math.hypot(ll.x() - ul.x(), ll.y() - ul.y())
        if w_px > 36.0 and h_px > 36.0:
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 58), 1.0))
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                top_p = ul + (ur - ul) * frac
                bot_p = ll + (lr - ll) * frac
                p.drawLine(top_p, bot_p)
                left_p = ul + (ll - ul) * frac
                right_p = ur + (lr - ur) * frac
                p.drawLine(left_p, right_p)

        # Center crosshair when rotating
        if self._crop_drag_mode == "rotate" or abs(self._rotation_deg) > 1e-4:
            ctr = self.src_to_widget(0.5 * (x0 + x1), 0.5 * (y0 + y1))
            p.setPen(QtGui.QPen(QtGui.QColor(251, 191, 36, 180), 1.2))
            p.drawLine(QtCore.QPointF(ctr.x() - 6.0, ctr.y()), QtCore.QPointF(ctr.x() + 6.0, ctr.y()))
            p.drawLine(QtCore.QPointF(ctr.x(), ctr.y() - 6.0), QtCore.QPointF(ctr.x(), ctr.y() + 6.0))

        # Outer cyan glow + crisp cyan border
        p.setBrush(Qt.NoBrush)
        p.setPen(QtGui.QPen(QtGui.QColor(34, 211, 238, 70), 5.0))
        p.drawPolygon(quad)
        p.setPen(QtGui.QPen(QtGui.QColor("#22d3ee"), 1.8))
        p.drawPolygon(quad)

        # 8 crisp resize handles + prominent top Rotate handle
        handles = self._crop_handle_points(crop_src)
        self._paint_rotate_handle(p, handles["t"], handles["rotate"], QtGui.QColor("#22d3ee"))

        p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 1.3))
        p.setBrush(QtGui.QColor("#38bdf8"))
        for key in ("tl", "t", "tr", "r", "br", "b", "bl", "l"):
            pt = handles[key]
            p.drawRect(QtCore.QRectF(pt.x() - 4.5, pt.y() - 4.5, 9.0, 9.0))

        # Crop size + rotation + scale pill
        cw = max(1, int(round(x1 - x0)))
        ch = max(1, int(round(y1 - y0)))
        parts = [f"{cw} × {ch} px"]
        if abs(self._rotation_deg) > 1e-4 or self._crop_drag_mode == "rotate":
            parts.append(f"{self._rotation_deg:+.1f}°")
        if abs(self._scale_x - 1.0) > 1e-3 or abs(self._scale_y - 1.0) > 1e-3:
            if abs(self._scale_x - self._scale_y) < 1e-3:
                parts.append(f"{self._scale_x * 100.0:.0f}%")
            else:
                parts.append(f"{self._scale_x * 100.0:.0f}%×{self._scale_y * 100.0:.0f}%")
        label = "  ·  ".join(parts)
        f = p.font()
        f.setPointSizeF(8.5)
        f.setBold(True)
        p.setFont(f)
        fm = QtGui.QFontMetricsF(f)
        tw = fm.horizontalAdvance(label) + 16.0
        bb = quad.boundingRect()
        rot_pt = handles["rotate"]
        pill_x = max(8.0, min(float(self.width()) - tw - 8.0, bb.left()))
        pill_y = max(8.0, bb.top() - 28.0)
        pill = QtCore.QRectF(pill_x, pill_y, tw, 22.0)
        rot_guard = QtCore.QRectF(
            rot_pt.x() - (_ROTATE_HANDLE_R + 6.0),
            rot_pt.y() - (_ROTATE_HANDLE_R + 6.0),
            (_ROTATE_HANDLE_R + 6.0) * 2.0,
            (_ROTATE_HANDLE_R + 6.0) * 2.0,
        )
        if pill.intersects(rot_guard):
            lifted_y = rot_guard.top() - 26.0
            if lifted_y >= 8.0:
                pill.moveTop(lifted_y)
            else:
                pill.moveTop(min(float(self.height()) - 60.0, bb.bottom() + 10.0))
        p.setPen(QtGui.QPen(QtGui.QColor("#22d3ee"), 1.0))
        p.setBrush(QtGui.QColor(11, 18, 32, 225))
        p.drawRoundedRect(pill, 6.0, 6.0)
        p.setPen(QtGui.QColor("#e0f7ff"))
        p.drawText(pill, Qt.AlignCenter, label)

    def _paint_full_transform_overlay(self, p: QtGui.QPainter) -> None:
        handles = self._full_xform_handle_points()
        quad = QtGui.QPolygonF([handles["tl"], handles["tr"], handles["br"], handles["bl"]])

        # Outer amber glow + crisp transform bounding box
        p.setBrush(Qt.NoBrush)
        p.setPen(QtGui.QPen(QtGui.QColor(251, 191, 36, 70), 5.0))
        p.drawPolygon(quad)
        p.setPen(QtGui.QPen(QtGui.QColor("#fbbf24"), 1.8))
        p.drawPolygon(quad)

        # Center pivot crosshair
        ctr = self.src_to_widget(0.5 * float(self._src_w), 0.5 * float(self._src_h))
        p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 3.0))
        p.drawEllipse(ctr, 5.5, 5.5)
        p.setPen(QtGui.QPen(QtGui.QColor("#fbbf24"), 1.5))
        p.setBrush(Qt.NoBrush)
        p.drawEllipse(ctr, 5.5, 5.5)
        p.drawLine(QtCore.QPointF(ctr.x() - 9.0, ctr.y()), QtCore.QPointF(ctr.x() + 9.0, ctr.y()))
        p.drawLine(QtCore.QPointF(ctr.x(), ctr.y() - 9.0), QtCore.QPointF(ctr.x(), ctr.y() + 9.0))

        # Top circular Rotate handle
        self._paint_rotate_handle(p, handles["t"], handles["rotate"], QtGui.QColor("#fbbf24"))

        # 8 scale handles
        p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 1.3))
        p.setBrush(QtGui.QColor("#fbbf24"))
        for key in ("tl", "t", "tr", "r", "br", "b", "bl", "l"):
            pt = handles[key]
            p.drawRect(QtCore.QRectF(pt.x() - 4.5, pt.y() - 4.5, 9.0, 9.0))

        # Live Rotation + Scale badge
        if abs(self._scale_x - self._scale_y) < 1e-3:
            scale_txt = f"Scale: {self._scale_x * 100.0:.0f}%"
        else:
            scale_txt = f"Scale: {self._scale_x * 100.0:.0f}% × {self._scale_y * 100.0:.0f}%"
        label = f"Rotate: {self._rotation_deg:+.1f}°  ·  {scale_txt}"
        f = p.font()
        f.setPointSizeF(8.5)
        f.setBold(True)
        p.setFont(f)
        fm = QtGui.QFontMetricsF(f)
        tw = fm.horizontalAdvance(label) + 16.0
        bb = quad.boundingRect()
        rot_pt = handles["rotate"]
        pill_x = max(8.0, min(float(self.width()) - tw - 8.0, bb.left()))
        pill_y = max(8.0, bb.top() - 28.0)
        pill = QtCore.QRectF(pill_x, pill_y, tw, 22.0)
        rot_guard = QtCore.QRectF(
            rot_pt.x() - (_ROTATE_HANDLE_R + 6.0),
            rot_pt.y() - (_ROTATE_HANDLE_R + 6.0),
            (_ROTATE_HANDLE_R + 6.0) * 2.0,
            (_ROTATE_HANDLE_R + 6.0) * 2.0,
        )
        if pill.intersects(rot_guard):
            lifted_y = rot_guard.top() - 26.0
            if lifted_y >= 8.0:
                pill.moveTop(lifted_y)
            else:
                pill.moveLeft(max(8.0, min(float(self.width()) - tw - 8.0, rot_guard.right() + 10.0)))
        p.setPen(QtGui.QPen(QtGui.QColor("#fbbf24"), 1.0))
        p.setBrush(QtGui.QColor(11, 18, 32, 228))
        p.drawRoundedRect(pill, 6.0, 6.0)
        p.setPen(QtGui.QColor("#fef3c7"))
        p.drawText(pill, Qt.AlignCenter, label)

    def _paint_draft_polygon(self, p: QtGui.QPainter) -> None:
        is_keep = self._tool == "keep_poly"
        stroke = QtGui.QColor("#34d399") if is_keep else QtGui.QColor("#fb7185")
        fill = QtGui.QColor(16, 185, 129, 55) if is_keep else QtGui.QColor(244, 63, 94, 55)

        pts_w = [self.src_to_widget(x, y) for x, y in self._draft_poly]
        preview_pts = list(pts_w)
        if self._hover_src is not None:
            preview_pts.append(self.src_to_widget(self._hover_src[0], self._hover_src[1]))

        if len(preview_pts) >= 3:
            p.setPen(Qt.NoPen)
            p.setBrush(fill)
            p.drawPolygon(QtGui.QPolygonF(preview_pts))

        p.setPen(QtGui.QPen(stroke, 2.0))
        p.setBrush(Qt.NoBrush)
        for i in range(len(pts_w) - 1):
            p.drawLine(pts_w[i], pts_w[i + 1])

        if self._hover_src is not None and pts_w:
            p.setPen(QtGui.QPen(stroke, 1.5, Qt.DashLine))
            p.drawLine(pts_w[-1], preview_pts[-1])

        # Vertices
        for i, pt in enumerate(pts_w):
            r = 5.5 if i == 0 and len(pts_w) >= 3 else 4.0
            p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 1.4))
            p.setBrush(QtGui.QColor("#ffffff") if i == 0 else stroke)
            p.drawEllipse(pt, r, r)

    def _paint_split_overlay(self, p: QtGui.QPainter, img_rect: QtCore.QRectF) -> None:
        split_x = img_rect.left() + img_rect.width() * self._split_pos
        top_y = max(6.0, img_rect.top())
        bot_y = min(float(self.height() - 6), img_rect.bottom())
        mid_y = (top_y + bot_y) * 0.5

        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 120), 4.0))
        p.drawLine(QtCore.QPointF(split_x, top_y), QtCore.QPointF(split_x, bot_y))
        p.setPen(QtGui.QPen(QtGui.QColor("#ffffff"), 2.0))
        p.drawLine(QtCore.QPointF(split_x, top_y), QtCore.QPointF(split_x, bot_y))

        # Draggable circular knob
        knob = QtCore.QRectF(split_x - 15.0, mid_y - 15.0, 30.0, 30.0)
        p.setPen(QtGui.QPen(QtGui.QColor("#38bdf8"), 1.6))
        p.setBrush(QtGui.QColor(15, 22, 36, 235))
        p.drawEllipse(knob)
        p.setPen(QtGui.QColor("#ffffff"))
        f = p.font()
        f.setPointSizeF(8.5)
        f.setBold(True)
        p.setFont(f)
        p.drawText(knob, Qt.AlignCenter, "◀▶")

        # BEFORE / AFTER badges
        for text, x_pos in (
            ("BEFORE", max(10.0, img_rect.left() + 10.0)),
            ("AFTER", min(float(self.width() - 74), img_rect.right() - 68.0)),
        ):
            pill = QtCore.QRectF(x_pos, max(10.0, img_rect.top() + 10.0), 58.0, 21.0)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 50), 1.0))
            p.setBrush(QtGui.QColor(12, 16, 26, 200))
            p.drawRoundedRect(pill, 6.0, 6.0)
            p.setPen(QtGui.QColor("#e5eefb"))
            p.drawText(pill, Qt.AlignCenter, text)

    def _paint_hud(self, p: QtGui.QPainter) -> None:
        hints = {
            "pan": "Drag to pan · Wheel to zoom",
            "crop": "Drag handles to resize · Drag top ↻ circle to rotate (Shift 15°) · Drag inside to move",
            "transform": "Drag ↻ handle or outside to rotate freely (Shift 15°) · Drag corners to scale",
            "keep_poly": "Click Keep Inside vertices · Double/Right-click to close",
            "erase_poly": "Click Cut Out vertices · Double/Right-click to close",
        }
        px_str = (
            f"X: {self._cursor_px[0]}  Y: {self._cursor_px[1]} px"
            if self._cursor_px[0] >= 0
            else f"{self._src_w} × {self._src_h} px"
        )
        rot_str = f"  ·  {self._rotation_deg:+.1f}°" if abs(self._rotation_deg) > 1e-4 else ""
        hud_text = f"{px_str}{rot_str}   ·   {hints.get(self._tool, '')}"
        f = p.font()
        f.setPointSizeF(8.5)
        f.setBold(False)
        p.setFont(f)
        fm = QtGui.QFontMetricsF(f)
        w = min(float(self.width() - 24), fm.horizontalAdvance(hud_text) + 22.0)
        rect = QtCore.QRectF(12.0, float(self.height() - 34), w, 24.0)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 28), 1.0))
        p.setBrush(QtGui.QColor(12, 16, 26, 205))
        p.drawRoundedRect(rect, 7.0, 7.0)
        p.setPen(QtGui.QColor("#cbd5e1"))
        p.drawText(rect.adjusted(10, 0, -10, 0), Qt.AlignVCenter | Qt.AlignLeft, hud_text)


class _RotationSpinBox(QtWidgets.QDoubleSpinBox):
    """Degree spinbox that wraps continuously across ±180° without a dead step."""

    def stepBy(self, steps: int) -> None:
        nxt = normalize_rotation_deg(self.value() + steps * self.singleStep())
        self.setValue(round(nxt, self.decimals()))


class TiffStudioDialog(QtWidgets.QDialog):
    """Photoshop-style TIFF / GeoTIFF Photo Studio with Location Lock."""

    def __init__(self, win: Any = None, parent: QtWidgets.QWidget | None = None):
        real_parent = parent if parent is not None else (win if isinstance(win, QtWidgets.QWidget) else None)
        super().__init__(real_parent)
        self._win = win
        self._pal = _theme_palette(win)
        self._is_dark = getattr(win, "theme_name", "dark") != "light"

        self.setObjectName("TiffStudioDialog")
        self.setWindowTitle("TIFF / GeoTIFF Photo Studio — Cut, Enhance & Location Lock")
        self.setMinimumSize(1040, 680)
        self.resize(1180, 740)
        self.setAcceptDrops(True)

        # Document & edit state
        self._source_path: str = ""
        self._scene_model: Any = None
        self._full_rgba: np.ndarray | None = None
        self._full_geo: GeoRef | None = None
        self._read_mark: tuple | None = None  # (time, size) of the file when the picture was read from it
        self._put_away = False  # the picture is not held: this is hidden, or its file was away when it was shown again
        self._saved_recipe: EditRecipe | None = None  # the work on this picture as it was last saved or applied
        self._preview_src_rgba: np.ndarray | None = None
        self._preview_scale: float = 1.0
        self._last_preview_rgba: np.ndarray | None = None

        self._crop_box: tuple[int, int, int, int] | None = None
        self._cut_polygons: list[tuple[str, list[tuple[float, float]]]] = []
        self._rotation_deg: float = 0.0
        self._scale_x: float = 1.0
        self._scale_y: float = 1.0
        self._lock_aspect: bool = True

        # Debounce timer for slider drags
        self._preview_timer = QtCore.QTimer(self)
        self._preview_timer.setSingleShot(True)
        self._preview_timer.setInterval(55)
        self._preview_timer.timeout.connect(self.render_preview)

        self._build_ui()
        self._apply_style()
        self._update_location_ui()
        self._sync_action_enabled()

    # ------------------------------------------------------------------ UI setup
    def _build_ui(self) -> None:
        root = QtWidgets.QVBoxLayout(self)
        root.setContentsMargins(12, 10, 12, 12)
        root.setSpacing(10)

        # Main 2-column body: Canvas (left) + 340 px Inspector (right)
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(12)

        # ---- Left column: Top Toolbar + Interactive Canvas
        left_col = QtWidgets.QVBoxLayout()
        left_col.setSpacing(8)

        toolbar_frame = QtWidgets.QFrame()
        toolbar_frame.setObjectName("TiffToolbar")
        tb = QtWidgets.QHBoxLayout(toolbar_frame)
        tb.setContentsMargins(6, 5, 6, 5)
        tb.setSpacing(4)

        self._tool_group = QtWidgets.QButtonGroup(self)
        self._tool_group.setExclusive(True)
        self._tool_buttons: dict[str, QtWidgets.QToolButton] = {}
        tool_specs = (
            ("pan", "Pan", "TiffToolPan", "Pan and zoom around fine pixels (scroll wheel zooms)"),
            ("crop", "Crop", "TiffToolCrop", "Drag a crop box, resize handles, or drag top ↻ circle to rotate freely (Shift 15°)"),
            ("transform", "Rotate / Scale", "TiffToolTransform", "Freely rotate to any degree and scale interactively on the canvas (Shift snaps 15°)"),
            ("keep_poly", "Keep Poly", "TiffToolKeepPoly", "Draw a green polygon to keep only the inside area"),
            ("erase_poly", "Cut Out", "TiffToolErasePoly", "Draw a red polygon to cut out / erase pixels"),
        )
        for key, label, obj_name, tip in tool_specs:
            btn = QtWidgets.QToolButton()
            btn.setText(label)
            btn.setObjectName(obj_name)
            btn.setProperty("tiffTool", True)
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(tip)
            btn.setMinimumHeight(28)
            if key == "pan":
                btn.setChecked(True)
            btn.clicked.connect(lambda _checked=False, k=key: self.set_tool(k))
            self._tool_group.addButton(btn)
            self._tool_buttons[key] = btn
            tb.addWidget(btn)

        sep = QtWidgets.QFrame()
        sep.setFrameShape(QtWidgets.QFrame.VLine)
        sep.setObjectName("TiffToolbarSep")
        tb.addWidget(sep)

        self.split_btn = QtWidgets.QToolButton()
        self.split_btn.setText("Split")
        self.split_btn.setObjectName("TiffSplitBtn")
        self.split_btn.setProperty("tiffTool", True)
        self.split_btn.setCheckable(True)
        self.split_btn.setCursor(Qt.PointingHandCursor)
        self.split_btn.setToolTip("Toggle draggable vertical Before / After comparison wipe")
        self.split_btn.setMinimumHeight(28)
        self.split_btn.toggled.connect(self._on_split_toggled)
        tb.addWidget(self.split_btn)

        tb.addStretch(1)

        self.fit_btn = QtWidgets.QToolButton()
        self.fit_btn.setText("Fit")
        self.fit_btn.setObjectName("TiffFitBtn")
        self.fit_btn.setProperty("tiffTool", True)
        self.fit_btn.setCursor(Qt.PointingHandCursor)
        self.fit_btn.setToolTip("Fit entire photo in viewport")
        self.fit_btn.setMinimumHeight(28)
        self.fit_btn.clicked.connect(lambda: self.canvas.fit_view())
        tb.addWidget(self.fit_btn)

        z_out = QtWidgets.QToolButton()
        z_out.setText("−")
        z_out.setObjectName("TiffZoomOutBtn")
        z_out.setProperty("tiffTool", True)
        z_out.setProperty("tiffIconBtn", True)
        z_out.setFixedSize(26, 28)
        z_out.clicked.connect(lambda: self.canvas.zoom_out())
        tb.addWidget(z_out)

        self.zoom_label = QtWidgets.QLabel("100%")
        self.zoom_label.setObjectName("TiffZoomLabel")
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.zoom_label.setFixedWidth(44)
        tb.addWidget(self.zoom_label)

        z_in = QtWidgets.QToolButton()
        z_in.setText("+")
        z_in.setObjectName("TiffZoomInBtn")
        z_in.setProperty("tiffTool", True)
        z_in.setProperty("tiffIconBtn", True)
        z_in.setFixedSize(26, 28)
        z_in.clicked.connect(lambda: self.canvas.zoom_in())
        tb.addWidget(z_in)

        left_col.addWidget(toolbar_frame)

        self.canvas = TiffCanvasWidget(self, dark=self._is_dark)
        self.canvas.cropChanged.connect(self._on_canvas_crop_changed)
        self.canvas.polygonAdded.connect(self._on_canvas_polygon_added)
        self.canvas.zoomChanged.connect(self._on_canvas_zoom_changed)
        self.canvas.rotationChanged.connect(self._on_canvas_rotation_changed)
        self.canvas.scaleChanged.connect(self._on_canvas_scale_changed)
        left_col.addWidget(self.canvas, 1)

        body.addLayout(left_col, 1)

        # ---- Right column: Scrollable 340 px Photoshop Inspector
        scroll = QtWidgets.QScrollArea()
        scroll.setObjectName("TiffInspectorScroll")
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        scroll.setFixedWidth(346)

        insp_host = QtWidgets.QWidget()
        insp_host.setObjectName("TiffInspectorHost")
        insp = QtWidgets.QVBoxLayout(insp_host)
        insp.setContentsMargins(2, 0, 6, 4)
        insp.setSpacing(10)

        # 1. Location Lock Card
        lock_card = QtWidgets.QFrame()
        lock_card.setObjectName("TiffLocationLockCard")
        lc = QtWidgets.QVBoxLayout(lock_card)
        lc.setContentsMargins(12, 11, 12, 11)
        lc.setSpacing(7)

        lc_head = QtWidgets.QLabel("LOCATION LOCK & GEOREFERENCE")
        lc_head.setObjectName("TiffSectionTitle")
        lc.addWidget(lc_head)

        self.lock_chk = QtWidgets.QCheckBox("Location Locked (preserve GeoTIFF / GPS)")
        self.lock_chk.setObjectName("TiffLocationLockCheck")
        self.lock_chk.setChecked(True)
        self.lock_chk.toggled.connect(self._on_lock_toggled)
        lc.addWidget(self.lock_chk)

        self.lock_badge = QtWidgets.QLabel("No GPS tags in file")
        self.lock_badge.setObjectName("TiffLocationBadge")
        self.lock_badge.setWordWrap(True)
        lc.addWidget(self.lock_badge)

        self.dims_label = QtWidgets.QLabel("No image loaded")
        self.dims_label.setObjectName("TiffDimsLabel")
        self.dims_label.setWordWrap(True)
        lc.addWidget(self.dims_label)

        insp.addWidget(lock_card)

        # 2. Cut & Mask Section
        cut_card = QtWidgets.QFrame()
        cut_card.setObjectName("TiffSectionCard")
        cc = QtWidgets.QVBoxLayout(cut_card)
        cc.setContentsMargins(12, 11, 12, 11)
        cc.setSpacing(8)

        cc_head = QtWidgets.QLabel("CUT & MASK")
        cc_head.setObjectName("TiffSectionTitle")
        cc.addWidget(cc_head)

        self.mask_summary_label = QtWidgets.QLabel("Crop: Full image · Cutouts: 0")
        self.mask_summary_label.setObjectName("TiffMutedNote")
        cc.addWidget(self.mask_summary_label)

        cut_btns = QtWidgets.QHBoxLayout()
        cut_btns.setSpacing(6)
        self.clear_crop_btn = QtWidgets.QPushButton("Clear Crop")
        self.clear_crop_btn.setObjectName("TiffClearCropBtn")
        self.clear_crop_btn.setCursor(Qt.PointingHandCursor)
        self.clear_crop_btn.clicked.connect(self.clear_crop)
        self.clear_cutouts_btn = QtWidgets.QPushButton("Clear Cutouts")
        self.clear_cutouts_btn.setObjectName("TiffClearCutoutsBtn")
        self.clear_cutouts_btn.setCursor(Qt.PointingHandCursor)
        self.clear_cutouts_btn.clicked.connect(self.clear_cutouts)
        cut_btns.addWidget(self.clear_crop_btn)
        cut_btns.addWidget(self.clear_cutouts_btn)
        cc.addLayout(cut_btns)

        self.feather_slider, self._feather_val = self._make_slider_row(
            cc, "Edge Feather", 0, 24, 0, fmt=lambda v: f"{v} px", obj_name="TiffFeatherSlider"
        )
        insp.addWidget(cut_card)

        # 2b. Rotate & Scale Section (Free + Exact Degree & Scale controls)
        xform_card = QtWidgets.QFrame()
        xform_card.setObjectName("TiffSectionCard")
        xc = QtWidgets.QVBoxLayout(xform_card)
        xc.setContentsMargins(12, 11, 12, 11)
        xc.setSpacing(7)

        xc_top = QtWidgets.QHBoxLayout()
        xc_head = QtWidgets.QLabel("ROTATE & SCALE")
        xc_head.setObjectName("TiffSectionTitle")
        xc_top.addWidget(xc_head)
        xc_top.addStretch(1)
        self.reset_transform_btn = QtWidgets.QPushButton("Reset")
        self.reset_transform_btn.setObjectName("TiffResetTransformBtn")
        self.reset_transform_btn.setProperty("tiffMiniBtn", True)
        self.reset_transform_btn.setCursor(Qt.PointingHandCursor)
        self.reset_transform_btn.setToolTip("Reset rotation to 0° and scale to 100%")
        self.reset_transform_btn.clicked.connect(self.reset_transform)
        xc_top.addWidget(self.reset_transform_btn)
        xc.addLayout(xc_top)

        # Exact Rotation Degree spinbox + smooth slider
        rot_row = QtWidgets.QHBoxLayout()
        rot_row.setSpacing(6)
        rot_lbl = QtWidgets.QLabel("Rotation")
        rot_lbl.setObjectName("TiffSliderLabel")
        rot_row.addWidget(rot_lbl)
        rot_row.addStretch(1)
        self.rotation_spin = _RotationSpinBox()
        self.rotation_spin.setObjectName("TiffRotationSpin")
        self.rotation_spin.setRange(-180.0, 180.0)
        self.rotation_spin.setDecimals(1)
        self.rotation_spin.setSingleStep(0.5)
        self.rotation_spin.setSuffix("°")
        self.rotation_spin.setWrapping(False)
        self.rotation_spin.setValue(0.0)
        self.rotation_spin.setFixedWidth(86)
        self.rotation_spin.setToolTip("Enter any exact rotation angle (-180° to +180°)")
        self.rotation_spin.valueChanged.connect(self._on_rotation_spin_changed)
        rot_row.addWidget(self.rotation_spin)
        xc.addLayout(rot_row)

        self.rotation_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.rotation_slider.setObjectName("TiffRotationSlider")
        self.rotation_slider.setRange(-1800, 1800)
        self.rotation_slider.setValue(0)
        self.rotation_slider.setSingleStep(10)
        self.rotation_slider.setPageStep(150)
        self.rotation_slider.setToolTip("Drag to rotate freely (-180° to +180°)")
        self.rotation_slider.valueChanged.connect(self._on_rotation_slider_changed)
        xc.addWidget(self.rotation_slider)

        # Quick rotation preset / nudge buttons
        self._transform_preset_btns: list[QtWidgets.QPushButton] = []
        rot_btns = QtWidgets.QHBoxLayout()
        rot_btns.setSpacing(4)
        for text, obj_name, delta_or_abs, is_abs, tip in (
            ("−90°", "TiffRotM90Btn", -90.0, False, "Rotate 90° counter-clockwise"),
            ("−15°", "TiffRotM15Btn", -15.0, False, "Rotate 15° counter-clockwise"),
            ("0°", "TiffRot0Btn", 0.0, True, "Reset rotation to 0°"),
            ("+15°", "TiffRotP15Btn", 15.0, False, "Rotate 15° clockwise"),
            ("+90°", "TiffRotP90Btn", 90.0, False, "Rotate 90° clockwise"),
            ("180°", "TiffRot180Btn", 180.0, False, "Rotate 180°"),
        ):
            b = QtWidgets.QPushButton(text)
            b.setObjectName(obj_name)
            b.setProperty("tiffMiniBtn", True)
            b.setCursor(Qt.PointingHandCursor)
            b.setToolTip(tip)
            if is_abs:
                b.clicked.connect(lambda _c=False, a=delta_or_abs: self.set_rotation_deg(a))
            else:
                b.clicked.connect(lambda _c=False, d=delta_or_abs: self.set_rotation_deg(self._rotation_deg + d))
            self._transform_preset_btns.append(b)
            rot_btns.addWidget(b)
        xc.addLayout(rot_btns)

        # Scale percentage spinbox + slider + X/Y & aspect lock
        sc_row = QtWidgets.QHBoxLayout()
        sc_row.setSpacing(6)
        sc_lbl = QtWidgets.QLabel("Scale")
        sc_lbl.setObjectName("TiffSliderLabel")
        sc_row.addWidget(sc_lbl)
        sc_row.addStretch(1)
        self.scale_spin = QtWidgets.QDoubleSpinBox()
        self.scale_spin.setObjectName("TiffScaleSpin")
        self.scale_spin.setRange(25.0, 400.0)
        self.scale_spin.setDecimals(1)
        self.scale_spin.setSingleStep(5.0)
        self.scale_spin.setSuffix("%")
        self.scale_spin.setValue(100.0)
        self.scale_spin.setFixedWidth(88)
        self.scale_spin.setToolTip("Uniform scale percentage (25% to 400%)")
        self.scale_spin.valueChanged.connect(self._on_scale_spin_changed)
        sc_row.addWidget(self.scale_spin)
        xc.addLayout(sc_row)

        self.scale_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.scale_slider.setObjectName("TiffScaleSlider")
        self.scale_slider.setRange(25, 400)
        self.scale_slider.setValue(100)
        self.scale_slider.setSingleStep(5)
        self.scale_slider.setToolTip("Drag to scale from 25% to 400%")
        self.scale_slider.valueChanged.connect(self._on_scale_slider_changed)
        xc.addWidget(self.scale_slider)

        xy_row = QtWidgets.QHBoxLayout()
        xy_row.setSpacing(4)
        wx_lbl = QtWidgets.QLabel("W")
        wx_lbl.setObjectName("TiffMutedNote")
        self.scale_x_spin = QtWidgets.QDoubleSpinBox()
        self.scale_x_spin.setObjectName("TiffScaleXSpin")
        self.scale_x_spin.setRange(25.0, 400.0)
        self.scale_x_spin.setDecimals(0)
        self.scale_x_spin.setSingleStep(5.0)
        self.scale_x_spin.setSuffix("%")
        self.scale_x_spin.setValue(100.0)
        self.scale_x_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.scale_x_spin.setAlignment(Qt.AlignCenter)
        self.scale_x_spin.setFixedWidth(56)
        self.scale_x_spin.setToolTip("Width scale % (type or scroll wheel)")
        self.scale_x_spin.valueChanged.connect(self._on_scale_x_spin_changed)

        hy_lbl = QtWidgets.QLabel("H")
        hy_lbl.setObjectName("TiffMutedNote")
        self.scale_y_spin = QtWidgets.QDoubleSpinBox()
        self.scale_y_spin.setObjectName("TiffScaleYSpin")
        self.scale_y_spin.setRange(25.0, 400.0)
        self.scale_y_spin.setDecimals(0)
        self.scale_y_spin.setSingleStep(5.0)
        self.scale_y_spin.setSuffix("%")
        self.scale_y_spin.setValue(100.0)
        self.scale_y_spin.setButtonSymbols(QtWidgets.QAbstractSpinBox.NoButtons)
        self.scale_y_spin.setAlignment(Qt.AlignCenter)
        self.scale_y_spin.setFixedWidth(56)
        self.scale_y_spin.setToolTip("Height scale % (type or scroll wheel)")
        self.scale_y_spin.valueChanged.connect(self._on_scale_y_spin_changed)

        self.lock_aspect_chk = QtWidgets.QCheckBox("Lock Aspect")
        self.lock_aspect_chk.setObjectName("TiffLockAspectCheck")
        self.lock_aspect_chk.setChecked(True)
        self.lock_aspect_chk.toggled.connect(self._on_lock_aspect_toggled)

        xy_row.addWidget(wx_lbl)
        xy_row.addWidget(self.scale_x_spin)
        xy_row.addWidget(hy_lbl)
        xy_row.addWidget(self.scale_y_spin)
        xy_row.addStretch(1)
        xy_row.addWidget(self.lock_aspect_chk)
        xc.addLayout(xy_row)

        sc_btns = QtWidgets.QHBoxLayout()
        sc_btns.setSpacing(4)
        for pct in (50, 100, 150, 200):
            sb_btn = QtWidgets.QPushButton(f"{pct}%")
            sb_btn.setObjectName(f"TiffScale{pct}Btn")
            sb_btn.setProperty("tiffMiniBtn", True)
            sb_btn.setCursor(Qt.PointingHandCursor)
            sb_btn.clicked.connect(lambda _c=False, p=pct / 100.0: self.set_scale(p, p))
            self._transform_preset_btns.append(sb_btn)
            sc_btns.addWidget(sb_btn)
        xc.addLayout(sc_btns)

        self.transform_note_label = QtWidgets.QLabel("Drag top ↻ handle on canvas or enter exact degrees.")
        self.transform_note_label.setObjectName("TiffMutedNote")
        self.transform_note_label.setWordWrap(True)
        xc.addWidget(self.transform_note_label)

        insp.addWidget(xform_card)

        # 3. Pixel Enhance Section
        enh_card = QtWidgets.QFrame()
        enh_card.setObjectName("TiffSectionCard")
        ec = QtWidgets.QVBoxLayout(enh_card)
        ec.setContentsMargins(12, 11, 12, 11)
        ec.setSpacing(8)

        ec_head = QtWidgets.QLabel("PIXEL ENHANCE")
        ec_head.setObjectName("TiffSectionTitle")
        ec.addWidget(ec_head)

        top_enh = QtWidgets.QHBoxLayout()
        top_enh.setSpacing(6)
        self.auto_enhance_chk = QtWidgets.QCheckBox("Auto Enhance")
        self.auto_enhance_chk.setObjectName("TiffAutoEnhance")
        self.auto_enhance_chk.toggled.connect(self._schedule_preview)
        top_enh.addWidget(self.auto_enhance_chk, 1)

        self.reset_edits_btn = QtWidgets.QPushButton("Reset Edits")
        self.reset_edits_btn.setObjectName("TiffResetBtn")
        self.reset_edits_btn.setCursor(Qt.PointingHandCursor)
        self.reset_edits_btn.clicked.connect(self.reset_edits)
        top_enh.addWidget(self.reset_edits_btn)
        ec.addLayout(top_enh)

        self.brightness_slider, self._brightness_val = self._make_slider_row(
            ec, "Brightness", -100, 100, 0, fmt=lambda v: f"{v:+d}" if v else "0", obj_name="TiffBrightnessSlider"
        )
        self.contrast_slider, self._contrast_val = self._make_slider_row(
            ec, "Contrast", -100, 100, 0, fmt=lambda v: f"{v:+d}" if v else "0", obj_name="TiffContrastSlider"
        )
        self.saturation_slider, self._saturation_val = self._make_slider_row(
            ec, "Saturation", -100, 100, 0, fmt=lambda v: f"{v:+d}" if v else "0", obj_name="TiffSaturationSlider"
        )
        self.gamma_slider, self._gamma_val = self._make_slider_row(
            ec, "Gamma", 40, 250, 100, fmt=lambda v: f"{v / 100.0:.2f}", obj_name="TiffGammaSlider"
        )
        self.sharpness_slider, self._sharpness_val = self._make_slider_row(
            ec, "Sharpness", 0, 200, 0, fmt=lambda v: f"{v}", obj_name="TiffSharpnessSlider"
        )
        self.denoise_slider, self._denoise_val = self._make_slider_row(
            ec, "Denoise", 0, 100, 0, fmt=lambda v: f"{v}", obj_name="TiffDenoiseSlider"
        )

        up_row = QtWidgets.QHBoxLayout()
        up_row.setSpacing(8)
        up_lbl = QtWidgets.QLabel("Pixel Upscale")
        up_lbl.setObjectName("TiffSliderLabel")
        up_row.addWidget(up_lbl)

        self.upscale_combo = QtWidgets.QComboBox()
        self.upscale_combo.setObjectName("TiffUpscaleCombo")
        self.upscale_combo.addItem("1× (Original)", 1.0)
        self.upscale_combo.addItem("1.5× (Sharper)", 1.5)
        self.upscale_combo.addItem("2× (Super-Res)", 2.0)
        self.upscale_combo.currentIndexChanged.connect(self._on_upscale_changed)
        up_row.addWidget(self.upscale_combo, 1)
        ec.addLayout(up_row)

        insp.addWidget(enh_card)
        insp.addStretch(1)

        scroll.setWidget(insp_host)
        body.addWidget(scroll)
        root.addLayout(body, 1)

        # ---- Bottom Action Bar
        bar = QtWidgets.QHBoxLayout()
        bar.setSpacing(8)

        self.open_btn = QtWidgets.QPushButton("Open TIFF / GeoTIFF…")
        self.open_btn.setObjectName("TiffOpenBtn")
        self.open_btn.setCursor(Qt.PointingHandCursor)
        self.open_btn.setMinimumHeight(34)
        self.open_btn.clicked.connect(self._browse_open)
        bar.addWidget(self.open_btn)

        bar.addStretch(1)

        self.save_btn = QtWidgets.QPushButton("Save Location-Locked GeoTIFF…")
        self.save_btn.setObjectName("TiffSaveBtn")
        self.save_btn.setCursor(Qt.PointingHandCursor)
        self.save_btn.setMinimumHeight(34)
        self.save_btn.clicked.connect(self._browse_save)
        bar.addWidget(self.save_btn)

        self.apply_btn = QtWidgets.QPushButton("Apply to 3D Scene (Location Locked)")
        self.apply_btn.setObjectName("TiffApplySceneBtn")
        self.apply_btn.setCursor(Qt.PointingHandCursor)
        self.apply_btn.setMinimumHeight(34)
        self.apply_btn.clicked.connect(self._on_apply_clicked)
        bar.addWidget(self.apply_btn)

        self.close_btn = QtWidgets.QPushButton("Close")
        self.close_btn.setObjectName("TiffCloseBtn")
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.setMinimumHeight(34)
        self.close_btn.clicked.connect(self.close)
        bar.addWidget(self.close_btn)

        root.addLayout(bar)

    def _make_slider_row(
        self,
        parent_layout: QtWidgets.QVBoxLayout,
        title: str,
        lo: int,
        hi: int,
        default: int,
        *,
        fmt,
        obj_name: str,
    ) -> tuple[QtWidgets.QSlider, QtWidgets.QLabel]:
        wrap = QtWidgets.QVBoxLayout()
        wrap.setSpacing(2)

        top = QtWidgets.QHBoxLayout()
        lbl = QtWidgets.QLabel(title)
        lbl.setObjectName("TiffSliderLabel")
        val_lbl = QtWidgets.QLabel(fmt(default))
        val_lbl.setObjectName("TiffSliderValue")
        val_lbl.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        top.addWidget(lbl)
        top.addStretch(1)
        top.addWidget(val_lbl)
        wrap.addLayout(top)

        sl = QtWidgets.QSlider(Qt.Horizontal)
        sl.setObjectName(obj_name)
        sl.setRange(lo, hi)
        sl.setValue(default)
        sl.setSingleStep(1)

        def _changed(v: int) -> None:
            val_lbl.setText(fmt(v))
            self._schedule_preview()

        sl.valueChanged.connect(_changed)
        wrap.addWidget(sl)
        parent_layout.addLayout(wrap)
        return sl, val_lbl

    def _apply_style(self) -> None:
        p = self._pal
        bg = p.get("bg", "#16181d")
        panel = p.get("panel", "#1c1f26")
        field = p.get("field", "#22262e")
        line = p.get("line", "#2c313a")
        text = p.get("text", "#e4e6ea")
        muted = p.get("muted", "#8b919a")
        accent = p.get("accent", "#378ADD")
        accent_hover = p.get("accent_hover", "#4a97e6")
        accent_soft = p.get("accent_soft", "#2d3d55")
        on_accent = p.get("on_accent", "#ffffff")

        if self._is_dark:
            ok_bg, ok_bd, ok_fg = "rgba(16, 185, 129, 28)", "#10b981", "#6ee7b7"
            warn_bg, warn_bd, warn_fg = "rgba(245, 158, 11, 28)", "#f59e0b", "#fcd34d"
            none_bg, none_bd, none_fg = field, line, muted
        else:
            ok_bg, ok_bd, ok_fg = "#ecfdf5", "#10b981", "#047857"
            warn_bg, warn_bd, warn_fg = "#fffbeb", "#f59e0b", "#b45309"
            none_bg, none_bd, none_fg = field, line, muted

        self.setStyleSheet(
            f"""
            QDialog#TiffStudioDialog {{
                background: {bg};
                color: {text};
            }}
            QFrame#TiffToolbar {{
                background: {panel};
                border: 1px solid {line};
                border-radius: 10px;
            }}
            QFrame#TiffToolbarSep {{
                color: {line};
                max-width: 1px;
                margin: 3px 2px;
            }}
            QToolButton[tiffTool="true"] {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 7px;
                padding: 4px 8px;
                font-size: 11px;
                font-weight: 600;
            }}
            QToolButton[tiffIconBtn="true"] {{
                padding: 0px;
                font-size: 13px;
            }}
            QToolButton[tiffTool="true"]:hover {{
                border-color: {accent};
                background: {accent_soft};
            }}
            QToolButton[tiffTool="true"]:checked {{
                background: {accent};
                color: {on_accent};
                border-color: {accent};
            }}
            QLabel#TiffZoomLabel {{
                color: {muted};
                font-size: 11.5px;
                font-weight: 600;
            }}
            QScrollArea#TiffInspectorScroll, QWidget#TiffInspectorHost {{
                background: transparent;
            }}
            QFrame#TiffLocationLockCard, QFrame#TiffSectionCard {{
                background: {panel};
                border: 1px solid {line};
                border-radius: 11px;
            }}
            QLabel#TiffSectionTitle {{
                color: {muted};
                font-size: 10px;
                font-weight: 700;
                letter-spacing: 0.8px;
            }}
            QCheckBox {{
                color: {text};
                font-size: 11.5px;
                font-weight: 600;
                spacing: 6px;
            }}
            QCheckBox:disabled {{
                color: {muted};
            }}
            QCheckBox#TiffLocationLockCheck {{
                color: {text};
                font-size: 12px;
                font-weight: 700;
                spacing: 7px;
            }}
            QLabel#TiffLocationBadge {{
                border-radius: 8px;
                padding: 6px 9px;
                font-size: 11.5px;
                font-weight: 700;
                background: {none_bg};
                border: 1px solid {none_bd};
                color: {none_fg};
            }}
            QLabel#TiffLocationBadge[lockState="locked"] {{
                background: {ok_bg};
                border: 1px solid {ok_bd};
                color: {ok_fg};
            }}
            QLabel#TiffLocationBadge[lockState="unlocked"] {{
                background: {warn_bg};
                border: 1px solid {warn_bd};
                color: {warn_fg};
            }}
            QLabel#TiffDimsLabel, QLabel#TiffMutedNote {{
                color: {muted};
                font-size: 11px;
            }}
            QLabel#TiffSliderLabel {{
                color: {text};
                font-size: 11.5px;
                font-weight: 600;
            }}
            QLabel#TiffSliderValue {{
                color: {muted};
                font-size: 11px;
                font-weight: 600;
            }}
            QSlider::groove:horizontal {{
                height: 5px;
                background: {field};
                border: 1px solid {line};
                border-radius: 3px;
            }}
            QSlider::sub-page:horizontal {{
                background: {accent};
                border-radius: 3px;
            }}
            QSlider::handle:horizontal {{
                background: {on_accent};
                border: 2px solid {accent};
                width: 13px;
                height: 13px;
                margin: -5px 0;
                border-radius: 7px;
            }}
            QComboBox#TiffUpscaleCombo, QDoubleSpinBox {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 7px;
                padding: 3px 6px;
                font-size: 11.5px;
                font-weight: 600;
            }}
            QDoubleSpinBox:focus {{
                border-color: {accent};
            }}
            QDoubleSpinBox::up-button, QDoubleSpinBox::down-button {{
                background: {panel};
                border-left: 1px solid {line};
                width: 16px;
                subcontrol-origin: border;
            }}
            QDoubleSpinBox::up-button {{
                subcontrol-position: top right;
                border-top-right-radius: 6px;
                border-bottom: 1px solid {line};
            }}
            QDoubleSpinBox::down-button {{
                subcontrol-position: bottom right;
                border-bottom-right-radius: 6px;
            }}
            QDoubleSpinBox::up-button:hover, QDoubleSpinBox::down-button:hover {{
                background: {accent_soft};
            }}
            QPushButton[tiffMiniBtn="true"] {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 6px;
                padding: 3px 2px;
                font-size: 10.5px;
                font-weight: 600;
                min-width: 0px;
                min-height: 22px;
            }}
            QPushButton[tiffMiniBtn="true"]:hover {{
                border-color: {accent};
                background: {accent_soft};
            }}
            QPushButton {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 8px;
                padding: 5px 12px;
                font-size: 12px;
                font-weight: 600;
            }}
            QPushButton:hover {{
                border-color: {accent};
            }}
            QPushButton:disabled {{
                color: {muted};
                opacity: 0.6;
            }}
            QPushButton#TiffApplySceneBtn {{
                background: {accent};
                color: {on_accent};
                border: 1px solid {accent};
                font-weight: 700;
                padding: 5px 15px;
            }}
            QPushButton#TiffApplySceneBtn:hover {{
                background: {accent_hover};
                border-color: {accent_hover};
            }}
            QPushButton#TiffApplySceneBtn:disabled {{
                background: {field};
                color: {muted};
                border-color: {line};
            }}
            """
        )

    # ------------------------------------------------------------------ drag & drop
    def dragEnterEvent(self, event: QtGui.QDragEnterEvent) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                if url.isLocalFile():
                    ext = Path(url.toLocalFile()).suffix.lower()
                    if ext in (".tif", ".tiff", ".png", ".jpg", ".jpeg"):
                        event.acceptProposedAction()
                        return
        super().dragEnterEvent(event)

    def dropEvent(self, event: QtGui.QDropEvent) -> None:
        for url in event.mimeData().urls():
            if url.isLocalFile():
                p = url.toLocalFile()
                if Path(p).is_file():
                    self.load_file(p)
                    event.acceptProposedAction()
                    return
        super().dropEvent(event)

    # ------------------------------------------------------------------ programmatic API
    def set_tool(self, mode: str) -> None:
        if mode in self._tool_buttons:
            self._tool_buttons[mode].setChecked(True)
        self.canvas.set_tool(mode)

    def set_crop_box(self, crop_box: tuple[int, int, int, int] | None) -> None:
        if self._full_rgba is None:
            self._crop_box = None
        else:
            h, w = self._full_rgba.shape[:2]
            self._crop_box = _clamp_crop(crop_box, w, h, rotation_deg=self._rotation_deg)
        self.canvas.set_crop_box(self._crop_box)
        self._update_location_ui()
        self._schedule_preview()

    def _reclamp_crop_if_axis_aligned(self) -> None:
        if abs(self._rotation_deg) <= 1e-6 and self._crop_box is not None and self._full_rgba is not None:
            h, w = self._full_rgba.shape[:2]
            clamped = _clamp_crop(self._crop_box, w, h, rotation_deg=0.0)
            if clamped != self._crop_box:
                self._crop_box = clamped
                self.canvas.set_crop_box(self._crop_box)

    def set_rotation_deg(self, deg: float) -> None:
        val = normalize_rotation_deg(deg)
        self._rotation_deg = round(val, 2)
        self._sync_transform_widgets()
        self.canvas.set_rotation_deg(self._rotation_deg)
        self._reclamp_crop_if_axis_aligned()
        self._update_location_ui()
        self._schedule_preview()

    def rotation_deg(self) -> float:
        return self._rotation_deg

    def set_scale(self, scale_x: float, scale_y: float | None = None) -> None:
        raw_x = float(scale_x)
        raw_y = raw_x if scale_y is None else float(scale_y)
        if not math.isfinite(raw_x) or raw_x <= 0.0:
            raise ValueError(f"scale_x must be positive and finite, got {scale_x!r}")
        if not math.isfinite(raw_y) or raw_y <= 0.0:
            raise ValueError(f"scale_y must be positive and finite, got {scale_y!r}")
        sx = float(max(0.25, min(4.0, raw_x)))
        sy = float(max(0.25, min(4.0, raw_y)))
        self._scale_x = round(sx, 4)
        self._scale_y = round(sy, 4)
        self._sync_transform_widgets()
        self.canvas.set_scale_xy(self._scale_x, self._scale_y)
        self._update_location_ui()
        self._schedule_preview()

    def scale_xy(self) -> tuple[float, float]:
        return (self._scale_x, self._scale_y)

    def reset_transform(self) -> None:
        self._rotation_deg = 0.0
        self._scale_x = 1.0
        self._scale_y = 1.0
        self._sync_transform_widgets()
        self.canvas.set_rotation_deg(0.0)
        self.canvas.set_scale_xy(1.0, 1.0)
        if self._crop_box is not None and self._full_rgba is not None:
            h, w = self._full_rgba.shape[:2]
            self._crop_box = _clamp_crop(self._crop_box, w, h, rotation_deg=0.0)
            self.canvas.set_crop_box(self._crop_box)
        self._update_location_ui()
        self._schedule_preview()

    def _sync_transform_widgets(self) -> None:
        widgets = (
            self.rotation_spin,
            self.rotation_slider,
            self.scale_spin,
            self.scale_slider,
            self.scale_x_spin,
            self.scale_y_spin,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            self.rotation_spin.setValue(self._rotation_deg)
            self.rotation_slider.setValue(int(round(self._rotation_deg * 10.0)))
            avg_pct = 0.5 * (self._scale_x + self._scale_y) * 100.0
            self.scale_spin.setValue(round(avg_pct, 1))
            self.scale_slider.setValue(int(round(avg_pct)))
            self.scale_x_spin.setValue(round(self._scale_x * 100.0, 1))
            self.scale_y_spin.setValue(round(self._scale_y * 100.0, 1))
        finally:
            for w in widgets:
                w.blockSignals(False)

    def add_polygon(self, kind: str, pts: list[tuple[float, float]]) -> None:
        if kind not in ("keep", "erase") or len(pts) < 3:
            return
        clean = [(float(x), float(y)) for x, y in pts]
        self._cut_polygons.append((kind, clean))
        self.canvas.set_polygons(self._cut_polygons)
        self._update_location_ui()
        self._schedule_preview()

    def clear_crop(self) -> None:
        self._crop_box = None
        self.canvas.set_crop_box(None)
        self._update_location_ui()
        self._schedule_preview()

    def clear_cutouts(self) -> None:
        self._cut_polygons.clear()
        self.canvas.set_polygons([])
        self.canvas.clear_draft()
        self._update_location_ui()
        self._schedule_preview()

    def reset_edits(self) -> None:
        widgets = (
            self.auto_enhance_chk,
            self.feather_slider,
            self.brightness_slider,
            self.contrast_slider,
            self.saturation_slider,
            self.gamma_slider,
            self.sharpness_slider,
            self.denoise_slider,
            self.upscale_combo,
        )
        for w in widgets:
            w.blockSignals(True)
        try:
            self.auto_enhance_chk.setChecked(False)
            self.feather_slider.setValue(0)
            self._feather_val.setText("0 px")
            self.brightness_slider.setValue(0)
            self._brightness_val.setText("0")
            self.contrast_slider.setValue(0)
            self._contrast_val.setText("0")
            self.saturation_slider.setValue(0)
            self._saturation_val.setText("0")
            self.gamma_slider.setValue(100)
            self._gamma_val.setText("1.00")
            self.sharpness_slider.setValue(0)
            self._sharpness_val.setText("0")
            self.denoise_slider.setValue(0)
            self._denoise_val.setText("0")
            self.upscale_combo.setCurrentIndex(0)
            self._rotation_deg = 0.0
            self._scale_x = 1.0
            self._scale_y = 1.0
        finally:
            for w in widgets:
                w.blockSignals(False)
        self._sync_transform_widgets()
        self.canvas.set_rotation_deg(0.0)
        self.canvas.set_scale_xy(1.0, 1.0)
        self._update_location_ui()
        self.render_preview()

    def current_recipe(self) -> EditRecipe:
        upscale_data = self.upscale_combo.currentData()
        upscale = float(upscale_data) if upscale_data is not None else 1.0
        return EditRecipe(
            crop_box=tuple(self._crop_box) if self._crop_box is not None else None,
            cut_polygons=[(k, list(pts)) for k, pts in self._cut_polygons],
            feather_px=float(self.feather_slider.value()),
            auto_enhance=bool(self.auto_enhance_chk.isChecked()),
            brightness=float(self.brightness_slider.value()),
            contrast=float(self.contrast_slider.value()),
            saturation=float(self.saturation_slider.value()),
            gamma=round(self.gamma_slider.value() / 100.0, 2),
            sharpness=float(self.sharpness_slider.value()),
            denoise=float(self.denoise_slider.value()),
            upscale=upscale,
            location_locked=bool(self.lock_chk.isChecked()),
            rotation_deg=float(self._rotation_deg),
            scale_x=float(self._scale_x),
            scale_y=float(self._scale_y),
        )

    @staticmethod
    def _file_mark(path) -> tuple | None:
        try:
            s = Path(path).stat() if path else None
        except OSError:
            s = None
        return None if s is None else (s.st_mtime_ns, s.st_size)

    def _nothing_to_lose(self) -> bool:
        """Is the work on this picture saved, or is there none?"""
        now = self.current_recipe()
        return now == self._saved_recipe or now == EditRecipe(
            feather_px=now.feather_px, location_locked=now.location_locked)  # (these two alone change nothing)

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        """The closed studio is kept for the next time, but not its full-size picture (hundreds of MB): that is read
        from its file again then. Not when the file is another one by now (saved over, say) or is not there, nor with
        work that is not saved: something may happen to the file."""
        super().hideEvent(event)
        if (not event.spontaneous() and self._full_rgba is not None and self._full_rgba is not self._preview_src_rgba
                and self._read_mark is not None and self._read_mark == self._file_mark(self._source_path)
                and self._nothing_to_lose()):
            self._full_rgba = None
            self._put_away = True

    def of_a_closed_design(self, project) -> bool:
        """Is the picture here a photo of a design that is not open any more?"""
        return self._scene_model is not None and not any(m is self._scene_model for m in project.models)

    def showEvent(self, event: QtGui.QShowEvent) -> None:
        self._take_out()
        super().showEvent(event)

    def _take_out(self) -> None:
        """Read the picture that hideEvent let go of again."""
        if not self._put_away:
            return
        path, say = Path(self._source_path), ""
        mark, worked = self._file_mark(path), self.current_recipe() == self._saved_recipe
        try:
            with _waiting():
                rgba = _normalize_rgba(load_tiff_document(path)[0])
        except Exception as exc:  # it is away, or still being written
            say = (f"{path.name} can not be read now. Your work on it is kept: open the studio again when the file is "
                   f"back.\n\n({exc})")
        else:
            if mark == self._read_mark:
                self._full_rgba, self._put_away = rgba, False
                self.render_preview()  # (one that was still to come when this was closed)
            else:  # another picture: what was cut or cropped (and saved) does not fit it
                del rgba
                model = self._scene_model
                if (self.load_file(path) if model is None else self.load_scene_model(model)) and worked:
                    say = f"{path.name} was changed by another program, so it was opened anew, without the cuts made before."
        self._sync_action_enabled()
        if say:
            QtCore.QTimer.singleShot(0, self, lambda: self._notify_error(say))  # once this window shows

    def load_file(self, path: str | Path) -> bool:
        """Load a TIFF / GeoTIFF (or image) file at full resolution with its GeoRef."""
        p = Path(path)
        mark = self._file_mark(p)
        try:
            with _waiting():
                rgba, geo = load_tiff_document(p)
        except Exception as exc:
            self._notify_error(f"Could not open {p.name}: {exc}")
            return False

        self._scene_model = None
        self._read_mark, self._put_away, self._saved_recipe = mark, False, None
        self._source_path = str(p.resolve())
        self._full_rgba = _normalize_rgba(rgba)
        self._full_geo = geo
        self._crop_box = None
        self._cut_polygons = []
        self._rotation_deg = 0.0
        self._scale_x = 1.0
        self._scale_y = 1.0
        self._sync_transform_widgets()
        self._build_preview_source()

        h, w = self._full_rgba.shape[:2]
        self.canvas.set_rotation_deg(0.0)
        self.canvas.set_scale_xy(1.0, 1.0)
        self.canvas.set_crop_box(None)
        self.canvas.set_polygons([])
        self.canvas.clear_draft()
        self.canvas.set_images(self._preview_src_rgba, self._preview_src_rgba, src_size=(w, h), fit=True)
        self.setWindowTitle(f"TIFF / GeoTIFF Photo Studio — {p.name}")

        self._update_location_ui()
        self._sync_action_enabled()
        self.render_preview()
        return True

    def load_scene_model(self, model: Any) -> bool:
        """Load a SketchMapper ground-photo ModelObject (preferring its disk file if present)."""
        if model is None:
            return False
        src = str(getattr(model, "source", "") or "")
        loaded_from_disk = False
        rgba: np.ndarray | None = None
        geo: GeoRef | None = None

        # If this scene model was already cropped/rotated/edited in TIFF Studio, its
        # in-scene texture matches its 3D quad vertices 1:1 — prefer the live texture
        # over the uncropped original disk file so a 2nd Apply never squashes pixels.
        use_live_texture = bool(getattr(model, "_tiff_studio_edited", False))
        mark = self._file_mark(src)
        if not use_live_texture and src and Path(src).is_file():
            try:
                with _waiting():
                    rgba, geo = load_tiff_document(src)
                loaded_from_disk = True
            except Exception:
                loaded_from_disk = False

        if not loaded_from_disk:
            parts = getattr(model, "parts", None) or []
            img = None
            for part in parts:
                if getattr(part, "image", None) is not None:
                    img = part.image
                    break
            if img is None:
                self._notify_error(f"Model '{getattr(model, 'name', '')}' has no photo texture to edit.")
                return False
            rgba = _normalize_rgba(img)
            h, w = rgba.shape[:2]
            saved_geo = getattr(model, "_tiff_studio_geo", None)
            if isinstance(saved_geo, GeoRef) and saved_geo.has_location:
                geo = GeoRef(
                    wf=saved_geo.wf,
                    epsg=saved_geo.epsg,
                    raw_geokeys=saved_geo.raw_geokeys,
                    raw_double_params=saved_geo.raw_double_params,
                    raw_ascii_params=saved_geo.raw_ascii_params,
                    prj_text=saved_geo.prj_text,
                    source_path=src,
                    orig_size=(w, h),
                    how=saved_geo.how,
                    locked=saved_geo.locked,
                )
            else:
                geo = GeoRef(
                    wf=None,
                    epsg=None,
                    source_path=src,
                    orig_size=(w, h),
                    how="scene ground photo",
                    locked=True,
                )

        self._scene_model = model
        self._source_path = src if loaded_from_disk else ""
        self._read_mark, self._put_away, self._saved_recipe = (mark if loaded_from_disk else None), False, None
        self._full_rgba = _normalize_rgba(rgba)
        self._full_geo = geo
        self._crop_box = None
        self._cut_polygons = []
        self._rotation_deg = 0.0
        self._scale_x = 1.0
        self._scale_y = 1.0
        self._sync_transform_widgets()
        self._build_preview_source()

        h, w = self._full_rgba.shape[:2]
        self.canvas.set_rotation_deg(0.0)
        self.canvas.set_scale_xy(1.0, 1.0)
        self.canvas.set_crop_box(None)
        self.canvas.set_polygons([])
        self.canvas.clear_draft()
        self.canvas.set_images(self._preview_src_rgba, self._preview_src_rgba, src_size=(w, h), fit=True)
        m_name = getattr(model, "name", "Ground Photo")
        self.setWindowTitle(f"TIFF / GeoTIFF Photo Studio — {m_name}")

        self._update_location_ui()
        self._sync_action_enabled()
        self.render_preview()
        return True

    def render_preview(self) -> np.ndarray | None:
        """Render the live preview synchronously and update the canvas."""
        if self._preview_timer.isActive():
            self._preview_timer.stop()
        if self._preview_src_rgba is None or self._full_rgba is None:
            self._last_preview_rgba = None
            return None

        recipe = self.current_recipe()
        scale = self._preview_scale

        # Map polygons & feather into preview pixel space; keep canvas uncropped so
        # crop handles, polygon vertices, and Before/After wipe stay 1:1 aligned!
        scaled_polys = [
            (k, [(x * scale, y * scale) for x, y in pts])
            for k, pts in recipe.cut_polygons
        ]
        canvas_recipe = EditRecipe(
            crop_box=None,
            cut_polygons=scaled_polys,
            feather_px=recipe.feather_px * scale,
            auto_enhance=recipe.auto_enhance,
            brightness=recipe.brightness,
            contrast=recipe.contrast,
            saturation=recipe.saturation,
            gamma=recipe.gamma,
            sharpness=recipe.sharpness,
            denoise=recipe.denoise,
            upscale=1.0,
            location_locked=recipe.location_locked,
        )

        after_canvas, _ = apply_recipe(self._preview_src_rgba, canvas_recipe, None)
        self.canvas.set_after_image(after_canvas)
        self._update_location_ui()

        # Return cropped/rotated preview slice if crop or rotation is active
        if recipe.crop_box is not None or abs(recipe.rotation_deg) > 1e-5:
            scaled_crop = None
            if recipe.crop_box is not None:
                x0, y0, x1, y1 = recipe.crop_box
                scaled_crop = (
                    int(round(x0 * scale)),
                    int(round(y0 * scale)),
                    int(round(x1 * scale)),
                    int(round(y1 * scale)),
                )
            out, _ = apply_recipe(
                after_canvas,
                EditRecipe(
                    crop_box=scaled_crop,
                    rotation_deg=recipe.rotation_deg,
                    scale_x=1.0,
                    scale_y=1.0,
                    upscale=1.0,
                    location_locked=False,
                ),
                None,
            )
        else:
            out = after_canvas

        self._last_preview_rgba = out
        return out

    def export_geotiff(
        self,
        out_path: str | Path,
        *,
        write_tfw: bool = True,
        write_prj: bool = True,
        flatten_transparent: bool = False,
    ) -> tuple[Path, GeoRef | None]:
        """Run full-resolution edit recipe and save a Location-Locked GeoTIFF (+ .tfw/.prj)."""
        if self._full_rgba is None:
            raise ValueError("No TIFF / GeoTIFF image is loaded.")

        recipe = self.current_recipe()
        with _waiting():
            edited_rgba, edited_geo = apply_recipe(self._full_rgba, recipe, self._full_geo)
            out_geo = edited_geo if (recipe.location_locked and edited_geo is not None and edited_geo.has_location) else None
            saved = save_geotiff(
                out_path,
                edited_rgba,
                out_geo,
                write_tfw=write_tfw,
                write_prj=write_prj,
                flatten_transparent=flatten_transparent,
            )
        self._saved_recipe = recipe
        return Path(saved), out_geo

    def apply_to_scene(self):
        """Apply the full-resolution edited photo straight into the 3D scene (Location Locked)."""
        if self._full_rgba is None:
            self._notify_error("Load a TIFF or GeoTIFF first.")
            return None
        prj = getattr(self._win, "project", None) if self._win is not None else None
        if prj is None:
            self._notify_error("No active SketchMapper 3D project.")
            return None

        recipe = self.current_recipe()
        orig_h, orig_w = self._full_rgba.shape[:2]

        with _waiting():
            edited_rgba, edited_geo = apply_recipe(self._full_rgba, recipe, self._full_geo)
            has_alpha = bool(edited_rgba.shape[2] >= 4 and int(edited_rgba[..., 3].min()) < 255)
            tex_img = np.ascontiguousarray(edited_rgba if has_alpha else edited_rgba[..., :3])

            placed = None
            is_new_georef = False

            # Case 1: In-place update of an existing scene ground-photo ModelObject
            if self._scene_model is not None and self._scene_model in getattr(prj, "models", []):
                mdl = self._scene_model
                corners_world = crop_model_world_corners(
                    mdl,
                    recipe.crop_box,
                    orig_w,
                    orig_h,
                    rotation_deg=recipe.rotation_deg,
                    scale_x=recipe.scale_x,
                    scale_y=recipe.scale_y,
                    location_locked=recipe.location_locked,
                )
                corners_xy = np.asarray(corners_world, dtype=float)[:, :2]
                middle = corners_xy.mean(axis=0)
                try:
                    z = float(mdl.matrix[2, 3])
                except Exception:
                    z = float(prj.base_ground_z()) + 0.005

                prj.checkpoint()
                mdl.parts = [photo_ground.ground_part(tex_img, corners_xy - middle)]
                mdl.matrix = _make_translation(float(middle[0]), float(middle[1]), z)
                mdl._bounds_cache = None
                placed = mdl

            # Case 2: Place new photo onto the 3D ground at exact GeoTIFF coordinates
            else:
                corners = None
                local_corners = None
                epsg = None
                if recipe.location_locked and edited_geo is not None and edited_geo.has_location:
                    out_h, out_w = edited_rgba.shape[:2]
                    corners = photo_ground.world_corners(edited_geo.wf, out_w, out_h)
                    epsg = edited_geo.epsg
                    is_new_georef = True
                elif (
                    abs(recipe.scale_x - 1.0) > 1e-4
                    or abs(recipe.scale_y - 1.0) > 1e-4
                    or abs(recipe.rotation_deg) > 1e-4
                ):
                    # Unlocked / non-georeferenced: physically size the placed 3D quad to
                    # match the transformed raster (R(theta) @ S(sx, sy)) without shear.
                    sb = prj.scene_bounds() if hasattr(prj, "scene_bounds") else None
                    if sb is None:
                        centre, longest = np.zeros(2), 20.0
                    else:
                        lo_b, hi_b = (np.asarray(v, float) for v in sb)
                        centre = (lo_b[:2] + hi_b[:2]) * 0.5
                        longest = 1.3 * float(max(hi_b[:2] - lo_b[:2]))
                        longest = longest if longest > 0.0 else 20.0
                    out_h, out_w = edited_rgba.shape[:2]
                    ref_side = float(max(orig_w, orig_h, 1))
                    m_per_px = longest / ref_side
                    if recipe.crop_box is None:
                        rad = math.radians(normalize_rotation_deg(recipe.rotation_deg))
                        phys_w = (float(orig_w) * recipe.scale_x * abs(math.cos(rad)) + float(orig_h) * recipe.scale_y * abs(math.sin(rad))) * m_per_px
                        phys_h = (float(orig_w) * recipe.scale_x * abs(math.sin(rad)) + float(orig_h) * recipe.scale_y * abs(math.cos(rad))) * m_per_px
                    else:
                        cb = _clamp_crop(recipe.crop_box, orig_w, orig_h, rotation_deg=recipe.rotation_deg)
                        cw_ref = float(cb[2] - cb[0]) if cb is not None else float(orig_w)
                        ch_ref = float(cb[3] - cb[1]) if cb is not None else float(orig_h)
                        phys_w = cw_ref * float(recipe.scale_x) * m_per_px
                        phys_h = ch_ref * float(recipe.scale_y) * m_per_px
                    local_corners = centre + np.array(
                        [[-phys_w, phys_h], [phys_w, phys_h], [phys_w, -phys_h], [-phys_w, -phys_h]],
                        dtype=float,
                    ) * 0.5

                img_path = self._source_path or "tiff_studio_photo.tif"
                placed = prj.add_photo_ground(
                    img_path,
                    corners=corners,
                    epsg=epsg,
                    image=tex_img,
                    local_corners=local_corners,
                )

            if placed is not None:
                self._saved_recipe = recipe
                placed._tiff_studio_edited = True
                placed._tiff_studio_geo = (
                    edited_geo
                    if (recipe.location_locked and edited_geo is not None and edited_geo.has_location)
                    else None
                )

            # Lock model inside a locked group when Location Lock is active
            if placed is not None and recipe.location_locked:
                self._lock_model_in_project(prj, placed)

            # Live-refresh any building roofs following the scene's GeoTIFF
            if placed is not None:
                mtc.refresh_geotiff_textures(prj)

        # Refresh 3D viewport & UI panels
        if placed is not None and self._win is not None:
            if hasattr(self._win, "_after_model_change"):
                self._win._after_model_change()
            if hasattr(self._win, "selected_models"):
                self._win.selected_models = {placed.id}
            if hasattr(self._win, "_model_selection_changed"):
                self._win._model_selection_changed()
            if is_new_georef and hasattr(self._win, "reset_view"):
                self._win.reset_view()

            lock_note = "Location Locked" if recipe.location_locked else "Unlocked"
            msg = f"TIFF Studio applied '{placed.name}' to 3D scene ({lock_note})"
            sb = self._win.statusBar() if hasattr(self._win, "statusBar") else None
            if sb is not None:
                sb.showMessage(msg)
            cmd_bar = getattr(self._win, "cmd_bar", None)
            if cmd_bar is not None and hasattr(cmd_bar, "log"):
                cmd_bar.log(msg)

        return placed

    # ------------------------------------------------------------------ internals
    def _lock_model_in_project(self, prj: Any, model: Any) -> None:
        try:
            _, locked_mids = prj.locked_items()
            if model.id in locked_mids:
                return
        except Exception:
            pass
        try:
            owner_gid = prj.owner_of("model", model.id) if hasattr(prj, "owner_of") else None
            if owner_gid is not None:
                prj.set_group_locked(owner_gid, True)
            elif hasattr(prj, "make_group") and hasattr(prj, "set_group_locked"):
                grp = prj.make_group([], [model.id], name=f"{model.name} (Location Locked)")
                prj.set_group_locked(grp.id, True)
        except Exception:
            pass

    def _build_preview_source(self) -> None:
        if self._full_rgba is None:
            self._preview_src_rgba = None
            self._preview_scale = 1.0
            return
        h, w = self._full_rgba.shape[:2]
        longest = max(h, w)
        if longest <= _PREVIEW_MAX_SIDE:
            self._preview_src_rgba = self._full_rgba
            self._preview_scale = 1.0
            return
        from PIL import Image

        k = _PREVIEW_MAX_SIDE / float(longest)
        nw = max(1, int(round(w * k)))
        nh = max(1, int(round(h * k)))
        im = Image.fromarray(self._full_rgba, mode="RGBA").resize((nw, nh), Image.LANCZOS)
        self._preview_src_rgba = np.ascontiguousarray(np.asarray(im, dtype=np.uint8))
        self._preview_scale = nw / float(w)

    def _schedule_preview(self) -> None:
        if self._full_rgba is None:
            return
        self._preview_timer.start()

    def _on_split_toggled(self, checked: bool) -> None:
        self.canvas.set_split_enabled(checked)

    def _on_canvas_crop_changed(self, box: tuple[int, int, int, int] | None) -> None:
        self._crop_box = box
        self._update_location_ui()
        self._schedule_preview()

    def _on_canvas_polygon_added(self, kind: str, pts: list[tuple[float, float]]) -> None:
        self._cut_polygons.append((kind, list(pts)))
        self.canvas.set_polygons(self._cut_polygons)
        self._update_location_ui()
        self._schedule_preview()

    def _on_canvas_zoom_changed(self, zoom: float) -> None:
        self.zoom_label.setText(f"{int(round(zoom * 100.0))}%")

    def _on_canvas_rotation_changed(self, deg: float) -> None:
        self._rotation_deg = round(normalize_rotation_deg(deg), 2)
        self._sync_transform_widgets()
        self._update_location_ui()

    def _on_canvas_scale_changed(self, sx: float, sy: float) -> None:
        self._scale_x = round(float(max(0.25, min(4.0, sx))), 4)
        self._scale_y = round(float(max(0.25, min(4.0, sy))), 4)
        self._sync_transform_widgets()
        self._update_location_ui()

    def _on_rotation_spin_changed(self, val: float) -> None:
        self._rotation_deg = round(normalize_rotation_deg(val), 2)
        if abs(val - self._rotation_deg) > 1e-6:
            self.rotation_spin.blockSignals(True)
            self.rotation_spin.setValue(self._rotation_deg)
            self.rotation_spin.blockSignals(False)
        self.rotation_slider.blockSignals(True)
        self.rotation_slider.setValue(int(round(self._rotation_deg * 10.0)))
        self.rotation_slider.blockSignals(False)
        self.canvas.set_rotation_deg(self._rotation_deg)
        self._reclamp_crop_if_axis_aligned()
        self._update_location_ui()
        self._schedule_preview()

    def _on_rotation_slider_changed(self, val: int) -> None:
        self._rotation_deg = round(normalize_rotation_deg(val / 10.0), 2)
        self.rotation_spin.blockSignals(True)
        self.rotation_spin.setValue(self._rotation_deg)
        self.rotation_spin.blockSignals(False)
        self.canvas.set_rotation_deg(self._rotation_deg)
        self._reclamp_crop_if_axis_aligned()
        self._update_location_ui()

    def _on_scale_spin_changed(self, pct: float) -> None:
        s = float(max(0.25, min(4.0, pct / 100.0)))
        self._scale_x = round(s, 4)
        self._scale_y = round(s, 4)
        self._sync_transform_widgets()
        self.canvas.set_scale_xy(self._scale_x, self._scale_y)
        self._update_location_ui()
        self._schedule_preview()

    def _on_scale_slider_changed(self, pct: int) -> None:
        s = float(max(0.25, min(4.0, pct / 100.0)))
        self._scale_x = round(s, 4)
        self._scale_y = round(s, 4)
        self._sync_transform_widgets()
        self.canvas.set_scale_xy(self._scale_x, self._scale_y)
        self._update_location_ui()

    def _on_scale_x_spin_changed(self, pct: float) -> None:
        sx = float(max(0.25, min(4.0, pct / 100.0)))
        self._scale_x = round(sx, 4)
        if self._lock_aspect:
            self._scale_y = self._scale_x
        self._sync_transform_widgets()
        self.canvas.set_scale_xy(self._scale_x, self._scale_y)
        self._update_location_ui()
        self._schedule_preview()

    def _on_scale_y_spin_changed(self, pct: float) -> None:
        sy = float(max(0.25, min(4.0, pct / 100.0)))
        self._scale_y = round(sy, 4)
        if self._lock_aspect:
            self._scale_x = self._scale_y
        self._sync_transform_widgets()
        self.canvas.set_scale_xy(self._scale_x, self._scale_y)
        self._update_location_ui()
        self._schedule_preview()

    def _on_lock_aspect_toggled(self, checked: bool) -> None:
        self._lock_aspect = bool(checked)
        self.canvas.set_lock_aspect(self._lock_aspect)
        if self._lock_aspect and abs(self._scale_x - self._scale_y) > 1e-4:
            self._scale_y = self._scale_x
            self._sync_transform_widgets()
            self.canvas.set_scale_xy(self._scale_x, self._scale_y)
            self._update_location_ui()

    def _on_lock_toggled(self, _checked: bool) -> None:
        self._update_location_ui()

    def _on_upscale_changed(self, _idx: int) -> None:
        self._update_location_ui()
        self._schedule_preview()

    def _update_location_ui(self) -> None:
        locked = bool(self.lock_chk.isChecked())
        geo = self._full_geo

        if geo is not None and geo.has_location:
            if locked:
                parts = ["🔒 Location Locked"]
                if geo.epsg is not None:
                    parts.append(f"EPSG:{geo.epsg}")
                elif geo.how:
                    parts.append(geo.how)
                px_m = self._effective_pixel_size_m()
                if px_m is not None:
                    parts.append(f"{px_m:.3f} m/px")
                self._set_lock_badge(" · ".join(parts), "locked")
            else:
                self._set_lock_badge("🔓 Location Unlocked (GeoTIFF tags omitted)", "unlocked")
        elif self._scene_model is not None:
            if locked:
                self._set_lock_badge("🔒 Scene Position Locked", "locked")
            else:
                self._set_lock_badge("🔓 Scene Position Unlocked", "unlocked")
        else:
            self._set_lock_badge("No GPS tags in file", "none")

        # Update dynamic button text while preserving objectNames
        self.save_btn.setText(
            "Save Location-Locked GeoTIFF…" if (locked and geo is not None and geo.has_location) else "Save Edited TIFF…"
        )
        self.apply_btn.setText(
            "Apply to 3D Scene (Location Locked)" if locked else "Apply to 3D Scene"
        )

        # Update transform status helper note
        if self._crop_box is not None:
            if locked and (self._scene_model is not None or (geo is not None and geo.has_location)):
                self.transform_note_label.setText("Oriented crop · Rotated frame stays GPS/Location Locked.")
            else:
                self.transform_note_label.setText("Oriented crop · Drag top ↻ circle or type exact degrees.")
        else:
            if locked and geo is not None and geo.has_location and abs(self._rotation_deg) > 1e-4:
                self.transform_note_label.setText(
                    "Raster rotated · GeoTIFF keeps North locked (uncheck Location Lock to rotate freely in 3D)."
                )
            elif not locked:
                self.transform_note_label.setText("Free transform · Rotation & scale apply directly to 3D quad.")
            else:
                self.transform_note_label.setText("Drag top ↻ handle on canvas or enter exact degrees.")

        # Dimensions & physical footprint summary
        if self._full_rgba is None:
            self.dims_label.setText("No image loaded")
            self.mask_summary_label.setText("Crop: Full image · Cutouts: 0")
            return

        src_h, src_w = self._full_rgba.shape[:2]
        rot = normalize_rotation_deg(self._rotation_deg)
        rad = math.radians(rot)
        k = float(self.upscale_combo.currentData() or 1.0)
        eff_crop = _clamp_crop(self._crop_box, src_w, src_h, rotation_deg=rot)
        if eff_crop is not None:
            cw = max(1.0, float(eff_crop[2] - eff_crop[0]))
            ch = max(1.0, float(eff_crop[3] - eff_crop[1]))
            crop_txt = f"Crop: {int(round(cw))}×{int(round(ch))} px"
            if abs(rot) > 1e-4:
                crop_txt += f" ({rot:+.1f}°)"
            out_w = max(1, int(round(cw * self._scale_x * k)))
            out_h = max(1, int(round(ch * self._scale_y * k)))
        else:
            ws = float(src_w) * self._scale_x
            hs = float(src_h) * self._scale_y
            base_w = ws * abs(math.cos(rad)) + hs * abs(math.sin(rad))
            base_h = ws * abs(math.sin(rad)) + hs * abs(math.cos(rad))
            crop_txt = f"Full image ({rot:+.1f}°)" if abs(rot) > 1e-4 else "Crop: Full image"
            out_w = max(1, int(round(base_w * k)))
            out_h = max(1, int(round(base_h * k)))

        dims_txt = f"Source: {src_w}×{src_h} px -> Output: {out_w}×{out_h} px"
        if abs(rot) > 1e-4:
            dims_txt += f" · Rot: {rot:+.1f}°"
        footprint = self._effective_footprint_m(out_w, out_h)
        if footprint is not None:
            dims_txt += f" · Footprint: {footprint[0]:.1f}m × {footprint[1]:.1f}m"
        self.dims_label.setText(dims_txt)

        n_keep = sum(1 for kind, _ in self._cut_polygons if kind == "keep")
        n_erase = sum(1 for kind, _ in self._cut_polygons if kind == "erase")
        if n_keep or n_erase:
            self.mask_summary_label.setText(f"{crop_txt} · Keep: {n_keep} · Cut Out: {n_erase}")
        else:
            self.mask_summary_label.setText(f"{crop_txt} · Cutouts: 0")

    def _effective_pixel_size_m(self) -> float | None:
        geo = self._full_geo
        if geo is None or not geo.has_location:
            return None
        k = float(self.upscale_combo.currentData() or 1.0)
        try:
            tgeo = transform_georef(
                geo,
                self._crop_box,
                upscale=k,
                rotation_deg=self._rotation_deg,
                scale_x=self._scale_x,
                scale_y=self._scale_y,
            )
            px = tgeo.pixel_size_m()
            if px is not None:
                return 0.5 * (float(px[0]) + float(px[1]))
        except Exception:
            pass
        return None

    def _effective_footprint_m(self, out_w: int, out_h: int) -> tuple[float, float] | None:
        geo = self._full_geo
        if geo is not None and geo.has_location:
            k = float(self.upscale_combo.currentData() or 1.0)
            try:
                tgeo = transform_georef(
                    geo,
                    self._crop_box,
                    upscale=k,
                    new_size=(out_w, out_h),
                    rotation_deg=self._rotation_deg,
                    scale_x=self._scale_x,
                    scale_y=self._scale_y,
                )
                return tgeo.footprint_size_m(out_w, out_h)
            except Exception:
                return None
        if self._scene_model is not None and self._full_rgba is not None:
            try:
                orig_h, orig_w = self._full_rgba.shape[:2]
                c = crop_model_world_corners(
                    self._scene_model,
                    self._crop_box,
                    orig_w,
                    orig_h,
                    rotation_deg=self._rotation_deg,
                    scale_x=self._scale_x,
                    scale_y=self._scale_y,
                    location_locked=bool(self.lock_chk.isChecked()),
                )
                w_m = float(np.linalg.norm(c[1] - c[0]))
                h_m = float(np.linalg.norm(c[3] - c[0]))
                return (w_m, h_m)
            except Exception:
                return None
        return None

    def _set_lock_badge(self, text: str, state: str) -> None:
        self.lock_badge.setText(text)
        if self.lock_badge.property("lockState") != state:
            self.lock_badge.setProperty("lockState", state)
            st = self.lock_badge.style()
            if st is not None:
                st.unpolish(self.lock_badge)
                st.polish(self.lock_badge)

    def _sync_action_enabled(self) -> None:
        has_img = self._full_rgba is not None
        has_prj = self._win is not None and getattr(self._win, "project", None) is not None
        self.save_btn.setEnabled(has_img)
        self.apply_btn.setEnabled(has_img and has_prj)
        self.clear_crop_btn.setEnabled(has_img)
        self.clear_cutouts_btn.setEnabled(has_img)
        self.reset_edits_btn.setEnabled(has_img)
        self.reset_transform_btn.setEnabled(has_img)
        self.rotation_spin.setEnabled(has_img)
        self.rotation_slider.setEnabled(has_img)
        self.scale_spin.setEnabled(has_img)
        self.scale_slider.setEnabled(has_img)
        self.scale_x_spin.setEnabled(has_img)
        self.scale_y_spin.setEnabled(has_img)
        self.lock_aspect_chk.setEnabled(has_img)
        for b in self._transform_preset_btns:
            b.setEnabled(has_img)

    def _browse_open(self) -> None:
        start = _last_folder() or (str(Path(self._source_path).parent) if self._source_path else str(Path.home()))
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open TIFF / GeoTIFF Photo",
            start,
            TIFF_OPEN_FILTER,
        )
        if chosen:
            _remember_folder(chosen)
            self.load_file(chosen)

    def _browse_save(self) -> None:
        if self._full_rgba is None:
            return
        if self._source_path:
            p = Path(self._source_path)
            default_out = str(p.with_name(f"{p.stem}_edited.tif"))
        else:
            default_out = str(Path(_last_folder() or str(Path.home())) / "edited_geotiff.tif")
        out_path, _ = QtWidgets.QFileDialog.getSaveFileName(
            self,
            "Save Location-Locked GeoTIFF",
            default_out,
            TIFF_SAVE_FILTER,
        )
        if not out_path:
            return
        if not out_path.lower().endswith((".tif", ".tiff")):
            out_path += ".tif"
        try:
            saved, out_geo = self.export_geotiff(out_path)
            _remember_folder(saved)
            geo_note = (
                f"Location Locked (EPSG:{out_geo.epsg})"
                if (out_geo is not None and out_geo.epsg is not None)
                else ("Location Locked (GeoTIFF + .tfw)" if out_geo is not None else "Plain TIFF")
            )
            msg = f"Saved {saved.name} · {geo_note}"
            sb = self._win.statusBar() if (self._win is not None and hasattr(self._win, "statusBar")) else None
            if sb is not None:
                sb.showMessage(msg)
            cmd_bar = getattr(self._win, "cmd_bar", None) if self._win is not None else None
            if cmd_bar is not None and hasattr(cmd_bar, "log"):
                cmd_bar.log(msg)
        except Exception as exc:
            self._notify_error(f"Could not save GeoTIFF: {exc}")

    def _on_apply_clicked(self) -> None:
        try:
            self.apply_to_scene()
        except Exception as exc:
            self._notify_error(f"Could not apply photo to 3D scene: {exc}")

    def _notify_error(self, msg: str) -> None:
        if self._win is not None and hasattr(self._win, "error"):
            self._win.error(msg)
        else:
            QtWidgets.QMessageBox.warning(self, "TIFF / GeoTIFF Photo Studio", msg)


def open_tiff_studio_dialog(
    win: Any = None,
    path: str | Path | None = None,
    model: Any = None,
) -> TiffStudioDialog:
    """Open (or reuse) the non-blocking TIFF / GeoTIFF Photo Studio dialog."""
    dlg = getattr(win, "_tiff_studio_dlg", None) if win is not None else None
    if dlg is not None:
        try:
            _ = dlg.isVisible()
        except RuntimeError:
            dlg = None

    if dlg is None:
        dlg = TiffStudioDialog(win)
        if win is not None:
            win._tiff_studio_dlg = dlg

    if model is not None:
        dlg.load_scene_model(model)
    elif path is not None:
        dlg.load_file(path)

    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg
