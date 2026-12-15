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

from .. import photo_ground
from ..tiff_studio import (
    EditRecipe,
    GeoRef,
    apply_recipe,
    crop_model_world_corners,
    load_tiff_document,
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
_SPLIT_HIT_PX = 10.0
_POLY_CLOSE_PX = 11.0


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
) -> tuple[int, int, int, int] | None:
    if crop is None or src_w <= 0 or src_h <= 0:
        return None
    x0, y0, x1, y1 = (float(v) for v in crop)
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    ix0 = max(0, min(src_w - 1, int(round(x0))))
    iy0 = max(0, min(src_h - 1, int(round(y0))))
    ix1 = max(ix0 + 1, min(src_w, int(round(x1))))
    iy1 = max(iy0 + 1, min(src_h, int(round(y1))))
    if ix1 - ix0 < 2 or iy1 - iy0 < 2:
        return None
    return (ix0, iy0, ix1, iy1)


class TiffCanvasWidget(QtWidgets.QWidget):
    """Interactive Photoshop-style preview canvas for TIFF / GeoTIFF editing."""

    cropChanged = QtCore.Signal(object)          # (x0, y0, x1, y1) | None in source pixels
    polygonAdded = QtCore.Signal(str, object)    # ("keep" | "erase", [(x, y), ...])
    zoomChanged = QtCore.Signal(float)
    cursorMoved = QtCore.Signal(int, int)        # (sx, sy) or (-1, -1)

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
        self._crop_drag_mode: str | None = None  # "new" or handle key ("tl","t","tr","r","br","b","bl","l")
        self._crop_anchor_src = QtCore.QPointF()
        self._crop_draft: tuple[float, float, float, float] | None = None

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
            else:
                self._fit_pending = True
        self.update()

    def set_after_image(self, after_rgba: np.ndarray | None) -> None:
        self._after_pm = _rgba_to_pixmap(after_rgba)
        self.update()

    def set_tool(self, mode: str) -> None:
        if mode not in ("pan", "crop", "keep_poly", "erase_poly"):
            return
        if self._tool != mode:
            self._draft_poly.clear()
            self._crop_drag_mode = None
            self._crop_draft = None
        self._tool = mode
        self._refresh_cursor()
        self.update()

    def tool(self) -> str:
        return self._tool

    def set_crop_box(self, crop_box: tuple[int, int, int, int] | None) -> None:
        self._crop_box = _clamp_crop(crop_box, self._src_w, self._src_h)
        self._crop_draft = None
        self.update()

    def crop_box(self) -> tuple[int, int, int, int] | None:
        return self._crop_box

    def set_polygons(self, polygons: list[tuple[str, list[tuple[float, float]]]]) -> None:
        self._committed_polys = [(str(k), [(float(x), float(y)) for x, y in pts]) for k, pts in polygons]
        self.update()

    def clear_draft(self) -> None:
        self._draft_poly.clear()
        self._crop_drag_mode = None
        self._crop_draft = None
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
        self._pan = QtCore.QPointF(anchor.x() - sx * self._zoom, anchor.y() - sy * self._zoom)
        self.zoomChanged.emit(self._zoom)
        self.update()

    def zoom_in(self) -> None:
        self.set_zoom(self._zoom * 1.25)

    def zoom_out(self) -> None:
        self.set_zoom(self._zoom / 1.25)

    def fit_view(self) -> None:
        if self._src_w <= 0 or self._src_h <= 0:
            return
        pad = 28.0
        avail_w = max(40.0, self.width() - pad * 2.0)
        avail_h = max(40.0, self.height() - pad * 2.0)
        self._zoom = float(max(0.05, min(32.0, min(avail_w / self._src_w, avail_h / self._src_h))))
        img_w = self._src_w * self._zoom
        img_h = self._src_h * self._zoom
        self._pan = QtCore.QPointF((self.width() - img_w) * 0.5, (self.height() - img_h) * 0.5)
        self._fit_pending = False
        self.zoomChanged.emit(self._zoom)
        self.update()

    def src_to_widget(self, sx: float, sy: float) -> QtCore.QPointF:
        return QtCore.QPointF(self._pan.x() + sx * self._zoom, self._pan.y() + sy * self._zoom)

    def widget_to_src(self, wx: float, wy: float) -> tuple[float, float]:
        z = self._zoom if self._zoom > 1e-9 else 1.0
        return ((wx - self._pan.x()) / z, (wy - self._pan.y()) / z)

    # ------------------------------------------------------------------ internals
    def _image_rect_widget(self) -> QtCore.QRectF:
        if self._src_w <= 0 or self._src_h <= 0:
            return QtCore.QRectF()
        tl = self.src_to_widget(0.0, 0.0)
        return QtCore.QRectF(tl.x(), tl.y(), self._src_w * self._zoom, self._src_h * self._zoom)

    def _active_crop_rect_src(self) -> tuple[float, float, float, float] | None:
        if self._crop_draft is not None:
            x0, y0, x1, y1 = self._crop_draft
            return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))
        if self._crop_box is not None:
            return tuple(float(v) for v in self._crop_box)
        return None

    def _crop_handle_points(self, box: tuple[float, float, float, float]) -> dict[str, QtCore.QPointF]:
        x0, y0, x1, y1 = box
        xm, ym = (x0 + x1) * 0.5, (y0 + y1) * 0.5
        return {
            "tl": self.src_to_widget(x0, y0),
            "t": self.src_to_widget(xm, y0),
            "tr": self.src_to_widget(x1, y0),
            "r": self.src_to_widget(x1, ym),
            "br": self.src_to_widget(x1, y1),
            "b": self.src_to_widget(xm, y1),
            "bl": self.src_to_widget(x0, y1),
            "l": self.src_to_widget(x0, ym),
        }

    def _hit_crop_handle(self, pos: QtCore.QPointF) -> str | None:
        box = self._active_crop_rect_src()
        if box is None:
            return None
        for key, pt in self._crop_handle_points(box).items():
            if math.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= _HANDLE_RADIUS + 4.5:
                return key
        return None

    def _hit_split_line(self, pos: QtCore.QPointF) -> bool:
        if not self._split_enabled or self._src_w <= 0:
            return False
        rect = self._image_rect_widget()
        sx = rect.left() + rect.width() * self._split_pos
        return abs(pos.x() - sx) <= _SPLIT_HIT_PX and (rect.top() - 18.0 <= pos.y() <= rect.bottom() + 18.0)

    def _clamp_src(self, sx: float, sy: float) -> tuple[float, float]:
        return (
            float(max(0.0, min(float(self._src_w), sx))),
            float(max(0.0, min(float(self._src_h), sy))),
        )

    def _refresh_cursor(self, pos: QtCore.QPointF | None = None) -> None:
        if self._panning:
            self.setCursor(Qt.ClosedHandCursor)
            return
        if self._dragging_split or (pos is not None and self._hit_split_line(pos)):
            self.setCursor(Qt.SplitHCursor)
            return
        if self._tool == "crop" and pos is not None:
            h = self._hit_crop_handle(pos)
            if h in ("tl", "br"):
                self.setCursor(Qt.SizeFDiagCursor)
                return
            if h in ("tr", "bl"):
                self.setCursor(Qt.SizeBDiagCursor)
                return
            if h in ("t", "b"):
                self.setCursor(Qt.SizeVerCursor)
                return
            if h in ("l", "r"):
                self.setCursor(Qt.SizeHorCursor)
                return
        if self._tool == "pan":
            self.setCursor(Qt.OpenHandCursor)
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

        sx, sy = self._clamp_src(*self.widget_to_src(pos.x(), pos.y()))

        if self._tool == "crop":
            h = self._hit_crop_handle(pos)
            if h is not None and self._crop_box is not None:
                self._crop_drag_mode = h
                self._crop_draft = tuple(float(v) for v in self._crop_box)
            else:
                self._crop_drag_mode = "new"
                self._crop_anchor_src = QtCore.QPointF(sx, sy)
                self._crop_draft = (sx, sy, sx, sy)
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
            rect = self._image_rect_widget()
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

        if self._crop_drag_mode is not None and self._src_w > 0:
            sx, sy = self._clamp_src(*self.widget_to_src(pos.x(), pos.y()))
            if self._crop_drag_mode == "new":
                ax, ay = self._crop_anchor_src.x(), self._crop_anchor_src.y()
                self._crop_draft = (min(ax, sx), min(ay, sy), max(ax, sx), max(ay, sy))
            elif self._crop_draft is not None:
                x0, y0, x1, y1 = self._crop_draft
                m = self._crop_drag_mode
                if "l" in m:
                    x0 = sx
                if "r" in m:
                    x1 = sx
                if "t" in m:
                    y0 = sy
                if "b" in m:
                    y1 = sy
                self._crop_draft = (x0, y0, x1, y1)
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

        if event.button() == Qt.LeftButton and self._crop_drag_mode is not None:
            draft = self._crop_draft
            self._crop_drag_mode = None
            self._crop_draft = None
            clamped = _clamp_crop(draft, self._src_w, self._src_h)
            if clamped is not None:
                self._crop_box = clamped
                self.cropChanged.emit(self._crop_box)
            self.update()
            event.accept()

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._tool in ("keep_poly", "erase_poly"):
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
            if self._draft_poly or self._crop_drag_mode is not None:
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

        # Soft drop shadow behind image
        shadow_rect = img_rect.adjusted(-2, -2, 4, 5)
        p.fillRect(shadow_rect, QtGui.QColor(0, 0, 0, 95))

        # Checkerboard transparency background strictly clipped to image bounds
        p.save()
        p.setClipRect(img_rect)
        p.fillRect(img_rect, QtGui.QBrush(self._checker))
        p.restore()

        # Draw image(s): crisp nearest-neighbor when zoomed deep into fine pixels, smooth otherwise
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, self._zoom < 3.5)
        after_pm = self._after_pm or self._before_pm
        before_pm = self._before_pm or self._after_pm

        if self._split_enabled and before_pm is not None and after_pm is not None:
            split_x = img_rect.left() + img_rect.width() * self._split_pos
            left_clip = QtCore.QRectF(img_rect.left(), img_rect.top(), max(0.0, split_x - img_rect.left()), img_rect.height())
            right_clip = QtCore.QRectF(split_x, img_rect.top(), max(0.0, img_rect.right() - split_x), img_rect.height())

            p.save()
            p.setClipRect(left_clip)
            p.drawPixmap(img_rect, before_pm, QtCore.QRectF(before_pm.rect()))
            p.restore()

            p.save()
            p.setClipRect(right_clip)
            p.drawPixmap(img_rect, after_pm, QtCore.QRectF(after_pm.rect()))
            p.restore()
        elif after_pm is not None:
            p.drawPixmap(img_rect, after_pm, QtCore.QRectF(after_pm.rect()))

        # Subtle crisp image frame
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 36), 1.0))
        p.setBrush(Qt.NoBrush)
        p.drawRect(img_rect)

        # Committed polygon mask outlines
        self._paint_committed_polygons(p)

        # Crop box overlay & glowing cyan handles
        crop_src = self._active_crop_rect_src()
        if crop_src is not None:
            self._paint_crop_overlay(p, img_rect, crop_src)

        # Active draft polygon
        if self._draft_poly:
            self._paint_draft_polygon(p)

        # Before / After vertical wipe bar & labels
        if self._split_enabled and before_pm is not None and after_pm is not None:
            self._paint_split_overlay(p, img_rect)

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
            "Cut, mask, enhance & upscale while keeping exact real-world GeoTIFF coordinates locked.",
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

    def _paint_crop_overlay(
        self,
        p: QtGui.QPainter,
        img_rect: QtCore.QRectF,
        crop_src: tuple[float, float, float, float],
    ) -> None:
        x0, y0, x1, y1 = crop_src
        tl = self.src_to_widget(x0, y0)
        br = self.src_to_widget(x1, y1)
        cr = QtCore.QRectF(tl, br).normalized()

        # Dim outside crop rectangle within image bounds
        veil = QtGui.QColor(6, 10, 18, 145)
        p.save()
        p.setClipRect(img_rect)
        p.fillRect(QtCore.QRectF(img_rect.left(), img_rect.top(), img_rect.width(), max(0.0, cr.top() - img_rect.top())), veil)
        p.fillRect(QtCore.QRectF(img_rect.left(), cr.bottom(), img_rect.width(), max(0.0, img_rect.bottom() - cr.bottom())), veil)
        p.fillRect(QtCore.QRectF(img_rect.left(), cr.top(), max(0.0, cr.left() - img_rect.left()), cr.height()), veil)
        p.fillRect(QtCore.QRectF(cr.right(), cr.top(), max(0.0, img_rect.right() - cr.right()), cr.height()), veil)
        p.restore()

        # Rule-of-thirds guides inside crop box
        if cr.width() > 36 and cr.height() > 36:
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255, 55), 1.0))
            for frac in (1.0 / 3.0, 2.0 / 3.0):
                gx = cr.left() + cr.width() * frac
                gy = cr.top() + cr.height() * frac
                p.drawLine(QtCore.QPointF(gx, cr.top()), QtCore.QPointF(gx, cr.bottom()))
                p.drawLine(QtCore.QPointF(cr.left(), gy), QtCore.QPointF(cr.right(), gy))

        # Outer cyan glow + crisp cyan/blue border
        p.setBrush(Qt.NoBrush)
        p.setPen(QtGui.QPen(QtGui.QColor(34, 211, 238, 70), 5.0))
        p.drawRect(cr)
        p.setPen(QtGui.QPen(QtGui.QColor("#22d3ee"), 1.8))
        p.drawRect(cr)

        # 8 crisp resize handles
        p.setPen(QtGui.QPen(QtGui.QColor("#0b1220"), 1.3))
        p.setBrush(QtGui.QColor("#38bdf8"))
        for pt in self._crop_handle_points(crop_src).values():
            p.drawRect(QtCore.QRectF(pt.x() - 4.5, pt.y() - 4.5, 9.0, 9.0))

        # Crop size pill
        cw = max(1, int(round(x1 - x0)))
        ch = max(1, int(round(y1 - y0)))
        label = f"{cw} × {ch} px"
        fm = QtGui.QFontMetricsF(p.font())
        tw = fm.horizontalAdvance(label) + 14.0
        pill = QtCore.QRectF(cr.left(), max(8.0, cr.top() - 26.0), tw, 21.0)
        p.setPen(QtGui.QPen(QtGui.QColor("#22d3ee"), 1.0))
        p.setBrush(QtGui.QColor(11, 18, 32, 220))
        p.drawRoundedRect(pill, 6.0, 6.0)
        p.setPen(QtGui.QColor("#e0f7ff"))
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
            "crop": "Drag rectangle or handles to crop",
            "keep_poly": "Click Keep Inside vertices · Double/Right-click to close",
            "erase_poly": "Click Cut Out vertices · Double/Right-click to close",
        }
        px_str = (
            f"X: {self._cursor_px[0]}  Y: {self._cursor_px[1]} px"
            if self._cursor_px[0] >= 0
            else f"{self._src_w} × {self._src_h} px"
        )
        hud_text = f"{px_str}   ·   {hints.get(self._tool, '')}"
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
        self._preview_src_rgba: np.ndarray | None = None
        self._preview_scale: float = 1.0
        self._last_preview_rgba: np.ndarray | None = None

        self._crop_box: tuple[int, int, int, int] | None = None
        self._cut_polygons: list[tuple[str, list[tuple[float, float]]]] = []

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
        tb.setContentsMargins(8, 6, 8, 6)
        tb.setSpacing(6)

        self._tool_group = QtWidgets.QButtonGroup(self)
        self._tool_group.setExclusive(True)
        self._tool_buttons: dict[str, QtWidgets.QToolButton] = {}
        tool_specs = (
            ("pan", "Pan / Zoom", "TiffToolPan", "Pan and zoom around fine pixels (scroll wheel zooms)"),
            ("crop", "Rect Crop", "TiffToolCrop", "Drag a crop box directly on the photo (Location Locked)"),
            ("keep_poly", "Keep Polygon", "TiffToolKeepPoly", "Draw a green polygon to keep only the inside area"),
            ("erase_poly", "Cut Out Polygon", "TiffToolErasePoly", "Draw a red polygon to cut out / erase pixels"),
        )
        for key, label, obj_name, tip in tool_specs:
            btn = QtWidgets.QToolButton()
            btn.setText(label)
            btn.setObjectName(obj_name)
            btn.setProperty("tiffTool", True)
            btn.setCheckable(True)
            btn.setCursor(Qt.PointingHandCursor)
            btn.setToolTip(tip)
            btn.setMinimumHeight(30)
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
        self.split_btn.setText("Before / After")
        self.split_btn.setObjectName("TiffSplitBtn")
        self.split_btn.setProperty("tiffTool", True)
        self.split_btn.setCheckable(True)
        self.split_btn.setCursor(Qt.PointingHandCursor)
        self.split_btn.setToolTip("Toggle draggable vertical Before / After comparison wipe")
        self.split_btn.setMinimumHeight(30)
        self.split_btn.toggled.connect(self._on_split_toggled)
        tb.addWidget(self.split_btn)

        tb.addStretch(1)

        self.fit_btn = QtWidgets.QToolButton()
        self.fit_btn.setText("Fit View")
        self.fit_btn.setObjectName("TiffFitBtn")
        self.fit_btn.setProperty("tiffTool", True)
        self.fit_btn.setCursor(Qt.PointingHandCursor)
        self.fit_btn.setMinimumHeight(30)
        self.fit_btn.clicked.connect(lambda: self.canvas.fit_view())
        tb.addWidget(self.fit_btn)

        z_out = QtWidgets.QToolButton()
        z_out.setText("−")
        z_out.setObjectName("TiffZoomOutBtn")
        z_out.setProperty("tiffTool", True)
        z_out.setFixedSize(28, 30)
        z_out.clicked.connect(lambda: self.canvas.zoom_out())
        tb.addWidget(z_out)

        self.zoom_label = QtWidgets.QLabel("100%")
        self.zoom_label.setObjectName("TiffZoomLabel")
        self.zoom_label.setAlignment(Qt.AlignCenter)
        self.zoom_label.setFixedWidth(52)
        tb.addWidget(self.zoom_label)

        z_in = QtWidgets.QToolButton()
        z_in.setText("+")
        z_in.setObjectName("TiffZoomInBtn")
        z_in.setProperty("tiffTool", True)
        z_in.setFixedSize(28, 30)
        z_in.clicked.connect(lambda: self.canvas.zoom_in())
        tb.addWidget(z_in)

        left_col.addWidget(toolbar_frame)

        self.canvas = TiffCanvasWidget(self, dark=self._is_dark)
        self.canvas.cropChanged.connect(self._on_canvas_crop_changed)
        self.canvas.polygonAdded.connect(self._on_canvas_polygon_added)
        self.canvas.zoomChanged.connect(self._on_canvas_zoom_changed)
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
                padding: 4px 10px;
                font-size: 11.5px;
                font-weight: 600;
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
            QComboBox#TiffUpscaleCombo {{
                background: {field};
                color: {text};
                border: 1px solid {line};
                border-radius: 7px;
                padding: 4px 8px;
                font-size: 11.5px;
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
            self._crop_box = _clamp_crop(crop_box, w, h)
        self.canvas.set_crop_box(self._crop_box)
        self._update_location_ui()
        self._schedule_preview()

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
        finally:
            for w in widgets:
                w.blockSignals(False)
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
        )

    def load_file(self, path: str | Path) -> bool:
        """Load a TIFF / GeoTIFF (or image) file at full resolution with its GeoRef."""
        p = Path(path)
        try:
            with _waiting():
                rgba, geo = load_tiff_document(p)
        except Exception as exc:
            self._notify_error(f"Could not open {p.name}: {exc}")
            return False

        self._scene_model = None
        self._source_path = str(p.resolve())
        self._full_rgba = _normalize_rgba(rgba)
        self._full_geo = geo
        self._crop_box = None
        self._cut_polygons = []
        self._build_preview_source()

        h, w = self._full_rgba.shape[:2]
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

        if src and Path(src).is_file():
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
        self._full_rgba = _normalize_rgba(rgba)
        self._full_geo = geo
        self._crop_box = None
        self._cut_polygons = []
        self._build_preview_source()

        h, w = self._full_rgba.shape[:2]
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

        # Return cropped preview slice if a crop box is active
        if recipe.crop_box is not None:
            ph, pw = after_canvas.shape[:2]
            x0, y0, x1, y1 = recipe.crop_box
            px0 = max(0, min(pw - 1, int(round(x0 * scale))))
            py0 = max(0, min(ph - 1, int(round(y0 * scale))))
            px1 = max(px0 + 1, min(pw, int(round(x1 * scale))))
            py1 = max(py0 + 1, min(ph, int(round(y1 * scale))))
            out = np.ascontiguousarray(after_canvas[py0:py1, px0:px1])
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
                corners_world = crop_model_world_corners(mdl, recipe.crop_box, orig_w, orig_h)
                corners_xy = np.asarray(corners_world, dtype=float)[:, :2]
                middle = corners_xy.mean(axis=0)
                try:
                    z = float(mdl.matrix[2, 3])
                except Exception:
                    z = float(prj.ground_z()) + 0.005

                prj.checkpoint()
                mdl.parts = [photo_ground.ground_part(tex_img, corners_xy - middle)]
                mdl.matrix = _make_translation(float(middle[0]), float(middle[1]), z)
                mdl._bounds_cache = None
                placed = mdl

            # Case 2: Place new photo onto the 3D ground at exact GeoTIFF coordinates
            else:
                corners = None
                epsg = None
                if recipe.location_locked and edited_geo is not None and edited_geo.has_location:
                    out_h, out_w = edited_rgba.shape[:2]
                    corners = photo_ground.world_corners(edited_geo.wf, out_w, out_h)
                    epsg = edited_geo.epsg
                    is_new_georef = True

                img_path = self._source_path or "tiff_studio_photo.tif"
                placed = prj.add_photo_ground(img_path, corners=corners, epsg=epsg, image=tex_img)

            # Lock model inside a locked group when Location Lock is active
            if placed is not None and recipe.location_locked:
                self._lock_model_in_project(prj, placed)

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

        # Dimensions & physical footprint summary
        if self._full_rgba is None:
            self.dims_label.setText("No image loaded")
            self.mask_summary_label.setText("Crop: Full image · Cutouts: 0")
            return

        src_h, src_w = self._full_rgba.shape[:2]
        if self._crop_box is not None:
            cw = max(1, self._crop_box[2] - self._crop_box[0])
            ch = max(1, self._crop_box[3] - self._crop_box[1])
            crop_txt = f"Crop: {cw}×{ch} px"
        else:
            cw, ch = src_w, src_h
            crop_txt = "Crop: Full image"

        k = float(self.upscale_combo.currentData() or 1.0)
        out_w = max(1, int(round(cw * k)))
        out_h = max(1, int(round(ch * k)))

        dims_txt = f"Source: {src_w}×{src_h} px -> Output: {out_w}×{out_h} px"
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
            tgeo = transform_georef(geo, self._crop_box, upscale=k)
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
                tgeo = transform_georef(geo, self._crop_box, upscale=k, new_size=(out_w, out_h))
                return tgeo.footprint_size_m(out_w, out_h)
            except Exception:
                return None
        if self._scene_model is not None and self._full_rgba is not None:
            try:
                orig_h, orig_w = self._full_rgba.shape[:2]
                c = crop_model_world_corners(self._scene_model, self._crop_box, orig_w, orig_h)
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
