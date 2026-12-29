"""Preview and correction dialog for Floor plan from a picture (File > Floor plan from a picture... (to DXF)).

Shows the straightened floor-plan picture with interactive overlays for walls, doors, windows and rooms, lets the user
adjust detection (wall darkness, straightening), set the scale (wall thickness or known lengths), fix mistakes (draw
walls, cut doors/windows, flip door <-> window, delete walls/openings/rooms, rename rooms) with full Undo/Redo, and
export a layered DXF or add the closed rooms into the 3D model.
"""
from __future__ import annotations

import contextlib
import importlib.util
import itertools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import Point

from .. import features
from ..planpic import detect, edits
from ..planpic import picture as _picture
from ..planpic.model import DEFAULT_WALL_M, Opening, Plan, Room, Scale, Wall, door_swing_sign_px, with_length
from .facade_dialog import PHOTO_FILTER, qimage

MENU_LABEL = "Floor plan from a picture… (to DXF)"
CONFIRM_REPLACE_MSG = "Find again? Your corrections will be replaced."
CLOSE_MSG = "Your floor plan corrections aren't saved. Close anyway?"
DRAG_ALONG_MSG = "Drag along the wall, from one side of the opening to the other."
UNDO_STEPS = 50
FOLDER_KEY = "floorplan/folder"
TOOLS = ("select", "wall", "door", "window", "measure")
TOOL_LABELS = {
    "select": "Select",
    "wall": "Wall",
    "door": "Door",
    "window": "Window",
    "measure": "Measure",
}
_HIT_MARGIN_PX = 3.0
_DOUBLE_DOOR_M = 1.2
_ROOM_PALETTE = (
    (66, 165, 245),
    (102, 187, 106),
    (171, 71, 188),
    (255, 167, 38),
    (38, 198, 218),
    (236, 64, 122),
    (156, 204, 101),
    (126, 87, 194),
)


@contextlib.contextmanager
def _waiting():
    """Show a wait cursor while detection or DXF export runs."""
    QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        yield
    finally:
        QtWidgets.QApplication.restoreOverrideCursor()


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


def add_menu_entry(menu, win) -> QtGui.QAction | None:
    """Add "Floor plan from a picture… (to DXF)" to *menu* only while the "floorplan" feature is switched on."""
    if not features.enabled("floorplan"):
        return None
    act = menu.addAction(MENU_LABEL)
    act.triggered.connect(lambda *_: open_floorplan_dialog(win))
    return act


def open_floorplan_dialog(win, path: str | None = None) -> "FloorPlanDialog":
    """Show the main window's non-modal FloorPlanDialog. Without a *path* it comes back as it was when a picture is
    loaded (Open… in it takes another one); with nothing loaded yet it asks for a picture."""
    dlg = getattr(win, "_floorplan_dialog", None)
    if dlg is None:
        dlg = FloorPlanDialog(win)
        if win is not None:
            win._floorplan_dialog = dlg
    chosen = path
    if chosen is None and not dlg.has_picture():
        parent = win if isinstance(win, QtWidgets.QWidget) else dlg
        chosen, _ = QtWidgets.QFileDialog.getOpenFileName(
            parent,
            "Open floor plan picture",
            _last_folder() or str(Path.home()),
            PHOTO_FILTER,
        )
    if chosen:
        _remember_folder(chosen)
        dlg.load_picture(chosen)
    dlg.show()
    dlg.raise_()
    dlg.activateWindow()
    return dlg


def may_close(win) -> bool:
    """Asked before the app closes: False when the user wants to keep floor plan corrections that aren't saved yet."""
    dlg = getattr(win, "_floorplan_dialog", None)
    if dlg is None or getattr(win, "synchronous", False) or not dlg.has_unsaved_corrections():
        return True
    if dlg.confirm(CLOSE_MSG):
        return True
    dlg.show()  # back in view, to save them
    dlg.raise_()
    return False


def _seg_hit_dist(px: float, py: float, x0: float, y0: float, x1: float, y1: float,
                  thickness: float, margin: float) -> float | None:
    """Perpendicular distance to a horizontal/vertical segment if *(px, py)* lies inside its expanded hit box."""
    half = thickness / 2.0 + margin
    if y0 == y1:
        lo, hi = (x0, x1) if x0 <= x1 else (x1, x0)
        if lo - margin <= px <= hi + margin and abs(py - y0) <= half:
            return abs(py - y0)
    else:
        lo, hi = (y0, y1) if y0 <= y1 else (y1, y0)
        if lo - margin <= py <= hi + margin and abs(px - x0) <= half:
            return abs(px - x0)
    return None


def _door_swing_sign(plan: Plan, op: Opening) -> float:
    """Choose +1 or -1 along the opening's perpendicular axis, honoring ``op.swing`` and matching DXF export."""
    return float(door_swing_sign_px(plan, op))


class PlanCanvas(QtWidgets.QWidget):
    """Interactive canvas displaying the straightened picture and editable overlays for walls, doors, windows, rooms."""

    selectionChanged = QtCore.Signal(object)
    wallDrawn = QtCore.Signal(object, object)
    openingDrawn = QtCore.Signal(object, object, str)
    measured = QtCore.Signal(object, object)
    roomDoubleClicked = QtCore.Signal(object)
    doorContextMenuRequested = QtCore.Signal(object, QtCore.QPoint)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("FloorPlanCanvas")
        self.setMinimumSize(520, 420)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

        self.plan: Plan | None = None
        self.backdrop: np.ndarray | None = None  # the picture shown while there is no plan
        self.tool: str = "select"
        self.selected: Wall | Opening | Room | None = None
        self.measure_lines: list[tuple[tuple[float, float], tuple[float, float], float]] = []

        self._pixmap: QtGui.QPixmap | None = None
        self._pic_id: int | None = None
        self._pic_size: tuple[int, int] = (1, 1)
        self._zoom: float = 1.0
        self._pan: QtCore.QPointF = QtCore.QPointF(0.0, 0.0)
        self._pan_start: QtCore.QPointF | None = None
        self._pan_origin: QtCore.QPointF = QtCore.QPointF(0.0, 0.0)
        self._right_press_pos: QtCore.QPointF | None = None
        self._right_dragged: bool = False
        self._suppress_context_menu: bool = False
        self._drag_start: tuple[float, float] | None = None
        self._drag_end: tuple[float, float] | None = None

    # ---- state & view helpers
    def set_plan(self, plan: Plan | None, reset_view: bool = False) -> None:
        self.plan = plan
        self.selected = None
        self._drag_start = None
        self._drag_end = None
        self.sync_plan()
        if reset_view:
            self.reset_view()
        else:
            self.update()
        self.selectionChanged.emit(None)

    def sync_plan(self) -> None:
        """Refresh the cached pixmap if the picture changed (e.g. after undo/redo or Find again)."""
        pic = self.backdrop if self.plan is None else self.plan.picture
        if pic is None:
            self._pixmap = None
            self._pic_id = None
            self._pic_size = (1, 1)
        elif id(pic) != self._pic_id:
            self._pixmap = QtGui.QPixmap.fromImage(qimage(pic))
            self._pic_id = id(pic)
            self._pic_size = (int(pic.shape[1]), int(pic.shape[0]))
        self.update()

    def cancel_drag(self) -> bool:
        """Forget the wall, opening or length being drawn; False when nothing is."""
        if self._drag_start is None:
            return False
        self._drag_start = None
        self._drag_end = None
        self.update()
        return True

    def drag_wall(self) -> Wall | None:
        """The wall the drag in progress would make."""
        if self.plan is None or self._drag_start is None or self._drag_end is None:
            return None
        return self.plan.snapped_wall(self._drag_start, self._drag_end)

    def reset_view(self) -> None:
        self._zoom = 1.0
        self._pan = QtCore.QPointF(0.0, 0.0)
        self.update()

    def set_tool(self, name: str) -> None:
        self.tool = name
        self._drag_start = None
        self._drag_end = None
        self.setCursor(Qt.ArrowCursor if name == "select" else Qt.CrossCursor)
        self.update()

    def set_selected(self, item: Wall | Opening | Room | None) -> None:
        if item is not self.selected:
            self.selected = item
            self.selectionChanged.emit(item)
            self.update()

    def set_measure_lines(self, lines: list[tuple[tuple[float, float], tuple[float, float], float]]) -> None:
        self.measure_lines = list(lines)
        self.update()

    # ---- coordinate transforms
    def _transform(self) -> tuple[float, float, float]:
        pw, ph = self._pic_size
        margin = 12.0
        ww = max(1.0, float(self.width()) - 2.0 * margin)
        wh = max(1.0, float(self.height()) - 2.0 * margin)
        base_s = min(ww / max(1, pw), wh / max(1, ph))
        s = max(1e-6, base_s * self._zoom)
        ox = (self.width() - pw * s) / 2.0 + self._pan.x()
        oy = (self.height() - ph * s) / 2.0 + self._pan.y()
        return ox, oy, s

    def to_widget(self, x: float, y: float) -> QtCore.QPointF:
        ox, oy, s = self._transform()
        return QtCore.QPointF(ox + x * s, oy + y * s)

    def to_picture(self, pos: QtCore.QPointF | QtCore.QPoint) -> tuple[float, float]:
        ox, oy, s = self._transform()
        return ((float(pos.x()) - ox) / s, (float(pos.y()) - oy) / s)

    # ---- hit testing
    def item_at(self, x: float, y: float) -> Wall | Opening | Room | None:
        """Return the topmost item at picture pixel *(x, y)*: openings first, then walls, then rooms."""
        if self.plan is None:
            return None
        best_op: tuple[float, Opening] | None = None
        for op in self.plan.openings:
            d = _seg_hit_dist(x, y, op.x0, op.y0, op.x1, op.y1, op.thickness, _HIT_MARGIN_PX)
            if d is not None and (best_op is None or d < best_op[0]):
                best_op = (d, op)
        if best_op is not None:
            return best_op[1]

        best_wall: tuple[float, Wall] | None = None
        for w in self.plan.walls:
            d = _seg_hit_dist(x, y, w.x0, w.y0, w.x1, w.y1, w.thickness, _HIT_MARGIN_PX)
            if d is not None and (best_wall is None or d < best_wall[0]):
                best_wall = (d, w)
        if best_wall is not None:
            return best_wall[1]

        pt = Point(x, y)
        hits = [r for r in self.plan.rooms if r.polygon.covers(pt)]
        if hits:
            return min(hits, key=lambda r: r.polygon.area)
        return None

    # ---- mouse & wheel events
    def wheelEvent(self, e: QtGui.QWheelEvent) -> None:
        delta = e.angleDelta().y()
        if delta == 0:
            return
        pos = e.position()
        px, py = self.to_picture(pos)
        factor = 1.15 if delta > 0 else 1.0 / 1.15
        self._zoom = min(30.0, max(0.2, self._zoom * factor))
        after = self.to_widget(px, py)
        self._pan = QtCore.QPointF(self._pan.x() + (pos.x() - after.x()), self._pan.y() + (pos.y() - after.y()))
        self.update()
        e.accept()

    def mousePressEvent(self, e: QtGui.QMouseEvent) -> None:
        self.setFocus()
        if e.button() == Qt.MiddleButton:
            self._pan_start = e.position()
            self._pan_origin = QtCore.QPointF(self._pan)
            self._right_press_pos = None
            self._right_dragged = False
            self.setCursor(Qt.ClosedHandCursor)
            return
        if e.button() == Qt.RightButton:
            self._pan_start = e.position()
            self._pan_origin = QtCore.QPointF(self._pan)
            self._right_press_pos = e.position()
            self._right_dragged = False
            self._suppress_context_menu = False
            return
        if e.button() != Qt.LeftButton or self.plan is None:
            return
        pt = self.to_picture(e.position())
        if self.tool == "select":
            self.set_selected(self.item_at(*pt))
        elif self.tool in ("wall", "door", "window", "measure"):
            self._drag_start = pt
            self._drag_end = pt
            self.update()

    def mouseMoveEvent(self, e: QtGui.QMouseEvent) -> None:
        if self._pan_start is not None:
            delta = e.position() - self._pan_start
            if self._right_press_pos is not None:
                if not self._right_dragged and delta.manhattanLength() < 4.0:
                    return
                if not self._right_dragged:
                    self._right_dragged = True
                    self.setCursor(Qt.ClosedHandCursor)
            self._pan = QtCore.QPointF(self._pan_origin.x() + delta.x(), self._pan_origin.y() + delta.y())
            self.update()
            return
        if self._drag_start is not None:
            self._drag_end = self.to_picture(e.position())
            self.update()

    def mouseReleaseEvent(self, e: QtGui.QMouseEvent) -> None:
        if self._pan_start is not None and e.button() in (Qt.MiddleButton, Qt.RightButton):
            if e.button() == Qt.RightButton:
                self._suppress_context_menu = self._right_dragged
                self._right_press_pos = None
                self._right_dragged = False
            self._pan_start = None
            self.setCursor(Qt.ArrowCursor if self.tool == "select" else Qt.CrossCursor)
            return
        if e.button() != Qt.LeftButton or self._drag_start is None:
            return
        a = self._drag_start
        b = self.to_picture(e.position())
        self._drag_start = None
        self._drag_end = None
        self.update()
        if math.hypot(b[0] - a[0], b[1] - a[1]) < 2.0:
            return
        if self.tool == "wall":
            self.wallDrawn.emit(a, b)
        elif self.tool in ("door", "window"):
            self.openingDrawn.emit(a, b, self.tool)
        elif self.tool == "measure":
            self.measured.emit(a, b)

    def contextMenuEvent(self, e: QtGui.QContextMenuEvent) -> None:
        if self._suppress_context_menu:
            self._suppress_context_menu = False
            e.accept()
            return
        if self.plan is None:
            return
        hit = self.item_at(*self.to_picture(e.pos()))
        door: Opening | None = None
        if isinstance(hit, Opening) and hit.kind == "door":
            self.set_selected(hit)
            door = hit
        elif isinstance(self.selected, Opening) and self.selected.kind == "door":
            if e.reason() != QtGui.QContextMenuEvent.Mouse or hit is None or isinstance(hit, Room):
                door = self.selected
        if door is not None:
            self.doorContextMenuRequested.emit(door, e.globalPos())
            e.accept()

    def mouseDoubleClickEvent(self, e: QtGui.QMouseEvent) -> None:
        if e.button() != Qt.LeftButton or self.plan is None:
            return
        pt = self.to_picture(e.position())
        hit = self.item_at(*pt)
        if isinstance(hit, Room):
            self.set_selected(hit)
            self.roomDoubleClicked.emit(hit)

    # ---- painting
    def paintEvent(self, _e: QtGui.QPaintEvent) -> None:
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            p.fillRect(self.rect(), QtGui.QColor("#23262b"))
            if self.plan is None and self._pixmap is None:
                p.setPen(QtGui.QColor("#9aa0a6"))
                p.drawText(self.rect(), Qt.AlignCenter, "Open a floor plan picture to begin")
                return
            ox, oy, s = self._transform()
            if self._pixmap is not None:
                pw, ph = self._pic_size
                pic_rect = QtCore.QRectF(ox, oy, pw * s, ph * s)
                p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
                p.drawPixmap(pic_rect, self._pixmap, QtCore.QRectF(self._pixmap.rect()))
                p.setPen(QtGui.QPen(QtGui.QColor("#444a54"), 1))
                p.setBrush(Qt.NoBrush)
                p.drawRect(pic_rect)
            if self.plan is None:
                return

            self._paint_rooms(p)
            self._paint_walls(p)
            self._paint_openings(p)
            self._paint_room_labels(p)
            self._paint_measure_lines(p)
            self._paint_drag_preview(p)
        finally:
            p.end()

    def _poly_path(self, poly) -> QtGui.QPainterPath:
        path = QtGui.QPainterPath()
        path.setFillRule(Qt.OddEvenFill)
        ext = [self.to_widget(x, y) for x, y in poly.exterior.coords]
        if ext:
            path.addPolygon(QtGui.QPolygonF(ext))
        for ring in poly.interiors:
            pts = [self.to_widget(x, y) for x, y in ring.coords]
            if pts:
                path.addPolygon(QtGui.QPolygonF(pts))
        return path

    def _paint_rooms(self, p: QtGui.QPainter) -> None:
        assert self.plan is not None
        for i, room in enumerate(self.plan.rooms):
            r, g, b = _ROOM_PALETTE[i % len(_ROOM_PALETTE)]
            sel = room is self.selected
            path = self._poly_path(room.polygon)
            if sel:
                fill = QtGui.QColor(255, 209, 102, 85)
                pen = QtGui.QPen(QtGui.QColor("#ffd166"), 3)
            elif room.closed:
                fill = QtGui.QColor(r, g, b, 52)
                pen = QtGui.QPen(QtGui.QColor(r, g, b, 150), 1.5)
            else:
                fill = QtGui.QColor(245, 180, 65, 48)
                pen = QtGui.QPen(QtGui.QColor(245, 180, 65, 170), 1.5, Qt.DashLine)
            p.setBrush(fill)
            p.setPen(pen)
            p.drawPath(path)

    def _paint_walls(self, p: QtGui.QPainter) -> None:
        assert self.plan is not None
        for w in self.plan.walls:
            sel = w is self.selected
            h = w.thickness / 2.0
            if w.horizontal:
                a = self.to_widget(min(w.x0, w.x1), w.y0 - h)
                b = self.to_widget(max(w.x0, w.x1), w.y0 + h)
            else:
                a = self.to_widget(w.x0 - h, min(w.y0, w.y1))
                b = self.to_widget(w.x0 + h, max(w.y0, w.y1))
            rect = QtCore.QRectF(a, b)
            if sel:
                p.setBrush(QtGui.QColor(255, 209, 102, 170))
                p.setPen(QtGui.QPen(QtGui.QColor("#ffd166"), 3))
            else:
                p.setBrush(QtGui.QColor(220, 38, 38, 128))  # red 50%
                p.setPen(QtGui.QPen(QtGui.QColor(185, 28, 28, 210), 1))
            p.drawRect(rect)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 240, 240, 210) if not sel else QtGui.QColor("#ffffff"), 1, Qt.DashLine))
            p.drawLine(self.to_widget(w.x0, w.y0), self.to_widget(w.x1, w.y1))

    def _paint_openings(self, p: QtGui.QPainter) -> None:
        assert self.plan is not None
        for op in self.plan.openings:
            sel = op is self.selected
            if op.kind == "door":
                self._paint_door(p, op, sel)
            else:
                self._paint_window(p, op, sel)

    def _door_leaf_specs(
        self, op: Opening
    ) -> list[tuple[tuple[float, float], tuple[float, float], tuple[float, float]]]:
        """Return ``[(hinge_px, closed_end_px, open_tip_px), ...]`` for *op* in straightened-picture pixels."""
        assert self.plan is not None
        sign = _door_swing_sign(self.plan, op)
        half_t = 0.5 * op.thickness
        if op.horizontal:
            y_face = op.y0 + sign * half_t
            p_start = (min(op.x0, op.x1), y_face)
            p_end = (max(op.x0, op.x1), y_face)
            nx, ny = (0.0, sign)
            width_m = op.width * self.plan.scale.sx
        else:
            x_face = op.x0 + sign * half_t
            p_start = (x_face, min(op.y0, op.y1))
            p_end = (x_face, max(op.y0, op.y1))
            nx, ny = (sign, 0.0)
            width_m = op.width * self.plan.scale.sy

        def _leaf(
            hpt: tuple[float, float], cpt: tuple[float, float]
        ) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
            rad = math.hypot(cpt[0] - hpt[0], cpt[1] - hpt[1])
            tpt = (hpt[0] + nx * rad, hpt[1] + ny * rad)
            return (hpt, cpt, tpt)

        if width_m > _DOUBLE_DOOR_M:
            mid = ((p_start[0] + p_end[0]) * 0.5, (p_start[1] + p_end[1]) * 0.5)
            return [_leaf(p_start, mid), _leaf(p_end, mid)]
        if op.hinge:
            return [_leaf(p_end, p_start)]
        return [_leaf(p_start, p_end)]

    def _paint_door(self, p: QtGui.QPainter, op: Opening, selected: bool) -> None:
        assert self.plan is not None
        h = op.thickness / 2.0
        if op.horizontal:
            r0 = self.to_widget(min(op.x0, op.x1), op.y0 - h)
            r1 = self.to_widget(max(op.x0, op.x1), op.y0 + h)
        else:
            r0 = self.to_widget(op.x0 - h, min(op.y0, op.y1))
            r1 = self.to_widget(op.x0 + h, max(op.y0, op.y1))

        p.setBrush(QtGui.QColor(255, 209, 102, 95) if selected else QtGui.QColor(34, 197, 94, 48))
        p.setPen(Qt.NoPen)
        p.drawRect(QtCore.QRectF(r0, r1))

        col = QtGui.QColor("#ffd166") if selected else QtGui.QColor("#22c55e")
        pen = QtGui.QPen(col, 3 if selected else 2)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)

        for (hx, hy), (cx, cy), (tx, ty) in self._door_leaf_specs(op):
            wh = self.to_widget(hx, hy)
            wc = self.to_widget(cx, cy)
            wt = self.to_widget(tx, ty)
            p.drawLine(wh, wt)
            rw = math.hypot(wc.x() - wh.x(), wc.y() - wh.y())
            if rw >= 1.0:
                a_closed = math.degrees(math.atan2(-(wc.y() - wh.y()), wc.x() - wh.x())) % 360.0
                a_open = math.degrees(math.atan2(-(wt.y() - wh.y()), wt.x() - wh.x())) % 360.0
                span = ((a_open - a_closed + 180.0) % 360.0) - 180.0
                arc_rect = QtCore.QRectF(wh.x() - rw, wh.y() - rw, 2.0 * rw, 2.0 * rw)
                p.drawArc(arc_rect, int(round(a_closed * 16.0)), int(round(span * 16.0)))

    def _paint_window(self, p: QtGui.QPainter, op: Opening, selected: bool) -> None:
        h = op.thickness / 2.0
        col = QtGui.QColor("#ffd166") if selected else QtGui.QColor("#3b82f6")
        fill = QtGui.QColor(255, 209, 102, 100) if selected else QtGui.QColor(59, 130, 246, 70)
        pen = QtGui.QPen(col, 3 if selected else 2)
        p.setBrush(fill)
        p.setPen(pen)
        if op.horizontal:
            x0, x1 = min(op.x0, op.x1), max(op.x0, op.x1)
            rect = QtCore.QRectF(self.to_widget(x0, op.y0 - h), self.to_widget(x1, op.y0 + h))
            p.drawRect(rect)
            p.drawLine(self.to_widget(x0, op.y0), self.to_widget(x1, op.y0))
        else:
            y0, y1 = min(op.y0, op.y1), max(op.y0, op.y1)
            rect = QtCore.QRectF(self.to_widget(op.x0 - h, y0), self.to_widget(op.x0 + h, y1))
            p.drawRect(rect)
            p.drawLine(self.to_widget(op.x0, y0), self.to_widget(op.x0, y1))

    def _paint_room_labels(self, p: QtGui.QPainter) -> None:
        assert self.plan is not None
        font = QtGui.QFont(p.font())
        font.setPointSize(9)
        font.setBold(True)
        p.setFont(font)
        fm = QtGui.QFontMetrics(font)
        for room in self.plan.rooms:
            lx, ly = room.label_point()
            center = self.to_widget(lx, ly)
            area = self.plan.room_area_m2(room)
            line1 = room.name + ("" if room.closed else " (open)")
            line2 = f"{area:.2f} m²"
            w = max(fm.horizontalAdvance(line1), fm.horizontalAdvance(line2)) + 12
            h = fm.height() * 2 + 8
            box_rect = QtCore.QRectF(center.x() - w / 2.0, center.y() - h / 2.0, w, h)
            bg = QtGui.QColor(255, 248, 220, 235) if room is self.selected else QtGui.QColor(255, 255, 255, 215)
            border = QtGui.QColor("#d97706") if room is self.selected else QtGui.QColor(60, 70, 85, 130)
            p.setBrush(bg)
            p.setPen(QtGui.QPen(border, 1.5 if room is self.selected else 1))
            p.drawRoundedRect(box_rect, 4, 4)
            p.setPen(QtGui.QColor("#111827"))
            p.drawText(box_rect, Qt.AlignCenter, f"{line1}\n{line2}")

    def _paint_measure_lines(self, p: QtGui.QPainter) -> None:
        if not self.measure_lines:
            return
        pen = QtGui.QPen(QtGui.QColor("#f97316"), 2, Qt.DashLine)
        font = QtGui.QFont(p.font())
        font.setPointSize(8)
        font.setBold(True)
        p.setFont(font)
        fm = QtGui.QFontMetrics(font)
        for a, b, metres in self.measure_lines:
            wa, wb = self.to_widget(*a), self.to_widget(*b)
            p.setPen(pen)
            p.drawLine(wa, wb)
            p.setBrush(QtGui.QColor("#f97316"))
            p.setPen(Qt.NoPen)
            p.drawEllipse(wa, 4, 4)
            p.drawEllipse(wb, 4, 4)
            mid = QtCore.QPointF((wa.x() + wb.x()) / 2.0, (wa.y() + wb.y()) / 2.0)
            txt = f"{metres:.2f} m"
            tw, th = fm.horizontalAdvance(txt) + 8, fm.height() + 4
            rect = QtCore.QRectF(mid.x() - tw / 2.0, mid.y() - th / 2.0, tw, th)
            p.setBrush(QtGui.QColor(249, 115, 22, 225))
            p.drawRoundedRect(rect, 3, 3)
            p.setPen(Qt.white)
            p.drawText(rect, Qt.AlignCenter, txt)

    def _paint_drag_preview(self, p: QtGui.QPainter) -> None:
        if self._drag_start is None or self._drag_end is None or self.plan is None:
            return
        a, b = self._drag_start, self._drag_end
        if self.tool == "wall":
            x0, y0, x1, y1 = self.drag_wall().polygon().bounds
            r0, r1 = self.to_widget(x0, y0), self.to_widget(x1, y1)
            p.setBrush(QtGui.QColor(239, 68, 68, 90))
            p.setPen(QtGui.QPen(QtGui.QColor("#ef4444"), 2, Qt.DashLine))
            p.drawRect(QtCore.QRectF(r0, r1))
        else:
            col = {
                "door": QtGui.QColor("#22c55e"),
                "window": QtGui.QColor("#3b82f6"),
                "measure": QtGui.QColor("#f97316"),
            }.get(self.tool, QtGui.QColor("#ffffff"))
            p.setPen(QtGui.QPen(col, 2.5, Qt.DashLine))
            p.drawLine(self.to_widget(*a), self.to_widget(*b))


@dataclass
class _Snapshot:
    """One undo step: the plan and everything about the picture it came from. Pictures are shared, never copied."""

    plan: Plan | None
    state: dict | None
    edited: bool
    lengths: list
    typed_wall_m: float | None
    version: int             # which version of the plan this is, to know the saved ones again
    found: int               # which detection it came from: the controls below only come back with another one
    path: Path | None
    rgb: np.ndarray | None
    auto_threshold: float | None
    controls: tuple[int, bool, bool]  # Wall darkness, whether the user moved it, Straighten picture
    note: str | None         # why there is no plan


class FloorPlanDialog(QtWidgets.QDialog):
    """Non-modal preview and correction dialog for converting a floor-plan picture to DXF and 3D rooms."""

    def __init__(self, win=None, parent=None):
        super().__init__(parent or (win if isinstance(win, QtWidgets.QWidget) else None))
        self.win = win
        self.setObjectName("FloorPlanDialog")
        self.setWindowTitle("Floor plan from a picture")
        self.setModal(False)
        self.resize(1200, 800)
        self.setMinimumSize(960, 620)

        self.plan: Plan | None = None
        self.confirm: Callable[[str], bool] = self._ask_confirm

        self._source_path: Path | None = None
        self._source_rgb: np.ndarray | None = None
        self._auto_threshold: float | None = None
        self._threshold_overridden: bool = False
        self._edited: bool = False
        self._undo_stack: list[_Snapshot] = []
        self._redo_stack: list[_Snapshot] = []
        self._known_lengths: list[tuple[tuple[float, float], tuple[float, float], float]] = []
        self._typed_wall_m: float | None = None  # the wall thickness the user typed; None = the box only shows it
        self._thick_text_typed: bool = False
        self._versions = itertools.count(1)
        self._version: int = 0
        self._saved_versions: set[int] = set()
        self._found: int = 0
        self._found_controls: tuple[int, bool, bool] = (128, False, True)
        self._status_note: str | None = None
        self._busy: bool = False

        self._build_ui()
        self._wire_shortcuts()
        self._refresh_ui()

    # ---- UI construction
    def _build_ui(self) -> None:
        outer = QtWidgets.QHBoxLayout(self)
        outer.setContentsMargins(10, 10, 10, 10)
        outer.setSpacing(10)

        # Left: interactive canvas
        self.canvas = PlanCanvas(self)
        self.canvas.selectionChanged.connect(self._on_selection_changed)
        self.canvas.wallDrawn.connect(self._on_wall_drawn)
        self.canvas.openingDrawn.connect(self._on_opening_drawn)
        self.canvas.measured.connect(self._on_measured)
        self.canvas.roomDoubleClicked.connect(self._on_room_double_clicked)
        self.canvas.doorContextMenuRequested.connect(self._on_door_context_menu)
        outer.addWidget(self.canvas, 1)

        # Right: control panel
        panel = QtWidgets.QWidget(self)
        panel.setMinimumWidth(310)
        panel.setMaximumWidth(360)
        right = QtWidgets.QVBoxLayout(panel)
        right.setContentsMargins(4, 0, 0, 0)
        right.setSpacing(10)

        # 1. Picture + Open...
        pic_row = QtWidgets.QHBoxLayout()
        self.picture_label = QtWidgets.QLabel("Picture: (none)")
        self.picture_label.setWordWrap(True)
        self.open_btn = QtWidgets.QPushButton("Open…")
        self.open_btn.clicked.connect(self.open_picture_dialog)
        pic_row.addWidget(self.picture_label, 1)
        pic_row.addWidget(self.open_btn)
        right.addLayout(pic_row)

        # 2. Notes
        self.notes_label = QtWidgets.QLabel("")
        self.notes_label.setObjectName("FloorPlanNotes")
        self.notes_label.setWordWrap(True)
        self.notes_label.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.notes_label.setMinimumHeight(44)
        right.addWidget(self.notes_label)

        right.addWidget(self._hline())

        # 3. Detection controls: Wall darkness slider + Straighten + Find again
        dark_head = QtWidgets.QHBoxLayout()
        dark_head.addWidget(QtWidgets.QLabel("Wall darkness"))
        dark_head.addStretch(1)
        self.darkness_value_label = QtWidgets.QLabel("—")
        dark_head.addWidget(self.darkness_value_label)
        right.addLayout(dark_head)

        self.darkness_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.darkness_slider.setRange(0, 255)
        self.darkness_slider.setValue(128)
        self.darkness_slider.valueChanged.connect(self._on_darkness_changed)
        right.addWidget(self.darkness_slider)

        det_row = QtWidgets.QHBoxLayout()
        self.straighten_cb = QtWidgets.QCheckBox("Straighten picture")
        self.straighten_cb.setChecked(True)
        self.find_again_btn = QtWidgets.QPushButton("Find again")
        self.find_again_btn.clicked.connect(self.find_again)
        det_row.addWidget(self.straighten_cb, 1)
        det_row.addWidget(self.find_again_btn)
        right.addLayout(det_row)

        right.addWidget(self._hline())

        # 4. Scale controls
        scale_title = QtWidgets.QLabel("<b>Scale</b>")
        right.addWidget(scale_title)
        self.scale_group = QtWidgets.QButtonGroup(self)

        thick_row = QtWidgets.QHBoxLayout()
        self.scale_thick_radio = QtWidgets.QRadioButton("Wall thickness")
        self.scale_thick_radio.setChecked(True)
        self.scale_group.addButton(self.scale_thick_radio)
        self.wall_thick_spin = QtWidgets.QDoubleSpinBox()
        self.wall_thick_spin.setRange(0.05, 2.0)
        self.wall_thick_spin.setSingleStep(0.01)
        self.wall_thick_spin.setDecimals(2)
        self.wall_thick_spin.setSuffix(" m")
        self.wall_thick_spin.setValue(DEFAULT_WALL_M)
        self.wall_thick_spin.setKeyboardTracking(False)
        self.wall_thick_spin.valueChanged.connect(self._on_wall_thick_spin)
        self.wall_thick_spin.lineEdit().textEdited.connect(self._on_wall_thick_text)
        self.wall_thick_spin.editingFinished.connect(self._on_wall_thick_finished)
        self.scale_thick_radio.toggled.connect(self._on_scale_radio_toggled)
        thick_row.addWidget(self.scale_thick_radio)
        thick_row.addWidget(self.wall_thick_spin)
        right.addLayout(thick_row)

        len_row = QtWidgets.QHBoxLayout()
        self.scale_length_radio = QtWidgets.QRadioButton("A length I know")
        self.scale_group.addButton(self.scale_length_radio)
        self.scale_length_label = QtWidgets.QLabel("use Measure tool")
        self.scale_length_label.setAlignment(Qt.AlignRight | Qt.AlignVCenter)
        len_row.addWidget(self.scale_length_radio)
        len_row.addWidget(self.scale_length_label, 1)
        right.addLayout(len_row)

        right.addWidget(self._hline())

        # 5. Tools
        right.addWidget(QtWidgets.QLabel("<b>Tools</b>"))
        tools_grid = QtWidgets.QGridLayout()
        tools_grid.setSpacing(4)
        self.tool_group = QtWidgets.QButtonGroup(self)
        self.tool_group.setExclusive(True)
        self.tool_buttons: dict[str, QtWidgets.QPushButton] = {}
        for idx, name in enumerate(TOOLS):
            btn = QtWidgets.QPushButton(TOOL_LABELS[name])
            btn.setCheckable(True)
            btn.setChecked(name == "select")
            btn.clicked.connect(lambda _=False, n=name: self.set_tool(n))
            self.tool_group.addButton(btn)
            self.tool_buttons[name] = btn
            tools_grid.addWidget(btn, idx // 3, idx % 3)
        right.addLayout(tools_grid)

        edit_row = QtWidgets.QHBoxLayout()
        self.flip_btn = QtWidgets.QPushButton("Door ↔ Window")
        self.flip_btn.clicked.connect(self.flip_selected)
        self.delete_btn = QtWidgets.QPushButton("Delete")
        self.delete_btn.clicked.connect(self.delete_selected)
        edit_row.addWidget(self.flip_btn)
        edit_row.addWidget(self.delete_btn)
        right.addLayout(edit_row)

        door_row = QtWidgets.QHBoxLayout()
        self.flip_door_swing_btn = QtWidgets.QPushButton("Flip Door")
        self.flip_door_swing_btn.setObjectName("FlipDoorSwingBtn")
        self.flip_door_swing_btn.setToolTip("Flip door swing inward / outward (F)")
        self.flip_door_swing_btn.clicked.connect(self.flip_door_swing_selected)
        self.flip_door_hinge_btn = QtWidgets.QPushButton("Flip Hinge")
        self.flip_door_hinge_btn.setObjectName("FlipDoorHingeBtn")
        self.flip_door_hinge_btn.setToolTip("Flip door hinge left / right along wall (Shift+F)")
        self.flip_door_hinge_btn.clicked.connect(self.flip_door_hinge_selected)
        door_row.addWidget(self.flip_door_swing_btn)
        door_row.addWidget(self.flip_door_hinge_btn)
        right.addLayout(door_row)

        hist_row = QtWidgets.QHBoxLayout()
        self.undo_btn = QtWidgets.QPushButton("Undo")
        self.undo_btn.setToolTip("Undo (Ctrl+Z)")
        self.undo_btn.clicked.connect(self.undo)
        self.redo_btn = QtWidgets.QPushButton("Redo")
        self.redo_btn.setToolTip("Redo (Ctrl+Y)")
        self.redo_btn.clicked.connect(self.redo)
        hist_row.addWidget(self.undo_btn)
        hist_row.addWidget(self.redo_btn)
        right.addLayout(hist_row)

        hint_lbl = QtWidgets.QLabel("Wheel = zoom · Middle/Right drag = pan · Double-click room to rename")
        hint_lbl.setWordWrap(True)
        hint_lbl.setStyleSheet("color: #7f8794; font-size: 11px;")
        right.addWidget(hint_lbl)

        right.addStretch(1)
        right.addWidget(self._hline())

        # 6. Summary
        self.summary_label = QtWidgets.QLabel("")
        self.summary_label.setObjectName("FloorPlanSummary")
        self.summary_label.setWordWrap(True)
        font = QtGui.QFont(self.summary_label.font())
        font.setBold(True)
        self.summary_label.setFont(font)
        right.addWidget(self.summary_label)

        # 7. Wall height + Export buttons
        height_row = QtWidgets.QHBoxLayout()
        height_row.addWidget(QtWidgets.QLabel("Wall height"))
        self.wall_height_spin = QtWidgets.QDoubleSpinBox()
        self.wall_height_spin.setRange(0.5, 20.0)
        self.wall_height_spin.setSingleStep(0.1)
        self.wall_height_spin.setDecimals(2)
        self.wall_height_spin.setSuffix(" m")
        self.wall_height_spin.setValue(2.70)
        height_row.addWidget(self.wall_height_spin)
        right.addLayout(height_row)

        export_row = QtWidgets.QHBoxLayout()
        self.save_dxf_btn = QtWidgets.QPushButton("Save DXF…")
        self.save_dxf_btn.clicked.connect(lambda *_: self.save_dxf())
        self.save_dwg_btn = QtWidgets.QPushButton("Save DWG…")
        self.save_dwg_btn.setToolTip(
            "Save as binary AutoCAD DWG (uses installed ODA File Converter, LibreDWG, or QCAD)"
        )
        self.save_dwg_btn.clicked.connect(lambda *_: self.save_dwg())
        self.add_model_btn = QtWidgets.QPushButton("Add to 3D model")
        self.add_model_btn.clicked.connect(self.add_to_model)
        self._has_3d = self._can_add_to_3d()
        self.add_model_btn.setVisible(self._has_3d)
        export_row.addWidget(self.save_dxf_btn)
        export_row.addWidget(self.save_dwg_btn)
        right.addLayout(export_row)
        right.addWidget(self.add_model_btn)

        outer.addWidget(panel)

        for btn in self.findChildren(QtWidgets.QPushButton):  # Enter in a number box presses no button
            btn.setAutoDefault(False)
            btn.setDefault(False)

    @staticmethod
    def _hline() -> QtWidgets.QFrame:
        line = QtWidgets.QFrame()
        line.setFrameShape(QtWidgets.QFrame.HLine)
        line.setFrameShadow(QtWidgets.QFrame.Sunken)
        return line

    @staticmethod
    def _can_add_to_3d() -> bool:
        if not features.enabled("rooms"):
            return False
        try:
            return importlib.util.find_spec("postterra_sketchmapper.planpic.to_model") is not None
        except Exception:
            return False

    def _wire_shortcuts(self) -> None:
        for box in (self.wall_thick_spin, self.wall_height_spin):
            box.installEventFilter(self)
            box.lineEdit().installEventFilter(self)
        self._sc_undo = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Z"), self)
        self._sc_undo.activated.connect(self.undo)
        self._sc_redo = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Y"), self)
        self._sc_redo.activated.connect(self.redo)
        self._sc_redo2 = QtGui.QShortcut(QtGui.QKeySequence("Ctrl+Shift+Z"), self)
        self._sc_redo2.activated.connect(self.redo)
        self._sc_del = QtGui.QShortcut(QtGui.QKeySequence(Qt.Key_Delete), self.canvas)
        self._sc_del.setContext(Qt.WidgetShortcut)
        self._sc_del.activated.connect(self.delete_selected)
        self._sc_flip_swing = QtGui.QShortcut(QtGui.QKeySequence("F"), self)
        self._sc_flip_swing.setContext(Qt.WidgetWithChildrenShortcut)
        self._sc_flip_swing.activated.connect(self.flip_door_swing_selected)
        self._sc_flip_hinge = QtGui.QShortcut(QtGui.QKeySequence("Shift+F"), self)
        self._sc_flip_hinge.setContext(Qt.WidgetWithChildrenShortcut)
        self._sc_flip_hinge.activated.connect(self.flip_door_hinge_selected)

    def eventFilter(self, obj, e: QtCore.QEvent) -> bool:
        """Ctrl+Z / Ctrl+Y in a number box undo and redo the plan, unless the box holds typing of its own to undo."""
        if e.type() in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress):
            box = obj if isinstance(obj, QtWidgets.QDoubleSpinBox) else obj.parent()
            undo, redo = e.matches(QtGui.QKeySequence.Undo), e.matches(QtGui.QKeySequence.Redo)
            redo = redo or (e.key() == Qt.Key_Z and e.modifiers() == Qt.ControlModifier | Qt.ShiftModifier)
            if (undo or redo) and isinstance(box, QtWidgets.QDoubleSpinBox) and not self._typing_in(box):
                if e.type() == QtCore.QEvent.ShortcutOverride:
                    e.ignore()  # not the box's: the window's shortcut takes it
                elif undo:
                    self.undo()
                else:
                    self.redo()
                return True
        return super().eventFilter(obj, e)

    @staticmethod
    def _typing_in(box: QtWidgets.QDoubleSpinBox) -> bool:
        """True while the box's text is not (yet) its value."""
        return box.text() != box.prefix() + box.textFromValue(box.value()) + box.suffix()

    def _on_escape(self) -> None:
        """Esc: first what is being typed or drawn, then the selection and the tool. It never closes the window."""
        box = self.focusWidget()
        self._thick_text_typed = False  # given up: leaving the box must not take its number as typed
        if isinstance(box, QtWidgets.QDoubleSpinBox) and self._typing_in(box):
            box.setValue(box.value())  # typing not entered yet: the box shows its number again
            return
        if self.canvas.cancel_drag():
            return
        self.canvas.set_selected(None)
        self.set_tool("select")

    def keyPressEvent(self, e: QtGui.QKeyEvent) -> None:
        if e.key() == Qt.Key_Escape:
            self._on_escape()
            e.accept()
            return
        if e.key() == Qt.Key_F and (e.modifiers() & (Qt.ControlModifier | Qt.AltModifier | Qt.MetaModifier)) == Qt.NoModifier:
            if e.modifiers() & Qt.ShiftModifier:
                if self.flip_door_hinge_selected():
                    e.accept()
                    return
            else:
                if self.flip_door_swing_selected():
                    e.accept()
                    return
        super().keyPressEvent(e)

    def _ask_confirm(self, message: str) -> bool:
        parent = self.win if not self.isVisible() and isinstance(self.win, QtWidgets.QWidget) else self
        ans = QtWidgets.QMessageBox.question(
            parent,
            "Floor plan from a picture",
            message,
            QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No,
            QtWidgets.QMessageBox.No,
        )
        return ans == QtWidgets.QMessageBox.Yes

    # ---- undo/redo helpers
    def has_picture(self) -> bool:
        """True once a picture is loaded, also when no plan was found in it."""
        return self.plan is not None or self._source_rgb is not None

    def has_unsaved_corrections(self) -> bool:
        """True when the plan was corrected (or its scale set) and not saved or added to the 3D model since."""
        corrected = self._edited or bool(self._known_lengths) or self._typed_wall_m is not None
        return self.plan is not None and corrected and self._version not in self._saved_versions

    def _controls(self) -> tuple[int, bool, bool]:
        return self.darkness_slider.value(), self._threshold_overridden, self.straighten_cb.isChecked()

    def _set_controls(self, controls: tuple[int, bool, bool]) -> None:
        slider, overridden, straighten = controls
        self._busy = True
        try:
            self.darkness_slider.setValue(slider)
            self.darkness_value_label.setText(str(slider))
            self.straighten_cb.setChecked(straighten)
        finally:
            self._busy = False
        self._threshold_overridden = overridden

    def _snapshot(self) -> _Snapshot:
        return _Snapshot(
            plan=self.plan,
            state=None if self.plan is None else self.plan.state(),
            edited=self._edited,
            lengths=list(self._known_lengths),
            typed_wall_m=self._typed_wall_m,
            version=self._version,
            found=self._found,
            path=self._source_path,
            rgb=self._source_rgb,
            auto_threshold=self._auto_threshold,
            controls=self._controls(),
            note=self._status_note if self.plan is None else None,
        )

    def _push_undo(self, mark_edited: bool = True, before: _Snapshot | None = None) -> None:
        """Remember the plan as it is now, or as it was *before* a change already made, as one step to undo."""
        if before is None:
            before = self._snapshot()
        if before.plan is None:
            return
        self._undo_stack.append(before)
        del self._undo_stack[:-UNDO_STEPS]
        self._redo_stack.clear()
        self._version = next(self._versions)
        if mark_edited:
            self._edited = True

    def _go_back_to(self, snap: _Snapshot) -> None:
        self.plan = snap.plan
        if snap.plan is not None:
            snap.plan.set_state(snap.state)
        self._edited = snap.edited
        self._known_lengths = list(snap.lengths)
        self._typed_wall_m = snap.typed_wall_m
        self._version = snap.version
        self._status_note = snap.note
        if snap.found != self._found:
            self._found = snap.found
            self._found_controls = snap.controls
            self._set_source(snap.path, snap.rgb, snap.auto_threshold)
            self._set_controls(snap.controls)
        self.canvas.backdrop = snap.rgb
        self.canvas.plan = snap.plan
        self.canvas.cancel_drag()
        self.canvas.set_selected(None)
        self.canvas.sync_plan()
        self._refresh_ui()

    def undo(self) -> bool:
        if not self._undo_stack:
            return False
        snap = self._undo_stack.pop()
        self._redo_stack.append(self._snapshot())
        self._go_back_to(snap)
        return True

    def redo(self) -> bool:
        if not self._redo_stack:
            return False
        snap = self._redo_stack.pop()
        if self.plan is not None:
            self._undo_stack.append(self._snapshot())
        self._go_back_to(snap)
        return True

    # ---- picture loading & re-detection
    def open_picture_dialog(self) -> bool:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self,
            "Open floor plan picture",
            _last_folder() or str(Path.home()),
            PHOTO_FILTER,
        )
        if not path:
            return False
        _remember_folder(path)
        return self.load_picture(path)

    def _set_source(self, path: Path | None, rgb: np.ndarray | None, auto_threshold: float | None) -> None:
        self._source_path = path
        self._source_rgb = rgb
        self._auto_threshold = auto_threshold
        self.picture_label.setText(f"Picture: {path.name}" if path is not None else "Picture: (none)")
        self.picture_label.setToolTip(str(path) if path is not None else "")

    def load_picture(self, path: str | Path) -> bool:
        """Open a picture and look for the plan in it. When there is none the picture stays loaded, so another Wall
        darkness can be tried, and a plan from before is one undo away. A file that can't be read changes nothing."""
        if self._edited and self.plan is not None:
            if not self.confirm(CONFIRM_REPLACE_MSG):
                return False
        p = Path(path)
        try:
            with _waiting():
                rgb = _picture.load(p)
                auto_t = float(_picture.strokes(rgb).threshold)
        except ValueError as exc:
            self._status_note = str(exc)
            self._refresh_ui()
            return False

        # A thickness typed before there was any picture is meant for this one; one typed for another picture is not.
        typed = None if self.has_picture() else self._typed_wall_m
        cfg = detect.Settings(threshold=None, straighten=self.straighten_cb.isChecked(), wall_m=typed)
        note, new_plan = None, None
        try:
            with _waiting():
                new_plan = detect.convert(rgb, cfg)
        except ValueError as exc:
            note = str(exc)

        self._push_undo(mark_edited=False)
        self._redo_stack.clear()
        self._set_source(p, rgb, auto_t)
        self._set_controls((int(round(min(255.0, max(0.0, auto_t)))), False, self.straighten_cb.isChecked()))
        self._show_found(new_plan, typed, [], reset_view=True)
        self._status_note = note
        self._refresh_ui()
        return new_plan is not None

    def _show_found(self, plan: Plan | None, typed_wall_m: float | None, lengths: list, reset_view: bool) -> None:
        """Take over what a detection gave (None = no plan in the picture)."""
        self.plan = plan
        self._found = self._version = next(self._versions)
        self._found_controls = self._controls()
        self._edited = False
        self._typed_wall_m = typed_wall_m
        self._known_lengths = lengths
        self._status_note = None
        self.canvas.backdrop = self._source_rgb
        self.canvas.set_plan(plan, reset_view=reset_view)

    def find_again(self) -> bool:
        """Look for the plan again with the Wall darkness and Straighten picture as they are now. A scale the user set
        stays: known lengths move along to the new straightened picture, a typed wall thickness is used again."""
        if self._source_rgb is None:
            return False
        if self._edited and self.plan is not None:
            if not self.confirm(CONFIRM_REPLACE_MSG):
                return False
        cfg = detect.Settings(
            threshold=float(self.darkness_slider.value()) if self._threshold_overridden else None,
            straighten=self.straighten_cb.isChecked(),
            wall_m=self._typed_wall_m,
        )
        try:
            with _waiting():
                new_plan = detect.convert(self._source_rgb, cfg)
        except ValueError as exc:
            self._status_note = str(exc)
            self._refresh_ui()
            return False

        lengths: list = []
        if self._known_lengths and self.plan is not None:
            try:
                lengths = edits.carry_lengths(self._known_lengths, self.plan.homography, new_plan.homography)
                new_plan.set_scale(Scale.from_lengths(lengths))
            except (ValueError, np.linalg.LinAlgError):  # they can't be placed in the new picture: a guess it is
                lengths = []

        old_shape = None if self.plan is None or self.plan.picture is None else self.plan.picture.shape[:2]
        new_shape = None if new_plan.picture is None else new_plan.picture.shape[:2]
        before = self._snapshot()
        before.controls = self._found_controls  # undo brings back what the old plan was found with
        self._push_undo(mark_edited=False, before=before)
        self._show_found(new_plan, self._typed_wall_m, lengths, reset_view=(old_shape != new_shape))
        self._refresh_ui()
        return True

    # ---- tools & edits
    def set_tool(self, name: str) -> None:
        if name not in TOOLS:
            raise ValueError(f"Unknown tool {name!r}; expected one of {', '.join(TOOLS)}")
        self._busy = True
        try:
            self.tool_buttons[name].setChecked(True)
        finally:
            self._busy = False
        self.canvas.set_tool(name)

    def set_wall_thickness_m(self, metres: float) -> None:
        if metres <= 0:
            raise ValueError("Wall thickness must be more than zero.")
        if self.plan is None:  # for the picture still to come
            self._typed_wall_m = float(metres)
            self._refresh_ui()
            return
        self._push_undo(mark_edited=False)
        self._typed_wall_m = float(metres)
        self._known_lengths = []
        self.plan.set_scale(Scale.from_thickness(self.plan.thickness, float(metres), guessed=False))
        self._status_note = None
        self._after_scale_change()

    def add_known_length(self, a: tuple[float, float], b: tuple[float, float], metres: float) -> None:
        if self.plan is None:
            return
        new = ((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), float(metres))
        lengths = with_length(self._known_lengths, new)
        new_scale = Scale.from_lengths(lengths)
        self._push_undo(mark_edited=False)
        self._typed_wall_m = None
        self._known_lengths = lengths
        self.plan.set_scale(new_scale)
        self._status_note = None
        self._after_scale_change()

    def _after_scale_change(self) -> None:
        if isinstance(self.canvas.selected, Room):  # the rooms were worked out again
            self.canvas.set_selected(None)
        self._refresh_ui()

    def delete_selected(self) -> bool:
        item = self.canvas.selected
        if self.plan is None or item is None:
            return False
        self._push_undo(mark_edited=True)
        self.plan.remove(item)
        self._status_note = None
        self.canvas.set_selected(None)
        self._refresh_ui()
        return True

    def flip_selected(self) -> bool:
        item = self.canvas.selected
        if self.plan is None or not isinstance(item, Opening):
            return False
        self._push_undo(mark_edited=True)
        self.plan.flip(item)
        self._status_note = None
        self._refresh_ui()
        return True

    def flip_door_swing_selected(self) -> bool:
        item = self.canvas.selected
        if self.plan is None or not isinstance(item, Opening) or item.kind != "door":
            return False
        self._push_undo(mark_edited=True)
        self.plan.flip_door_swing(item)
        self._status_note = None
        self._refresh_ui()
        return True

    def flip_door_hinge_selected(self) -> bool:
        item = self.canvas.selected
        if self.plan is None or not isinstance(item, Opening) or item.kind != "door":
            return False
        self._push_undo(mark_edited=True)
        self.plan.flip_door_hinge(item)
        self._status_note = None
        self._refresh_ui()
        return True

    def create_door_context_menu(self, door: Opening) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self)
        menu.setObjectName("DoorContextMenu")
        act_swing = menu.addAction("Flip Swing (In / Out)")
        act_swing.setShortcut(QtGui.QKeySequence("F"))
        act_swing.triggered.connect(self.flip_door_swing_selected)
        act_hinge = menu.addAction("Flip Hinge (Left / Right)")
        act_hinge.setShortcut(QtGui.QKeySequence("Shift+F"))
        act_hinge.triggered.connect(self.flip_door_hinge_selected)
        menu.addSeparator()
        act_win = menu.addAction("Switch to Window")
        act_win.triggered.connect(self.flip_selected)
        act_del = menu.addAction("Delete")
        act_del.triggered.connect(self.delete_selected)
        return menu

    def _on_door_context_menu(self, door: Opening, global_pos: QtCore.QPoint) -> None:
        if self.plan is None or door.kind != "door":
            return
        self.canvas.set_selected(door)
        menu = self.create_door_context_menu(door)
        menu.exec(global_pos)

    def rename_room(self, room: Room, name: str) -> bool:
        if self.plan is None or room is None:
            return False
        clean = name.strip()
        if not clean or clean == room.name:
            return False
        self._push_undo(mark_edited=True)
        self.plan.rename(room, clean)
        self._status_note = None
        self._refresh_ui()
        return True

    # ---- canvas callbacks
    def _on_darkness_changed(self, value: int) -> None:
        self.darkness_value_label.setText(str(value))
        if not self._busy:
            self._threshold_overridden = True

    def _on_wall_thick_spin(self, value: float) -> None:
        if self._busy:
            return
        self._thick_text_typed = False
        self.set_wall_thickness_m(value)

    def _on_wall_thick_text(self, _text: str) -> None:
        self._thick_text_typed = self.wall_thick_spin.hasAcceptableInput()  # an emptied box says nothing

    def _on_wall_thick_finished(self) -> None:
        """Typing the very thickness the box already showed confirms a guess (the box itself reports no change). A
        measured length stays: it is more exact than the rounded number in the box."""
        typed, self._thick_text_typed = self._thick_text_typed, False
        known = self.plan is not None and not self.plan.scale.guessed
        if typed and not known and not self._busy and self._typed_wall_m != self.wall_thick_spin.value():
            self.set_wall_thickness_m(self.wall_thick_spin.value())

    def _on_scale_radio_toggled(self, thick_checked: bool) -> None:
        if self._busy:
            return
        if thick_checked:
            if self.plan is not None and self._known_lengths:
                self.set_wall_thickness_m(self.wall_thick_spin.value())
        else:
            if not self._known_lengths:
                self.set_tool("measure")

    def _on_selection_changed(self, _item) -> None:
        self._sync_action_buttons()

    def _on_wall_drawn(self, a: tuple[float, float], b: tuple[float, float]) -> None:
        if self.plan is None:
            return
        before = self._snapshot()
        try:
            wall = self.plan.add_wall(a, b)
        except ValueError as exc:
            self._status_note = str(exc)
            self._refresh_ui()
            return
        self._push_undo(mark_edited=True, before=before)
        self._status_note = None
        self.canvas.set_selected(wall)
        self._refresh_ui()

    def _on_opening_drawn(self, a: tuple[float, float], b: tuple[float, float], kind: str) -> None:
        if self.plan is None:
            return
        before = self._snapshot()
        op = self.plan.add_opening(a, b, kind)
        if op is None:
            self._status_note = DRAG_ALONG_MSG
            self._refresh_ui()
            return
        self._push_undo(mark_edited=True, before=before)
        self._status_note = None
        self.canvas.set_selected(op)
        self._refresh_ui()

    def _on_measured(self, a: tuple[float, float], b: tuple[float, float]) -> None:
        if self.plan is None:
            return
        dx_m = (b[0] - a[0]) * self.plan.scale.sx
        dy_m = (b[1] - a[1]) * self.plan.scale.sy
        guess = max(0.05, round(math.hypot(dx_m, dy_m), 2))
        val, ok = QtWidgets.QInputDialog.getDouble(
            self,
            "Known length",
            "Length in metres:",
            guess,
            0.05,
            500.0,
            2,
        )
        if ok:
            try:
                self.add_known_length(a, b, val)
            except ValueError as exc:
                self._status_note = str(exc)
                self._refresh_ui()
        else:
            self._refresh_ui()

    def _on_room_double_clicked(self, room: Room) -> None:
        text, ok = QtWidgets.QInputDialog.getText(self, "Rename room", "Room name:", text=room.name)
        if ok:
            self.rename_room(room, text)

    # ---- summary & export
    def summary_text(self) -> str:
        if self.plan is None:
            return "No floor plan loaded."
        nw = len(self.plan.walls)
        nd = sum(1 for o in self.plan.openings if o.kind == "door")
        nwin = sum(1 for o in self.plan.openings if o.kind == "window")
        nr = len(self.plan.rooms)
        area = self.plan.total_area_m2()
        return (
            f"{nw} wall{'' if nw == 1 else 's'}, "
            f"{nd} door{'' if nd == 1 else 's'}, "
            f"{nwin} window{'' if nwin == 1 else 's'}, "
            f"{nr} room{'' if nr == 1 else 's'}, "
            f"{area:.2f} m²"
        )

    def save_dxf(self, path: str | Path | None = None) -> bool:
        if self.plan is None:
            self._status_note = "Load a floor plan picture first."
            self._refresh_ui()
            return False
        from_dialog = False
        if path is None:
            from_dialog = True
            stem = self._source_path.stem if self._source_path is not None else "floorplan"
            start = str(Path(_last_folder() or str(Path.home())) / f"{stem}.dxf")
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save DXF", start, "DXF drawing (*.dxf)")
            if not chosen:
                return False
            path = chosen if chosen.lower().endswith(".dxf") else chosen + ".dxf"

        from ..planpic.dxf import write_dxf

        try:
            with _waiting():
                written = write_dxf(self.plan, path)
        except OSError as exc:
            self._status_note = f"Couldn't save DXF: {exc}"
            self._refresh_ui()
            return False

        if from_dialog:
            _remember_folder(written)
        self._saved_versions.add(self._version)
        self._status_note = f"Saved DXF: {written}"
        self._refresh_ui()
        return True

    def save_dwg(self, path: str | Path | None = None) -> bool:
        if self.plan is None:
            self._status_note = "Load a floor plan picture first."
            self._refresh_ui()
            return False

        from .. import dwg
        from ..planpic.dxf import write_dwg
        from .dwg_dialog import configured_converter, ensure_dwg_converter

        from_dialog = False
        if path is None:
            choice = ensure_dwg_converter(self, offer_dxf_fallback=True, mode="write")
            if choice == "dxf":
                return self.save_dxf()
            if choice != "ready":
                return False
            from_dialog = True
            stem = self._source_path.stem if self._source_path is not None else "floorplan"
            start = str(Path(_last_folder() or str(Path.home())) / f"{stem}.dwg")
            chosen, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save DWG", start, "AutoCAD DWG (*.dwg)")
            if not chosen:
                return False
            path = chosen if chosen.lower().endswith(".dwg") else chosen + ".dwg"

        try:
            with _waiting():
                written = write_dwg(self.plan, path, converter=configured_converter())
        except (dwg.DwgUnavailable, OSError, RuntimeError, ValueError, ImportError) as exc:
            self._status_note = f"Couldn't save DWG: {exc}"
            self._refresh_ui()
            return False

        if from_dialog:
            _remember_folder(written)
        self._saved_versions.add(self._version)
        self._status_note = f"Saved DWG: {written}"
        self._refresh_ui()
        return True

    def add_to_model(self) -> bool:
        if self.plan is None:
            self._status_note = "Load a floor plan picture first."
            self._refresh_ui()
            return False
        prj = getattr(self.win, "project", None) if self.win is not None else None
        if prj is None:
            self._status_note = "No open 3D project to add rooms to."
            self._refresh_ui()
            return False
        try:
            from ..planpic.to_model import add_to_project
        except ImportError as exc:
            self._status_note = f"3D model import is not available: {exc}"
            self._refresh_ui()
            return False

        try:
            with _waiting():
                res = add_to_project(prj, self.plan, height=self.wall_height_spin.value())
        except ValueError as exc:
            self._status_note = str(exc)
            self._refresh_ui()
            return False

        self._saved_versions.add(self._version)
        if hasattr(self.win, "_after_model_change"):
            self.win._after_model_change()

        nr = len(res.rooms)
        parts = [
            f"Added {nr} room{'' if nr == 1 else 's'}",
            f"{res.doors} door{'' if res.doors == 1 else 's'}",
            f"{res.windows} window{'' if res.windows == 1 else 's'}",
        ]
        msg = ", ".join(parts) + " to the 3D model"
        extras = []
        if res.open_left_out:
            extras.append(f"{res.open_left_out} open room{'' if res.open_left_out == 1 else 's'} left out")
        if res.skipped:
            extras.append(f"{res.skipped} opening{'' if res.skipped == 1 else 's'} skipped")
        if extras:
            msg += " (" + ", ".join(extras) + ")"
        msg += "."

        self._status_note = msg
        self._refresh_ui()
        sb = self.win.statusBar() if hasattr(self.win, "statusBar") else None
        if sb is not None:
            sb.showMessage(msg)
        return True

    # ---- UI sync
    def _sync_action_buttons(self) -> None:
        has_plan = self.plan is not None
        sel = self.canvas.selected
        is_door = has_plan and isinstance(sel, Opening) and sel.kind == "door"
        self.flip_btn.setEnabled(has_plan and isinstance(sel, Opening))
        self.flip_door_swing_btn.setEnabled(is_door)
        self.flip_door_hinge_btn.setEnabled(is_door)
        self.delete_btn.setEnabled(has_plan and sel is not None)
        self.undo_btn.setEnabled(bool(self._undo_stack))
        self.redo_btn.setEnabled(bool(self._redo_stack))

    def _sync_scale_controls(self) -> None:
        """The scale's box, buttons and label follow the plan's scale; what the box shows does not count as typed."""
        metres = self._typed_wall_m
        if metres is None and self.plan is not None:
            metres = self.plan.thickness * math.sqrt(self.plan.scale.sx * self.plan.scale.sy)
        self._busy = True
        try:
            self.wall_thick_spin.setValue(DEFAULT_WALL_M if metres is None else metres)
            (self.scale_length_radio if self._known_lengths else self.scale_thick_radio).setChecked(True)
        finally:
            self._busy = False
        if self._known_lengths:
            n = len(self._known_lengths)
            last_m = self._known_lengths[-1][2]
            self.scale_length_label.setText(f"{last_m:.2f} m" if n == 1 else f"{last_m:.2f} m ({n} lengths)")
        else:
            self.scale_length_label.setText("use Measure tool")

    def _refresh_ui(self) -> None:
        has_plan = self.plan is not None
        self.find_again_btn.setEnabled(self._source_rgb is not None)
        self.save_dxf_btn.setEnabled(has_plan)
        self.save_dwg_btn.setEnabled(has_plan)
        self.add_model_btn.setVisible(self._can_add_to_3d())
        self.add_model_btn.setEnabled(has_plan and getattr(self.win, "project", None) is not None)

        self._sync_scale_controls()

        if self._status_note is not None:
            self.notes_label.setText(self._status_note)
        elif self.plan is not None:
            notes = list(self.plan.notes)
            if not self.plan.scale.guessed:
                notes = [n for n in notes if not n.startswith(detect.GUESS_NOTE)]
            self.notes_label.setText("\n".join(notes))
        else:
            self.notes_label.setText("")

        self.summary_label.setText(self.summary_text())
        self.canvas.set_measure_lines(self._known_lengths)
        self._sync_action_buttons()
        self.canvas.update()
