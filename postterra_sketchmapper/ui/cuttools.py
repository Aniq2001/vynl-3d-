"""The Cut tool (U), for the main window (a mixin like FaceTools): draw a shape on a wall (or a roof) of a building,
then push it in, pull it out or open it right through (wallcut.py).

* A row of glass chips over the top of the view picks the shape: **Square**, **Circle**, **Curve** or **Free draw**
  (Tab: the next one; the choice is remembered).
* Square: click two corners, or one corner and type ``width,height`` (Shift: a square).
* Circle: click the middle, then click or type the radius. Round shapes get enough sides to look round (wallcut).
* Curve: click points; the shape bends smoothly through them. L makes the next side straight, A curved again (an
  arched window: straight sides and a curved top). Click the first point or press Enter to close it.
* Free draw: press on the wall and draw with the mouse like a pencil; letting go closes the shape (smoothed). Clicks
  without moving place corners; click the first one or press Enter to close those.
* Once the shape is closed, moving the mouse pushes it in or pulls it out (the next stage, Task 7).
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .. import wallcut as wc
from ..solid import FaceError
from . import store
from .widgets import Segmented

CUT_SHAPES = ("square", "circle", "curve", "free")
CUT_LABELS = {"square": "Square", "circle": "Circle", "curve": "Curve", "free": "Free draw"}
SHAPE_KEY = "cut/shape"
DRAG_PX = 4  # a press that moves further than this (screen pixels) is a pencil stroke, not a click
CLOSE_M = 0.15  # a click this near the first point (metres) closes a curve or free shape
LIFT = 0.03  # the preview is drawn this far in front of the face
CHIP_TOP = 12  # the chip row's gap from the top of the view
SHAPE_HINTS = {
    "square": "Click a corner on a wall, then the opposite corner, or type width,height · Shift: a square",
    "circle": "Click the middle on a wall, then click or type the radius",
    "curve": "Click points on a wall: the shape bends through them · L: the next side straight, A: curved · click the "
             "first point or press Enter to close",
    "free": "Press on a wall and draw like a pencil: letting go closes the shape · clicks place corners",
}


class CutChips(Segmented):
    """The Cut tool's shapes, a row of glass chips over the top of the 3D view."""

    def __init__(self, parent=None):
        super().__init__([CUT_LABELS[k] for k in CUT_SHAPES], parent)
        self.setToolTip("The shape the Cut tool draws · Tab: the next one")
        self.hide()

    def choose(self, i: int) -> None:
        """As a click on chip *i*."""
        self._buttons[i].click()

    def lit_text(self) -> str:
        i = self.index()
        return self._buttons[i].text() if i >= 0 else ""


class _CutKeys(QtCore.QObject):
    """Tab in the 3D view while Cut is the tool: the next shape."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if (e.type() == QtCore.QEvent.KeyPress and e.key() == Qt.Key_Tab and self.win.click_mode == "cut"
                and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier)):
            self.win.next_cut_shape()
            return True
        return False


class CutTools:
    def _init_cut_tools(self):
        kind = str(store.settings().value(SHAPE_KEY, "square") or "square")
        self.cut_shape_kind = kind if kind in CUT_SHAPES else "square"
        self._cut = None  # the shape under way: {"stage": "draw" | "push", "fd", "shape", "pts", "straight", ...}
        host = self.plotter.interactor.parentWidget() if hasattr(self.plotter, "interactor") else self
        self.cut_chips = CutChips(host)
        self.cut_chips.set_index(CUT_SHAPES.index(self.cut_shape_kind))
        self.cut_chips.changed.connect(lambda i: self.choose_cut_shape(CUT_SHAPES[i]))
        glass = getattr(self, "glass", None)
        if glass is not None:
            glass.attach(self.cut_chips, 12, blur_radius=10)
        iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
        self._cut_obs = {}
        if iren is not None:  # Free draw's pencil: before the camera tools (20) and Walk (25)
            self._cut_obs = {
                "press": iren.AddObserver("LeftButtonPressEvent", self._cut_vtk_press, 26.0),
                "move": iren.AddObserver("MouseMoveEvent", self._cut_vtk_move, 26.0),
                "release": iren.AddObserver("LeftButtonReleaseEvent", self._cut_vtk_release, 26.0),
            }
            self._cut_keys = _CutKeys(self)
            self.plotter.interactor.installEventFilter(self._cut_keys)

    # ------------------------------------------------------------------ the shape chosen
    def choose_cut_shape(self, kind: str) -> None:
        """Draw *kind* ("square", "circle", "curve" or "free") from now on (a shape half drawn is dropped)."""
        if kind not in CUT_SHAPES:
            return
        if self._cut is not None and self._cut["stage"] == "draw":
            self._cut_drop()
        self.cut_shape_kind = kind
        store.settings().setValue(SHAPE_KEY, kind)
        if self.cut_chips.index() != CUT_SHAPES.index(kind):
            self.cut_chips.set_index(CUT_SHAPES.index(kind))
        if self.click_mode == "cut":
            self._hint(f"Cut · {CUT_LABELS[kind]}: {SHAPE_HINTS[kind]} · Tab: the next shape")

    def next_cut_shape(self) -> None:
        """Tab: the next shape (not while a shape is being pushed)."""
        if self._cut is not None and self._cut["stage"] == "push":
            return
        i = CUT_SHAPES.index(self.cut_shape_kind)
        self.choose_cut_shape(CUT_SHAPES[(i + 1) % len(CUT_SHAPES)])

    # ------------------------------------------------------------------ hooks from gui.py
    def _cut_mode_changed(self, mode):
        """set_mode: a shape under way is dropped; the chips show while Cut is the tool."""
        if getattr(self, "_cut", None) is not None:
            self._cut_drop()
        chips = getattr(self, "cut_chips", None)
        if chips is None:
            return
        if mode == "cut":
            self._place_cut_chips()
            chips.show()
            chips.raise_()
            if self.project.target_mesh() is not None:  # else set_mode said what to make first
                self._hint(f"Cut · {CUT_LABELS[self.cut_shape_kind]}: {SHAPE_HINTS[self.cut_shape_kind]} · Tab: the "
                           "next shape")
        else:
            chips.hide()

    def _place_cut_chips(self):
        chips = getattr(self, "cut_chips", None)
        if chips is None or self.click_mode != "cut":
            return
        free = self.free_view_rect()
        size = chips.sizeHint()
        chips.setGeometry(free.left() + max(0, (free.width() - size.width()) // 2), free.top() + CHIP_TOP,
                          size.width(), size.height())

    def _cut_key(self, mode) -> bool:
        """L / A (the Line and Curve keys) while a Curve is being drawn: the next side straight or curved again."""
        c = getattr(self, "_cut", None)
        if (self.click_mode != "cut" or c is None or c["stage"] != "draw" or c["shape"] != "curve"
                or mode not in ("line", "curve")):
            return False
        side = max(len(c["pts"]) - 1, 0)
        if mode == "line":
            c["straight"].add(side)
            self._hint("The next side is straight · A: curved again")
        else:
            c["straight"].discard(side)
            self._hint("The next side is curved · L: straight")
        return True

    def _cut_typed(self, text) -> bool:
        """A value typed (or Enter) while drawing: width,height of a square, a circle's radius; Enter closes a curve
        or a free shape."""
        c = getattr(self, "_cut", None)
        if self.click_mode != "cut" or c is None or c["stage"] != "draw":
            return False
        from .. import cad

        text = text.strip()
        try:
            if c["shape"] in ("curve", "free"):
                if text:
                    return False
                return self._cut_close() or True
            if not text or not c["pts"]:
                return False
            if c["shape"] == "square":
                parts = [cad.parse_length(t) for t in text.replace(";", ",").split(",")]
                if len(parts) != 2:
                    raise ValueError("Type the width and height, e.g. 1.2,2.1")
                c["pts"] = [c["pts"][0], c["pts"][0] + np.array(parts, float)]
            else:
                r = cad.parse_length(text)
                c["pts"] = [c["pts"][0], c["pts"][0] + np.array([abs(r), 0.0])]
        except ValueError as e:
            self._hint(str(e))
            return True
        return self._cut_close() or True

    # ------------------------------------------------------------------ clicks
    def _cut_start(self, fd) -> dict:
        _poly, o, u, v = fd["solid"].polygon2d(fd["face"])
        self._cut = {"stage": "draw", "fd": fd, "shape": self.cut_shape_kind, "pts": [], "straight": set(),
                     "o": o, "u": u, "v": v, "stroked": False, "down": None}
        return self._cut

    def _cut_xy(self, p) -> np.ndarray:
        c = self._cut
        q = np.asarray(p, float) - c["o"]
        return np.array([float(q @ c["u"]), float(q @ c["v"])])

    def _cut_3d(self, xy) -> np.ndarray:
        c = self._cut
        xy = np.asarray(xy, float).reshape(-1, 2)
        return c["o"] + xy[:, :1] * c["u"] + xy[:, 1:2] * c["v"]

    def _cut_points3d(self) -> np.ndarray:
        """The closed shape's outline as 3D points on the face."""
        return self._cut_3d(self._cut["outline"])

    def _cut_point(self, x, y):
        """The face-plane point (face axes) under the mouse, snapped to whole steps from the first point."""
        p = self._on_face_plane(x, y, self._cut["fd"])
        if p is None:
            return None
        q = self._cut_xy(p)
        step = self._snap_step()
        pts = self._cut["pts"]
        if step and pts and self._cut["shape"] in ("square", "circle"):
            q = pts[0] + np.round((q - pts[0]) / step) * step
        return q

    def _cut_click(self, x, y, ctrl=False) -> bool:
        """A click of the Cut tool."""
        c = self._cut
        if c is not None and c["stage"] == "push":
            return self._cut_push_click(x, y)
        if c is None:
            fd = self._face_under(x, y)
            if fd is None:
                self._hint("Click on a wall (or a roof) of a building to draw the shape on it")
                return False
            c = self._cut_start(fd)
            q = self._cut_xy(fd["pos"])
        else:
            q = self._cut_point(x, y)
            if q is None:
                return False
        return self._cut_add(q)

    def _cut_add(self, q) -> bool:
        """A point clicked (face axes) for the shape under way; closes it when it is complete."""
        c = self._cut
        pts = c["pts"]
        if c["shape"] in ("square", "circle"):
            pts.append(np.asarray(q, float))
            if len(pts) == 1:
                self._hint("Click the opposite corner, or type width,height · Shift: a square · Esc cancels"
                           if c["shape"] == "square" else "Click or type the radius · Esc cancels")
                return True
            return self._cut_close()
        if len(pts) >= 3 and float(np.hypot(*(np.asarray(q) - pts[0]))) <= CLOSE_M:
            return self._cut_close()
        if pts and float(np.hypot(*(np.asarray(q) - pts[-1]))) < 1e-3:
            return False
        pts.append(np.asarray(q, float))
        self._hint(f"{len(pts)} point(s) · click the first point or press Enter to close · Esc cancels")
        return True

    @staticmethod
    def _cut_shift() -> bool:
        return bool(QtWidgets.QApplication.keyboardModifiers() & Qt.ShiftModifier)

    def _cut_outline(self, pts, closing=True):
        """The shape's outline (face axes) from points *pts*, as the chosen shape makes it."""
        c = self._cut
        if c["shape"] == "square":
            return wc.square_outline(pts[0], pts[1], square=self._cut_shift())
        if c["shape"] == "circle":
            return wc.circle_outline(pts[0], float(np.hypot(*(pts[1] - pts[0]))))
        if c["shape"] == "curve":
            return wc.curve_outline(pts, c["straight"])
        if c["stroked"]:
            return wc.free_outline(pts)
        return wc.curve_outline(pts, set(range(len(pts))))  # corners clicked: straight sides

    def _cut_close(self) -> bool:
        c = self._cut
        need = 2 if c["shape"] in ("square", "circle") else 3
        if len(c["pts"]) < need:
            self._hint("Click at least three points for the shape" if need == 3 else "Click the second point")
            return False
        try:
            outline = self._cut_outline(c["pts"])
        except FaceError as e:
            if c["shape"] in ("square", "circle"):
                c["pts"] = c["pts"][:1]
            self._hint(str(e))
            return False
        self._cut_closed(np.asarray(outline, float))
        return True

    def _cut_closed(self, outline2d):
        """The shape is closed: next, push it in or pull it out."""
        c = self._cut
        c["outline"] = outline2d
        c["stage"] = "push"
        c["down"] = None
        ring = self._cut_3d(np.vstack([outline2d, outline2d[:1]])) + c["fd"]["normal"] * LIFT
        self._show_preview([ring], [ring[0]], [CUT_LABELS[c["shape"]]])
        self._hint("Move the mouse to push the shape in or pull it out, then click · type a depth, or t for through "
                   "· Esc cancels")

    def _cut_push_click(self, x, y) -> bool:
        return False

    def _cut_drop(self):
        """Forget the shape under way (Esc, another tool, another shape)."""
        self._cut = None
        for name in ("preview", "preview_label"):
            self.plotter.remove_actor(name, render=False)

    # ------------------------------------------------------------------ the preview while drawing
    def _cut_move(self, x, y):
        c = getattr(self, "_cut", None)
        if c is None or c["stage"] != "draw" or not c["pts"] or c["down"] is not None:
            return
        q = self._cut_point(x, y)
        if q is None:
            return
        pts = [*c["pts"], q]
        label = ""
        try:
            if c["shape"] == "square":
                ring = wc.square_outline(pts[0], pts[1], square=self._cut_shift())
                w, h = np.ptp(ring, axis=0)
                label = f"{w:.2f} × {h:.2f} m"
            elif c["shape"] == "circle":
                r = float(np.hypot(*(q - pts[0])))
                ring = wc.circle_outline(pts[0], r)
                label = f"Radius {r:.2f} m"
            elif c["shape"] == "curve" and len(pts) >= 3:
                ring = wc.curve_outline(pts, c["straight"])
                label = f"{len(pts)} points"
            else:
                ring = np.asarray(pts, float)
                label = f"{np.hypot(*(pts[-1] - pts[-2])):.2f} m"
        except FaceError:
            return
        ring = np.asarray(ring, float)
        closed = c["shape"] in ("square", "circle") or len(ring) > len(pts)
        if closed:
            ring = np.vstack([ring, ring[:1]])
        line = self._cut_3d(ring) + c["fd"]["normal"] * LIFT
        self._show_preview([line], [self._cut_3d(q)[0] + c["fd"]["normal"] * LIFT], [label])

    # ------------------------------------------------------------------ Free draw: the pencil
    def _cut_press(self, x, y) -> bool:
        """A press in Free draw: on a wall it may start a stroke (or be a click placing a corner)."""
        c = self._cut
        if self.cut_shape_kind != "free" or (c is not None and c["stage"] != "draw"):
            return False
        if c is None:
            fd = self._face_under(x, y)
            if fd is None:
                return False
            c = self._cut_start(fd)
            q = self._cut_xy(fd["pos"])
        else:
            q = self._cut_point(x, y)
            if q is None:
                return False
        c["down"] = (float(x), float(y), q)
        return True

    def _cut_drag(self, x, y) -> bool:
        c = self._cut
        if c is None or c["down"] is None:
            return False
        dx, dy, q0 = c["down"]
        if not c.get("stroke") and abs(x - dx) + abs(y - dy) <= DRAG_PX:
            return True
        if not c.get("stroke"):
            c["stroke"] = True
            c["stroked"] = True
            c["pts"].append(q0)
        q = self._cut_point(x, y)
        if q is not None and float(np.hypot(*(q - c["pts"][-1]))) >= wc.KEEP:
            c["pts"].append(q)
            line = self._cut_3d(np.asarray(c["pts"])) + c["fd"]["normal"] * LIFT
            self._show_preview([line], [line[-1]], [""])
        return True

    def _cut_release(self, x, y) -> bool:
        c = self._cut
        if c is None or c["down"] is None:
            return False
        _dx, _dy, q0 = c["down"]
        c["down"] = None
        if c.pop("stroke", False):
            q = self._cut_point(x, y)
            if q is not None and float(np.hypot(*(q - c["pts"][-1]))) >= 1e-3:
                c["pts"].append(q)
            if not self._cut_close():
                self._cut_drop()
            return True
        if not self._cut_add(q0) and not c["pts"]:  # a click: a corner (or the first one again: closed)
            self._cut_drop()
        return True

    # ---- the VTK side of the pencil (gui.py's interactor)
    def _cut_abort(self, name):
        self.plotter.iren.interactor.GetCommand(self._cut_obs[name]).SetAbortFlag(1)

    def _cut_in_view(self, x, y) -> bool:
        view_at = getattr(self, "_view_at", None)
        return not getattr(self, "is_presenting", False) and (view_at is None or view_at(x, y) is self.main_view)

    def _cut_vtk_press(self, obj, _event):
        if self.click_mode != "cut" or self.cut_shape_kind != "free":
            return
        x, y = obj.GetEventPosition()
        if self._cut_in_view(x, y) and self._cut_press(x, y):
            self._cut_abort("press")

    def _cut_vtk_move(self, obj, _event):
        c = self._cut
        if c is None or c["down"] is None:
            return
        if self._cut_drag(*obj.GetEventPosition()):
            self._cut_abort("move")
            self.plotter.render()

    def _cut_vtk_release(self, obj, _event):
        c = self._cut
        if c is None or c["down"] is None:
            return
        if self._cut_release(*obj.GetEventPosition()):
            self._cut_abort("release")
            self.plotter.render()
