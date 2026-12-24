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

import math
import re

import numpy as np
import pyvista as pv
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from .. import depth_order
from .. import wallcut as wc
from ..solid import FaceError
from . import store
from .widgets import Segmented

CUT_SHAPES = ("square", "circle", "curve", "free", "line")
CUT_LABELS = {
    "square": "Square",
    "circle": "Circle",
    "curve": "Curve",
    "free": "Free draw",
    "line": "Line / Slice",
}
SHAPE_KEY = "cut/shape"
DRAG_PX = 4  # a press that moves further than this (screen pixels) is a pencil stroke, not a click
CLOSE_M = 0.15  # a click this near the first point (metres) closes a curve or free shape
LIFT = 0.03  # the preview is drawn this far in front of the face
CHIP_TOP = 12  # the chip row's gap from the top of the view
SHAPE_HINTS = {
    "square": "Click a corner on a wall or roof, then the opposite corner, or type width,height · Shift: a square · S: separate part",
    "circle": "Click the middle on a wall or roof, then click or type the radius · S: separate part",
    "curve": "Click points on a wall or roof: the shape bends through them · L: straight, A: curved · click the first "
             "point or press Enter to close · S: separate part",
    "free": "Press on a wall or roof and draw like a pencil: letting go closes the shape · clicks place corners · S: separate part",
    "line": "Click two points on a wall or roof, or type length @angle (e.g. 4 @30) · Shift: 0°/45°/90° · X or Slice block: slice whole block",
}


class CutChips(Segmented):
    """The Cut tool's shapes, a row of glass chips over the top of the 3D view, plus contextual toggles for
    **Slice block** (Line / Slice mode) and **Separate part** (closed cut shapes)."""

    slice_toggled = QtCore.Signal(bool)
    separate_toggled = QtCore.Signal(bool)

    def __init__(self, parent=None):
        super().__init__([CUT_LABELS[k] for k in CUT_SHAPES], parent)
        self.setToolTip("The shape the Cut tool draws · Tab: the next one")
        lay = self.layout()
        self._opt_sep = QtWidgets.QFrame(self)
        self._opt_sep.setFrameShape(QtWidgets.QFrame.VLine)
        self._opt_sep.setFixedWidth(1)
        lay.addWidget(self._opt_sep)

        self.slice_btn = QtWidgets.QToolButton(self)
        self.slice_btn.setText("Slice block")
        self.slice_btn.setCheckable(True)
        self.slice_btn.setCursor(Qt.PointingHandCursor)
        self.slice_btn.setToolTip("Slice the entire building through into 2 separate editable blocks (X)")
        self.slice_btn.toggled.connect(self.slice_toggled.emit)
        lay.addWidget(self.slice_btn)

        self.separate_btn = QtWidgets.QToolButton(self)
        self.separate_btn.setText("Separate part")
        self.separate_btn.setCheckable(True)
        self.separate_btn.setCursor(Qt.PointingHandCursor)
        self.separate_btn.setToolTip("Detach the cut shape as its own independent editable building (S)")
        self.separate_btn.toggled.connect(self.separate_toggled.emit)
        lay.addWidget(self.separate_btn)

        self.sync_mode(CUT_SHAPES[0])
        self.hide()

    def sync_mode(self, kind: str) -> None:
        """Show Slice block in Line / Slice mode, and Separate part for closed cut shapes."""
        is_line = kind == "line"
        self.slice_btn.setVisible(is_line)
        self.separate_btn.setVisible(not is_line)
        self.adjustSize()

    def choose(self, i: int) -> None:
        """As a click on chip *i*."""
        self._buttons[i].click()

    def lit_text(self) -> str:
        i = self.index()
        return self._buttons[i].text() if i >= 0 else ""


class _CutKeys(QtCore.QObject):
    """Keyboard shortcuts in the 3D view while Cut is active:
    Tab cycles shapes; X toggles Slice block in Line / Slice mode; S toggles Separate part for closed shapes."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if e.type() != QtCore.QEvent.KeyPress or self.win.click_mode != "cut":
            return False
        mods = e.modifiers()
        if mods & (Qt.ControlModifier | Qt.AltModifier):
            return False
        key = e.key()
        if key == Qt.Key_Tab:
            self.win.next_cut_shape()
            return True
        if key == Qt.Key_X and not (mods & Qt.ShiftModifier) and self.win.cut_shape_kind == "line":
            self.win.toggle_cut_slice_block()
            return True
        if key == Qt.Key_S and not (mods & Qt.ShiftModifier) and self.win.cut_shape_kind != "line":
            if getattr(self.win, "_cut", None) is not None:
                self.win.toggle_cut_separate_part()
                return True
        return False


class LiveBuilding:
    """One building drawn from a mesh of its own while it changes (a Cut pushed, a face dragged with Push/Pull),
    without drawing the others again: it is taken out of the drawn surfaces (their meshes swapped for the rows of the
    other buildings, the old ones kept to put back) and drawn from Project.preview_objects, with its own textures."""

    def _live_show(self, bid: int, V, F, K, solid=None) -> None:
        """Draw building *bid* as the mesh (V, F, K). With *solid* (a Push/Pull drag) its lines and selection
        highlight follow it too (gui._outline_polylines reads _live_solid)."""
        live = getattr(self, "_live", None)
        drawn = tuple(id(a) for a in getattr(self, "model_actors", ()))
        if live is None or live["bid"] != int(bid):
            self._live_clear()
            live = self._live = {"bid": int(bid), "swapped": self._live_hide(int(bid)), "names": [], "drawn": drawn}
        elif live["drawn"] != drawn:  # the model was drawn again meanwhile (render_model): hide it in the new meshes
            live["swapped"], live["drawn"] = self._live_hide(int(bid)), drawn
        names = []
        for i, o in enumerate(self.project.preview_objects(bid, V, F, K)):
            name = f"cut_preview_{i}"
            self._live_actor(o, name)
            names.append(name)
        for name in live["names"][len(names):]:
            self.plotter.remove_actor(name, render=False)
        live["names"] = names
        live["solid"] = solid
        if hasattr(self, "_live_things"):
            self._live_things(live)  # the doors and windows on a wall that is dragged (ui/push_things.py)
        if solid is not None and hasattr(self, "render_outlines"):
            if not (hasattr(self, "_move_live_lines") and self._move_live_lines()):
                self.render_outlines()  # it renders
                if hasattr(self, "_live_lines_key"):
                    live["lines"] = self._live_lines_key()
        else:
            self.plotter.render()

    def _live_solid(self, b):
        """Building *b*'s solid as drawn now: the live one while it is dragged, else its own."""
        live = getattr(self, "_live", None)
        if live is not None and live.get("solid") is not None and live["bid"] == b.id:
            return live["solid"]
        if getattr(b, "roof", None) is not None:  # its walls and its roof piece (roofs.py)
            if b.id not in getattr(self, "hidden_roof_ids", ()):
                return self.project.view_solid(b.id)
        return getattr(b, "solid", None)

    def _live_clear(self) -> None:
        """The building drawn as it is again (its live mesh removed, the others' meshes put back)."""
        live = getattr(self, "_live", None)
        self._live = None
        self._live_kept = {}
        if live is None:
            return
        if hasattr(self, "_live_things_back"):
            self._live_things_back(live)
        for name in live["names"]:
            self.plotter.remove_actor(name, render=False)
        for mapper, old in live["swapped"]:
            mapper.SetInputData(old)

    def _live_hide(self, bid: int) -> list:
        """Take building *bid* out of the drawn surfaces: [(mapper, its old mesh)] to put back."""
        swapped = []
        for actor, o in zip(getattr(self, "model_actors", []), getattr(self, "model_objs", [])):
            ids = getattr(o, "building_ids", None)
            if ids is None or not np.any(ids == bid):
                continue
            from ..gui import poly_mesh

            keep = ids != bid
            mapper = actor.GetMapper()
            old = mapper.GetInput()
            used, inv = np.unique(np.asarray(o.faces)[keep].ravel(), return_inverse=True)
            uv = o.uv[used] if o.uv is not None and o.image is not None else None
            mapper.SetInputData(poly_mesh(o.vertices[used], inv.reshape(-1, 3), uv) if keep.any() else pv.PolyData())
            swapped.append((mapper, old))
        return swapped

    def _live_actor(self, o, name: str) -> None:
        """Draw surface *o* as actor *name*, as render_model draws the model's surfaces."""
        from ..gui import make_texture, poly_mesh

        mesh = poly_mesh(o.vertices, o.faces, o.uv if o.image is not None else None)
        shading = self._shading_kw()
        common = dict(name=name, reset_camera=False, ambient=0.25, diffuse=0.85, pickable=False, **shading)
        pictured = o.uv is not None and o.image is not None and self.face_style == "textured"
        look = (self.face_style, o.back, id(o.image) if pictured else str(self._style_colour(o)))
        kept = self.__dict__.setdefault("_live_kept", {})
        was = kept.get(name)
        if not shading.get("smooth_shading") and was is not None and was[0] == look \
                and self.plotter.actors.get(name) is was[1]:  # the same surface in a new shape: only its mesh is new
            was[1].GetMapper().SetInputData(mesh)
            return
        if pictured:
            kept = self.__dict__.setdefault("_model_textures", {})
            tex = kept.get(id(o.image))
            if tex is None or tex[0] is not o.image:
                tex = kept[id(o.image)] = (o.image, make_texture(o.image, True))
            actor = self.plotter.add_mesh(mesh, texture=tex[1], color="white", **common)
        else:
            actor = self.plotter.add_mesh(mesh, color=self._style_colour(o), **common)
        self._style_actor(actor)
        depth_order.place(actor, o.back)
        self._live_kept[name] = (look, actor)


def _parse_line_typed(text: str) -> tuple[float, float | None]:
    """Parse ``length`` or ``length @angle`` (also ``length <angle`` or ``length, angle``) for Line / Slice mode."""
    from .. import cad

    raw = (text or "").strip()
    if not raw:
        raise ValueError("Type a length or length @angle, e.g. 4 @30")
    m = re.match(r"^(.+?)\s*[@<]\s*(.+)$", raw)
    if m:
        length = cad.parse_length(m.group(1).strip())
        angle = cad.parse_angle(m.group(2).strip())
        return abs(length), angle
    if "," in raw:
        parts = [p.strip() for p in raw.split(",", 1)]
        if len(parts) == 2 and parts[1]:
            length = cad.parse_length(parts[0])
            angle = cad.parse_angle(parts[1])
            return abs(length), angle
    return abs(cad.parse_length(raw)), None


class CutTools(LiveBuilding):
    def _init_cut_tools(self):
        kind = str(store.settings().value(SHAPE_KEY, "square") or "square")
        self.cut_shape_kind = kind if kind in CUT_SHAPES else "square"
        self.cut_slice_block = False
        self.cut_separate_part = False
        self._cut = None  # the shape under way: {"stage": "draw" | "push", "fd", "shape", "pts", "straight", ...}
        host = self.plotter.interactor.parentWidget() if hasattr(self.plotter, "interactor") else self
        self.cut_chips = CutChips(host)
        self.cut_chips.set_index(CUT_SHAPES.index(self.cut_shape_kind))
        self.cut_chips.sync_mode(self.cut_shape_kind)
        self.cut_chips.changed.connect(lambda i: self.choose_cut_shape(CUT_SHAPES[i]))
        self.cut_chips.slice_toggled.connect(self.set_cut_slice_block)
        self.cut_chips.separate_toggled.connect(self.set_cut_separate_part)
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

    # ------------------------------------------------------------------ the shape chosen & option toggles
    def set_cut_slice_block(self, on: bool) -> None:
        """Toggle whether Line / Slice mode slices the entire building block through into 2 separate buildings."""
        on = bool(on)
        self.cut_slice_block = on
        chips = getattr(self, "cut_chips", None)
        if chips is not None and chips.slice_btn.isChecked() != on:
            chips.slice_btn.blockSignals(True)
            chips.slice_btn.setChecked(on)
            chips.slice_btn.blockSignals(False)
        if self.click_mode == "cut" and self.cut_shape_kind == "line":
            msg = ("Slice block ON: the line slices the whole block into 2 editable buildings · X: face cut only"
                   if on else "Slice block OFF: the line splits the face only · X: slice whole block")
            self._hint(msg)
            self._cut_say(msg)

    def toggle_cut_slice_block(self) -> bool:
        self.set_cut_slice_block(not getattr(self, "cut_slice_block", False))
        return self.cut_slice_block

    def set_cut_separate_part(self, on: bool) -> None:
        """Toggle whether finishing a closed Cut detaches the cut shape as its own independent editable Building."""
        on = bool(on)
        self.cut_separate_part = on
        chips = getattr(self, "cut_chips", None)
        if chips is not None and chips.separate_btn.isChecked() != on:
            chips.separate_btn.blockSignals(True)
            chips.separate_btn.setChecked(on)
            chips.separate_btn.blockSignals(False)
        if self.click_mode == "cut":
            msg = ("Separate part ON: finishing this cut detaches it as its own editable building · S: normal cut"
                   if on else "Separate part OFF: normal cut into the building · S: detach as separate part")
            self._hint(msg)
            self._cut_say(msg)

    def toggle_cut_separate_part(self) -> bool:
        self.set_cut_separate_part(not getattr(self, "cut_separate_part", False))
        return self.cut_separate_part

    def choose_cut_shape(self, kind: str) -> None:
        """Draw *kind* ("square", "circle", "curve", "free" or "line") from now on (a shape half drawn is dropped)."""
        if kind not in CUT_SHAPES:
            return
        if self._cut is not None and self._cut["stage"] == "draw":
            self._cut_drop()
        self.cut_shape_kind = kind
        store.settings().setValue(SHAPE_KEY, kind)
        if self.cut_chips.index() != CUT_SHAPES.index(kind):
            self.cut_chips.set_index(CUT_SHAPES.index(kind))
        self.cut_chips.sync_mode(kind)
        if self.click_mode == "cut":
            self._place_cut_chips()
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
            chips.sync_mode(self.cut_shape_kind)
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
        """Tool-key intercepts while Cut is active:
        - L / A while drawing a Curve: next side straight / curved;
        - X (text tool key) in Line / Slice mode: toggle Slice block;
        - S (scale tool key) while cutting / pushing a closed shape: toggle Separate part."""
        if self.click_mode != "cut":
            return False
        c = getattr(self, "_cut", None)
        if mode == "text" and self.cut_shape_kind == "line":
            self.toggle_cut_slice_block()
            return True
        if mode == "scalebld" and c is not None and c["shape"] != "line":
            self.toggle_cut_separate_part()
            return True
        if c is None or c["stage"] != "draw" or c["shape"] != "curve" or mode not in ("line", "curve"):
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
        """A value typed (or Enter) while drawing: width,height of a square, a circle's radius, length @angle for
        Line / Slice; Enter closes a curve or a free shape."""
        c = getattr(self, "_cut", None)
        if self.click_mode != "cut" or c is None:
            return False
        if c["stage"] == "push":
            return self._cut_push_typed(text)
        from .. import cad

        text = text.strip()
        try:
            if c["shape"] == "line":
                if not text:
                    return False
                if text.lower() in ("x", "slice"):
                    self.toggle_cut_slice_block()
                    return True
                if not c["pts"]:
                    return False
                length, angle_deg = _parse_line_typed(text)
                if length < wc.SMALLEST:
                    raise ValueError("Type a cut length of at least 1 cm.")
                if angle_deg is not None:
                    ca, sa = cad._cos_sin(angle_deg)
                    direction = np.array([ca, sa], float)
                else:
                    direction = np.asarray(c.get("last_dir", (1.0, 0.0)), float)
                    norm = float(np.hypot(*direction))
                    direction = direction / norm if norm > 1e-9 else np.array([1.0, 0.0])
                p0 = c["pts"][0]
                p1 = p0 + length * direction
                return self._cut_finish_line(p0, p1) or True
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
                     "o": o, "u": u, "v": v, "stroked": False, "down": None, "last_dir": np.array([1.0, 0.0])}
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

    def _cut_lock_line(self, p0: np.ndarray, q: np.ndarray) -> np.ndarray:
        """With Shift held in Line / Slice mode, lock the line direction to 0°/45°/90° increments."""
        if not self._cut_shift():
            return q
        d = np.asarray(q, float) - np.asarray(p0, float)
        length = float(np.hypot(*d))
        if length < 1e-9:
            return q
        snapped = round(math.atan2(d[1], d[0]) / (math.pi / 4.0)) * (math.pi / 4.0)
        return np.asarray(p0, float) + length * np.array([math.cos(snapped), math.sin(snapped)])

    def _cut_point(self, x, y):
        """The face-plane point (face axes) under the mouse, snapped to whole steps from the first point."""
        p = self._on_face_plane(x, y, self._cut["fd"])
        if p is None:
            return None
        q = self._cut_xy(p)
        step = self._snap_step()
        pts = self._cut["pts"]
        if step and pts and self._cut["shape"] in ("square", "circle", "line"):
            q = pts[0] + np.round((q - pts[0]) / step) * step
        return q

    def _cut_click(self, x, y, ctrl=False) -> bool:
        """A click of the Cut tool."""
        c = self._cut
        if c is not None and c["stage"] == "push":
            return self._cut_push_click(x, y)
        again = c is not None and self._clicked_again(c.get("click"), x, y)  # a double click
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
        c["click"], c["at"] = self._click_stamp(x, y), (float(x), float(y))
        return self._cut_add(q, again)

    def _cut_add(self, q, again: bool = False) -> bool:
        """A point clicked (face axes) for the shape under way; closes it when it is complete. A double click on the
        last point of a curve or free shape closes it and pushes it the last Cut's depth at once (*again*)."""
        c = self._cut
        pts = c["pts"]
        if c["shape"] == "line":
            q = np.asarray(q, float)
            if not pts:
                pts.append(q)
                mode_str = "Slice block" if self.cut_slice_block else "Face line cut"
                self._hint(f"{mode_str}: click the second point, or type length @angle (e.g. 4 @30) · Shift: 0°/45°/90° "
                           "· X: toggle Slice block · Esc cancels")
                return True
            q2 = self._cut_lock_line(pts[0], q)
            return self._cut_finish_line(pts[0], q2)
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
            return self._cut_close(repeat=True) if again and len(pts) >= 3 else False
        pts.append(np.asarray(q, float))
        self._hint(f"{len(pts)} point(s) · click the first point or press Enter to close · Esc cancels")
        return True

    def _cut_finish_line(self, p0_2d, p1_2d, slice_block: bool | None = None) -> bool:
        """Finish a Line / Slice cut: either split the face along p0..p1, or slice the entire building block into
        two separate editable Building objects (one undo step)."""
        c = self._cut
        fd = c["fd"]
        p0_2d, p1_2d = np.asarray(p0_2d, float), np.asarray(p1_2d, float)
        if float(np.hypot(*(p1_2d - p0_2d))) < wc.SMALLEST:
            self._hint("Draw a longer cut line (at least 1 cm).")
            return False
        pts3 = self._cut_3d(np.vstack([p0_2d, p1_2d]))
        p0, p1 = pts3[0], pts3[1]
        do_slice = self.cut_slice_block if slice_block is None else bool(slice_block)
        self._cut_drop()
        try:
            if do_slice:
                bid_a, bid_b = wc.slice_building(self.project, fd["bid"], p0, p1, fd["normal"], checkpoint=True)
                self._after_model_change(select=[bid_a, bid_b])
                msg = f"Block sliced into 2 separate editable buildings (#{bid_a} and #{bid_b})"
            else:
                b = wc.line_cut_building(self.project, fd["bid"], fd["pos"], fd["normal"], p0, p1, checkpoint=True)
                self._after_model_change(select=[b.id])
                msg = "Face split along the line: each half can be edited or detached separately"
        except ValueError as e:
            self._hint(str(e))
            self._cut_say(str(e))
            return False
        self._hint(msg + " · Ctrl+Z takes it back")
        self._cut_say(msg + " (Ctrl+Z to undo)")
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

    def _cut_close(self, repeat: bool = False) -> bool:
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
        return self._cut_closed(np.asarray(outline, float), repeat)

    def _cut_closed(self, outline2d, repeat: bool = False) -> bool:
        """The shape is closed: worked out against the building (what is behind it), then pushed in or pulled out
        with the mouse. *repeat*: at once, the last Cut's depth (a double click)."""
        c = self._cut
        fd = c["fd"]
        c.update(outline=outline2d, stage="push", down=None)
        V, F, K = self.project.building_triangles(fd["bid"])
        try:
            plan = wc.plan_cut(fd["solid"], fd["face"], self._cut_points3d(), tris=(V, F))
            preview = wc.CutPreview(fd["solid"], plan, V, F, K)
        except FaceError as e:
            self._hint(str(e))
            self._cut_drop()
            return False
        c.update(plan=plan, pv=preview, depth=0.0, through=False, sign=-1.0, moved=False)
        ring = self._cut_3d(np.vstack([plan.outline, plan.outline[:1]])) + fd["normal"] * LIFT
        self._show_preview([ring], [ring[0]], [CUT_LABELS[c["shape"]]])
        last = getattr(self, "_last_cut_depth", None)
        if repeat and last is not None:
            if last == "through" and plan.through_reason is None:
                return self._cut_finish(0.0, True)
            return self._cut_finish(-plan.max_depth if last == "through" else float(last), False)
        sep_note = "Separate part ON (S)" if self.cut_separate_part else "S: detach as separate part"
        self._hint("Move the mouse to push the shape in or pull it out, then click · type a depth, or t for through "
                   f"· {sep_note} · a click without moving keeps it as a face · Esc cancels")
        return True

    # ------------------------------------------------------------------ the push: in, out or through
    def _cut_say(self, msg: str) -> None:
        bar = getattr(self, "statusBar", None)
        if callable(bar):
            bar().showMessage(msg)

    def _cut_push_move(self, x, y):
        c = self._cut
        at = c.get("at")
        if not c["moved"] and at is not None and abs(x - at[0]) + abs(y - at[1]) <= DRAG_PX:
            return
        c["moved"] = True
        ray = self._display_ray(x, y)
        if ray is None:
            return
        from ..modeling import line_ray_param

        plan = c["plan"]
        t = line_ray_param(plan.middle3d(), plan.n, ray[0], ray[1])
        step = self._snap_step()
        if step:
            t = round(t / step) * step
        self._cut_set_depth(t)

    def _cut_set_depth(self, t: float) -> None:
        """Show the shape pushed in (*t* < 0) or pulled out: right through when it reaches the back of a wall that
        can be opened; never deeper than 2 cm short of the far side otherwise."""
        c = self._cut
        plan = c["plan"]
        t = float(t)
        through = False
        if (t < 0 and plan.through_reason is None and plan.thickness is not None
                and -t >= plan.thickness - wc.SNAP_BACK):
            through = True
            msg = f"Through the wall ({plan.thickness:.2f} m)"
        elif t < 0 and -t > plan.max_depth:
            t = -plan.max_depth
            msg = f"Pushed in {abs(t):.2f} m (as deep as it goes)"
            self._hint(f"{plan.through_reason or 'There is no more room behind it'} · it stops 2 cm short")
        elif t < 0:
            msg = f"Pushed in {abs(t):.2f} m · type a depth, or t for through"
        else:
            msg = f"Pulled out {t:.2f} m · type a distance"
        if self.cut_separate_part:
            msg += " · Separate part ON"
        try:
            V, F, K = c["pv"].mesh(t, through)
        except FaceError as e:
            self._cut_say(str(e))
            return
        c["depth"], c["through"] = t, through
        if abs(t) > 1e-9:
            c["sign"] = -1.0 if t < 0 else 1.0
        front = self._cut_3d(np.vstack([plan.outline, plan.outline[:1]])) + plan.n * LIFT
        rings = [front]
        far = -plan.thickness if through else t
        if abs(far) > 1e-9:  # the shape at the back of the recess (or the hole, or the top of the bump) too
            rings.append(front + plan.n * (far + (-2 * LIFT if far < 0 else 0.0)))
        self._show_preview(rings, [front[0]], [CUT_LABELS[c["shape"]]])
        self._live_show(c["fd"]["bid"], V, F, K)
        self._cut_say(msg)

    def _cut_push_click(self, x, y) -> bool:
        """A click while pushing: done, as deep as shown (a click without moving: the shape stays a face)."""
        c = self._cut
        if not c["moved"]:
            return self._cut_finish(0.0, False)
        return self._cut_finish(c["depth"], c["through"])

    def _cut_push_typed(self, text) -> bool:
        """While pushing: a depth (along the way the mouse went; minus turns it), t / through, s / separate to toggle
        detaching as a separate part, detach to detach right away, or Enter: done."""
        from .. import cad

        c = self._cut
        text = text.strip().lower()
        if not text:
            return self._cut_push_click(0, 0) or True
        if text in ("s", "separate"):
            self.toggle_cut_separate_part()
            return True
        if text == "detach":
            self.set_cut_separate_part(True)
            return self._cut_finish(c["depth"], c["through"]) or True
        if text in ("t", "through"):
            if c["plan"].through_reason is not None:
                self._hint(c["plan"].through_reason)
                return True
            return self._cut_finish(0.0, True) or True
        try:
            value = cad.parse_length(text)
        except ValueError as e:
            self._hint(str(e))
            return True
        return self._cut_finish(value * c.get("sign", -1.0), False) or True

    def _cut_finish(self, depth: float, through: bool) -> bool:
        """Make the cut (one undo step) and draw the building again. When Separate part is enabled, detaches the
        cut shape as its own independent editable Building while keeping the cut on the parent."""
        c = self._cut
        fd, plan = c["fd"], c["plan"]
        depth = float(depth)
        if depth < 0 and not through:
            depth = max(depth, -plan.max_depth)
        pts = self._cut_points3d()
        separate = bool(getattr(self, "cut_separate_part", False))
        self._cut_drop()
        if separate:
            try:
                new_bid = wc.detach_cut_part(
                    self.project, fd["bid"], plan, depth=depth, through=through,
                    separate_only=False, checkpoint=True,
                )
            except ValueError as e:
                self._hint(str(e))
                self._cut_say(str(e))
                return False
            if through or abs(depth) > 1e-9:
                self._last_cut_depth = "through" if through else depth
            self._after_model_change(select=[new_bid])
            msg = f"Detached cut as separate editable part (Building #{new_bid})"
            self._hint(msg + " · select, move, rotate or paint it independently · Ctrl+Z takes it back")
            self._cut_say(msg + " (Ctrl+Z to undo)")
            return True
        roofs_before = {b.id: len(b.roof.solid.faces) for b in self.project.buildings if b.roof is not None}
        try:
            b = self.project.cut_shape(fd["bid"], fd["pos"], fd["normal"], pts, depth, through)
        except ValueError as e:
            self._hint(str(e))
            self._cut_say(str(e))
            return False
        if through or abs(depth) > 1e-9:
            self._last_cut_depth = "through" if through else depth
        self._after_model_change(select=[b.id])
        self._select_drawn_roof(b, roofs_before)
        if through:
            msg = f"A hole right through the wall ({plan.thickness:.2f} m)"
        elif abs(depth) > 1e-9:
            msg = f"{'Pushed in' if depth < 0 else 'Pulled out'} {abs(depth):.2f} m"
        else:
            msg = "The shape is a face of its own: Push/Pull (P) it in or out later"
        self._hint(msg + " · Ctrl+Z takes it back · double-click the last point of the next shape to repeat")
        self._cut_say(msg + " (Ctrl+Z to undo)")
        return True

    def detach_selected_cut_face(self, bid: int, face_index: int,
                                 thickness: float = wc.DEFAULT_DETACH_THICKNESS) -> int | None:
        """Turn any cut/drawn face on a wall or roof into its own standalone editable Building (one undo step).
        Returns the new building id, or None on error."""
        try:
            new_bid = wc.detach_cut_part(
                self.project, int(bid), int(face_index),
                depth=float(thickness), separate_only=True, checkpoint=True,
            )
        except ValueError as e:
            self._hint(str(e))
            self._cut_say(str(e))
            return None
        self._after_model_change(select=[new_bid])
        msg = f"Detached face as separate editable part (Building #{new_bid})"
        self._hint(msg + " · select, move, rotate or paint it independently · Ctrl+Z takes it back")
        self._cut_say(msg + " (Ctrl+Z to undo)")
        return new_bid

    def _cut_context_items(self, menu, hit) -> None:
        """Right-click menu hook for any building face: adds 'Detach face as separate part'."""
        if hit is None or hit.get("bid") is None or hit.get("mid") is not None:
            return
        bid = int(hit["bid"])
        if self.project.building(bid) is None:
            return
        s = self.project.view_solid(bid)
        f = s.face_at(hit["pos"], hit.get("normal"), tol=0.05)
        if f is None:
            return
        menu.addAction("Detach face as separate part",
                       lambda bid=bid, f=int(f): self.detach_selected_cut_face(bid, f))

    def _cut_drop(self):
        """Forget the shape under way (Esc, another tool, another shape): the building is drawn as it is again."""
        self._cut = None
        self._live_clear()
        for name in ("preview", "preview_label"):
            self.plotter.remove_actor(name, render=False)

    def _cut_interrupted(self) -> bool:
        """Undo, Redo or another project while a shape is under way: only that shape is dropped, as Esc does (the
        step before it stays, so Redo can't be lost). Whether there was one."""
        if getattr(self, "_cut", None) is None:
            return False
        self._cut_drop()
        self.plotter.render()
        self._hint("The Cut under way was cancelled")
        return True

    # ------------------------------------------------------------------ the preview while drawing
    def _cut_move(self, x, y):
        c = getattr(self, "_cut", None)
        if c is not None and c["stage"] == "push":
            return self._cut_push_move(x, y)
        if c is None or c["stage"] != "draw" or not c["pts"] or c["down"] is not None:
            return
        q = self._cut_point(x, y)
        if q is None:
            return
        if c["shape"] == "line":
            q = self._cut_lock_line(c["pts"][0], q)
            d = q - c["pts"][0]
            length = float(np.hypot(*d))
            if length > 1e-6:
                c["last_dir"] = d / length
            ang = math.degrees(math.atan2(d[1], d[0])) if length > 1e-6 else 0.0
            tag = "Slice" if self.cut_slice_block else "Cut"
            label = f"{tag} {length:.2f} m · {ang:.0f}°"
            line = self._cut_3d(np.vstack([c["pts"][0], q])) + c["fd"]["normal"] * LIFT
            self._show_preview([line], [self._cut_3d(q)[0] + c["fd"]["normal"] * LIFT], [label])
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
        c["at"] = (float(x), float(y))  # where the shape closed: the push starts once the mouse leaves it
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
