"""More of SketchUp's ways of working, as its YouTube tutorials teach them (a mixin like NavigationTools).

* **Copies and arrays with Move and Rotate.** Hold Ctrl when you press (or tap Ctrl first: the tool says *Copy*)
  and the drag moves or turns a copy while the original stays. Then type ``5x`` (or ``*5``) for that many copies
  spaced the same, one after another, or ``/5`` to put copies evenly between the original and the copy. Another
  ``8x`` or ``/3`` replaces the last one, and a typed distance or angle still makes the copy exact (the array follows).
* **Selection box** with the Select tool: drag left to right for a *window* (a solid box: what is wholly inside),
  right to left for a *crossing* (a dashed box: whatever it touches). Ctrl adds, Shift adds or takes out, Ctrl+Shift
  takes out. A group counts as one thing. A click without moving still selects what is under the mouse.
* **Arrow keys lock an axis**, as in SketchUp: Right = red (X), Left = green (Y), Up = blue (up, Move only); the same
  arrow again or Down lets go. In Move the lock holds for that drag (press it before or during the drag); while
  drawing a Line or Polygon or measuring it holds the next point, then lets go.
* **Right-click menu** in the 3D view (a right click without dragging; a right drag still pans): Erase, Hide, Hide
  Others, Unhide, Make Group / Component, Explode, Flip Along red or green, Zoom Selection, Select All / None, Zoom
  Extents and the standard views. A right click on something not selected selects it first.
* **Hide and Unhide** (Edit menu and the right-click menu): Hide, Hide Others, Unhide Last, Unhide All. Shift+click
  with the Eraser hides instead of erasing.
* **Camera** (View > Camera): Standard Views (Top, Bottom, Front, Back, Left, Right, Iso), Parallel Projection or
  Perspective, Previous / Next view, Field of View and Zoom Selection.
* **Double clicks repeat**: with Push/Pull a double click on a face pushes or pulls it the last distance again; with
  Offset a double click on a face offsets it the last distance.
* **Paint Bucket keys**: Shift paints every surface in the model that has the clicked surface's material, Ctrl those
  of the buildings connected to it, Ctrl+Shift those of that building (Alt still samples).
* **Tape Measure guides**: tap Ctrl in Measure (or hold Ctrl on the first click). From a building's edge, the next
  click or a typed distance puts a guide line parallel to it; from a corner, a guide point. Drawing tools snap to
  guides and to where they cross walls and each other. Edit > Delete Guides removes them. The arrow keys lock the
  tape's second point to an axis too (Up: straight up).
"""
from __future__ import annotations

import math
import re

import numpy as np
import shapely
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .guide_look import GuideLook

_ARRAY = re.compile(r"^\s*(?:(\d+)\s*[x*×]|[x*×]\s*(\d+)|/\s*(\d+))\s*$", re.IGNORECASE)
COPY_TOOLS = ("movebld", "rotatebld")
LOCK_TOOLS = ("movebld", "line", "poly", "tape")  # the tools the arrow keys lock an axis in
ARROW_AXES = {Qt.Key_Right: "x", Qt.Key_Left: "y", Qt.Key_Up: "z", Qt.Key_Down: None}  # Down lets go
AXIS_WORDS = {"x": "red (X)", "y": "green (Y)", "z": "blue (up)"}
AXIS_UNITS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
LOCK_COLOURS = {"x": "#d62828", "y": "#2a9d3c", "z": "#1f5fd6"}
# SketchUp's Camera > Standard Views: the direction from the model to the camera, and the screen's up
STANDARD_VIEWS = {
    "Top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "Bottom": ((0.0, 0.0, -1.0), (0.0, -1.0, 0.0)),
    "Front": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "Back": ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
    "Left": ((-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "Right": ((1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
    "Iso": ((1.0, 1.0, 1.0), (0.0, 0.0, 1.0)),
}
GUIDE_REACH = 500.0  # m each way: how far a guide line reaches for snapping
HISTORY_LIMIT = 50  # camera positions kept for Previous / Next
CLICK_PX = 4  # a right press and release closer than this is a click (the menu), not a pan


def parse_array(text: str):
    """("times", n) for 5x / x5 / *5, ("divide", n) for /5; None for anything else."""
    m = _ARRAY.match(str(text or ""))
    if not m:
        return None
    n = int(m.group(1) or m.group(2) or m.group(3))
    return ("divide" if m.group(3) else "times", n)


def array_steps(kind: str, n: int) -> list:
    """How far along the copy's move (1 = where the copy is) each extra copy goes."""
    if kind == "times":
        return [float(k) for k in range(2, n + 1)]
    return [k / n for k in range(1, n)]


class _CtrlTap(QtCore.QObject):
    """A tap of Ctrl (pressed and let go with nothing in between) in Move or Rotate turns copying on or off, in Measure
    guides; the arrow keys lock an axis (see SketchUpExtras.arrow_lock)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.armed = False

    def eventFilter(self, obj, e):
        t = e.type()
        if t == QtCore.QEvent.KeyPress:
            self.armed = e.key() == Qt.Key_Control and not e.isAutoRepeat()
            if e.key() in ARROW_AXES and not e.isAutoRepeat() and self.win.arrow_lock(e.key()):
                return True  # SketchUp's arrow keys lock an axis
        elif t == QtCore.QEvent.ShortcutOverride and e.key() != Qt.Key_Control:
            self.armed = False  # a shortcut (Ctrl+V, Ctrl+Z...) took the key: letting go of Ctrl is not a tap
        elif t in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.Wheel):
            self.armed = False
        elif t == QtCore.QEvent.KeyRelease and e.key() == Qt.Key_Control and not e.isAutoRepeat():
            if self.armed:
                self.win._ctrl_tapped()
            self.armed = False
        return False


def project_to_display(ren, pts) -> tuple:
    """(N, 2) display pixels of world points *pts* in renderer *ren*, and which of them are in front of the camera."""
    pts = np.atleast_2d(np.asarray(pts, float))
    cam = ren.GetActiveCamera()
    m = cam.GetCompositeProjectionTransformMatrix(ren.GetTiledAspectRatio(), -1, 1)
    mat = np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])
    clip = np.column_stack([pts, np.ones(len(pts))]) @ mat.T
    w = clip[:, 3]
    front = w > 1e-9
    ndc = clip[:, :2] / np.where(front, w, 1.0)[:, None]
    sw, sh = ren.GetRenderWindow().GetSize()
    vx0, vy0, vx1, vy1 = ren.GetViewport()
    x = (vx0 + (ndc[:, 0] + 1.0) / 2.0 * (vx1 - vx0)) * sw
    y = (vy0 + (ndc[:, 1] + 1.0) / 2.0 * (vy1 - vy0)) * sh
    return np.column_stack([x, y]), front


def box_hits(screen_pts, front, rect, crossing: bool) -> bool:
    """Does a thing drawn at *screen_pts* fall in the box *rect* (x0, y0, x1, y1) or in a Lasso's loop (a shapely
    polygon): wholly inside for a window, touching it for a crossing? Points behind the camera never count as
    inside."""
    from shapely.geometry import MultiPoint, box

    if not len(screen_pts):
        return False
    b = rect if hasattr(rect, "covers") else box(*rect)
    if not crossing:
        return bool(np.all(front)) and bool(b.covers(MultiPoint(screen_pts).convex_hull))
    seen = screen_pts[front]
    if not len(seen):
        return False
    return bool(b.intersects(MultiPoint(seen).convex_hull))


WINDOW_INK = (51, 102, 199)  # a window box / clockwise lasso: solid blue
CROSS_INK = (40, 158, 92)  # a crossing box / anticlockwise lasso: dashed green


def loop_is_anticlockwise(pts) -> bool:
    """Is a Lasso's loop (display pixels, y up) drawn anticlockwise on screen? Then it takes whatever it touches;
    drawn clockwise only what is wholly inside it (loop_takes_touched), as IngeTrazo's."""
    p = np.asarray(pts, float)
    if len(p) < 3:
        return False
    x, y = p[:, 0], p[:, 1]
    return float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))) > 0.0


def loop_takes_touched(pts) -> bool:
    """A Lasso's loop drawn anticlockwise takes what it touches, clockwise only what is wholly inside (IngeTrazo's)."""
    return len(pts) >= 3 and loop_is_anticlockwise(np.asarray(pts, float))


class _LassoPath(QtWidgets.QWidget):
    """The Lasso's loop over the 3D view (Qt pixels): solid blue while it takes what is wholly inside, dashed green
    while it goes round anticlockwise and takes what it touches (IngeTrazo's)."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.crossing = False
        self.points: list = []

    def paintEvent(self, _e):
        if len(self.points) < 2:
            return
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        colour = QtGui.QColor(*(CROSS_INK if self.crossing else WINDOW_INK))
        p.setPen(QtGui.QPen(colour, 1.5, Qt.DashLine if self.crossing else Qt.SolidLine))
        fill = QtGui.QColor(colour)
        fill.setAlpha(28)
        p.setBrush(fill)
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(q) for q in self.points]))
        p.end()


class _SelectBox(QtWidgets.QWidget):
    """The selection box over the 3D view: solid blue for a window, dashed green for a crossing (IngeTrazo's)."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.crossing = False

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        colour = QtGui.QColor(*(CROSS_INK if self.crossing else WINDOW_INK))
        pen = QtGui.QPen(colour, 1.5, Qt.DashLine if self.crossing else Qt.SolidLine)
        p.setPen(pen)
        fill = QtGui.QColor(colour)
        fill.setAlpha(28)
        p.setBrush(fill)
        p.drawRect(QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75))
        p.end()


class SketchUpExtras(GuideLook):
    # Tape Measure guides live in the project (project.guides / guide_points): undone, and gone with File > New/Open
    guides = property(lambda self: self.project.guides, lambda self, v: setattr(self.project, "guides", list(v)))
    guide_points = property(lambda self: self.project.guide_points,
                            lambda self, v: setattr(self.project, "guide_points", list(v)))

    def _init_sketchup_extras(self):
        self._copy_mode = None  # the tool in which a tap of Ctrl turned copying on
        self._axis_lock = None  # {"axis", "mode", "base"}: an arrow key's lock waiting for (or held to) a point
        self._lock_line_key = None
        self._hide_history = []  # what each Hide hid, for Unhide Last
        self._cam_history, self._cam_at, self._cam_seen = [], -1, None
        self._right_press = None
        self.parallel_3d = False
        self._guide, self._guide_mode = None, False
        self._tape_last_dir = None
        self._suppress_preview_record = False
        self._pushpull_last = self._pp_click = self._last_offset = None  # (_pp_last is pinpoint's)
        self._ctrl_tap = _CtrlTap(self)
        self.plotter.interactor.installEventFilter(self._ctrl_tap)
        iren = self.plotter.iren.interactor
        iren.AddObserver("RightButtonPressEvent", self._su_right_press, 30.0)  # before the right-drag pan (20)
        iren.AddObserver("RightButtonReleaseEvent", self._su_right_release, 30.0)
        self._cam_timer = QtCore.QTimer(self, singleShot=True, interval=600, timeout=self._camera_settled)
        self.plotter.ren_win.AddObserver("EndEvent", self._camera_watch)
        self._su_actions()

    def _su_actions(self):
        """Edit > Hide / Unhide and View > Camera's standard views, projection, Previous / Next and Field of View."""
        def action(text, slot, keys=(), tip="", checkable=False):
            act = QtGui.QAction(text, self, toolTip=tip or text, checkable=checkable)
            act.setShortcuts([QtGui.QKeySequence(k) for k in keys])
            act.triggered.connect(lambda *_: slot())
            self.addAction(act)
            return act

        self.hide_act = action("Hide", self.hide_selection, tip="Hide what is selected (Edit > Unhide brings it back)")
        self.hide_others_act = action("Hide Others", self.hide_others, tip="Hide everything but what is selected")
        self.unhide_last_act = action("Unhide Last", self.unhide_last)
        self.unhide_all_act = action("Unhide All", self.unhide_all)
        self.show_hidden_act = action(
            "Hidden Objects", lambda: self.set_show_hidden_objects(self.show_hidden_act.isChecked()),
            tip="Show what is hidden as see-through shapes", checkable=True)
        self.two_point_act = action(
            "Two-Point Perspective", lambda: self.set_two_point_perspective(self.two_point_act.isChecked()),
            tip="Upright edges stay upright, until you orbit", checkable=True)
        self.delete_guides_act = action("Delete Guides", self.delete_guides, tip="Remove every Tape Measure guide")
        self.zoom_selection_act = action("Zoom Selection", lambda: self.zoom_selection(animate=True), ["Shift+W"],
                                         "Zoom Selection (Shift+W): fill the view with what is selected")
        self.previous_view_act = action("Previous", self.previous_view, tip="Back to the view before")
        self.next_view_act = action("Next", self.next_view, tip="Forward again after Previous")
        self.fov_act = action("Field of View…", self.ask_field_of_view, tip="How wide the camera sees, in degrees")
        self.parallel_act = action("Parallel Projection", lambda: self.set_parallel_projection(True), checkable=True)
        self.perspective_act = action("Perspective", lambda: self.set_parallel_projection(False), checkable=True)
        g = QtGui.QActionGroup(self)
        for a in (self.parallel_act, self.perspective_act):
            g.addAction(a)
        self.perspective_act.setChecked(True)
        self.standard_view_acts = {name: action(name, lambda n=name: self.standard_view(n, animate=True),
                                                tip=f"Look at the model from the {name.lower()}" if name != "Iso"
                                                else "Look at the model from above a corner")
                                   for name in STANDARD_VIEWS}
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        edit = menus.get("Edit")
        if edit is not None:
            edit.addSeparator()
            for a in (self.hide_act, self.hide_others_act):
                edit.addAction(a)
            unhide = edit.addMenu("Unhide")
            unhide.addAction(self.unhide_last_act)
            unhide.addAction(self.unhide_all_act)
            edit.addAction(self.delete_guides_act)
        view = menus.get("View")
        if view is not None:
            view.addAction(self.show_hidden_act)
        cam = next((a.menu() for a in view.actions() if a.menu() is not None
                    and a.menu().title().replace("&", "") == "Camera"), None) if view is not None else None
        if cam is not None:
            cam.addAction(self.zoom_selection_act)
            cam.addSeparator()
            cam.addAction(self.previous_view_act)
            cam.addAction(self.next_view_act)
            cam.addSeparator()
            cam.addMenu(self._standard_views_menu(cam))
            cam.addSeparator()
            cam.addAction(self.parallel_act)
            cam.addAction(self.perspective_act)
            cam.addAction(self.two_point_act)
            cam.addAction(self.fov_act)

    def _standard_views_menu(self, parent):
        m = QtWidgets.QMenu("Standard Views", parent)
        for name in STANDARD_VIEWS:
            m.addAction(self.standard_view_acts[name])
        return m

    # ------------------------------------------------------------------ copies and arrays (Move, Rotate)
    def toggle_copy_mode(self) -> bool:
        if self.click_mode not in COPY_TOOLS:
            return False
        on = self._copy_mode != self.click_mode
        self._copy_mode = self.click_mode if on else None
        what = "moves" if self.click_mode == "movebld" else "turns"
        self._hint(f"Copy: each drag {what} a copy (then type 5x or /5 for more) · tap Ctrl again to stop"
                   if on else "Copy off: the drag moves the things themselves")
        return on

    def _copy_wanted(self) -> bool:
        if self.click_mode not in COPY_TOOLS:
            return False
        iren = self.plotter.iren.interactor
        return bool(iren.GetControlKey()) or self._copy_mode == self.click_mode

    def _copy_for_drag(self, bids, mids) -> tuple:
        """Copies of the items in place (one undo step with the drag that follows), selected: the drag moves them. The
        doors of a copied house go along with it, as those of the house itself do: they are not picked."""
        going = self.project._with_attached(bids, mids)
        source = [m.id for m in self.project.models if m.id in going]
        nb, nm = self.project.copy_items(bids, mids, 0.0, 0.0)
        nm = [new for old, new in zip(source, nm) if old in mids]
        self._after_model_change(select=list(nb))
        self._set_selection(set(nb), set(nm))
        return list(nb), list(nm)

    def _typed_array(self, d, spec) -> bool:
        """5x / /5 after a copy drag (see the module docstring)."""
        from ..project import _rotation_z, _translation

        prj = self.project
        kind, n = spec
        if n < 1 or n > 500:
            self.cmd_bar.log("Type 1 to 500 copies, like 5x or /5.")
            return True
        if d.get("array_undo") is not None and len(prj._undo) == d["array_undo"]:
            prj.undo()  # the last array goes: this one replaces it
            prj._redo.clear()
        d["array_undo"], d["array_spec"] = None, None
        src_b, src_m = d["copy"]
        steps = array_steps(kind, n)
        if d["kind"] == "move":
            dx, dy, dz = (tuple(d.get("last", (0.0, 0.0))) + (0.0,))[:3]  # dz after an Up-arrow lock
            transforms = [_translation(dx * s, dy * s, dz * s) for s in steps]
            what = f"{abs((dx ** 2 + dy ** 2 + dz ** 2) ** 0.5 * (1 if kind == 'times' else 1 / n)):.2f} m apart"
        else:
            a = float(d.get("angle", 0.0))
            if d.get("axis", "z") != "z":  # copies tilted round the red / green axis (turning.py)
                from ..turning import rotation

                transforms = [rotation(a * s, d["axis"], d["centre3"]) for s in steps]
            else:
                transforms = [_rotation_z(a * s, tuple(d["origin"])) for s in steps]
            what = f"{abs(a if kind == 'times' else a / n):.1f}° apart"
        if transforms:
            prj._copy_with(src_b, src_m, transforms)
            d["array_undo"], d["array_spec"] = len(prj._undo), spec
        self._after_model_change()
        self._last_drag_undo = len(prj._undo)
        total = (n if kind == "times" else n - 1) + 1
        msg = (f"{total} in a row, {what}" if kind == "times" else f"{n - 1} copies in between, {what}") \
            + " · type another like 8x or /3 to change it (Ctrl+Z to undo)"
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)
        return True

    def _drop_array_for_exact(self, d):
        """A typed distance or angle after an array: the array goes for now (it comes back at the new spacing)."""
        prj = self.project
        spec = d.get("array_spec")
        if spec is not None and len(prj._undo) == d.get("array_undo"):
            prj.undo()
            prj._redo.clear()
            d["array_undo"] = None
            self._last_drag_undo = len(prj._undo)
            return spec
        return None

    # ------------------------------------------------------------------ selection box (Select tool)
    def _begin_box_select(self, x, y, lasso: bool = False) -> bool:
        """A press in Select (a box) or in Lasso (a free loop, ui/extension_tools.py)."""
        self._drag = {"kind": "box", "press": (x, y), "started": False, "ren": self._renderer_at(x, y),
                      "lasso": lasso, "loop": [(x, y)]}
        return True

    def _lasso_drag_to(self, x, y):
        d = self._drag
        loop = d["loop"]
        lx, ly = loop[-1]
        if abs(x - lx) + abs(y - ly) >= 2:
            loop.append((x, y))
        if not d["started"]:
            px, py = d["press"]
            if abs(x - px) + abs(y - py) <= 4:
                return
            d["started"] = True
            d["band"] = _LassoPath(self.plotter.interactor)
            d["band"].setGeometry(self.plotter.interactor.rect())
        crossing = loop_takes_touched(loop)
        band = d["band"]
        band.crossing = crossing
        band.points = [self._display_to_qt(*q) for q in loop]
        band.show()
        band.update()
        d["end"] = (x, y)
        self.statusBar().showMessage("Lasso, drawn anticlockwise: what the loop touches" if crossing
                                     else "Lasso, drawn clockwise: only what is wholly inside the loop")

    def _box_drag_to(self, x, y):
        d = self._drag
        if d.get("lasso"):
            return self._lasso_drag_to(x, y)
        px, py = d["press"]
        if not d["started"]:
            if abs(x - px) + abs(y - py) <= 4:
                return
            d["started"] = True
            d["band"] = _SelectBox(self.plotter.interactor)
        crossing = x < px  # right to left: what the box touches
        a, b = self._display_to_qt(px, py), self._display_to_qt(x, y)
        band = d["band"]
        band.crossing = crossing
        band.setGeometry(QtCore.QRect(a, b).normalized())
        band.show()
        band.update()
        d["end"] = (x, y)
        self.statusBar().showMessage("Crossing: what the box touches" if crossing
                                     else "Window: what is wholly inside the box")

    def _end_box(self, d):
        band = d.get("band")
        if band is not None:
            band.hide()
            band.deleteLater()
        iren = self.plotter.iren.interactor
        ctrl, shift = bool(iren.GetControlKey()), bool(iren.GetShiftKey())
        alt = bool(iren.GetAltKey())  # SketchUp's Lasso: Alt adds, Shift+Alt takes out (as Ctrl, Ctrl+Shift)
        if not d["started"]:  # no box: the press was a click
            x, y = d["press"]
            QtCore.QTimer.singleShot(0, lambda: self.click_at(x, y, ctrl))
            return
        (px, py), (x, y) = d["press"], d.get("end", d["press"])
        if d.get("lasso"):  # the loop closes back to where it started; a figure eight is cleaned into its parts
            from shapely.geometry import Polygon

            loop = d["loop"]
            shape = Polygon(loop).buffer(0) if len(loop) >= 3 else None
            if shape is None or shape.is_empty:
                self.statusBar().showMessage("Draw a loop round what you want to select")
                return
            crossing = loop_takes_touched(loop)
            area = shape
            bids, mids = self.items_in_box(d["ren"], shape, crossing=crossing)
        else:
            crossing = x < px
            rect = (min(px, x), min(py, y), max(px, x), max(py, y))
            area = rect
            bids, mids = self.items_in_box(d["ren"], rect, crossing=crossing)
        if not bids and not mids and not (ctrl or alt or shift):
            ms = self.measures_in_box(d["ren"], area, crossing=crossing) if hasattr(self, "measures_in_box") else []
            gl, gp = (self.guides_in_box(d["ren"], area, crossing=crossing)
                      if hasattr(self, "guides_in_box") else ([], []))
            if ms and (gl or gp) and hasattr(self, "select_measurements_and_guides"):
                self.select_measurements_and_guides(ms, gl, gp)
                return
            if ms and hasattr(self, "select_measurements"):
                self.select_measurements(ms)
                return
            if (gl or gp) and hasattr(self, "select_guides"):
                self.select_guides(gl, gp)
                return
        if hasattr(self, "drop_label_pick"):
            self.drop_label_pick(render=False)
        cur_b, cur_m = set(self._selected_building_ids()), set(self.selected_models)
        if (ctrl or alt) and shift:
            want_b, want_m = cur_b - bids, cur_m - mids
        elif shift:
            want_b, want_m = cur_b ^ bids, cur_m ^ mids
        elif ctrl or alt:
            want_b, want_m = cur_b | bids, cur_m | mids
        else:
            want_b, want_m = bids, mids
        self._set_selection(want_b, want_m)
        n = len(want_b) + len(want_m)
        self.statusBar().showMessage(f"{n} selected" + (" · Ctrl adds, Shift adds or takes out, Ctrl+Shift takes out"
                                                        if n else ""))
        self.plotter.render()

    def items_in_box(self, ren, rect, crossing: bool) -> tuple:
        """(building ids, model ids) a selection box picks in renderer *ren* (display pixels x0, y0, x1, y1, or a
        Lasso's loop as a shapely polygon in display pixels).
        Hidden things are left out; a closed group is one thing (a window needs all of it inside)."""
        prj = self.project
        hb, hm = self._hidden_now()
        flags = {}  # ("building", id) / ("model", id) -> in the box?
        for bld in prj.buildings:
            if bld.id in hb:
                continue
            ring = np.vstack([np.asarray(g.exterior.coords)[:, :2] for g in getattr(bld.polygon, "geoms", [bld.polygon])
                              if not g.is_empty])
            top = float(getattr(bld, "top_z", None) or bld.roof_z)
            pts = np.vstack([np.column_stack([ring, np.full(len(ring), bld.base_z)]),
                             np.column_stack([ring, np.full(len(ring), top)])])
            flags[("building", bld.id)] = box_hits(*project_to_display(ren, pts), rect, crossing)
        for m in prj.models:
            if m.id in hm or m.locked:  # a model locked on its own (an orthophoto) is not picked by a box
                continue
            lo, hi = m.bounds()
            corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
            flags[("model", m.id)] = box_hits(*project_to_display(ren, corners), rect, crossing)
        units = {}
        for (kind, iid), hit in flags.items():
            gid = prj.pick_target(kind, iid, getattr(self, "edit_context", None)) if prj.groups else None
            units.setdefault(("group", gid) if gid is not None else (kind, iid), []).append(hit)
        bids, mids = set(), set()
        for (kind, iid), hits in units.items():
            if not (any(hits) if crossing else all(hits)):
                continue
            if kind == "group":
                b, m = prj.group_items(iid)
                bids |= set(b) - hb
                mids |= set(m) - hm
            elif kind == "building":
                bids.add(iid)
            else:
                mids.add(iid)
        return bids, mids

    # ------------------------------------------------------------------ arrow keys: axis locks
    def arrow_lock(self, key) -> bool:
        """Right / Left / Up lock the red / green / blue axis (the same arrow again, or Down, lets go). True when the
        key was used."""
        if hasattr(self, "_ext_turn_arrow") and self._ext_turn_arrow(key):  # Rotate: tilt round red / green
            return True  # (ui/turntools.py)
        mode = self.click_mode
        moving = self._drag is not None and self._drag.get("kind") == "move"  # also a drag of the selection in Select
        if getattr(self, "is_presenting", False) or (mode not in LOCK_TOOLS and not self.command_running
                                                     and not moving):
            return False
        axis = ARROW_AXES.get(key)
        iren = self.plotter.iren.interactor
        d = self._drag
        if d is not None and d.get("kind") == "move":  # during a Move drag: the drag itself is held
            self._move_lock(d)
            d["lock"] = None if axis is None or d.get("lock") == axis else axis
            if d["lock"] is None:
                self._clear_lock_line()
            self._drag_update(*iren.GetEventPosition())
            if d["lock"] is None:
                self.statusBar().showMessage("Axis lock off")
            return True
        if axis == "z" and mode not in ("movebld", "tape"):
            self.statusBar().showMessage("Up (blue) locks Move to go straight up or down; drawings stay on their "
                                         "plane: use Right (red) or Left (green)")
            return True
        cur = self._axis_lock
        if cur is not None and mode == "tape" and cur.get("base") is not None:  # a lock used from an earlier point
            a = self._tape_start  # has let go (as SketchUp's at the next click): this arrow locks, not unlocks
            if a is None or tuple(round(float(v), 6) for v in np.asarray(a, float)[:2]) != cur["base"]:
                cur = self._axis_lock = None
        if axis is None or (cur is not None and cur["axis"] == axis):
            self._axis_lock = None
            msg = "Axis lock off"
        else:
            self._axis_lock = {"axis": axis, "mode": "cmd" if self.command_running else mode, "base": None}
            msg = (f"Locked to the {AXIS_WORDS[axis]} axis" + (" for the next drag" if mode == "movebld" else "")
                   + " · the same arrow again (or Down) lets go")
        self._tape_last_dir = None
        g = getattr(self, "_guide", None)
        if g is not None:
            new_axis = None if self._axis_lock is None else self._axis_lock["axis"]
            if g.get("kind") == "line" and new_axis == "z":
                for up, val in (("last_up", "last_val"), ("was_up", "was")):
                    if g.get(up) is False:
                        g.pop(up)
                        g.pop(val, None)
            elif g.get("kind") == "point" and new_axis is not None:
                ld = g.get("last_dir")
                if ld is not None and abs(float(np.asarray(ld, float) @ np.array(AXIS_UNITS[new_axis], float))) < 0.5:
                    g.pop("last_dir", None)
                    g.pop("last_pos", None)
        x, y = iren.GetEventPosition()
        if self._draw_pts or self._tape_start is not None:
            self._suppress_preview_record = True
            try:
                self._update_preview(x, y)
            finally:
                self._suppress_preview_record = False
        self._cad_mouse_move(x, y)
        self.statusBar().showMessage(msg)
        self.plotter.render()
        return True

    def _axis_lock_now(self, base):
        """The axis an arrow key holds a point to while drawing from *base*, or None. A lock belongs to the point it
        was first used from: once the next point is clicked it lets go, as in SketchUp."""
        lock = self._axis_lock
        if lock is None or lock["mode"] == "movebld":
            return None
        if lock["mode"] != ("cmd" if self.command_running else self.click_mode):
            self._axis_lock = None
            return None
        key = tuple(round(float(v), 6) for v in np.asarray(base, float)[:2])
        if lock["base"] is None:
            lock["base"] = key
        elif lock["base"] != key:
            self._axis_lock = None
            return None
        return lock["axis"]

    def _move_lock(self, d):
        """The axis a Move drag is held to: an arrow pressed during it, or before it in the Move tool."""
        if "lock" not in d:
            lock = self._axis_lock
            d["lock"] = lock["axis"] if lock is not None and lock["mode"] == "movebld" else None
            if d["lock"] is not None:
                self._axis_lock = None
        return d["lock"]

    def _locked_move(self, d, o, ray, snap) -> str:
        """A Move drag held to one axis: the move is the point on that axis nearest the mouse (any view angle)."""
        from .. import overlap
        from ..modeling import line_ray_param
        from .photo_grips import is_only_photo_grounds

        axis = d["lock"]
        u = np.array(AXIS_UNITS[axis])
        t = snap(line_ray_param(d["pos"], u, o, ray))
        dx, dy, dz = (float(v) for v in u * t)
        blocker = None
        if (not is_only_photo_grounds(self.project, d["ids"], d.get("mids", []))
                and not (d.get("base") or {}).get("roofs") and hasattr(self, "_overlap_drag_cache")):
            moving, static = self._overlap_drag_cache(d, d["ids"], d.get("mids", []))
            dx, dy, dz, _cl, blocker = overlap.clamp_move_delta(moving, dx, dy, dz, static)
            t = float(dx * u[0] + dy * u[1] + dz * u[2])
        self.project.move_items(d["ids"], d.get("mids", []), dx, dy, dz, checkpoint=False, base=d["base"])
        d["last"] = (dx, dy, dz)
        self._show_lock_line(d["pos"], axis)
        if blocker is not None:
            return f"{overlap.stopped_msg(blocker)} ({abs(t):.2f} m along the {AXIS_WORDS[axis]} axis)"
        return (f"Moved {abs(t):.2f} m along the {AXIS_WORDS[axis]} axis · type a distance to make it exact"
                + (", or 5x or /5 for more copies" if d.get("copy") else ""))

    def _show_lock_line(self, pos, axis):
        """The locked axis drawn through where the drag started, in its colour."""
        import pyvista as pv

        key = (axis, tuple(np.round(np.asarray(pos, float), 4)))
        if key == self._lock_line_key:
            return
        self._lock_line_key = key
        b = np.asarray(self._content_bounds(), float)
        reach = max(float(np.max(b[1::2] - b[::2])), 10.0) * 2.0
        u = np.array(AXIS_UNITS[axis])
        p = np.asarray(pos, float)
        self.plotter.add_mesh(pv.Line(p - u * reach, p + u * reach), color=LOCK_COLOURS[axis], line_width=2,
                              name="axis_lock_line", pickable=False, reset_camera=False, lighting=False,
                              render=False)

    def _clear_lock_line(self):
        if self._lock_line_key is not None:
            self.plotter.remove_actor("axis_lock_line", render=False)
            self._lock_line_key = None

    # ------------------------------------------------------------------ Hide and Unhide
    def _after_hiding(self, msg):
        self._snap_cache = None
        self.render_model()
        self.render_stickers()
        self._tree_timer.start()
        self._sync_selected_building_box()
        self._sync_model_box()
        self.statusBar().showMessage(msg)
        self.plotter.render()

    def _hide(self, bids, mids, msg):
        hb, hm = self._hidden_now()
        bids, mids = set(bids) - hb, set(mids) - hm
        if not bids and not mids:
            self.statusBar().showMessage("Nothing to hide")
            return 0
        self.hidden_ids |= bids
        self.hidden_models |= mids
        self._hide_history.append((bids, mids))
        self._set_selection(set(self._selected_building_ids()) - bids, set(self.selected_models) - mids)
        self._after_hiding(msg.format(n=len(bids) + len(mids)))
        return len(bids) + len(mids)

    def hide_selection(self) -> int:
        """Hide what is selected (SketchUp's Edit > Hide)."""
        return self._hide(*self._selection(), "{n} hidden · Edit > Unhide > Last (or All) brings them back")

    def hide_others(self) -> int:
        """Hide everything that is not selected."""
        bids, mids = self._selection()
        if not bids and not mids:
            self.statusBar().showMessage("Select what to keep first: Hide Others hides everything else")
            return 0
        prj = self.project
        return self._hide({b.id for b in prj.buildings} - set(bids), {m.id for m in prj.models} - set(mids),
                          "{n} others hidden · Edit > Unhide > All shows them again")

    def unhide_last(self) -> int:
        while self._hide_history:
            bids, mids = self._hide_history.pop()
            bids, mids = bids & self.hidden_ids, mids & self.hidden_models
            if bids or mids:
                self.hidden_ids -= bids
                self.hidden_models -= mids
                self._after_hiding(f"{len(bids) + len(mids)} shown again")
                return len(bids) + len(mids)
        self.statusBar().showMessage("Nothing hidden to show")
        return 0

    def unhide_all(self) -> int:
        n = len(self.hidden_ids) + len(self.hidden_models)
        self.hidden_ids.clear()
        self.hidden_models.clear()
        self._hide_history.clear()
        hidden_edges = 0
        for b in list(self.project.buildings):
            if b.solid is not None and b.solid.marks:
                keys = [k for k, v in b.solid.marks.items() if v == "hidden"]
                for p, q in keys:
                    self.project.mark_edge(b.id, p, q, None, checkpoint=(hidden_edges == 0))
                    hidden_edges += 1
        n += hidden_edges
        self._after_hiding(f"{n} shown again" if n else "Nothing was hidden")
        return n

    def _hide_at(self, x, y) -> bool:
        """Eraser with Shift: hide what is under the mouse (a group as a whole) instead of erasing it."""
        hit = self._model_hit(x, y)
        if hit is None or (hit.get("bid") is None and hit.get("mid") is None):
            return False
        kind, iid = ("model", hit["mid"]) if hit.get("mid") is not None else ("building", hit["bid"])
        prj = self.project
        gid = prj.pick_target(kind, iid, getattr(self, "edit_context", None)) if prj.groups else None
        if gid is not None:
            bids, mids = prj.group_items(gid)
        else:
            bids, mids = ({iid}, set()) if kind == "building" else (set(), {iid})
        return bool(self._hide(bids, mids, "{n} hidden (Shift+Eraser) · Edit > Unhide brings it back"))

    # ------------------------------------------------------------------ Flip Along
    def flip_selection(self, axis, copy=None) -> bool:
        """Flip Along the red ("x"), green ("y") or blue ("z", upside down) direction: the selection is mirrored in
        place about its middle. With *copy* (Ctrl held when it is chosen, as SketchUp's Flip with Ctrl) red and green
        leave the original where it is and flip a copy."""
        if copy is None:
            copy = bool(QtWidgets.QApplication.keyboardModifiers() & Qt.ControlModifier)
        bids, mids = self._selection()
        if not bids and not mids:
            self.statusBar().showMessage("Select something to flip")
            return False
        if axis == "z":  # models and shaped buildings turn upside down; a plain block looks the same (quick_ops.py)
            from ..quick_ops import flip_z

            n = flip_z(self.project, bids, mids)
            if not n:
                self.statusBar().showMessage("A plain block looks the same upside down: nothing to flip")
                return False
            self._after_model_change(select=list(bids))
            self._set_selection(set(bids), set(mids))
            self.statusBar().showMessage(f"Flipped along the {AXIS_WORDS[axis]} direction (Ctrl+Z to undo)")
            return True
        lo, hi = self._selection_bounds(bids, mids)
        cx, cy = (lo[0] + hi[0]) / 2.0, (lo[1] + hi[1]) / 2.0
        p1, p2 = ((cx, cy - 1.0), (cx, cy + 1.0)) if axis == "x" else ((cx - 1.0, cy), (cx + 1.0, cy))
        try:
            nb, nm = self.project.mirror_items(bids, mids, p1, p2, keep_original=bool(copy))
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return False
        self._after_model_change(select=list(nb))
        self._set_selection(set(nb), set(nm))
        self.statusBar().showMessage(f"Flipped {'a copy ' if copy else ''}along the {AXIS_WORDS[axis]} direction "
                                     "(Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ Intersect Faces & Reverse / Orient Faces
    def intersect_faces_selection(self, scope: str = "model") -> bool:
        """Non-destructively intersect faces of selected buildings with the model or with the selection."""
        bids, mids = self._selection()
        if not bids:
            self.statusBar().showMessage("Select at least one building to intersect faces")
            return False
        try:
            res = self.project.intersect_faces(bids, scope=scope)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return False
        if not res["modified"]:
            self.statusBar().showMessage(f"No intersecting faces found ({scope})")
            return False
        self._after_model_change(select=list(bids))
        self._set_selection(set(bids), set(mids))
        msg = (f"Intersect Faces ({scope}): split {len(res['modified'])} building(s), "
               f"+{res['faces_added']} face(s) · Ctrl+Z to undo")
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)
        return True

    def reverse_faces_selection(self, hit=None, all_faces: bool = False) -> bool:
        """Reverse the picked face (when right-clicking a single building face) or all faces of selected buildings."""
        bids, mids = self._selection()
        if not bids:
            self.statusBar().showMessage("Select a building to reverse faces")
            return False
        try:
            hit_pt = None if hit is None else (hit.get("pos") if hit.get("pos") is not None else hit.get("point"))
            if (not all_faces and hit is not None and len(bids) == 1
                    and hit.get("bid") == bids[0] and hit_pt is not None):
                self.project.reverse_face(
                    bids[0],
                    point=hit_pt,
                    normal=hit.get("normal"),
                    roof_part=bool(hit.get("roof")),
                )
                msg = "Reversed face normal · Ctrl+Z to undo"
            else:
                self.project.reverse_faces(bids)
                msg = f"Reversed faces on {len(bids)} building(s) · Ctrl+Z to undo"
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return False
        self._after_model_change(select=list(bids))
        self._set_selection(set(bids), set(mids))
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)
        return True

    def orient_faces_selection(self) -> bool:
        """Consistently orient all faces of selected buildings outward."""
        bids, mids = self._selection()
        if not bids:
            self.statusBar().showMessage("Select at least one building to orient faces")
            return False
        try:
            self.project.orient_faces(bids)
        except ValueError as e:
            self.statusBar().showMessage(str(e))
            return False
        self._after_model_change(select=list(bids))
        self._set_selection(set(bids), set(mids))
        msg = f"Oriented faces outward on {len(bids)} building(s) · Ctrl+Z to undo"
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)
        return True

    def _selection_bounds(self, bids, mids):
        lo, hi = np.full(3, np.inf), np.full(3, -np.inf)
        for i in bids:
            b = self.project.building(i)
            if b is None:
                continue
            x0, y0, x1, y1 = b.polygon.bounds
            top = float(getattr(b, "top_z", None) or b.roof_z)
            lo, hi = np.minimum(lo, (x0, y0, b.base_z)), np.maximum(hi, (x1, y1, top))
        for i in mids:
            m = self.project.model(i)
            if m is None:
                continue
            a, c = m.bounds()
            lo, hi = np.minimum(lo, a), np.maximum(hi, c)
        return lo, hi

    # ------------------------------------------------------------------ camera
    def _main_camera(self):
        return self.main_view.renderer.GetActiveCamera()

    def standard_view(self, name, animate: bool = False):
        """Camera > Standard Views: look at the whole model from the top, a side or above a corner. The main view
        keeps its projection (parallel or perspective)."""
        view = self.main_view
        if view.kind != "3D":
            view.kind = "3D"
            self._build_view_bar()
            self.render_plan()
        d, up = STANDARD_VIEWS[name]
        d = np.asarray(d, float) / np.linalg.norm(d)
        b = np.asarray(self._content_bounds(), float)
        c = (b[::2] + b[1::2]) / 2.0
        size = max(float(np.max(b[1::2] - b[::2])), 1.0)

        def _apply():
            cam = self._main_camera()
            cam.SetFocalPoint(*c)
            cam.SetPosition(*(c + d * size * 3.0))
            cam.SetViewUp(*up)
            cam.SetParallelProjection(self.parallel_3d)
            view.renderer.ResetCamera(*b)
            view.renderer.ResetCameraClippingRange()
            view.fitted = True

        if animate and hasattr(self, "_animate_main_camera"):
            self._animate_main_camera(_apply, animate=True)
        else:
            _apply()
            self.plotter.render()
        self.statusBar().showMessage(f"{name} view")

    def set_parallel_projection(self, on: bool):
        """Camera > Parallel Projection (no perspective: lines stay parallel, sizes read true) or Perspective. The
        view keeps showing the same part of the model."""
        on = bool(on)
        if getattr(self, "_two_point_active", False):
            self.set_two_point_perspective(False)
        self.parallel_3d = on
        (self.parallel_act if on else self.perspective_act).setChecked(True)
        view = self.main_view
        cam = self._main_camera()
        if view.kind == "3D" and bool(cam.GetParallelProjection()) != on:
            f, p = np.array(cam.GetFocalPoint()), np.array(cam.GetPosition())
            dist = max(float(np.linalg.norm(p - f)), 1e-6)
            half = math.tan(math.radians(cam.GetViewAngle()) / 2.0)
            if on:
                cam.SetParallelScale(max(dist * half, 1e-3))
            else:
                cam.SetPosition(*(f + (p - f) / dist * (cam.GetParallelScale() / max(half, 1e-6))))
            cam.SetParallelProjection(on)
            view.renderer.ResetCameraClippingRange()
            self.plotter.render()
        self.statusBar().showMessage("Parallel Projection: no perspective" if on else "Perspective")

    def set_field_of_view(self, degrees: float) -> float:
        deg = float(min(max(float(degrees), 1.0), 120.0))
        cam = self._main_camera()
        cam.SetViewAngle(deg)
        self.main_view.renderer.ResetCameraClippingRange()
        self.plotter.render()
        self.statusBar().showMessage(f"Field of view {deg:g}°" + (" (it shows in Perspective)"
                                                                   if cam.GetParallelProjection() else ""))
        return deg

    def ask_field_of_view(self):
        cur = self._main_camera().GetViewAngle()
        deg, ok = QtWidgets.QInputDialog.getDouble(self, "Field of View", "Degrees (SketchUp starts at 35°):",
                                                   cur, 1.0, 120.0, 1)
        if ok:
            self.set_field_of_view(deg)

    def zoom_selection(self, animate: bool = False) -> bool:
        """Fill the main view with what is selected, looking the same way."""
        bids, mids = self._selection()
        if not bids and not mids:
            self.statusBar().showMessage("Select something to zoom to")
            return False
        lo, hi = self._selection_bounds(bids, mids)
        if not np.all(np.isfinite(lo)):
            return False
        pad = 0.08 * max(float(np.max(hi - lo)), 1.0)
        ren = self.main_view.renderer

        def _apply():
            ren.ResetCamera(lo[0] - pad, hi[0] + pad, lo[1] - pad, hi[1] + pad, lo[2] - pad, hi[2] + pad)
            ren.ResetCameraClippingRange()

        if animate and hasattr(self, "_animate_main_camera"):
            self._animate_main_camera(_apply, animate=True)
        else:
            _apply()
            self.plotter.render()
        return True

    # ---- Previous / Next: the camera's history (a move counts once the camera has rested for a moment)
    def _camera_history_state(self):
        cam = self._main_camera()

        def r(v):
            return tuple(round(float(a), 6) for a in v)
        return (r(cam.GetPosition()), r(cam.GetFocalPoint()), r(cam.GetViewUp()), bool(cam.GetParallelProjection()),
                round(float(cam.GetParallelScale()), 6), round(float(cam.GetViewAngle()), 6), self.main_view.kind)

    def _camera_watch(self, *_):
        state = self._camera_history_state()
        if state != self._cam_seen:
            self._cam_seen = state
            self._cam_timer.start()

    def _camera_settled(self):
        state = self._cam_seen
        self._back_edges_settled()  # dashes as long as before on the screen (ui/back_edges.py)
        self._tag_dashes_settled()  # and those of the tags (ui/tag_dashes.py)
        if getattr(self, "_two_point_active", False):  # orbited, or another view: the uprights lean again
            cam = self._main_camera()
            if abs(cam.GetDirectionOfProjection()[2]) > 1e-3 or cam.GetParallelProjection():
                self.set_two_point_perspective(False)
        if state is None or (self._cam_history and self._cam_history[self._cam_at] == state):
            return
        del self._cam_history[self._cam_at + 1:]
        self._cam_history.append(state)
        del self._cam_history[:-HISTORY_LIMIT]
        self._cam_at = len(self._cam_history) - 1

    def _go_to_view(self, step) -> bool:
        if self._cam_timer.isActive():  # the view now counts, so Next comes back to it
            self._cam_timer.stop()
            self._camera_settled()
        i = self._cam_at + step
        if not 0 <= i < len(self._cam_history):
            self.statusBar().showMessage("No earlier view" if step < 0 else "No later view")
            return False
        self._cam_at = i
        pos, focal, up, parallel, scale, angle, kind = self._cam_history[i]
        if kind != self.main_view.kind:
            self.main_view.kind = kind
            self._build_view_bar()
            self.render_plan()
        cam = self._main_camera()
        cam.SetPosition(*pos)
        cam.SetFocalPoint(*focal)
        cam.SetViewUp(*up)
        cam.SetParallelProjection(parallel)
        cam.SetParallelScale(scale)
        cam.SetViewAngle(angle)
        self.main_view.renderer.ResetCameraClippingRange()
        self._cam_seen = self._camera_history_state()
        self.plotter.render()
        return True

    def previous_view(self) -> bool:
        return self._go_to_view(-1)

    def next_view(self) -> bool:
        return self._go_to_view(1)

    # ------------------------------------------------------------------ right-click menu
    def _su_right_press(self, obj, _event):
        self._right_press = obj.GetEventPosition()

    def _su_right_release(self, obj, _event):
        press, self._right_press = self._right_press, None
        if press is None or getattr(self, "is_presenting", False) or self._drag is not None:
            return
        x, y = obj.GetEventPosition()
        if abs(x - press[0]) + abs(y - press[1]) <= CLICK_PX:  # a click, not a pan
            QtCore.QTimer.singleShot(0, lambda: self.show_view_menu(x, y))

    def show_view_menu(self, x, y):
        menu = self.view_menu_at(x, y)
        menu.popup(self.plotter.interactor.mapToGlobal(self._display_to_qt(x, y)))
        return menu

    def view_menu_at(self, x, y) -> QtWidgets.QMenu:
        """SketchUp's right-click menu for display point (x, y): what is under the mouse gets selected first."""
        hit = self._model_hit(x, y)
        bids, mids = self._selection()
        roof = None  # a building's roof piece under the mouse (roofs.py): selected on its own
        if (hit is not None and hit.get("roof") and hit.get("mid") is None and hasattr(self, "select_roof")
                and self._loose(hit["bid"])):  # not shut inside a closed group
            if self.selected_roof != hit["bid"]:
                self._clear_model_selection()
                self.select_roof(hit["bid"])
            roof = self.selected_roof_building()
            bids, mids = self._selection()
            self.plotter.render()
        elif hit is not None and (hit.get("bid") is not None or hit.get("mid") is not None):
            if getattr(self, "selected_roof", None) is not None:
                self.clear_roof_selection()
            bid, mid = hit.get("bid"), hit.get("mid")
            if mid is not None and mid not in mids:
                self._set_selection(set(), set())
                self._select_model(mid)
            elif mid is None and bid not in bids:
                self._clear_model_selection()
                self._select_building(bid)
            bids, mids = self._selection()
            self.plotter.render()
        menu = QtWidgets.QMenu(self)
        # Right-click directly on a visible section plane: SketchUp section plane context menu
        sec_sid = self._section_plane_at(x, y) if hasattr(self, "_section_plane_at") else None
        if sec_sid is not None:
            sp = self.project.section_plane_by_id(sec_sid)
            if sp is not None:
                self._selected_section_id = int(sec_sid)
                act_active = menu.addAction(f"Active Cut ({sp['name']})")
                act_active.setCheckable(True)
                act_active.setChecked(bool(sp.get("active", True)))
                act_active.triggered.connect(lambda on, s=sec_sid: self.set_section_plane_active(s, on))
                act_vis = menu.addAction("Show Section Plane")
                act_vis.setCheckable(True)
                act_vis.setChecked(bool(sp.get("visible", True)))
                act_vis.triggered.connect(lambda on, s=sec_sid: self.set_section_plane_visible(s, on))
                menu.addAction("Reverse Cut", lambda s=sec_sid: self.reverse_section_plane(s))
                menu.addAction("Align View to Section", lambda s=sec_sid: self.align_view_to_section(s))
                act_fill = menu.addAction("Section Fill")
                act_fill.setCheckable(True)
                act_fill.setChecked(bool(getattr(self.project, "section_fill_enabled", True)))
                act_fill.triggered.connect(self.set_section_fill_enabled)
                menu.addAction("Section Fill Color…", self.pick_section_fill_color)
                menu.addAction("Rename Section Plane…", lambda s=sec_sid: self.rename_section_plane(s))
                menu.addAction("Delete Section Plane", lambda s=sec_sid: self.delete_section_plane(s))
                menu.addSeparator()
        if roof is not None:  # the roof alone: take it off (its walls stay), or change it (ui/roofsel.py, rooftools.py)
            menu.addAction("Delete roof", self.delete_selected_roof)
            menu.addAction("Roof tool…", lambda bid=roof.id: self.edit_roof_with_tool(bid))
            if hasattr(self, "_roof_lock_menu_item"):  # free or locked to its walls (ui/roofobject.py)
                self._roof_lock_menu_item(menu, roof)
            menu.addSeparator()
        if bids or mids:
            if hasattr(self, "copy_selection"):
                from .clipboard_tools import add_clipboard_menu_actions
                add_clipboard_menu_actions(menu, self)
                if mids and hasattr(self, "copy_model_texture"):
                    from .model_texture_tools import add_model_texture_context_actions
                    menu.addSeparator()
                    add_model_texture_context_actions(menu, self, hit=hit)
                menu.addSeparator()
            menu.addAction("Erase", lambda: self.delete_items(*self._selection()))
            menu.addAction(self.hide_act)
            menu.addAction(self.hide_others_act)
            if mids and not bids and hasattr(self, "_model_lock_action"):  # Lock / Unlock (ui/cadtools.py)
                self._model_lock_action(menu, mids)
            if mids and not bids and hasattr(self, "_map_round_photo_action"):  # your photo or the map (maplayer)
                self._map_round_photo_action(menu, mids)
            menu.addSeparator()
            for name in ("make_group_act", "make_component_act", "explode_act", "whole_act", "merge_act"):
                act = getattr(self, name, None)
                if act is not None and act.isEnabled():
                    menu.addAction(act)
            flip = menu.addMenu("Flip Along")
            flip.addAction("Red Direction", lambda: self.flip_selection("x"))
            flip.addAction("Green Direction", lambda: self.flip_selection("y"))
            flip.addAction("Blue Direction", lambda: self.flip_selection("z"))
            if bids:
                intersect = menu.addMenu("Intersect Faces")
                intersect.addAction("With Model", lambda: self.intersect_faces_selection("model"))
                intersect.addAction("With Selection", lambda: self.intersect_faces_selection("selection"))
                menu.addAction("Reverse Faces", lambda h=hit: self.reverse_faces_selection(h))
                menu.addAction("Orient Faces", self.orient_faces_selection)
            menu.addAction(self.zoom_selection_act)
            if hasattr(self, "_ext_context_items"):  # Select same material / tag, Show only (ui/extension_tools.py)
                self._ext_context_items(menu)
            if hit is not None and hit.get("bid") is not None and hasattr(self, "_cut_context_items"):
                self._cut_context_items(menu, hit)
            from . import angle_edit
            angle_edit.add_context_action(menu, self, hit=hit)
            b_ctx = hit.get("bid") if (hit is not None and hit.get("bid") is not None) else (
                bids[0] if len(bids) == 1 else None
            )
            if b_ctx is not None and hasattr(self, "open_showcase_editor"):
                from . import showcase_overlay
                showcase_overlay.add_context_action(menu, self, b_ctx)
            if hasattr(self, "share_selection"):  # ui/communitytools.py
                menu.addAction("Share to the community…", self.share_selection)
            menu.addSeparator()
        elif hasattr(self, "has_clipboard") and self.has_clipboard():
            menu.addAction(self.paste_act)
            menu.addSeparator()
        if self.hidden_ids or self.hidden_models:
            unhide = menu.addMenu("Unhide")
            unhide.addAction(self.unhide_last_act)
            unhide.addAction(self.unhide_all_act)
        sel_lbl = self.selected_label_now() if hasattr(self, "selected_label_now") else None
        if sel_lbl is None and hasattr(self, "label_at"):
            lhit = self.label_at(x, y)
            if lhit is not None and lhit[0] == "text":
                self.select_label(*lhit)
                sel_lbl = self.selected_label_now()
        if sel_lbl is not None and sel_lbl[0] == "text" and hasattr(self, "edit_annotation"):
            menu.addAction("Edit Text…", lambda idx=sel_lbl[1]: self.edit_annotation(idx))
        if (sel_lbl is not None
                or (hasattr(self, "selected_measurements_now") and bool(self.selected_measurements_now()))
                or (hasattr(self, "selected_guides_now") and any(self.selected_guides_now()))):
            menu.addAction("Erase", self.delete_selected_label)
        if self.guides or self.guide_points:
            menu.addAction(self.delete_guides_act)
        menu.addAction(self.select_all_act)
        if bids or mids:
            menu.addAction(self.select_none_act)
        menu.addAction(self.zoom_extents_act)
        if hasattr(self, "align_view") and hasattr(self, "reset_axes"):
            axes_menu = menu.addMenu("Axes")
            axes_menu.addAction("Place 3D Axes", lambda: self.set_mode("axes3d"))
            axes_menu.addAction("Align View", self.align_view)
            reset_act = axes_menu.addAction("Reset Axes", self.reset_axes)
            reset_act.setEnabled(bool(self.axes_turned()))
        menu.addMenu(self._standard_views_menu(menu))
        menu.addAction(self.parallel_act)
        menu.addAction(self.perspective_act)
        return menu

    # ------------------------------------------------------------------ double clicks repeat (Push/Pull, Offset)
    def _click_stamp(self, x, y):
        return QtCore.QTime.currentTime().msecsSinceStartOfDay(), float(x), float(y)

    def _clicked_again(self, stamp, x, y) -> bool:
        """Is a click at (x, y) now the second click of a double click whose first was *stamp*?"""
        if stamp is None:
            return False
        t, px, py = stamp
        now = QtCore.QTime.currentTime().msecsSinceStartOfDay()
        return 0 <= now - t <= QtWidgets.QApplication.doubleClickInterval() and abs(px - x) + abs(py - y) <= 6

    def _note_pushpull(self, d):
        """Remember how far the last Push/Pull went: a double click on a face repeats it, as in SketchUp."""
        kind = d.get("kind")
        if kind == "roof":
            b = self.project.building(d["ids"][0])
            t = None if b is None else float(b.height) - float(d["h0"])
        elif kind in ("wall", "face"):
            t = d.get("t")
        else:
            return
        if t:
            self._pushpull_last = float(t)

    def _pushpull_end(self, d):
        """The end of a Push/Pull press. One that moved is remembered; one that did not is a click, and the second
        click of a double click pushes or pulls that face the last distance again. A message when it repeated."""
        prj = self.project
        bid = d["ids"][0]
        b = prj.building(bid)
        moved = (b is not None and abs(float(b.height) - float(d["h0"])) > 1e-9) if d["kind"] == "roof" \
            else bool(d.get("t"))
        x, y = self.plotter.iren.interactor.GetEventPosition()
        if moved:
            self._pp_click = None
            self._note_pushpull(d)
            return None
        first, self._pp_click = getattr(self, "_pp_click", None), self._click_stamp(x, y)
        t = getattr(self, "_pushpull_last", None)
        if not t or not self._clicked_again(first, x, y):
            return None
        self._pp_click = None
        try:
            from .. import overlap

            if d["kind"] == "roof":
                want_h = max(0.5, float(d["h0"]) + t)
                b0 = prj.building(bid)
                if b0 is not None and hasattr(self, "_overlap_clamp_height"):
                    want_h, blocker = self._overlap_clamp_height(b0, want_h)
                    if blocker is not None:
                        t = want_h - float(d["h0"])
                prj.set_building_height(bid, want_h, checkpoint=False)
            elif d["kind"] == "wall":
                b0 = (d.get("base") or {}).get("buildings", {}).get(bid)
                if b0 is not None and hasattr(self, "_overlap_colliders"):
                    static = self._overlap_face_free(d, bid)
                    if static:
                        from ..modeling import push_pull_polygon

                        if b0.solid is None:
                            z0, z1 = float(b0.base_z), max(float(b0.roof_z), float(b0.top_z or b0.roof_z))

                            def _wc(v):
                                c = overlap.collider_from_polygon(
                                    push_pull_polygon(b0.polygon, d["ring"], d["edge"], v), z0, z1, item_id=bid
                                )
                                return [c] if c is not None else []

                            t, _cl, _blk = overlap.clamp_param(_wc, t, static, zero=0.0)
                        t = self._things_clamp(d, t, static)[0]
                prj.push_pull_wall(bid, d["ring"], d["edge"], t, checkpoint=False, base=d["base"])
            else:
                t, stop = self._things_stop(d, t)
                if stop and abs(t) < 1e-6:
                    return stop
                if hasattr(self, "_overlap_clamp_face_t"):
                    t, _blk = self._overlap_clamp_face_t(d, t)
                    if abs(t) < 1e-6:
                        return overlap.stopped_msg(_blk) if _blk else overlap.BLOCKED_MSG
                prj.push_pull_face(bid, d["pos"], d["normal"], t, checkpoint=False, base=d["base"], soft=d.get("soft"),
                                   roof_alone=bool(d.get("roof_alone") or d.get("roofpush")))
        except ValueError as e:
            return str(e)
        d["t"] = t
        return f"Push/Pull repeated: {abs(t):.2f} m {'out' if t > 0 else 'in'} (double click) · Ctrl+Z to undo"

    # ------------------------------------------------------------------ Paint Bucket: Shift / Ctrl / Ctrl+Shift
    def _surface_key(self, bid, kind):
        """What a building's walls / roof / floor are painted with, to find the same material elsewhere."""
        prj = self.project
        tex = prj.building_textures.get(bid, {}).get(kind) or prj.textures.get(kind)
        if tex is None:
            return ("plain", kind)
        return ("named", tex.name) if tex.name else ("picture", id(tex.image))

    def _face_mat_key(self, bid, face_key, kind):
        """What a single face of building *bid* is painted with (per-face override -> building -> global -> plain)."""
        prj = self.project
        tex = prj.face_texture_at(bid, face_key=face_key)
        if tex is None:
            return ("plain", kind)
        return ("named", tex.name) if tex.name else ("picture", id(tex.image))

    def _connected_buildings(self, bid):
        """The building and every building touching it, and those touching them (SketchUp's connected faces)."""
        prj = self.project
        polys = {b.id: b.polygon for b in prj.buildings}
        seen, todo = {bid}, [bid]
        while todo:
            p = polys[todo.pop()].buffer(0.02)
            for other, q in polys.items():
                if other not in seen and p.intersects(q):
                    seen.add(other)
                    todo.append(other)
        return seen

    def _paint_with_keys(self, hit, clicked_sticker=None) -> bool:
        """Paint Bucket with SketchUp's keys: Shift paints every face in the model that has the clicked face's
        material, Ctrl those of the buildings connected to it (touching), Ctrl+Shift those of this building."""
        iren = self.plotter.iren.interactor
        ctrl, shift = bool(iren.GetControlKey()), bool(iren.GetShiftKey())
        if not (ctrl or shift) or hit is None or hit.get("bid") is None or hit.get("mid") is not None:
            return False
        mat = self._current_material()
        if mat is None:
            return False
        from ..project import SurfaceTexture

        prj = self.project
        bid = int(hit["bid"])
        roof_part = bool(hit.get("roof", False))
        fk0 = hit.get("face_key") or prj.face_key_at(bid, hit["pos"], hit["normal"], roof_part=roof_part)
        if fk0:
            kind0 = prj._face_key_kind(bid, fk0)
            key = self._face_mat_key(bid, fk0, kind0)
        else:
            kind0 = prj.surface_kind_at(bid, hit["pos"], hit["normal"])  # a spire is roof
            key = self._surface_key(bid, kind0)
        if shift and not ctrl:
            scope, where = [b.id for b in prj.buildings], "in the whole model"
        elif ctrl and not shift:
            scope, where = sorted(self._connected_buildings(bid)), "on the connected buildings"
        else:
            scope, where = [bid], f"on building #{bid}"
        if getattr(self, "edit_path", None):
            in_ctx, _ = prj.group_items(self.edit_context)
            scope = [i for i in scope if i in in_ctx]

        # Collect matching faces per building; collapse to whole-surface override when all faces of a kind match.
        plan = []  # ("surface", bid, kind, all_fks) | ("faces", bid, kind, matched_fks)
        face_count = 0
        for i in scope:
            fkeys = prj.building_face_keys(i)
            by_kind = {"walls": [], "roof": [], "floor": []}
            for fk, kk in fkeys:
                by_kind.setdefault(kk, []).append(fk)
            for k in ("walls", "roof", "floor"):
                all_k = by_kind.get(k, [])
                if all_k:
                    matched_list = [fk for fk in all_k if self._face_mat_key(i, fk, k) == key]
                    if matched_list and hasattr(prj, "merged_face_keys"):
                        all_k_set = set(all_k)
                        expanded = list(matched_list)
                        seen = set(expanded)
                        for fk in matched_list:
                            for mk in prj.merged_face_keys(i, fk):
                                if mk in all_k_set and mk not in seen:
                                    seen.add(mk)
                                    expanded.append(mk)
                        matched_list = expanded
                    if len(matched_list) == len(all_k):
                        plan.append(("surface", i, k, all_k))
                        face_count += len(all_k)
                    elif matched_list:
                        plan.append(("faces", i, k, matched_list))
                        face_count += len(matched_list)
                elif self._surface_key(i, k) == key:
                    plan.append(("surface", i, k, []))
                    face_count += 1

        name, img = mat
        tex = SurfaceTexture(img, float(self.t_w.value()), float(self.t_h.value()), name)
        before_st = len(prj.stickers)
        extra_st = (clicked_sticker,) if clicked_sticker is not None else ()
        prj.checkpoint()
        touched_b = set()
        for mode, i, k, fks in plan:
            ii = int(i)
            touched_b.add(ii)
            if mode == "surface":
                prj.clear_geotiff_follow(ii, {k})  # the map it showed does not come back over the paint
                prj.building_textures.setdefault(ii, {})[k] = tex
                fov = prj.building_face_textures.get(ii)
                if fov:
                    for fk in fks:
                        fov.pop(fk, None)
                    for fk in [fk for fk in list(fov) if prj._face_key_kind(ii, fk) == k]:
                        fov.pop(fk, None)
                    if not fov:
                        prj.building_face_textures.pop(ii, None)
                prj._clear_stickers_on_surfaces(ii, {k}, extra=extra_st)
            else:
                fov = prj.building_face_textures.setdefault(ii, {})
                for fk in fks:
                    fov[fk] = tex
                prj._clear_stickers_on_faces(ii, fks, extra=extra_st)
        if getattr(self, "edit_path", None) and hasattr(self, "_components_after_change"):
            self._components_after_change()
        self.render_model()
        removed = before_st - len(prj.stickers)
        if removed > 0:
            self.render_stickers()
            self._refresh_placed_list()
            self._stickers_changed()
            if hasattr(self, "render_handles"):
                self.render_handles(render=False)
        n = len(touched_b)
        note = f" · replaced {removed} sticker(s)" if removed > 0 else ""
        self.statusBar().showMessage(f"{name} on {face_count} face(s) of {n} building(s) that had the same "
                                     f"material {where}{note} (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ Tape Measure: guides and axis locks
    def _ctrl_tapped(self):
        if self.click_mode == "tape":
            return self.toggle_guide_mode()
        return self.toggle_copy_mode()

    def toggle_guide_mode(self) -> bool:
        self._guide_mode = not self._guide_mode
        self._hint("Wall & Ground Ruler Guides ON: click any wall/ground edge or guide and drag along the wall (or type distance); "
                   "click a corner for a guide point · tap Ctrl to just measure" if self._guide_mode
                   else "Measure: click two points · tap Ctrl for Wall & Ground Ruler Guides (click any wall edge and drag along the wall)")
        return self._guide_mode

    def _tape_locked_point(self, q, x, y):
        """The Measure tool's second point held on the axis an arrow key locked (from the first point)."""
        a = self._tape_start
        if a is None:
            return q
        lock = self._axis_lock_now(a)
        if lock is None:
            return q
        from ..modeling import line_ray_param

        a = np.asarray(a, float)
        u = np.array(AXIS_UNITS[lock])
        o, ray = self._display_ray(x, y)
        return a + u * line_ray_param(a, u, o, ray)

    def _tape_locked(self, q, x, y):
        """The Measure tool's second point held on the axis an arrow key locked, also recording the last meaningful
        preview direction so moving the mouse toward the command bar to type a length cannot flip its direction."""
        res = self._tape_locked_point(q, x, y)
        if (
            not getattr(self, "_suppress_preview_record", False)
            and self._tape_start is not None
            and getattr(self, "_guide", None) is None
            and res is not None
        ):
            a = np.asarray(self._tape_start, float)[:3]
            d = np.asarray(res, float)[:3] - a
            dist = float(np.linalg.norm(d))
            if dist > 1e-3:
                self._tape_last_dir = (self._tape_start, tuple(round(float(c), 6) for c in a), d / dist)
        return res

    def _tape_toward(self, base, text):
        """A bare length typed for the Measure tool's second point: along the tape as the mouse (or an arrow
        lock) holds it, up and down included; None when flat and unlocked (then the plan's own typing, Ortho and all)."""
        from .. import cad
        from ..cad import CadInputError

        try:
            length = cad.parse_length(text)
        except CadInputError:
            return None
        base3 = np.asarray(base, float)[:3]
        base_key = tuple(round(float(c), 6) for c in base3)
        lock = self._axis_lock_now(base3)
        saved = getattr(self, "_tape_last_dir", None)
        d = None
        if saved is not None and saved[0] is self._tape_start and saved[1] == base_key:
            cand = np.asarray(saved[2], float)
            if float(np.linalg.norm(cand)) > 1e-9:
                if lock is not None:
                    u = np.array(AXIS_UNITS[lock], float)
                    proj = float(cand @ u)
                    if abs(proj) > 1e-6:
                        d = u * (-1.0 if proj < 0 else 1.0)
                else:
                    d = cand
        if d is None:
            x, y = self.plotter.iren.interactor.GetEventPosition()
            q = self._tape_locked_point(self._tape_point(x, y), x, y)
            d = None if q is None else np.asarray(q, float)[:3] - base3
        if lock is not None:
            u = np.array(AXIS_UNITS[lock], float)
            proj = 0.0 if d is None else float(d @ u)
            sign = -1.0 if proj < -1e-6 else 1.0
            self._tape_last_dir = None
            return base3 + u * (sign * length)
        if d is None or float(np.linalg.norm(d)) < 1e-9 or abs(d[2]) < 1e-6:
            return None
        self._tape_last_dir = None
        return base3 + d / float(np.linalg.norm(d)) * length

    def _edge_near(self, xy, tol, z=None):
        """(corner, None, z) for a building corner within *tol* of plan point *xy*, else (a, b, z) for the nearest
        footprint edge within *tol*, else None. When *z* is near the roof edge, starts at the roof's height."""
        from .. import cad

        hb, _hm = self._hidden_now()
        xy = np.asarray(xy, float)
        corner, edge = None, None
        for b in self.project.buildings:
            if b.id in hb:
                continue
            bz, rz = float(b.base_z), float(b.roof_z)
            ez = rz if (z is not None and abs(float(z) - rz) < abs(float(z) - bz)
                        and abs(float(z) - rz) <= max(tol, 0.3)) else bz
            for a, c in cad.polygon_segments(b.polygon):
                a, c = np.asarray(a, float), np.asarray(c, float)
                for v in (a, c):
                    dv = float(np.linalg.norm(xy - v))
                    if dv <= tol and (corner is None or dv < corner[0]):
                        corner = (dv, v, ez)
                ab = c - a
                L2 = float(ab @ ab)
                if L2 < 1e-12:
                    continue
                s = min(max(float((xy - a) @ ab) / L2, 0.0), 1.0)
                de = float(np.linalg.norm(xy - (a + ab * s)))
                if de <= tol and (edge is None or de < edge[0]):
                    edge = (de, a, c, ez)
        if corner is not None:
            return corner[1], None, corner[2]
        if edge is not None:
            return edge[1], edge[2], edge[3]
        return None

    def _wall_normal_for_line(self, anchor3, u3, solids=None):
        """Find a unit normal of a visible building face containing *anchor3* and parallel to *u3*, else None."""
        from ..project import _solid_of

        anchor3 = np.asarray(anchor3, float)[:3]
        u3 = np.asarray(u3, float)[:3]
        if solids is None:
            hb, _hm = self._hidden_now()
            solids = []
            for b in self.project.buildings:
                if b.id in hb:
                    continue
                solids.append(_solid_of(b))
                if getattr(b, "roof", None) is not None and getattr(b.roof, "solid", None) is not None:
                    solids.append(b.roof.solid)
        best = None
        for s in solids:
            for f in range(len(s.faces)):
                fn = np.asarray(s.normal(f), float)[:3]
                if abs(float(np.dot(fn, u3))) > 0.2:
                    continue
                o = np.asarray(s.vertices[s.faces[f][0][0]], float)[:3]
                if abs(float(np.dot(anchor3 - o, fn))) > 0.12:
                    continue
                # Prefer vertical wall faces over flat top/bottom faces
                score = abs(float(fn[2]))
                if best is None or score < best[0]:
                    best = (score, fn.copy())
        return None if best is None else best[1]

    def _edge_near_3d(self, p3, tol, hit_normal=None):
        """Find the nearest 3D building edge or existing guide line within *tol* of *p3*.

        Returns ``("line3d" | "line", a3, u3, anchor3, wall_normal)`` or ``None``.
        Points within ``0.45 * tol`` of a bounded edge's endpoints are skipped so true building corners still
        create Guide Points. Existing infinite guide lines are never endpoint-excluded.
        """
        from ..project import _solid_of

        p3 = np.asarray(p3, float)[:3]
        tol = float(tol)
        hit_n = None
        if hit_normal is not None:
            hn = np.asarray(hit_normal, float).ravel()[:3]
            hnn = float(np.linalg.norm(hn))
            if hnn > 1e-9:
                hit_n = hn / hnn

        hb, _hm = self._hidden_now()
        solids = []
        for b in self.project.buildings:
            if b.id in hb:
                continue
            solids.append(_solid_of(b))
            if getattr(b, "roof", None) is not None and getattr(b.roof, "solid", None) is not None:
                solids.append(b.roof.solid)

        end_margin = 0.45 * tol
        best = None  # (dist, kind, a3, u3, anchor3, wall_normal)

        for s in solids:
            ef = s._edge_faces()
            for (i, j), fs in ef.items():
                a3 = np.asarray(s.vertices[i], float)[:3]
                b3 = np.asarray(s.vertices[j], float)[:3]
                ab = b3 - a3
                L = float(np.linalg.norm(ab))
                if L < 1e-6:
                    continue
                u3 = ab / L
                t = float(np.clip(np.dot(p3 - a3, ab) / (L * L), 0.0, 1.0))
                anchor3 = a3 + t * ab
                dist = float(np.linalg.norm(p3 - anchor3))
                if dist > tol:
                    continue
                da = float(np.linalg.norm(p3 - a3))
                db = float(np.linalg.norm(p3 - b3))
                if da <= end_margin or db <= end_margin or (t * L) <= end_margin or ((1.0 - t) * L) <= end_margin:
                    continue
                wall_n = None
                if hit_n is not None and abs(float(np.dot(hit_n, u3))) < 0.25:
                    wall_n = hit_n.copy()
                else:
                    cands = []
                    for f in fs:
                        fn = np.asarray(s.normal(f), float)[:3]
                        if abs(float(np.dot(fn, u3))) < 0.25:
                            align = abs(float(np.dot(fn, hit_n))) if hit_n is not None else 0.0
                            cands.append((abs(float(fn[2])), -align, fn))
                    if cands:
                        cands.sort(key=lambda r: (r[0], r[1]))
                        wall_n = cands[0][2].copy()
                kind = "line" if abs(float(u3[2])) <= 0.15 else "line3d"
                if best is None or dist < best[0]:
                    best = (dist, kind, a3.copy(), u3.copy(), anchor3.copy(), wall_n)

        for gl in getattr(self.project, "guides", ()):
            is_3d = gl.get("p3") is not None and gl.get("u3") is not None
            if is_3d:
                gp = np.asarray(gl["p3"], float)[:3]
                gu = np.asarray(gl["u3"], float)[:3]
            else:
                gp = np.array([float(gl["p"][0]), float(gl["p"][1]), float(gl.get("z", 0.0))], float)
                gu = np.array([float(gl["u"][0]), float(gl["u"][1]), 0.0], float)
            gun = float(np.linalg.norm(gu))
            if gun < 1e-9:
                continue
            gu = gu / gun
            s_param = float(np.dot(p3 - gp, gu))
            anchor3 = gp + s_param * gu
            dist = float(np.linalg.norm(p3 - anchor3))
            if dist > tol:
                continue
            wall_n = None
            if hit_n is not None and abs(float(np.dot(hit_n, gu))) < 0.25:
                wall_n = hit_n.copy()
            else:
                wall_n = self._wall_normal_for_line(anchor3, gu, solids=solids)
            kind = "line3d" if (is_3d or abs(float(gu[2])) > 0.15) else "line"
            if best is None or dist < best[0]:
                best = (dist, kind, gp.copy(), gu.copy(), anchor3.copy(), wall_n)

        if best is None:
            return None
        return best[1], best[2], best[3], best[4], best[5]

    def _guide_click(self, x, y) -> bool:
        """Measure with guides (SketchUp's Tape Measure): from any horizontal/vertical/sloped wall edge or existing
        guide line, pull a parallel ruler guide where the next click (or a typed distance) puts it; from a corner,
        a guide point. Tap Ctrl in Measure to turn guides on or off, or hold Ctrl on the first click."""
        g = self._guide
        if g is not None and self._tape_start is None:  # Esc or another tool dropped it
            self._guide = g = None
        if g is not None:
            return self._guide_finish(self._guide_target(g, x, y))
        if not (self._guide_mode or self.plotter.iren.interactor.GetControlKey()):
            return False
        p = self._tape_point(x, y)
        if p is None:
            return False
        p = np.asarray(p, float)
        hit_n = None
        if not (hasattr(self, "_in_plan") and self._in_plan(x, y)):
            mh = self._model_hit(x, y) if hasattr(self, "_model_hit") else None
            if mh is not None and mh.get("normal") is not None:
                hit_n = np.asarray(mh["normal"], float)[:3]
            elif hasattr(self, "_face_under"):
                fu = self._face_under(x, y)
                if fu is not None and fu.get("normal") is not None:
                    hit_n = np.asarray(fu["normal"], float)[:3]
        tol = self._pick_tolerance((x, y))
        tol_3d = tol
        if hit_n is not None and abs(float(hit_n[2])) < 0.5 and tol_3d > 1.0:
            if hasattr(self, "_pg_world_radius"):
                tol_3d = float(min(max(self._pg_world_radius(p, px=12.0), 0.15), 0.65))
            else:
                tol_3d = 0.5
        hit_3d = self._edge_near_3d(p, tol_3d, hit_normal=hit_n)
        if hit_3d is not None and hit_3d[0] == "line3d":
            _kind, a3, u3, anchor3, wall_n = hit_3d
            self._guide = {
                "kind": "line3d",
                "a3": a3,
                "u3": u3,
                "anchor3": anchor3,
                "face_n": wall_n,
            }
            self._hint("Drag along the wall and click where the guide goes, or type its distance · Esc cancels")
            self._tape_start = anchor3.copy()
            return True

        near = self._edge_near(p[:2], tol, z=p[2])
        # True 3D corner near the click wins over a horizontal edge so corner clicks still make Guide Points
        is_3d_corner = (
            near is not None
            and near[1] is None
            and abs(float(p[2]) - float(near[2])) <= tol_3d
        )
        if hit_3d is not None and not is_3d_corner:
            _kind, _a3, u3, anchor3, wall_n = hit_3d
            u2 = u3[:2].copy()
            u2n = float(np.linalg.norm(u2))
            u2 = (u2 / u2n) if u2n > 1e-9 else np.array([1.0, 0.0])
            self._guide = {
                "kind": "line",
                "a": anchor3[:2].copy(),
                "u": u2,
                "z": float(anchor3[2]),
                "face_n": wall_n,
            }
            self._hint("Move away from the edge (or up/down along the wall) and click, or type its distance · Esc cancels")
            self._tape_start = anchor3.copy()
            return True

        if near is not None and near[1] is not None:
            a, c, z = near
            u = (c - a) / np.linalg.norm(c - a)
            face_n = hit_n if (hit_n is not None and abs(float(hit_n[2])) < 0.3) else None
            self._guide = {"kind": "line", "a": a, "u": u, "z": z, "face_n": face_n}
            self._hint("Move away from the edge (or up/down along the wall) and click, or type its distance · Esc cancels")
        else:
            if near is not None:  # a corner: the guide point is measured from it
                p = np.array([near[0][0], near[0][1], p[2]])
            self._guide = {"kind": "point", "start": p}
            self._hint("Click where the guide point goes, or type its distance · Esc cancels")
        self._tape_start = p  # the tape's own Esc and cancel drop the guide too
        return True

    def _guide_anchor(self, g):
        """Point on the guide's starting edge nearest the first click (eliminates parallax on long walls)."""
        if self._tape_start is not None:
            s = np.asarray(self._tape_start, float)[:2]
            return g["a"] + g["u"] * float((s - g["a"]) @ g["u"])
        return g["a"]

    def _ray_rise(self, a3, x, y):
        """Signed +Z rise along the vertical line through *a3* closest to the display ray at *(x, y)*,
        or None if the ray is parallel to Z or meets the vertical line behind the camera."""
        try:
            o, ray = self._display_ray(x, y)
        except Exception:
            return None
        o = np.asarray(o, float)
        ray = np.asarray(ray, float)
        u = np.array(AXIS_UNITS["z"], float)
        w0 = np.asarray(a3, float) - o
        a = float(u @ u)
        b = float(u @ ray)
        c = float(ray @ ray)
        denom = a * c - b * b
        if abs(denom) < 1e-12:
            return None
        d = float(u @ w0)
        e = float(ray @ w0)
        s = (a * e - b * d) / denom
        if s < -1e-6:
            return None
        return float((b * e - c * d) / denom)

    def _guide_rise(self, g, x, y):
        """How far above (or below) its edge a line guide goes when it goes upright: with the blue (Z) arrow lock,
        with the mouse on the wall straight above/below the edge, or when dragging upward into open air above an edge;
        else None."""
        from ..modeling import line_ray_param

        a3 = np.array([*self._guide_anchor(g), g["z"]], float)
        if self._axis_lock_now(self._tape_start) == "z":
            o, ray = self._display_ray(x, y)
            return float(line_ray_param(a3, np.array(AXIS_UNITS["z"]), o, ray))
        q = g["on"] = self._tape_point(x, y)  # (what the mouse is on: _guide_target measures to it)
        ground_z = float(self.project.ground_z())
        n = np.array([-g["u"][1], g["u"][0]])
        if q is not None:
            q = np.asarray(q, float)
            off = abs(float((q[:2] - g["a"]) @ n))
            rise = float(q[2]) - g["z"]
            on_wall = g.get("face_n") is not None and abs(float(np.asarray(g["face_n"], float)[2])) < 0.3
            min_rise = 1e-3 if on_wall else 0.05
            if rise > 0.05 and off < 0.1 * rise:  # a wall goes up from the edge: it is not the edge of a roof
                g["foot"] = True
            if abs(rise) > min_rise and off < max(0.05, 0.1 * abs(rise)):
                # Guard against dragging UP above an elevated edge and hitting the ground behind the building
                if rise < -0.05 and abs(float(q[2]) - ground_z) < 0.05:
                    t_z = self._ray_rise(a3, x, y)
                    if t_z is not None and t_z > 0.05:
                        return t_z
                return rise
        # Open-air upward drag without holding Up-arrow:
        # 1) ray points into open sky above the horizon (q is None),
        # 2) continuing an upward drag past the top of a wall into open air, or
        # 3) dragging upward above an elevated edge (e.g. a roof edge) when the ray misses the roof and hits lower ground.
        look = np.asarray(self._renderer_at(x, y).GetActiveCamera().GetDirectionOfProjection(), float)
        if look[2] < -0.9:  # from above (Top): the mouse shows out, never up
            return None
        open_air = (
            q is None
            or (g.get("was_up") and float(g.get("was", 0.0)) > 0.05)
            or (float(g["z"]) > ground_z + 0.05 and float(q[2]) < float(g["z"]) - 0.05 and g.get("was_up") is not False)
        )
        if open_air:
            t_z = self._ray_rise(a3, x, y)
            if t_z is not None and t_z > 0.05:
                g["air"] = True
                return t_z
        return None

    def _guide_back_on_roof(self, g, x, y) -> bool:
        """Is the mouse on the roof that the guide's edge belongs to, flat at its height or sloping up from it, and so
        not in the air above it? (Never from an edge on the ground, or from the foot of what stands on something.)"""
        q, start = g["on"], np.array([*self._guide_anchor(g), g["z"]], float)
        rise = -1.0 if q is None else float(q[2]) - g["z"]
        if rise < -0.05 or g.get("foot") or g["z"] <= float(self.project.ground_z()) + 0.05:
            return False
        hit = self._model_hit(x, y)
        level = hit is not None and abs(float(hit["normal"][2])) > 0.9
        ends = shapely.MultiPoint([start[:2], np.asarray(q, float)[:2]])
        if rise > 0.05:  # a sloping roof, and its edge
            b = self.project.building(hit["bid"]) if hit is not None and hit.get("roof") else None
            if b is None or b.roof is None or abs(float(hit["normal"][2])) < 0.3:
                return False
            return bool(g["z"] > float(np.asarray(b.roof.solid.vertices)[:, 2].min()) - 0.05
                        and b.polygon.buffer(float(b.roof.spec.overhang or 0.0) + 0.05).covers(ends))
        mid = hit.get("mid") if level else None
        for a, obj in zip(self.model_actors, self.model_objs) if mid is not None else ():  # a 3D model's roof
            if getattr(obj, "model_id", None) == mid:
                box = np.reshape(a.GetBounds(), (3, 2))
                if (box[:, 0] - 0.05 <= start).all() and (start <= box[:, 1] + 0.05).all():
                    return True
        near = [b.polygon for b in self.project.buildings if b.id not in self.hidden_ids
                and (level and b.id == hit["bid"] or abs(b.roof_z - g["z"]) <= 0.05)]  # (or the dot on its corner)
        near = [p for p in near if shapely.dwithin(p, shapely.Point(start[:2]), 0.05)]
        return any(p.buffer(0.05).covers(ends) for p in near)

    def _guide_on_dot(self, g, q) -> bool:
        """Does the guide go exactly to *q*, off the grid: is *q* the corner or midpoint that the dot shows, or on an
        edge alongside the guide (along a crossing edge it goes by the grid)?"""
        dot = getattr(self, "_pp_last", None)
        if dot is None or not np.allclose(dot.point, np.asarray(q, float)[:3]):
            return False
        if dot.kind != "on_edge":
            return dot.kind in ("endpoint", "midpoint", "intersection", "center")
        along = np.zeros(3) if dot.along is None else np.asarray(dot.along, float)
        size = float(np.linalg.norm(along))
        return size > 1e-9 and abs(float(along[:2] @ g["u"])) > 0.9999 * size

    def _guide_target(self, g, x, y):
        """Line guides: the signed distance from the edge to the cursor (snapped), across the ground or straight up
        (g["up"] says which); 3D wall guides ("line3d"): signed offset perpendicular to u3 along the wall plane;
        point guides: the cursor point."""
        if g["kind"] == "line3d":
            anchor3 = np.asarray(g["anchor3"], float)
            u3 = np.asarray(g["u3"], float)
            face_n = g.get("face_n")
            if face_n is not None:
                face_n = np.asarray(face_n, float)

            q = None
            if not (hasattr(self, "_in_plan") and self._in_plan(x, y)):
                mh = self._model_hit(x, y) if hasattr(self, "_model_hit") else None
                if mh is not None and mh.get("pos") is not None and mh.get("normal") is not None:
                    hn = np.asarray(mh["normal"], float)[:3]
                    hnn = float(np.linalg.norm(hn))
                    if hnn > 1e-9:
                        hn = hn / hnn
                        hp = np.asarray(mh["pos"], float)[:3]
                        if abs(float(np.dot(hn, u3))) < 0.25 and abs(float(np.dot(hp - anchor3, hn))) <= 0.15:
                            face_n = hn
                            g["face_n"] = face_n.copy()
                            q = hp - face_n * float(np.dot(hp - anchor3, face_n))

            if q is None:
                tp = self._tape_point(x, y)
                if tp is not None:
                    tp = np.asarray(tp, float)[:3]
                    if face_n is not None and abs(float(np.dot(tp - anchor3, face_n))) <= 0.15:
                        q = tp - face_n * float(np.dot(tp - anchor3, face_n))
                if q is None and face_n is not None and hasattr(self, "_display_ray"):
                    try:
                        o, ray = self._display_ray(x, y)
                        den = float(np.dot(ray, face_n))
                        if abs(den) > 1e-4:
                            t_hit = float(np.dot(anchor3 - o, face_n)) / den
                            if math.isfinite(t_hit) and t_hit > 0.0:
                                q = o + ray * t_hit
                    except Exception:
                        pass
                if q is None and tp is not None:
                    q = tp - face_n * float(np.dot(tp - anchor3, face_n)) if face_n is not None else tp
                if q is None:
                    gp = self._ground_point(x, y)
                    if gp is not None:
                        gp = np.asarray(gp, float)[:3]
                        q = gp - face_n * float(np.dot(gp - anchor3, face_n)) if face_n is not None else gp

            if q is None:
                return None

            diff = q - anchor3
            lock = self._axis_lock_now(self._tape_start)
            if lock is not None:
                ax = np.array(AXIS_UNITS[lock], float)
                pdir = ax - u3 * float(np.dot(ax, u3))
                pm = float(np.linalg.norm(pdir))
                if pm > 0.1:
                    pdir = pdir / pm
                    d = float(np.dot(diff, pdir))
                    g["perp3"] = pdir
                    g["_raw_val"] = float(d)
                    step = self._snap_step()
                    return round(d / step) * step if step else d

            perp_vec = diff - u3 * float(np.dot(diff, u3))
            if face_n is not None and abs(float(np.dot(face_n, u3))) < 0.25:
                perp_vec = perp_vec - face_n * float(np.dot(perp_vec, face_n))
            mag = float(np.linalg.norm(perp_vec))
            if mag > 1e-6:
                pdir = perp_vec / mag
                prev_p = g.get("perp3")
                if prev_p is not None and abs(float(np.dot(pdir, prev_p))) > 0.95:
                    d = float(np.dot(perp_vec, prev_p))
                else:
                    g["perp3"] = pdir
                    d = mag
            else:
                if g.get("perp3") is None and face_n is not None:
                    tvec = np.cross(face_n, u3)
                    tm = float(np.linalg.norm(tvec))
                    if tm > 1e-9:
                        g["perp3"] = tvec / tm
                d = 0.0
            g["_raw_val"] = float(d)
            step = self._snap_step()
            return round(d / step) * step if step else d

        if g["kind"] == "line":
            g["on"], g["air"] = None, False
            d = self._guide_rise(g, x, y)
            n = np.array([-g["u"][1], g["u"][0]])
            ground = self._ground_point(x, y) if d is None else None
            # what says at the next move whether the drag is up in the air: the ground behind a roof counts as out
            g["now"] = d is not None, d if ground is None else float((np.asarray(ground[:2], float) - g["a"]) @ n)
            if g["air"] and self._guide_back_on_roof(g, x, y):
                d = None
            g["up"] = d is not None
            step = self._snap_step()
            if d is None:
                q = g["on"]  # what the mouse is on: the ground behind a roof is further away than the roof
                if q is None:
                    q = ground
                if q is None:
                    return None
                d = float((np.asarray(q[:2], float) - g["a"]) @ n)
                if self._guide_on_dot(g, q):
                    step = 0.0
            g["_raw_val"] = float(d)
            return round(d / step) * step if step else d
        q = self._tape_locked(self._tape_point(x, y), x, y)
        if q is None:
            a3 = np.asarray(g["start"], float)
            t_z = self._ray_rise(a3, x, y)
            if t_z is not None and t_z > 0.05:
                q = a3 + np.array([0.0, 0.0, t_z])
        return q

    def _guide_line_points(self, p, u, z, reach, z_lift: float = 0.03):
        p, u = np.asarray(p, float), np.asarray(u, float)
        return np.array([[*(p - u * reach), z + z_lift], [*(p + u * reach), z + z_lift]])

    def _guide_reach(self) -> float:
        b = np.asarray(self._content_bounds(), float)
        return max(float(np.max(b[1:4:2] - b[0:4:2])), 50.0) * 2.0

    def _guide_preview(self, x, y):
        g = self._guide
        v = self._guide_target(g, x, y)
        if v is None:
            return
        record = not getattr(self, "_suppress_preview_record", False)
        if g["kind"] == "line3d":
            raw = float(g.get("_raw_val", v))
            if record and abs(raw) > 1e-3:
                g["last_val"] = raw
            perp3 = g.get("perp3")
            if perp3 is None:
                return
            anchor3 = np.asarray(g["anchor3"], float)
            u3 = np.asarray(g["u3"], float)
            p_off = anchor3 + np.asarray(perp3, float) * float(v)
            face_n = g.get("face_n")
            lift = (np.asarray(face_n, float) * 0.008) if face_n is not None else np.array([0.0, 0.0, 0.008])
            reach = self._guide_drag_reach(g)
            self._guide_show_drag(anchor3 + lift, p_off + lift, v,
                                  guide=(p_off - u3 * reach + lift, p_off + u3 * reach + lift))
            return
        if g["kind"] == "line":
            raw = float(g.get("_raw_val", v))
            up, was = g.get("now", (False, None))
            if record and was is not None and abs(was) > 1e-3:
                g["was_up"], g["was"] = up, was
            if abs(raw) <= 1e-3:  # still on the edge's own dot: the side it is dragged to
                from ..modeling import ray_plane_z

                p = ray_plane_z(*self._display_ray(x, y), g["z"])
                raw = 0.0 if p is None else float((p[:2] - g["a"]) @ np.array([-g["u"][1], g["u"][0]]))
            if record and abs(raw) > 1e-3:
                g["last_up"] = bool(g.get("up"))
                g["last_val"] = raw
            anchor = self._guide_anchor(g)
            n = np.zeros(2) if g.get("up") else np.array([-g["u"][1], g["u"][0]])
            p = anchor + n * v
            z, z1 = g["z"], g["z"] + (v if g.get("up") else 0.0)
            face_n = g.get("face_n")
            if g.get("up") and face_n is not None:
                lift = np.asarray(face_n, float)[:3] * 0.008
            else:
                lift = np.array([0.0, 0.0, 0.03])
            along = np.array([g["u"][0], g["u"][1], 0.0], float) * self._guide_drag_reach(g)
            p3 = np.array([p[0], p[1], z1], float) + lift
            a3 = np.array([anchor[0], anchor[1], z], float) + lift
            self._guide_show_drag(a3, p3, v, guide=(p3 - along, p3 + along))
        else:
            a, q = np.asarray(g["start"], float), np.asarray(v, float)
            d = q - a
            dist = float(np.linalg.norm(d))
            if record and dist > 1e-3:
                g["last_dir"] = d / dist
                g["last_pos"] = q.copy()
            self._guide_show_drag(a, q, dist, at=(a + q) / 2)

    def _guide_drag_reach(self, g) -> float:
        """How far each way the guide being dragged is drawn: as at its first move (in an empty design the guide drawn
        would itself count as the design, and reach further with every move)."""
        if "reach" not in g:
            g["reach"] = self._guide_reach()
        return g["reach"]

    def _guide_finish(self, value) -> bool:
        g = self._guide
        if g is None or value is None:
            return False
        if g["kind"] == "line3d":
            perp3 = g.get("perp3")
            if perp3 is None:
                return False
            d = float(value)
            p_off = np.asarray(g["anchor3"], float) + np.asarray(perp3, float) * d
            u3 = np.asarray(g["u3"], float)
            self.project.add_guide_3d(p_off, u3)
            msg = f"Wall guide {abs(d):.2f} m from the edge"
        elif g["kind"] == "line":
            d = float(value)
            if g.get("up"):  # straight above (or below) the edge
                self.project.add_guide(g["a"], g["u"], float(g["z"]) + d)
                msg = f"Guide {abs(d):.2f} m {'above' if d >= 0 else 'below'} the edge"
            else:
                p = g["a"] + np.array([-g["u"][1], g["u"][0]]) * d
                self.project.add_guide(p, g["u"], g["z"])
                msg = f"Guide {abs(d):.2f} m from the edge"
        else:
            q = np.asarray(value, float)
            self.project.add_guide_point(q)
            msg = f"Guide point {np.linalg.norm(q - g['start']):.2f} m from the first point"
        self._guide = None
        self._tape_last_dir = None
        if self._axis_lock is not None and self._axis_lock.get("mode") == "tape":
            self._axis_lock = None
        self._cancel_drawing()
        self._snap_cache = None
        self.render_guides()
        self.statusBar().showMessage(msg + " · drawing snaps to guides · Edit > Delete Guides removes them")
        return True

    def _guide_typed(self, text) -> bool:
        """A distance typed while placing a guide: along the dragged direction (positive = dragged way,
        negative = opposite way, as in SketchUp)."""
        g = self._guide
        if g is None or self._tape_start is None:
            return False
        from .. import cad
        from ..cad import CadInputError

        try:
            value = cad.parse_length(text)
        except CadInputError:
            return False
        lock = self._axis_lock_now(self._tape_start)
        if g["kind"] == "line3d":
            if "last_val" in g and abs(float(g["last_val"])) > 1e-3 and g.get("perp3") is not None:
                cur = float(g["last_val"])
            else:
                x, y = self.plotter.iren.interactor.GetEventPosition()
                cur = self._guide_target(g, x, y)
            if g.get("perp3") is None:
                u3 = np.asarray(g["u3"], float)
                if lock is not None:
                    ax = np.array(AXIS_UNITS[lock], float)
                    pdir = ax - u3 * float(np.dot(ax, u3))
                    pm = float(np.linalg.norm(pdir))
                    if pm > 0.1:
                        g["perp3"] = pdir / pm
                elif g.get("face_n") is not None:
                    tvec = np.cross(np.asarray(g["face_n"], float), u3)
                    tm = float(np.linalg.norm(tvec))
                    if tm > 1e-9:
                        g["perp3"] = tvec / tm
            if g.get("perp3") is None:
                self.cmd_bar.log("Drag along the wall in the direction the guide should go, then type the distance.")
                return True
            side = -1.0 if cur is not None and cur < -1e-6 else 1.0
            return self._guide_finish(side * value)
        if g["kind"] == "line":
            if "last_val" in g and abs(float(g["last_val"])) > 1e-3 and (lock != "z" or g.get("last_up")):
                g["up"] = bool(g.get("last_up"))
                cur = float(g["last_val"])
            else:
                x, y = self.plotter.iren.interactor.GetEventPosition()
                cur = self._guide_target(g, x, y)
                if cur is not None and not g["up"] and abs(float(g["_raw_val"])) <= 1e-3:
                    cur, step = g["now"][1], self._snap_step()  # still on the edge's own dot: the side of the ground
                    cur = round(cur / step) * step if cur and step else cur  # behind it
                if lock == "z":
                    g["up"] = True
            side = -1.0 if cur is not None and cur < -1e-6 else 1.0
            return self._guide_finish(side * value)
        a = np.asarray(g["start"], float)
        d = None
        if "last_dir" in g and g["last_dir"] is not None:
            cand = np.asarray(g["last_dir"], float)
            if float(np.linalg.norm(cand)) > 1e-9:
                if lock is not None:
                    u = np.array(AXIS_UNITS[lock], float)
                    proj = float(cand @ u)
                    if abs(proj) > 1e-6:
                        d = u * (-1.0 if proj < 0 else 1.0)
                else:
                    d = cand
        if d is None:
            x, y = self.plotter.iren.interactor.GetEventPosition()
            cur = self._guide_target(g, x, y)
            d = None if cur is None else np.asarray(cur, float) - a
        if d is None or float(np.linalg.norm(d)) < 1e-9:
            if lock is not None:
                d = np.array(AXIS_UNITS[lock], float)
            else:
                self.cmd_bar.log("Point the mouse the way the guide point should go, then type the distance.")
                return True
        return self._guide_finish(a + d / float(np.linalg.norm(d)) * value)

    def _guide_snap_geometry(self):
        """Guide lines (as long segments: their crossings with each other and with walls snap) and guide points.
        Vertical 3D wall guides project to a ground point rather than a phantom horizontal line."""
        segs = []
        pts = [(float(q[0]), float(q[1])) for q in self.guide_points]
        for gl in self.guides:
            u3 = gl.get("u3")
            if u3 is not None and abs(float(np.asarray(u3, float)[2])) > 0.85:
                p3 = gl.get("p3")
                p2 = p3[:2] if p3 is not None else gl["p"]
                pts.append((float(p2[0]), float(p2[1])))
                continue
            segs.append((tuple(gl["p"] - gl["u"] * GUIDE_REACH), tuple(gl["p"] + gl["u"] * GUIDE_REACH)))
        return segs, pts

    def _on_guide(self, xy, tol):
        """A point within *tol* of a horizontal guide line goes onto it (SketchUp's On Guide)."""
        best = None
        for gl in self.guides:
            u3 = gl.get("u3")
            if u3 is not None and abs(float(np.asarray(u3, float)[2])) > 0.85:
                continue
            d = np.asarray(xy, float) - gl["p"]
            off = float(d @ np.array([-gl["u"][1], gl["u"][0]]))
            if abs(off) <= tol and (best is None or abs(off) < abs(best[0])):
                best = (off, gl)
        if best is None:
            return xy
        off, gl = best
        return np.asarray(xy, float) - np.array([-gl["u"][1], gl["u"][0]]) * off

    def render_guides(self, render=True):
        """Guides as thin dashed lines (and crosses for guide points), like SketchUp's construction lines
        (ui/guide_look.py): those of the Tape Measure on the ground and on walls, and the Protractor's."""
        self._snap_cache = None  # drawing snaps to the guides as they are now (after an undo too)
        self.plotter.remove_actor("guides", render=False)
        reach = self._guide_reach() if self.guides else 0.0
        self._guide_ends = [self._guide_drawn_ends(gl, reach) for gl in self.guides]
        self._guides_plain()
        if render:
            self.plotter.render()

    def delete_guides(self, render=True) -> int:
        """Edit > Delete Guides."""
        n = self.project.clear_guides()  # one undo step
        self._guide = None
        self._tape_last_dir = None
        self._snap_cache = None
        self.render_guides(render)
        if render:
            self.statusBar().showMessage(f"{n} guide(s) deleted" if n else "No guides to delete")
        return n
