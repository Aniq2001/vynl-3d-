"""More of SketchUp's ways of working, as its YouTube tutorials teach them (a mixin like NavigationTools).

* **Copies and arrays with Move and Rotate.** Hold Ctrl when you press (or tap Ctrl first: the tool says *Copy*)
  and the drag moves or turns a copy while the original stays. Then type ``5x`` (or ``*5``) for that many copies
  spaced the same, one after another, or ``/5`` to put copies evenly between the original and the copy. Another
  ``8x`` or ``/3`` replaces the last one, and a typed distance or angle still makes the copy exact (the array follows).
* **Selection box** with the Select tool: drag left to right for a *window* (a solid box: what is wholly inside),
  right to left for a *crossing* (a dashed box: whatever it touches). Ctrl adds, Shift adds or takes out, Ctrl+Shift
  takes out. A group counts as one thing. A click without moving still selects what is under the mouse.
"""
from __future__ import annotations

import re

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

_ARRAY = re.compile(r"^\s*(?:(\d+)\s*[x*×]|[x*×]\s*(\d+)|/\s*(\d+))\s*$", re.IGNORECASE)
COPY_TOOLS = ("movebld", "rotatebld")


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
    """A tap of Ctrl (pressed and let go with nothing in between) in Move or Rotate turns copying on or off."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win
        self.armed = False

    def eventFilter(self, obj, e):
        t = e.type()
        if t == QtCore.QEvent.KeyPress:
            self.armed = e.key() == Qt.Key_Control and not e.isAutoRepeat()
        elif t in (QtCore.QEvent.MouseButtonPress, QtCore.QEvent.Wheel):
            self.armed = False
        elif t == QtCore.QEvent.KeyRelease and e.key() == Qt.Key_Control and not e.isAutoRepeat():
            if self.armed:
                self.win.toggle_copy_mode()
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
    """Does a thing drawn at *screen_pts* fall in the box *rect* (x0, y0, x1, y1): wholly inside for a window,
    touching it for a crossing? Points behind the camera never count as inside."""
    from shapely.geometry import MultiPoint, box

    if not len(screen_pts):
        return False
    b = box(*rect)
    if not crossing:
        return bool(np.all(front)) and bool(b.covers(MultiPoint(screen_pts).convex_hull))
    seen = screen_pts[front]
    if not len(seen):
        return False
    return bool(b.intersects(MultiPoint(seen).convex_hull))


class _SelectBox(QtWidgets.QWidget):
    """The selection box over the 3D view: solid for a window, dashed for a crossing."""

    def __init__(self, parent):
        super().__init__(parent)
        self.setAttribute(Qt.WA_TransparentForMouseEvents)
        self.setAttribute(Qt.WA_NoSystemBackground)
        self.crossing = False

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        colour = QtGui.QColor(30, 110, 230)
        pen = QtGui.QPen(colour, 1.5, Qt.DashLine if self.crossing else Qt.SolidLine)
        p.setPen(pen)
        fill = QtGui.QColor(colour)
        fill.setAlpha(28 if self.crossing else 40)
        p.setBrush(fill)
        p.drawRect(QtCore.QRectF(self.rect()).adjusted(0.75, 0.75, -0.75, -0.75))
        p.end()


class SketchUpExtras:
    def _init_sketchup_extras(self):
        self._copy_mode = None  # the tool in which a tap of Ctrl turned copying on
        self._ctrl_tap = _CtrlTap(self)
        self.plotter.interactor.installEventFilter(self._ctrl_tap)

    # ------------------------------------------------------------------ copies and arrays (Move, Rotate)
    def toggle_copy_mode(self) -> bool:
        if self.click_mode not in COPY_TOOLS:
            return False
        on = self._copy_mode != self.click_mode
        self._copy_mode = self.click_mode if on else None
        what = "moves" if self.click_mode == "movebld" else "turns"
        self._hint(f"Copy: the next drag {what} a copy (then type 5x or /5 for more) · tap Ctrl again to stop"
                   if on else "Copy off: the drag moves the things themselves")
        return on

    def _copy_wanted(self) -> bool:
        if self.click_mode not in COPY_TOOLS:
            return False
        iren = self.plotter.iren.interactor
        return bool(iren.GetControlKey()) or self._copy_mode == self.click_mode

    def _copy_for_drag(self, bids, mids) -> tuple:
        """Copies of the items in place (one undo step with the drag that follows), selected: the drag moves them."""
        self._copy_mode = None
        nb, nm = self.project.copy_items(bids, mids, 0.0, 0.0)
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
            dx, dy = d.get("last", (0.0, 0.0))
            transforms = [_translation(dx * s, dy * s) for s in steps]
            what = f"{abs((dx ** 2 + dy ** 2) ** 0.5 * (1 if kind == 'times' else 1 / n)):.2f} m apart"
        else:
            a = float(d.get("angle", 0.0))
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
    def _begin_box_select(self, x, y) -> bool:
        self._drag = {"kind": "box", "press": (x, y), "started": False, "ren": self._renderer_at(x, y)}
        return True

    def _box_drag_to(self, x, y):
        d = self._drag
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
        if not d["started"]:  # no box: the press was a click
            x, y = d["press"]
            QtCore.QTimer.singleShot(0, lambda: self.click_at(x, y, ctrl))
            return
        (px, py), (x, y) = d["press"], d.get("end", d["press"])
        rect = (min(px, x), min(py, y), max(px, x), max(py, y))
        bids, mids = self.items_in_box(d["ren"], rect, crossing=x < px)
        cur_b, cur_m = set(self._selected_building_ids()), set(self.selected_models)
        if ctrl and shift:
            want_b, want_m = cur_b - bids, cur_m - mids
        elif shift:
            want_b, want_m = cur_b ^ bids, cur_m ^ mids
        elif ctrl:
            want_b, want_m = cur_b | bids, cur_m | mids
        else:
            want_b, want_m = bids, mids
        self._set_selection(want_b, want_m)
        n = len(want_b) + len(want_m)
        self.statusBar().showMessage(f"{n} selected" + (" · Ctrl adds, Shift adds or takes out, Ctrl+Shift takes out"
                                                        if n else ""))
        self.plotter.render()

    def items_in_box(self, ren, rect, crossing: bool) -> tuple:
        """(building ids, model ids) a selection box picks in renderer *ren* (display pixels x0, y0, x1, y1).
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
            if m.id in hm:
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
