"""Tools that act as IngeTrazo's (and SketchUp's) do, where SketchMapper's did something else (a part of the main
window, in ui/more_tools.PARTS). Our own code: IngeTrazo is GPL, only what its tools do was looked at.

* **Circle**: a tap of **Ctrl** (or Ctrl held at the second click) makes a **guide circle**: a grey ring to snap to,
  no face. Edit › Delete Guides takes the guide circles away with the other guides.
* **Rectangle**: a tap of **Ctrl** switches between drawing **from a corner** and **from the centre**, before the
  first click or after it (Alt held at the first click still starts from the centre).
* **Follow Me**: select the path first (3D lines that join end to end), then click the face that is the shape: it runs
  along the path at once, whichever profile the tool had.
* **Tool tips** are short: the tool's name and its key, e.g. "Roof (Shift+R)" (the owner's wish, 12-18).
* **Select**: a **double-click** on a dimension edits its text (``<>`` stands for the measured length), on a text label
  its words; a double-click on a section plane switches its cut on or off.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import followme as fm
from .. import lines3d

GUIDE_NAME = "Guide circle"
GUIDE_RGB = (91, 100, 114)  # the Tape Measure guides' grey (sketchup_extras.GUIDE_COLOUR)
DOUBLE_PX = 6.0  # two clicks this near each other, quickly, are a double-click


def short_tip(act) -> str:
    """A tool button's tooltip: its name and its key only, e.g. "Roof (Shift+R)"."""
    name = (act.iconText() or act.text() or "").replace("&&", "\0").replace("&", "").replace("\0", "&").strip()
    name = name.rstrip("…").rstrip(".").strip()
    key = act.shortcut().toString(QtGui.QKeySequence.NativeText)
    return f"{name} ({key})" if key else name


class _ShortTips(QtCore.QObject):
    """Shows short tooltips on this window's tool buttons (whatever long text their actions carry)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if e.type() != QtCore.QEvent.ToolTip or not isinstance(obj, QtWidgets.QToolButton):
            return False
        act = obj.defaultAction()
        if act is None or obj.window() is not self.win:
            return False
        tip = short_tip(act)
        if not tip:
            return False
        QtWidgets.QToolTip.showText(e.globalPos(), tip, obj)
        return True


class IngeTools:
    _ig_guide = False  # Circle: the next circle is a guide
    _ig_centre = False  # Rectangle: drawn from the centre
    _ig_z = None  # the height the circle being drawn stands at
    _ig_click = None  # (time, x, y, what) of the last Select click, for double-clicks

    def _install_inge_tools(self) -> tuple:
        self._ig_tips = _ShortTips(self)
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.installEventFilter(self._ig_tips)
        return [], {}

    # ------------------------------------------------------------------ keys
    def _ig_ctrl_now(self) -> bool:
        if QtWidgets.QApplication.keyboardModifiers() & Qt.ControlModifier:
            return True
        try:
            return bool(self.plotter.iren.interactor.GetControlKey())
        except AttributeError:
            return False

    def _ctrl_tapped(self):
        if self._drag is None and self.click_mode == "circle":
            self._ig_guide = not self._ig_guide
            self._hint("Guide circle: the next circle is a guide to snap to · tap Ctrl for a face again"
                       if self._ig_guide else "Circle: makes a face · Ctrl = guide")
            self.statusBar().showMessage("Guide circle" if self._ig_guide else "Circle")
            return True
        if self._drag is None and self.click_mode == "rect":
            on = not (self._rect_from_centre if self._draw_pts else self._ig_centre)
            self._ig_centre = on
            if self._draw_pts:
                self._rect_from_centre = on
                if getattr(self, "_last_mouse", None) is not None:
                    self._sketch_mouse_move(*self._last_mouse)
            self.statusBar().showMessage("Rectangle from the centre" if on else "Rectangle from a corner")
            return True
        return super()._ctrl_tapped()

    def _su_tools_mode_changed(self, mode):
        self._ig_guide = self._ig_centre = False  # a new tool starts as it always does
        done = super()._su_tools_mode_changed(mode)
        n = len(getattr(self, "_fs_faces", ()) or ())
        if mode == "pushpull" and n > 1:
            self._hint(f"{n} faces selected — push or pull one of them to move them all")
        return done

    # ------------------------------------------------------------------ Circle: guide circles
    def _circle_click(self, x, y):
        if self._circle_center is None:
            p = self._ground_point(x, y)
            self._ig_z = None if p is None else float(p[2])
        return super()._circle_click(x, y)

    def _circle_radius(self, radius):
        if (self._circle_center is None or self.click_mode != "circle"
                or not (self._ig_guide or self._ig_ctrl_now())):
            return super()._circle_radius(radius)
        if radius < 0.05:
            self._hint("The radius is too small: click further out or type it")
            return False
        ring = np.asarray(self._round_outline(self._circle_center, radius).exterior.coords, float)[:-1, :2]
        z = self.project.ground_z() if self._ig_z is None else self._ig_z
        prj = self.project
        prj.checkpoint()
        lines3d.add_lines(prj, [(np.column_stack([ring, np.full(len(ring), z)]), True)], name=GUIDE_NAME,
                          color=GUIDE_RGB)
        self._circle_center = self._ig_z = None
        self._cancel_drawing()
        self._after_model_change(select=[])
        self.statusBar().showMessage(f"Guide circle, radius {self._md_len(radius)} (Ctrl+Z to undo)")
        return True

    def guide_circle_ids(self) -> list:
        return [m.id for m in lines3d.line_models(self.project) if m.name == GUIDE_NAME]

    def delete_guides(self, render=True) -> int:
        rings = self.guide_circle_ids()
        if rings:
            self.project.remove_models(rings)
            self._after_model_change(select=[])
        n = super().delete_guides(render=False) + len(rings)
        if render:
            self.plotter.render()
            self.statusBar().showMessage(f"{n} guide(s) deleted" if n else "No guides to delete")
        return n

    # ------------------------------------------------------------------ Rectangle: from the centre
    def _rect_started(self, xy) -> str:
        hint = super()._rect_started(xy)
        if (self._ig_centre or self._ig_ctrl_now()) and not self._rect_from_centre:
            self._rect_from_centre = True
            hint = hint.replace("Click the opposite corner, or type width,height (e.g. 12,8) or @12,8",
                                "From the centre: click a corner, or type width,height (e.g. 12,8)")
        return hint

    # ------------------------------------------------------------------ Follow Me: the path first
    def _ig_path(self):
        """The selected 3D lines as one run (points, closed); a message when they don't make one; None when no line is
        selected."""
        mids = sorted(self._selection()[1])
        if not lines3d.line_models(self.project, mids):
            return None
        runs = lines3d.weld_runs(lines3d.picked_runs(self.project, mids))
        if len(runs) != 1:
            return "Follow Me: the selected edges must form one simple path"
        return np.asarray(runs[0][0], float), bool(runs[0][1])

    def _followme_click(self, x, y):
        path = self._ig_path() if self._own_state() is None else None
        if path is None:
            return super()._followme_click(x, y)
        if isinstance(path, str):
            self._hint(path)
            return False
        face = self._face_under(x, y)
        if face is None:
            self._hint("Follow Me: the path is selected; now click the face that is the shape")
            return False
        if not self.own_take_shape(*face["solid"].polygon2d(face["face"]), face["normal"], face["pos"]):
            return False
        st, (P, closed) = self._own_state(), path
        if not self._own_make(lambda **k: fm.follow(st["shape"], P, closed, **k)):
            self._own_reset()
            self._hint("Follow Me: could not sweep along that path")
            return False
        if self.fm_profile != "own":
            self._own_reset()  # back to the tool's profile for the next click (a size typed now still works)
        return True

    # ------------------------------------------------------------------ Select: double-clicks
    def _ig_double(self, x, y, what) -> bool:
        """Whether this click on *what* is the second of a double-click (and remember it for the next one)."""
        now, last = time.monotonic(), self._ig_click
        self._ig_click = (now, float(x), float(y), what)
        if (last is None or last[3] != what or now - last[0] > QtWidgets.QApplication.doubleClickInterval() / 1000.0
                or math.hypot(x - last[1], y - last[2]) > DOUBLE_PX * self.plotter.interactor.devicePixelRatioF()):
            return False
        self._ig_click = None
        return True

    def select_label_at(self, x, y, toggle: bool = False) -> bool:
        hit = None if toggle else self.label_at(x, y)
        if hit is not None and hit[0] in ("dimension", "text") and self._ig_double(x, y, tuple(hit)):
            return self.edit_label_text(*hit)
        sid = None if hit is not None or toggle else self.section_plane_at(x, y)
        if sid is not None:
            if self._ig_double(x, y, ("section", sid)):
                sp = next(s for s in self.project.section_planes if int(s["id"]) == sid)
                self.set_section_plane_active(sid, not sp.get("active", True))
                return True
            return super().select_label_at(x, y, toggle=toggle)
        if hit is None:
            self._ig_click = None
        return super().select_label_at(x, y, toggle=toggle)

    def edit_label_text(self, kind, i, text=None) -> bool:
        """A dimension's text (<> is the measured length; empty: just the length) or a text label's words."""
        if kind == "text":
            return self.edit_annotation(int(i), text)
        dims = self.project.dimensions
        if not 0 <= int(i) < len(dims):
            return False
        if text is None:
            text, ok = QtWidgets.QInputDialog.getText(self, "Dimension text", "Dimension text (<> = measured value):",
                                                      text=str(dims[int(i)].get("text") or "<>"))
            if not ok:
                return False
        text = "" if text.strip() == "<>" else text
        self.project.set_dimension_text(int(i), text)
        self.render_dimensions()
        self.statusBar().showMessage("Dimension text changed (Ctrl+Z to undo)")
        return True

    def section_plane_at(self, x, y):
        """The id of the shown section plane under display point (x, y), the nearest first, else None: the mouse's
        ray meets the plane inside its frame."""
        if not getattr(self, "section_plane_shown", True):
            return None
        ren = self.plotter.renderer
        ends = []
        for depth in (0.0, 1.0):
            ren.SetDisplayPoint(float(x), float(y), depth)
            ren.DisplayToWorld()
            w = np.asarray(ren.GetWorldPoint(), float)
            ends.append(w[:3] / w[3])
        start, ray = ends[0], ends[1] - ends[0]
        best = None
        for sp in getattr(self.project, "section_planes", []):
            if not sp.get("visible", True):
                continue
            o, n, u, v, corners, _size = self._section_frame_geometry(sp)
            across = float(np.dot(ray, n))
            if abs(across) < 1e-12:
                continue
            t = float(np.dot(np.asarray(o, float) - start, n)) / across
            if not 0.0 <= t <= 1.0:
                continue
            q = start + ray * t
            c = np.mean(corners, axis=0)
            half_u = max(abs(float(np.dot(k - c, u))) for k in corners)
            half_v = max(abs(float(np.dot(k - c, v))) for k in corners)
            if abs(float(np.dot(q - c, u))) <= half_u and abs(float(np.dot(q - c, v))) <= half_v:
                if best is None or t < best[0]:
                    best = (t, int(sp["id"]))
        return None if best is None else best[1]
