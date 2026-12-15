"""Rectangles that move and turn freely (a mixin for the main window).

* **A shape drawn on a face moves and turns on it.** Move (M) pressed inside a rectangle (or any closed shape) drawn
  flat on a wall or roof drags just that shape over its face, with Snap and Ortho as in Move; Rotate (Q) pressed on
  it turns it about its middle (15° steps while snapping is on). The face heals where it was. Then type a distance
  or an angle to make it exact. One undo step. Edges and points near the mouse still raise roofs by hand (Move), and
  a press anywhere else moves or turns the whole building as before. Once Push/Pull has made it part of the
  building's shape it moves with the building (drawnshape.py).
* **Rectangle at any angle.** Tab while drawing with Rectangle (R) turns it into a turned rectangle: the next click
  sets the end of the first side at any angle (or type its length), the one after the width (Rotated Rectangle in
  ☰ Tools, ui/sketchup_tools.py); the corner already clicked stays. Tab again: square to the axes.
* **Rectangle from its centre, and typed sizes (SketchUp).** Alt held at the first click makes that point the
  rectangle's centre (on the ground and on a face); the second click is a corner. After the first point, typing
  ``20,40`` gives the width and height, out from the first corner the way the mouse is (minus turns a side round;
  from the centre they are the whole size); ``@12,8`` counts from the first point, clicked or typed.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt
from shapely.geometry import Polygon

from .. import drawnshape
from ..modeling import rectangle
from ..solid import FaceError, face_axes
from . import angle_edit

SHAPE_KINDS = ("shape", "shapeturn")  # the drags of a shape on its face: moved, turned
TURN_STEP = 15.0  # degrees: Rotate's steps while snapping is on
RECT_TAB_HINT = "Tab: turned, at any angle"


class _RectKeys(QtCore.QObject):
    """Tab in the 3D view while Rectangle or Rotated Rectangle is the tool: the other one, keeping the first corner."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if (e.type() == QtCore.QEvent.KeyPress and e.key() == Qt.Key_Tab
                and self.win.click_mode in ("rect", "rrect")
                and not e.modifiers() & (Qt.ControlModifier | Qt.AltModifier)):
            self.win.toggle_turned_rectangle()
            return True
        return False


class FreeRectangles:
    """Mixed into MainWindow (see the module docstring)."""

    def _init_free_rect(self):
        self._rect_keys = None
        self._shape_angle_bar = None
        it = getattr(getattr(self, "plotter", None), "interactor", None)
        if it is not None:
            self._rect_keys = _RectKeys(self)
            it.installEventFilter(self._rect_keys)

    # ------------------------------------------------------------------ Rectangle (R) <-> turned (Tab)
    def toggle_turned_rectangle(self) -> bool:
        """Tab with Rectangle: a turned rectangle (the corner clicked so far stays); Tab again: square to the axes."""
        mode = self.click_mode
        if mode == "rect":
            if getattr(self, "_face_draw", None) is not None:
                self._hint("A rectangle on a face is drawn square to it: draw it, then turn it with Rotate (Q) · Esc "
                           "cancels")
                return False
            first = np.asarray(self._draw_pts[0], float)[:2] if self._draw_pts else None
            self.set_mode("rrect")
            act = getattr(self, "tool_actions", {}).get("rect")
            if act is not None:
                act.setChecked(True)  # still the Rectangle on the tool rail (checking it picks no tool)
            if first is not None:
                self._su_state = {"mode": "rrect", "pts": [np.array([*first, self.project.ground_z()])]}
                self._hint("Turned rectangle: click the end of the first side at any angle, or type its length · "
                           "Tab: square again · Esc cancels")
            else:
                self._hint("Turned rectangle: click a corner, then the end of the first side at any angle, then the "
                           "width · Tab: square again · Esc cancels")
            self.statusBar().showMessage("Rectangle: turned, at any angle (Tab: square to the axes again)")
            return True
        if mode == "rrect":
            st = getattr(self, "_su_state", None)
            first = np.asarray(st["pts"][0], float)[:2] if st and st.get("pts") else None
            self.set_mode("rect")
            self._rect_from_centre = False  # the turned rectangle's first point was a corner
            if first is not None:
                self._draw_pts = [first]
                self._hint(f"Click or type the opposite corner (e.g. @12,8) · {RECT_TAB_HINT} · Esc cancels")
            self.statusBar().showMessage(f"Rectangle: square to the axes ({RECT_TAB_HINT})")
            return True
        return False

    # ------------------------------------------------------------------ Rectangle (R): from the centre, typed sizes
    def _rect_started(self, xy) -> str:
        """gui._rect_xy, the first point: Alt held makes it the centre. "@" counts from it. Returns the hint."""
        self._rect_from_centre = self._alt_held()  # ui/mappaint.py
        self._last_pt = (float(xy[0]), float(xy[1]), float(self.project.ground_z()))
        if self._rect_from_centre:
            hint = f"From the centre: click a corner, or type width,height (e.g. 12,8) · {RECT_TAB_HINT} · Esc cancels"
        else:
            hint = (f"Click the opposite corner, or type width,height (e.g. 12,8) or @12,8 · {RECT_TAB_HINT} · Esc "
                    "cancels")
        if hasattr(self, "_rect_line_up"):  # square to turned axes, or lined up with the edge it starts on (rectaxes)
            hint = self._rect_line_up(xy, hint)
        return hint

    def _rect_poly(self, xy):
        """The rectangle from the first point to *xy*: corner to corner, or centre to corner (Alt at the start)."""
        if hasattr(self, "_rect_is_turned") and self._rect_is_turned():  # turned axes or edge (ui/rectaxes.py)
            return self._turned_rect_poly(xy)
        first = np.asarray(self._draw_pts[0], float)[:2]
        xy = np.asarray(xy, float)[:2]
        if getattr(self, "_rect_from_centre", False):
            d = np.abs(xy - first)
            return rectangle(first - d, first + d)
        return rectangle(first, xy)

    def _rect_typed_size(self, text):
        """ui/cadtools._tool_typed: ``20,40`` after the first point is the width and height (SketchUp), out from the
        first corner the way the mouse is (minus turns that side round); from the centre the whole size.
        Also supports angled sizes like ``4, 2 @30``, ``4x2 @45``, or ``4,2,30°`` to immediately place a rotated
        rectangle at that exact angle. Returns None when it is something else (``@12,8``, ``10<30``, a bare length)."""
        parsed = angle_edit.parse_rect_angle(text)
        if parsed is not None and parsed[2] is not None:
            w, h, ang = parsed
            first = np.asarray(self._draw_pts[0], float)[:2]
            base_ang = self._rect_frame() if (hasattr(self, "_rect_is_turned") and self._rect_is_turned()) else 0.0
            corners = angle_edit.rotated_rect_2d(
                first, w, h, base_ang + ang, centred=bool(getattr(self, "_rect_from_centre", False))
            )
            poly = Polygon(corners)
            self.cmd_bar.log(f"Rectangle: {w:g} × {h:g} m @ {ang:g}°")
            self._last_pt = (float(corners[2, 0]), float(corners[2, 1]), float(self.project.ground_z()))
            self._cancel_drawing()
            return poly.area >= 0.01 and self._create_building(poly)
        if hasattr(self, "_rect_is_turned") and self._rect_is_turned():  # turned axes or edge (ui/rectaxes.py)
            return self._turned_rect_typed_size(text)
        from .. import cad
        from ..cad import CadInputError

        t = text.strip().replace(";", ",")
        if any(c in t for c in "@<") or t.count(",") != 1:
            return None
        try:
            w, h = (cad.parse_length(p) for p in t.split(","))
        except CadInputError as e:
            self.cmd_bar.log(str(e))
            return False
        first = np.asarray(self._draw_pts[0], float)[:2]
        if getattr(self, "_rect_from_centre", False):
            corner = first + (abs(w) / 2.0, abs(h) / 2.0)
        else:
            cur = getattr(self, "_cursor_xy", None)
            sx = -1.0 if cur is not None and cur[0] < first[0] else 1.0
            sy = -1.0 if cur is not None and cur[1] < first[1] else 1.0
            corner = first + (sx * w, sy * h)
        self.cmd_bar.log(f"Rectangle: {text} (width, height)")
        self._last_pt = (float(corner[0]), float(corner[1]), float(self.project.ground_z()))
        return self._rect_xy(corner)

    def _finish_face_rect_angled(self, width: float, height: float, angle_deg: float) -> bool:
        """Finish a Rectangle drawn on a face at an explicit *width*, *height*, and *angle_deg*."""
        fd = getattr(self, "_face_draw", None)
        if fd is None or fd.get("mode") != "rect":
            return False
        if abs(width) < 0.01 or abs(height) < 0.01:
            return False
        u, v = face_axes(fd["normal"])
        start = np.asarray(fd["start"], float)
        pts2 = angle_edit.rotated_rect_2d((0.0, 0.0), abs(width), abs(height), float(angle_deg),
                                          centred=bool(fd.get("centre", False)))
        corners = [start + float(du) * u + float(dv) * v for du, dv in pts2]
        self._cancel_drawing()
        return self._face_edit(
            lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], corners),
            f"{abs(width):.2f} × {abs(height):.2f} m @ {float(angle_deg):g}° drawn on the face · "
            "Push/Pull (P) it in or out, or Move (M) or Rotate (Q) it on the face",
        )

    def _face_angle_typed(self, text: str) -> bool:
        """Handle angled VCB input while drawing a Rectangle (``4, 2 @30``, ``4x2 @45``, ``4,2,30°``)
        or Line (``5.2 @35``, ``3.5, 60°``) on a building face. Returns False when *text* has no explicit angle
        so normal ``facetools._face_typed`` handling runs unchanged."""
        fd = getattr(self, "_face_draw", None)
        if fd is None:
            return False
        mode = fd.get("mode")
        if mode == "rect":
            parsed = angle_edit.parse_rect_angle(text)
            if parsed is None or parsed[2] is None:
                return False
            w, h, ang = parsed
            return self._finish_face_rect_angled(w, h, ang) or True
        if mode == "line":
            parsed = angle_edit.parse_line_angle(text)
            if parsed is None or parsed[1] is None:
                return False
            length, ang = parsed
            path = fd.get("path") or []
            if not path:
                return False
            u, v = face_axes(fd["normal"])
            du, dv = angle_edit.line_end_2d((0.0, 0.0), length, ang)
            q = np.asarray(path[-1], float) + float(du) * u + float(dv) * v
            return bool(self._line_click(fd, q)) or True
        return False

    # ------------------------------------------------------------------ Move / Rotate a shape drawn on a face
    def _begin_shape_drag(self, x, y, hit):
        """gui._begin_drag (Move, Rotate): pressed inside a shape drawn flat on a face, a drag of just that shape on
        its face; None for anything else (the building moves or turns as before)."""
        if self.click_mode not in ("movebld", "rotatebld") or self._in_plan(x, y):
            return None
        if hasattr(self, "_copy_wanted") and self._copy_wanted():  # Ctrl: a copy of the building, as before
            return None
        bid = hit.get("bid")
        b = None if bid is None or hit.get("mid") is not None else self.project.building(bid)
        if b is None or (b.solid is None and getattr(b, "roof", None) is None):
            return None
        if hasattr(self, "_loose") and not self._loose(bid):
            return None
        s = self.project.view_solid(bid)  # its walls and its roof piece (roofs.py)
        f = s.face_at(hit["pos"], hit["normal"], tol=0.1)
        if f is None:
            return None
        ray = self._display_ray(x, y)
        if ray is not None and hasattr(self, "_face_toward"):
            f = self._face_toward(s, f, hit["pos"], ray[1])
        if not drawnshape.is_drawn_shape(s, f):
            return None
        n = s.normal(f)
        u, v = face_axes(n)
        centre = s.centroid(f)  # a point inside it: finds it again in the solid as it was
        pos = np.asarray(hit["pos"], float)
        pos = pos - n * float(np.dot(pos - centre, n))  # exactly on its plane
        q = pos - centre
        turn = self.click_mode == "rotatebld"
        self._hint("Turn the shape on its face (Alt: free angle) · then type any angle (e.g. 27.5) to make it exact"
                   if turn else "Drag the shape over its face · then type a distance to make it exact")
        return {"kind": "shapeturn" if turn else "shape", "ids": [int(bid)], "pos": pos, "point": centre,
                "centre": centre, "normal": n, "u": u, "v": v, "a0": math.atan2(float(q @ v), float(q @ u)),
                "delta": np.zeros(3), "angle": 0.0}

    def _shape_alt_held(self) -> bool:
        """True while Alt is held to disable 15° snapping for smooth free-angle shape rotation."""
        if hasattr(self, "_alt_held") and self._alt_held():
            return True
        if hasattr(self, "_su_alt_held") and self._su_alt_held():
            return True
        return bool(QtWidgets.QApplication.keyboardModifiers() & Qt.AltModifier)

    def _shape_moved(self, s0, d, delta, angle):
        f = s0.face_at(d["point"], d["normal"], tol=0.05)
        if f is None:
            raise FaceError("The shape isn't on its face any more")
        s = drawnshape.move_drawn(s0, f, delta, angle, d["centre"])
        if s.zones is None and s0.zones:  # the Cut tool's shapes keep their look (wallcut.py)
            s = s.with_zones(s0.zones)
        return s

    @staticmethod
    def _shape_msg(d, exactly="") -> str:
        if d["kind"] == "shapeturn":
            ang = float(d["angle"])
            fmt = f"{ang:.1f}" if abs(ang * 10.0 - round(ang * 10.0)) < 1e-6 else f"{ang:.2f}"
            return f"Shape turned {exactly}{fmt}° on its face"
        return f"Shape moved {exactly}{float(np.linalg.norm(d['delta'])):.2f} m on its face"

    def _shape_drag_update(self, d, o, ray, snap) -> str:
        """gui._drag_update: the shape where the mouse takes it, drawn (only that building); made at the release."""
        from ..outlines import solid_mesh

        n, u, v = d["normal"], d["u"], d["v"]
        denom = float(np.dot(ray, n))
        if abs(denom) < 1e-9:
            return "Look at the face more from the front to move the shape on it"
        p = o + float(np.dot(d["pos"] - o, n)) / denom * np.asarray(ray, float)
        delta, angle = np.zeros(3), 0.0
        if d["kind"] == "shape":
            w = p - d["pos"]
            du, dv = snap(float(w @ u)), snap(float(w @ v))
            if getattr(self, "ortho_on", False):  # only along one of the face's axes
                du, dv = (du, 0.0) if abs(du) >= abs(dv) else (0.0, dv)
            delta = du * u + dv * v
        else:
            q = p - d["centre"]
            angle = math.degrees(math.atan2(float(q @ v), float(q @ u)) - d["a0"])
            angle = (angle + 180.0) % 360.0 - 180.0
            if self._snap_step() and not self._shape_alt_held():
                angle = round(angle / TURN_STEP) * TURN_STEP
        bid = d["ids"][0]
        try:
            s = self._shape_moved(self.project.view_solid(bid, base=d["base"]), d, delta, angle)
        except ValueError as e:  # off the face: it stays where it last fitted
            return f"{e} · {self._shape_msg(d)}"
        d["delta"], d["angle"] = delta, angle
        self._live_show(bid, *solid_mesh(s), solid=s)
        return self._shape_msg(d) + (" · Alt: free angle · type any angle to make it exact" if d["kind"] == "shapeturn"
                                     else " · type a distance to make it exact")

    def _shape_drag_commit(self, d):
        """gui._end_drag: the one real change (the mouse moves only drew that building)."""
        self._live_clear()
        if not np.any(d["delta"]) and not d["angle"]:
            return
        try:
            self.project.move_drawn(d["ids"][0], d["point"], d["normal"], d["delta"], d["angle"], d["centre"],
                                    checkpoint=False, base=d["base"])
        except ValueError as e:
            d["delta"], d["angle"] = np.zeros(3), 0.0
            self.statusBar().showMessage(str(e))
            return
        self.statusBar().showMessage(self._shape_msg(d) + " (Ctrl+Z to undo)")

    def _shape_drag_typed(self, d, value) -> str:
        """ui/sketchtools._typed_after_drag: a distance (Move) or any angle including decimals (Rotate) typed
        after the drag."""
        from .. import cad

        if d["kind"] == "shapeturn":
            ang = cad.parse_angle(value) if isinstance(value, str) else float(value)
            delta, angle = np.zeros(3), float(ang)
        else:
            dist = cad.parse_length(value) if isinstance(value, str) else float(value)
            length = float(np.linalg.norm(d["delta"]))
            way = d["delta"] / length if length > 1e-9 else d["u"]  # the way it was dragged
            delta, angle = way * float(dist), 0.0
        self.project.move_drawn(d["ids"][0], d["point"], d["normal"], delta, angle, d["centre"], checkpoint=False,
                                base=d["base"])
        d["delta"], d["angle"] = delta, angle
        return self._shape_msg(d, "exactly ")

    # ------------------------------------------------------------------ Floating ShapeAngleBar editor
    def _close_shape_angle_bar(self):
        bar = getattr(self, "_shape_angle_bar", None)
        if bar is not None:
            self._shape_angle_bar = None
            bar.hide()
            bar.deleteLater()

    def open_shape_angle_bar(self, bid: int | None = None, face_idx: int | None = None, *,
                             point=None, normal=None):
        """Open the compact floating ShapeAngleBar to edit a drawn face shape's or building's exact width,
        height/length, depth, and angle in degrees."""
        self._close_shape_angle_bar()
        prj = self.project
        if bid is None:
            ids = list(self._selected_building_ids()) if hasattr(self, "_selected_building_ids") else []
            if len(ids) != 1:
                self.statusBar().showMessage("Select a building or right-click a drawn shape to edit size & angle")
                return None
            bid = int(ids[0])
        bid = int(bid)
        if prj.building(bid) is None:
            return None

        if face_idx is None and point is not None and normal is not None:
            s = prj.view_solid(bid)
            f = s.face_at(point, normal, tol=0.1)
            if f is not None and drawnshape.is_drawn_shape(s, f):
                face_idx = int(f)

        host = self.plotter.interactor.parentWidget() if hasattr(getattr(self, "plotter", None), "interactor") else self
        state = {"face_idx": face_idx}

        if face_idx is not None:
            info = angle_edit.measure_drawn_shape(prj.view_solid(bid), face_idx)

            def _apply_shape(vals):
                state["face_idx"] = angle_edit.edit_drawn_shape(
                    prj, bid, state["face_idx"],
                    width=vals["width"], height=vals["height"], angle_deg=vals["angle_deg"],
                )
                if hasattr(self, "_after_model_change"):
                    self._after_model_change(select=[bid])
                self.statusBar().showMessage(
                    f"Shape edited to {vals['width']:.2f} × {vals['height']:.2f} m @ {vals['angle_deg']:.1f}° "
                    "(Ctrl+Z to undo)"
                )

            bar = angle_edit.ShapeAngleBar(
                host,
                width=info["width"],
                height=info["height"],
                angle_deg=info["angle_deg"],
                title="Edit Shape Size & Angle",
                subtitle=f"Drawn face shape on building #{bid}",
                on_apply=_apply_shape,
            )
        else:
            info = angle_edit.measure_building(prj, bid)

            def _apply_building(vals):
                angle_edit.edit_building_dimensions(
                    prj, bid,
                    width=vals["width"], depth=vals["depth"], height=vals["height"],
                    angle_deg=vals["angle_deg"],
                )
                if hasattr(self, "_after_model_change"):
                    self._after_model_change(select=[bid])
                self.statusBar().showMessage(
                    f"Building #{bid} edited to {vals['width']:.2f} × {vals['depth']:.2f} × "
                    f"{vals['height']:.2f} m @ {vals['angle_deg']:.1f}° (Ctrl+Z to undo)"
                )

            bar = angle_edit.ShapeAngleBar(
                host,
                width=info["width"],
                height=info["height"],
                depth=info["depth"],
                angle_deg=info["angle_deg"],
                title="Edit Building Size & Angle",
                subtitle=f"Building #{bid}",
                on_apply=_apply_building,
            )

        bar.cancelled.connect(self._close_shape_angle_bar)
        self._shape_angle_bar = bar
        bar.adjustSize()
        if hasattr(self, "free_view_rect"):
            free = self.free_view_rect()
            sz = bar.sizeHint()
            bar.move(max(free.left() + 12, free.right() - sz.width() - 16), free.top() + 16)
        bar.show()
        bar.raise_()
        return bar
