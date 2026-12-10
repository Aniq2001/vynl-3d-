"""Rectangles at any angle, and drawing axes that turn (a mixin for the main window).

From the testers' feedback: "Rectangle to create model need to be free, not fixed to 1 angle only (rotation maybe or
snapping align to grid need improve)". As in SketchUp (geometry in rectdraw.py):

* **Chips over the 3D view** while the Rectangle is the tool: **Rectangle** (square to the axes) | **Any angle**
  (SketchUp's Rotated Rectangle: a corner, the end of the first side at any angle, then the width) | **Turn axes**.
  Tab still swaps Rectangle and Any angle, keeping the corner clicked (ui/freerect.py).
* **Turn axes** (also the AXES command; "AXES 30" turns them 30°, "AXES 0" puts them back): click the new origin,
  then a point along the new red axis; corners and edges snap, so two corners of a turned house line the axes up
  with it. Or type the angle. The Rectangle draws square to them; the snap grid and the ground grid turn with them;
  the red/green inference, Ortho and the arrow-key locks follow them. Saved with the design (``Project.axes``).
* **A Rectangle started on a turned building's outline lines up with that edge** (its label says so), its size
  snapping in steps from that corner. Started anywhere else it is square to the axes.
* **Any angle, the first side snaps** along the red or green axis, parallel to a nearby edge or square to it, with a
  dashed guide (red / green / magenta) and the edge it follows lit, as SketchUp's "Parallel to edge". The width
  snaps in steps (or to a corner). Typed: ``12`` (along the mouse), ``12,30`` or ``12<30`` (length at an angle from
  the red axis), ``12,8,30`` (length, width, angle: done at once); then ``8`` (``-8``: the other side).

Hooks: gui.MainWindow lists this mixin before SketchUpTools / CadTools / FreeRectangles, so it overrides their steps
(``_rect_started``, ``_rect_poly``, ``_rect_typed_size``, ``_plan_point``, ``_rrect_*``, ``_along_axis``,
``_ortho_xy``, ``_on_axis_line``, ``_su_tools_*``); gui calls ``_init_rect_axes``, ``_turned_grid``,
``_rect_label``, ``_draw_axes_click`` and ``_place_rect_chips``.
"""
from __future__ import annotations

import math

import numpy as np

from .. import cad
from .. import rectdraw as rd
from .widgets import Segmented

RECT_CHIPS = ("rect", "rrect", "drawaxes")
RECT_CHIP_LABELS = {"rect": "Rectangle", "rrect": "Any angle", "drawaxes": "Turn axes"}
CHIP_TOP = 12  # the chip row's gap from the top of the view (as the Cut tool's)
ON_EDGE_M = 0.03  # a first corner this near an outline edge lines the Rectangle up with it
GUIDE_COLOURS = {"x": "#e53935", "y": "#2e9d3a", "parallel": "#d81b9b", "perpendicular": "#d81b9b"}
GUIDE_WORDS = {"x": "on the red axis", "y": "on the green axis", "parallel": "parallel to the edge",
               "perpendicular": "square to the edge"}
AXES_HINT = ("Turn axes: click the new origin, then a point along the new red axis (corners snap), or type an angle "
             "· 0 puts them back · Esc cancels")


class RectChips(Segmented):
    """Rectangle | Any angle | Turn axes, a row of glass chips over the top of the 3D view."""

    def __init__(self, parent=None):
        super().__init__([RECT_CHIP_LABELS[k] for k in RECT_CHIPS], parent)
        self.setToolTip("Rectangle: square to the drawing axes · Any angle: a corner, the first side at any angle, "
                        "then the width (Tab swaps them) · Turn axes: line the axes and grid up with a building")
        self.hide()

    def choose(self, i: int) -> None:
        """As a click on chip *i*."""
        self._buttons[i].click()

    def set_axes_angle(self, angle: float) -> None:
        a = rd.norm_angle(angle)
        self._buttons[2].setText("Turn axes" if abs(a) < 0.05 else f"Axes {a:.1f}°")


def _dashes(a, b, z, n=26):
    a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
    out = []
    for t in np.linspace(0.0, 1.0, n, endpoint=False):
        p, q = a + (b - a) * t, a + (b - a) * min(1.0, t + 0.6 / n)
        out.append(np.array([[*p, z], [*q, z]]))
    return out


class RectAxes:
    """Mixed into MainWindow (see the module docstring)."""

    def _init_rect_axes(self):
        from .. import gui as _gui

        _gui.STEP_HINTS.setdefault("drawaxes", AXES_HINT)
        self._rect_edge = None  # the outline edge the Rectangle under way lines up with: (4,) array or None
        self._rect_angle = None  # its frame's angle (degrees), None: the drawing axes
        self._rr_infer = None  # (kind, edge) of the Any angle's first side: "x", "y", "parallel", "perpendicular"
        self._rr_last_edge = None  # the outline edge the mouse last passed over (SketchUp's "hover to teach")
        self._guide_key = None
        host = self.plotter.interactor.parentWidget() if hasattr(self.plotter, "interactor") else self
        self.rect_chips = RectChips(host)
        self.rect_chips.changed.connect(lambda i: self.choose_rect_kind(RECT_CHIPS[i]))
        glass = getattr(self, "glass", None)
        if glass is not None:
            glass.attach(self.rect_chips, 12, blur_radius=10)

    # ------------------------------------------------------------------ the drawing axes
    def draw_axes(self) -> tuple:
        """(angle in degrees counter-clockwise from the plan's X, origin (2,)) of the drawing axes."""
        ax = getattr(self.project, "axes", None) or {}
        return float(ax.get("angle", 0.0)), np.asarray(ax.get("origin", (0.0, 0.0)), float)[:2]

    def axes_turned(self) -> bool:
        angle, origin = self.draw_axes()
        return abs(angle) > 1e-9 or bool(np.any(np.abs(origin) > 1e-9))

    def set_draw_axes(self, angle: float, origin=None) -> None:
        """Turn the drawing axes to *angle* (degrees from the plan's X) about *origin* (kept when None). An angle of
        0 with the origin at 0,0 is the plain axes again. Not an Undo step (as the design's place on the map)."""
        _a, o = self.draw_axes()
        o = o if origin is None else np.asarray(origin, float)[:2]
        a = rd.norm_angle(angle)
        if abs(a) < 1e-9:
            a = 0.0
        plain = a == 0.0 and not np.any(np.abs(o) > 1e-9)
        self.project.axes = None if plain else {"angle": a, "origin": [float(o[0]), float(o[1])]}
        if hasattr(self.project, "_rev"):
            self.project._rev += 1  # the design has changed: it asks to be saved
        self._ground_key = None
        self.render_ground()
        self.rect_chips.set_axes_angle(a)
        if hasattr(self, "_axis_held"):
            self._axis_held = None

    def _turned_grid(self):
        """gui._snap_xy: (angle, origin) of the snap grid when it is not the plain one, else None. A Rectangle that
        lines up with an edge snaps its size in steps from its first corner, square to that edge."""
        if self.click_mode == "rect" and self._draw_pts and getattr(self, "_face_draw", None) is None \
                and self._rect_angle is not None:
            return self._rect_angle, np.asarray(self._draw_pts[0], float)[:2]
        if self.axes_turned():
            return self.draw_axes()
        return None

    def _render_draw_axes(self, z: float) -> None:
        """gui.render_ground: short red and green lines out of the origin while the axes are turned."""
        for name in ("draw_axes_red", "draw_axes_green"):
            self.plotter.remove_actor(name, render=False)
        if not self.axes_turned():
            return
        angle, o = self.draw_axes()
        red, green = rd.axis_dirs(angle)
        for name, d, colour in (("draw_axes_red", red, GUIDE_COLOURS["x"]),
                                ("draw_axes_green", green, GUIDE_COLOURS["y"])):
            line = np.array([[*o, z + 0.03], [*(o + d * 10.0), z + 0.03]])
            self.plotter.add_mesh(_lines([line]), color=colour, line_width=3, pickable=False, name=name,
                                  reset_camera=False, lighting=False, render=False)

    def _grid_lines(self, cx, cy, size, step):
        """gui.render_ground: the ground grid's lines, turned with the axes."""
        angle, origin = self.draw_axes()
        return rd.grid_lines((cx, cy), size, step, angle, origin)

    # ------------------------------------------------------------------ red / green inference, Ortho, arrow keys
    def _along_axis(self, xy, base) -> np.ndarray:
        """ui/cadtools._along_axis on turned axes: nearly along the red or green axis from *base* snaps onto it."""
        if not self.axes_turned():
            return super()._along_axis(xy, base)
        angle, origin = self.draw_axes()
        b = np.asarray(base, float)[:2]
        raw = np.asarray(xy, float)[:2]
        bl, rl = rd.to_axes(b, angle, origin), rd.to_axes(raw, angle, origin)
        held = getattr(self, "_axis_held", None)
        held = held[1] if held is not None and np.allclose(held[0], b) else None
        axis = None
        if held is not None:
            _p, axis = cad.axis_lock(tuple(bl), tuple(rl), tolerance_deg=2 * cad.AXIS_LOCK_DEG)
            axis = axis if axis == held else None
        if axis is None:
            _p, axis = cad.axis_lock(tuple(bl), tuple(rl))
        step = self._snap_step()
        if axis == "x":
            out = rd.from_axes((round(rl[0] / step) * step if step else rl[0], bl[1]), angle, origin)
        elif axis == "y":
            out = rd.from_axes((bl[0], round(rl[1] / step) * step if step else rl[1]), angle, origin)
        else:
            out = np.asarray(self._snap_xy(raw), float)
        self._axis_hit = axis
        self._axis_held = (b, axis) if axis else None
        return np.asarray(out, float)

    def _ortho_xy(self, base, xy):
        """Ortho: along the red or green axis through *base*, whichever is nearer (turned with the axes)."""
        if not self.axes_turned():
            return super()._ortho_xy(base, xy)
        angle, _o = self.draw_axes()
        b = np.asarray(base, float)[:2]
        uv = rd.to_axes(xy, angle, b)
        uv = (uv[0], 0.0) if abs(uv[0]) >= abs(uv[1]) else (0.0, uv[1])
        return rd.from_axes(uv, angle, b)

    def _on_axis_line(self, base, xy, axis):
        """An arrow key's lock: on the red ("x") or green ("y") line through *base* (turned with the axes)."""
        if not self.axes_turned():
            return super()._on_axis_line(base, xy, axis)
        angle, _o = self.draw_axes()
        b = np.asarray(base, float)[:2]
        uv = rd.to_axes(xy, angle, b)
        return rd.from_axes((uv[0], 0.0) if axis == "x" else (0.0, uv[1]), angle, b)

    # ------------------------------------------------------------------ Rectangle (R): square to the axes or an edge
    def _rect_started(self, xy) -> str:
        """The first corner: lined up with the outline edge it is on (when that edge is turned from the axes), else
        square to the axes. Returns the hint."""
        hint = super()._rect_started(xy)
        angle, _o = self.draw_axes()
        segs = self._snap_geometry()[0] if hasattr(self, "_snap_geometry") else ()
        edge_angle = rd.edge_angle_at(xy, segs, ON_EDGE_M, axes=angle)
        self._rect_edge = None
        if edge_angle is not None:
            seg = rd.nearby_edges(segs, [xy], ON_EDGE_M, limit=1)
            self._rect_edge = seg[0] if len(seg) else None
            self._rect_angle = edge_angle
            return "Lined up with the edge it starts on · " + hint
        self._rect_angle = angle if self.axes_turned() else None
        return hint

    def _rect_frame(self) -> float:
        if self._rect_angle is not None:
            return self._rect_angle
        return self.draw_axes()[0]

    def _rect_poly(self, xy):
        """The rectangle from the first point to *xy*, square to the axes (or the edge it started on)."""
        if self._rect_angle is None and not self.axes_turned():
            return super()._rect_poly(xy)
        return rd.frame_rectangle(self._draw_pts[0], xy, self._rect_frame(), getattr(self, "_rect_from_centre", False))

    def _rect_label(self, xy) -> str:
        """The size label of the Rectangle under way (its own sides, not its box on the plan)."""
        w, h = rd.frame_size(self._draw_pts[0], xy, self._rect_frame(), getattr(self, "_rect_from_centre", False))
        text = f"{w:.2f} × {h:.2f} m"
        if self._rect_edge is not None:
            return text + " · lined up with the edge"
        if self.axes_turned():
            return text + f" · axes {self.draw_axes()[0]:.1f}°"
        return text

    def _rect_typed_size(self, text):
        """``20,40`` after the first corner: width along the red axis (or the edge it lines up with), height along
        the green, out the way the mouse is (minus turns a side round); from the centre: the whole size."""
        if self._rect_angle is None and not self.axes_turned():
            return super()._rect_typed_size(text)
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
        angle = self._rect_frame()
        if getattr(self, "_rect_from_centre", False):
            uv = (abs(w) / 2.0, abs(h) / 2.0)
        else:
            cur = getattr(self, "_cursor_xy", None)
            cu = rd.to_axes(cur, angle, first) if cur is not None else np.ones(2)
            uv = ((-1.0 if cu[0] < 0 else 1.0) * w, (-1.0 if cu[1] < 0 else 1.0) * h)
        corner = rd.from_axes(uv, angle, first)
        self.cmd_bar.log(f"Rectangle: {text} (width, height)")
        self._last_pt = (float(corner[0]), float(corner[1]), float(self.project.ground_z()))
        return self._rect_xy(corner)

    # ------------------------------------------------------------------ Any angle (Rotated Rectangle)
    def _edges_near(self, points, x, y):
        segs = self._snap_geometry()[0] if hasattr(self, "_snap_geometry") else ()
        reach = max(2.0, 8.0 * float(self._pick_tolerance((x, y))))
        near = rd.nearby_edges(segs, points, reach)
        if self._rr_last_edge is not None:
            near = np.vstack([near.reshape(-1, 4), self._rr_last_edge.reshape(1, 4)])
        return near

    def _plan_point(self, x, y, base=None):
        """The Any angle's first side: snapped (corners, edges), on the red / green axis, parallel to a nearby edge
        or square to it (SketchUp's inference), else on the grid. Other points as before."""
        st = getattr(self, "_su_state", None)
        if not (self.click_mode == "rrect" and base is not None and st is not None and st.get("mode") == "rrect"
                and len(st["pts"]) == 1):
            return super()._plan_point(x, y, base)
        p = super()._plan_point(x, y, base)  # object snap, Ortho, arrow keys, the red / green axis, else the grid
        self._rr_infer = None
        if p is None:
            return None
        axis = getattr(self, "_axis_hit", None)
        if getattr(self, "_snap_hit", None) is not None or getattr(self, "ortho_on", False):
            return p
        if axis is not None:
            self._rr_infer = (axis, None)
            return p
        g = self._ground_point(x, y)
        if g is None:
            return p
        b = np.asarray(base, float)
        q, kind, edge = rd.infer_direction(b[:2], g[:2], self._edges_near([b[:2], g[:2]], x, y),
                                           self.draw_axes()[0])
        if kind not in ("parallel", "perpendicular"):
            return p
        d = q - b[:2]
        length = float(np.hypot(*d))
        step = self._snap_step()
        if step and length > 1e-9:
            q = b[:2] + d / length * max(step, round(length / step) * step)
        self._rr_infer = (kind, edge)
        return np.array([q[0], q[1], b[2]])

    def _rrect_width(self, q) -> float:
        """The width for the third point *q*: how far it is from the first side, in steps unless it snapped."""
        from .sketchup_tools import side_offset

        pts = self._su_state["pts"]
        w = side_offset(pts[0], pts[1], q)
        step = self._snap_step()
        if step and getattr(self, "_snap_hit", None) is None:
            w = math.copysign(round(abs(w) / step) * step, w)
        return w

    def _rrect_point(self, q) -> bool:
        pts = self._su_state["pts"]
        if len(pts) == 1:
            done = super()._rrect_point(q)
            self._rr_infer = None
            self._clear_rect_guide()
            if done:
                self._hint("Any angle: click or type the width (minus: the other side) · Esc cancels")
            return done
        return self._rrect_finish(self._rrect_width(q))

    def _rrect_finish(self, width) -> bool:
        self._clear_rect_guide()
        return super()._rrect_finish(width)

    def _side_angle(self, d) -> float:
        """Degrees of plan direction *d* from the red axis (counter-clockwise)."""
        return rd.norm_angle(math.degrees(math.atan2(d[1], d[0])) - self.draw_axes()[0])

    def _rrect_preview(self, x, y):
        from .sketchup_tools import rotated_rectangle

        st = self._su_state
        pts = st["pts"]
        q = self._plan_point(x, y, pts[-1])
        if q is None:
            return
        z = pts[0][2] + 0.05
        if len(pts) == 1:
            d = q[:2] - pts[0][:2]
            label = f"{np.linalg.norm(d):.2f} m at {self._side_angle(d):.1f}°"
            if self._rr_infer is not None:
                label += f" · {GUIDE_WORDS[self._rr_infer[0]]}"
            self._show_preview([np.array([[*pts[0][:2], z], [*q[:2], z]])], [[*q[:2], z]], [label])
            self._show_rect_guide(pts[0][:2], q[:2], z)
            return
        self._clear_rect_guide()
        w = self._rrect_width(q)
        r = np.asarray(rotated_rectangle(pts[0], pts[1], w).exterior.coords)[:, :2]
        length = float(np.linalg.norm(pts[1][:2] - pts[0][:2]))
        self._show_preview([np.column_stack([r, np.full(len(r), z)])], [[*r[:4].mean(0), z]],
                           [f"{length:.2f} × {abs(w):.2f} m"])

    def _rrect_typed(self, text) -> bool:
        """Typed while drawing at any angle: ``12`` / ``12,30`` / ``12<30`` / ``12,8,30`` for the first side (the
        angle from the red axis), then the width (``-8``: the other side)."""
        from ..cad import CadInputError
        from .sketchup_tools import _numbers, side_offset

        st = self._su_state
        pts = st["pts"]
        x, y = self.plotter.iren.interactor.GetEventPosition()
        cur = self._plan_point(x, y, pts[-1])
        red = self.draw_axes()[0]
        if len(pts) == 1:
            t = text.strip()
            if "<" in t:  # length<angle, as AutoCAD's polar points
                nums = _numbers(t.replace("<", ","))
            else:
                nums = _numbers(t)
            if not nums or not 1 <= len(nums) <= 3 or nums[0] <= 0:
                return False
            length = nums[0]
            if len(nums) == 3:  # length, width, angle: the whole rectangle at once
                d = rd.axis_dirs(red + nums[2])[0]
            elif len(nums) == 2:
                d = rd.axis_dirs(red + nums[1])[0]
            else:
                d = None if cur is None else cur[:2] - pts[0][:2]
                if d is None or np.linalg.norm(d) < 1e-9:
                    d = rd.axis_dirs(red)[0]
                d = d / np.linalg.norm(d)
            self.cmd_bar.log(f"Any angle: {text}")
            if not super()._rrect_point(np.array([*(pts[0][:2] + d * length), pts[0][2]])):
                return False
            self._clear_rect_guide()
            if len(nums) == 3:
                return self._rrect_finish(nums[1])
            self._hint("Any angle: click or type the width (minus: the other side) · Esc cancels")
            return True
        try:
            w = cad.parse_length(text)
        except CadInputError:
            return False
        self.cmd_bar.log(f"Any angle: width {text}")
        if w < 0:
            return self._rrect_finish(w if cur is None or side_offset(pts[0], pts[1], cur) >= 0 else -w)
        side = -1.0 if cur is not None and side_offset(pts[0], pts[1], cur) < 0 else 1.0
        return self._rrect_finish(side * abs(w))

    # ------------------------------------------------------------------ guides
    def _show_rect_guide(self, a, b, z, edge=None, kind=None):
        """A dashed guide along the side under way (red / green / magenta) and the edge it follows lit."""
        kind = kind or (self._rr_infer[0] if self._rr_infer is not None else None)
        edge = edge if edge is not None else (self._rr_infer[1] if self._rr_infer is not None else None)
        key = None if kind is None else (kind, *np.round(np.asarray(a, float), 3), *np.round(np.asarray(b, float), 3),
                                         None if edge is None else tuple(np.round(edge, 3)))
        if key == self._guide_key:
            return
        self._clear_rect_guide()
        self._guide_key = key
        if kind is None:
            return
        a, b = np.asarray(a, float)[:2], np.asarray(b, float)[:2]
        d = b - a
        length = float(np.hypot(*d))
        if length > 1e-6:
            far = a + d / length * (length * 1.3 + 2.0)
            self.plotter.add_mesh(_lines(_dashes(a, far, z + 0.02)), color=GUIDE_COLOURS[kind], line_width=2,
                                  pickable=False, name="rect_guide", reset_camera=False, lighting=False, render=False)
        if edge is not None:
            e = np.asarray(edge, float).reshape(2, 2)
            self.plotter.add_mesh(_lines([np.column_stack([e, np.full(2, z + 0.1)])]), color=GUIDE_COLOURS[kind],
                                  line_width=5, pickable=False, name="rect_guide_edge", reset_camera=False,
                                  lighting=False, render=False)

    def _clear_rect_guide(self):
        if self._guide_key is None and "rect_guide" not in self.plotter.actors \
                and "rect_guide_edge" not in self.plotter.actors:
            return
        self._guide_key = None
        for name in ("rect_guide", "rect_guide_edge"):
            self.plotter.remove_actor(name, render=False)

    def _remember_hovered_edge(self, x, y):
        """The outline edge under the mouse (within the pick tolerance) is remembered for the Any angle's
        parallel / square inference, as SketchUp learns an edge you hover over."""
        g = self._ground_point(x, y)
        if g is None or not hasattr(self, "_snap_geometry"):
            return
        near = rd.nearby_edges(self._snap_geometry()[0], [g[:2]], float(self._pick_tolerance((x, y))), limit=1)
        if len(near):
            self._rr_last_edge = near[0].copy()

    # ------------------------------------------------------------------ Turn axes (AXES)
    def _draw_axes_click(self, x, y) -> bool:
        st = self._su_state
        if st is None or st.get("mode") != "drawaxes":
            p = super()._plan_point(x, y)
            if p is None:
                return False
            self._su_state = {"mode": "drawaxes", "pts": [p]}
            self._hint("Turn axes: click a point along the new red axis, or type its angle · Esc cancels")
            return True
        o = st["pts"][0]
        q = super()._plan_point(x, y, o)
        if q is None:
            return False
        angle = rd.axes_from_points(o, q)
        if angle is None:
            return False
        return self._axes_done(angle, o[:2])

    def _axes_done(self, angle, origin=None) -> bool:
        self._su_state = None
        self._cancel_drawing()
        self.set_draw_axes(angle, origin)
        a = self.draw_axes()[0]
        msg = ("The drawing axes are back to normal" if not self.axes_turned() else
               f"Drawing axes turned {a:.1f}° · the Rectangle and the grid follow them · AXES 0 puts them back")
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)
        self.set_mode("rect")
        self._hint(msg + " · draw with Rectangle (R)")
        return True

    def _draw_axes_preview(self, x, y):
        st = self._su_state
        if st is None or st.get("mode") != "drawaxes":
            return
        o = st["pts"][0]
        q = super()._plan_point(x, y, o)
        if q is None:
            return
        angle = rd.axes_from_points(o, q)
        if angle is None:
            return
        z = o[2] + 0.05
        red, green = rd.axis_dirs(angle)
        reach = max(3.0, float(np.hypot(*(q[:2] - o[:2]))))
        self._show_preview([np.array([[*o[:2], z], [*(o[:2] + red * reach), z]]),
                            np.array([[*o[:2], z], [*(o[:2] + green * reach * 0.6), z]])],
                           [[*(o[:2] + red * reach), z]], [f"red axis {angle:.1f}°"])

    def _draw_axes_typed(self, text) -> bool:
        t = text.strip().lower().rstrip("°")
        if t in ("reset", "r", "world", "w"):
            return self._axes_done(0.0, (0.0, 0.0))
        try:
            angle = cad.parse_angle(t)
        except Exception:
            return False
        st = self._su_state
        origin = st["pts"][0][:2] if st is not None and st.get("mode") == "drawaxes" else None
        if abs(rd.norm_angle(angle)) < 1e-9 and origin is None:
            origin = (0.0, 0.0)  # 0 alone: the plain axes again
        return self._axes_done(angle, origin)

    def _cmd_axes(self, rest=None):
        """AXES: turn the drawing axes by clicks; AXES 30 turns them 30°, AXES 0 puts them back."""
        if rest:
            if not self._draw_axes_typed(rest):
                self.cmd_bar.log("Type an angle in degrees, like AXES 30, or AXES 0 to put them back")
            return
        self.set_mode("drawaxes")
        self.cmd_bar.log("Turn axes: click the origin, then a point along the new red axis, or type an angle")

    # ------------------------------------------------------------------ chips and hooks
    def choose_rect_kind(self, kind: str) -> None:
        """A chip: Rectangle, Any angle (the corner clicked so far stays) or Turn axes."""
        mode = self.click_mode
        if kind == mode:
            return
        if {kind, mode} == {"rect", "rrect"} and hasattr(self, "toggle_turned_rectangle"):
            self.toggle_turned_rectangle()
        else:
            self.set_mode(kind)
        self._sync_rect_chips()

    def _sync_rect_chips(self):
        chips = getattr(self, "rect_chips", None)
        if chips is None:
            return
        mode = self.click_mode
        if mode in RECT_CHIPS:
            if chips.index() != RECT_CHIPS.index(mode):
                chips.set_index(RECT_CHIPS.index(mode))
            chips.set_axes_angle(self.draw_axes()[0])
            self._place_rect_chips()
            chips.show()
            chips.raise_()
        else:
            chips.hide()

    def _place_rect_chips(self):
        chips = getattr(self, "rect_chips", None)
        if chips is None or self.click_mode not in RECT_CHIPS:
            return
        free = self.free_view_rect()
        size = chips.sizeHint()
        chips.setGeometry(free.left() + max(0, (free.width() - size.width()) // 2), free.top() + CHIP_TOP,
                          size.width(), size.height())

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._rect_edge = self._rect_angle = self._rr_infer = None
        self._clear_rect_guide()
        if mode == "drawaxes":
            self._hint(AXES_HINT)
            act = getattr(self, "tool_actions", {}).get("rect")
            if act is not None:
                act.setChecked(True)  # the Rectangle stays lit on the rail
        self._sync_rect_chips()

    def _su_tools_move(self, x, y):
        mode = self.click_mode
        if mode == "drawaxes":
            return self._draw_axes_preview(x, y)
        if mode in ("rect", "rrect") and not self._in_plan(x, y):
            self._remember_hovered_edge(x, y)
        if mode == "rect":
            if self._draw_pts and self._rect_edge is not None:
                z = self.project.ground_z() + 0.05
                e = np.asarray(self._rect_edge, float).reshape(2, 2)
                self._show_rect_guide(e[0], e[1], z, edge=self._rect_edge, kind="parallel")
            else:
                self._clear_rect_guide()
        return super()._su_tools_move(x, y)

    def _su_typed(self, text) -> bool:
        if self.click_mode == "drawaxes" and self._draw_axes_typed(text):
            return True
        return super()._su_typed(text)


def _lines(lines):
    from ..gui import lines_mesh

    return lines_mesh(lines)
