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

Hooks (no method here shares a name with another window part: tests/test_window_parts.py): ui/cadtools.py calls
``_turned_along_axis``, ``_turned_ortho`` and ``_turned_axis_line`` while the axes are turned; ui/freerect.py calls
``_rect_line_up``, ``_rect_is_turned``, ``_turned_rect_poly`` and ``_turned_rect_typed_size``; ui/sketchup_tools.py
calls ``_rrect_inferred``, ``_rrect_side_done``, ``_rrect_side_label``, ``_rrect_width``, the guides and
``_rect_axes_mode_changed`` / ``_rect_axes_move`` / ``_rect_axes_typed``; gui calls ``_init_rect_axes``,
``_turned_grid``, ``_rect_label``, ``_draw_axes_click`` and ``_place_rect_chips``.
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
GUIDE_COLOURS = {"x": "#e53935", "y": "#2e9d3a", "z": "#1e88e5", "parallel": "#d81b9b", "perpendicular": "#d81b9b"}
GUIDE_WORDS = {"x": "on the red axis", "y": "on the green axis", "parallel": "parallel to the edge",
               "perpendicular": "square to the edge"}
AXES_HINT = ("Turn axes: click the new origin, then a point along the new red axis (3D faces/vertices snap), or type "
             "an angle · 0 puts them back · Esc cancels")
AXES3D_HINT = ("3D Axes (1/3): click the new origin on the ground or any 3D face/vertex · Esc cancels")
AXES_PREVIEW_ACTORS = ("axes_preview_red", "axes_preview_green", "axes_preview_blue", "axes_preview_label")


def orthonormal_frame(origin, x_dir, y_dir=None, z_dir=None):
    """Build a right-handed 3D orthonormal frame ``(origin, x_axis, y_axis, z_axis)`` as ``(3,)`` float arrays.

    *x_dir* becomes the unit Red axis; *y_dir* (if provided and not collinear) is Gram-Schmidt orthogonalized in-plane
    to become the unit Green axis; the Blue axis ``z_axis = x_axis × y_axis`` is derived automatically (right-handed).
    """
    o = np.asarray(origin, float).ravel()
    if o.size == 2:
        o = np.array([o[0], o[1], 0.0], float)
    elif o.size >= 3:
        o = o[:3].astype(float)
    else:
        raise ValueError("origin must have 2 or 3 coordinates")
    x = np.asarray(x_dir, float).ravel()[:3]
    nx = float(np.linalg.norm(x))
    if nx < 1e-9:
        raise ValueError("x_dir must be non-zero")
    x = x / nx
    y = None
    if y_dir is not None:
        yv = np.asarray(y_dir, float).ravel()[:3]
        yp = yv - float(np.dot(yv, x)) * x
        ny = float(np.linalg.norm(yp))
        if ny > 1e-8:
            y = yp / ny
    if y is None and z_dir is not None:
        zv = np.asarray(z_dir, float).ravel()[:3]
        yp = np.cross(zv, x)
        ny = float(np.linalg.norm(yp))
        if ny > 1e-8:
            y = yp / ny
    if y is None:
        ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.99 else np.array([0.0, 1.0, 0.0])
        y = np.cross(ref, x)
        y = y / float(np.linalg.norm(y))
    z = np.cross(x, y)
    z = z / float(np.linalg.norm(z))
    y = np.cross(z, x)
    y = y / float(np.linalg.norm(y))
    return o, x, y, z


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

    def set_axes_angle(self, angle: float, tilted: bool = False) -> None:
        if tilted:
            self._buttons[2].setText("Axes 3D")
            return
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
        _gui.STEP_HINTS.setdefault("axes3d", AXES3D_HINT)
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
    def draw_axes_3d(self) -> tuple:
        """Full 3D right-handed orthonormal drawing axes: ``(origin, x_axis, y_axis, z_axis)`` as ``(3,)`` arrays."""
        ax = getattr(self.project, "axes", None)
        if not isinstance(ax, dict):
            return (np.zeros(3, float), np.array([1.0, 0.0, 0.0]),
                    np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]))
        raw_o = np.asarray(ax.get("origin", (0.0, 0.0, 0.0)), float).ravel()
        o = np.array([raw_o[0], raw_o[1], raw_o[2] if raw_o.size >= 3 else 0.0], float)
        if "x_axis" in ax:
            try:
                return orthonormal_frame(o, ax["x_axis"], ax.get("y_axis"), ax.get("z_axis"))
            except ValueError:
                pass
        rad = math.radians(float(ax.get("angle", 0.0)))
        c, s = math.cos(rad), math.sin(rad)
        return o, np.array([c, s, 0.0]), np.array([-s, c, 0.0]), np.array([0.0, 0.0, 1.0])

    def draw_axes(self) -> tuple:
        """(angle in degrees counter-clockwise from the plan's X, origin (2,)) of the drawing axes."""
        ax = getattr(self.project, "axes", None) or {}
        if "angle" in ax:
            angle = float(ax["angle"])
        elif "x_axis" in ax:
            xv = np.asarray(ax["x_axis"], float)
            angle = rd.norm_angle(math.degrees(math.atan2(xv[1], xv[0]))) if np.hypot(xv[0], xv[1]) > 1e-9 else 0.0
        else:
            angle = 0.0
        return angle, np.asarray(ax.get("origin", (0.0, 0.0)), float)[:2]

    def axes_tilted(self) -> bool:
        """True when the 3D drawing axes plane is tilted away from horizontal (Blue Z != +world Z)."""
        _o, _x, _y, z = self.draw_axes_3d()
        return abs(float(z[2]) - 1.0) > 1e-5

    def axes_turned(self) -> bool:
        o, x, y, z = self.draw_axes_3d()
        return not (np.allclose(o, (0.0, 0.0, 0.0), atol=1e-9)
                    and np.allclose(x, (1.0, 0.0, 0.0), atol=1e-9)
                    and np.allclose(y, (0.0, 1.0, 0.0), atol=1e-9)
                    and np.allclose(z, (0.0, 0.0, 1.0), atol=1e-9))

    def set_draw_axes_3d(self, origin, x_axis, y_axis=None, z_axis=None) -> None:
        """Set the full 3D right-handed orthonormal drawing axes ``(origin, x_axis, y_axis, z_axis)``."""
        o, x, y, z = orthonormal_frame(origin, x_axis, y_axis, z_axis)
        a = rd.norm_angle(math.degrees(math.atan2(float(x[1]), float(x[0])))) if math.hypot(x[0], x[1]) > 1e-9 else 0.0
        if abs(a) < 1e-9:
            a = 0.0
        plain = (np.allclose(o, (0.0, 0.0, 0.0), atol=1e-9)
                 and np.allclose(x, (1.0, 0.0, 0.0), atol=1e-9)
                 and np.allclose(y, (0.0, 1.0, 0.0), atol=1e-9)
                 and np.allclose(z, (0.0, 0.0, 1.0), atol=1e-9))
        self.project.axes = None if plain else {
            "angle": float(a),
            "origin": [float(o[0]), float(o[1]), float(o[2])],
            "x_axis": [float(x[0]), float(x[1]), float(x[2])],
            "y_axis": [float(y[0]), float(y[1]), float(y[2])],
            "z_axis": [float(z[0]), float(z[1]), float(z[2])],
        }
        if hasattr(self.project, "_rev"):
            self.project._rev += 1  # the design has changed: it asks to be saved
        self._ground_key = None
        self.render_ground()
        if hasattr(self, "rect_chips"):
            self.rect_chips.set_axes_angle(a, tilted=self.axes_tilted())
        if hasattr(self, "_axis_held"):
            self._axis_held = None

    def set_draw_axes(self, angle, origin=None) -> None:
        """Turn the drawing axes to *angle* (degrees from the plan's X) about *origin* (kept when None).
        Also accepts ``set_draw_axes(origin, angle)`` when *angle* is a 2D/3D sequence and *origin* is a number."""
        if isinstance(angle, (tuple, list, np.ndarray)):
            origin, angle = angle, (0.0 if origin is None else float(origin))
        o_cur = self.draw_axes_3d()[0]
        if origin is None:
            o = o_cur
        else:
            raw_o = np.asarray(origin, float).ravel()
            o = np.array([raw_o[0], raw_o[1], raw_o[2] if raw_o.size >= 3 else 0.0], float)
        a = rd.norm_angle(float(angle))
        if abs(a) < 1e-9:
            a = 0.0
        rad = math.radians(a)
        c, s = math.cos(rad), math.sin(rad)
        self.set_draw_axes_3d(o, (c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0))

    def reset_axes(self) -> None:
        """Restore the drawing axes to world X / Y / Z at the world origin."""
        if getattr(self, "_su_state", None) and self._su_state.get("mode") in ("drawaxes", "axes3d"):
            self._su_state = None
            self._clear_axes_3d_preview()
        self.set_draw_axes_3d((0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))
        msg = "Drawing axes reset to world X / Y / Z"
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)

    def align_view(self, animate: bool = False) -> None:
        """Align the 3D camera orthogonally looking along ``-z_axis`` with ``+y_axis`` screen-up, centered on the
        current selection (or the active axes origin / model bounds)."""
        o, _x_ax, y_ax, z_ax = self.draw_axes_3d()
        view = self.main_view
        if view.kind != "3D":
            view.kind = "3D"
            self._build_view_bar()
            self.render_plan()
        bids, mids = self._selection() if hasattr(self, "_selection") else ([], [])
        if bids or mids:
            lo, hi = self._selection_bounds(bids, mids)
            c = (lo + hi) / 2.0
            size = max(float(np.max(hi - lo)), 4.0)
        else:
            b = np.asarray(self._content_bounds(), float)
            bc = (b[::2] + b[1::2]) / 2.0
            size = max(float(np.max(b[1::2] - b[::2])), 10.0)
            c = o.copy() if self.axes_turned() else bc
        dist = max(size * 2.5, 10.0)

        def _apply():
            cam = self._main_camera()
            cam.SetFocalPoint(float(c[0]), float(c[1]), float(c[2]))
            pos = c + z_ax * dist
            cam.SetPosition(float(pos[0]), float(pos[1]), float(pos[2]))
            cam.SetViewUp(float(y_ax[0]), float(y_ax[1]), float(y_ax[2]))
            cam.SetParallelProjection(bool(getattr(self, "parallel_3d", False)))
            if cam.GetParallelProjection():
                cam.SetParallelScale(max(size * 0.65, 1.0))
            view.renderer.ResetCameraClippingRange()
            view.fitted = True

        if animate and hasattr(self, "_animate_main_camera"):
            self._animate_main_camera(_apply, animate=True)
        else:
            _apply()
            self.plotter.render()
        msg = "View aligned to drawing axes"
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)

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
        """gui.render_ground: RGB 3D axes lines out of the drawing axes origin while axes are turned/placed."""
        for name in ("draw_axes_red", "draw_axes_green", "draw_axes_blue"):
            self.plotter.remove_actor(name, render=False)
        if not self.axes_turned():
            return
        o, red, green, blue = self.draw_axes_3d()
        if not self.axes_tilted() and abs(float(o[2])) < 1e-6:
            base = np.array([o[0], o[1], z + 0.03], float)
        else:
            base = o + blue * 0.02
        for name, d, colour in (("draw_axes_red", red, GUIDE_COLOURS["x"]),
                                ("draw_axes_green", green, GUIDE_COLOURS["y"]),
                                ("draw_axes_blue", blue, GUIDE_COLOURS["z"])):
            line = np.array([base, base + d * 10.0])
            self.plotter.add_mesh(_lines([line]), color=colour, line_width=3, pickable=False, name=name,
                                  reset_camera=False, lighting=False, render=False)

    def _grid_lines(self, cx, cy, size, step):
        """gui.render_ground: the ground grid's lines, turned with the axes."""
        angle, origin = self.draw_axes()
        return rd.grid_lines((cx, cy), size, step, angle, origin)

    # ------------------------------------------------------------------ red / green inference, Ortho, arrow keys
    def _turned_along_axis(self, xy, base) -> np.ndarray:
        """ui/cadtools._along_axis on turned axes: nearly along the red or green axis from *base* snaps onto it."""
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

    def _turned_ortho(self, base, xy):
        """ui/cadtools._ortho_xy on turned axes: along the red or green axis through *base*, whichever is nearer."""
        angle, _o = self.draw_axes()
        b = np.asarray(base, float)[:2]
        uv = rd.to_axes(xy, angle, b)
        uv = (uv[0], 0.0) if abs(uv[0]) >= abs(uv[1]) else (0.0, uv[1])
        return rd.from_axes(uv, angle, b)

    def _turned_axis_line(self, base, xy, axis):
        """ui/cadtools._on_axis_line on turned axes: an arrow key's lock on the red ("x") or green ("y") line."""
        angle, _o = self.draw_axes()
        b = np.asarray(base, float)[:2]
        uv = rd.to_axes(xy, angle, b)
        return rd.from_axes((uv[0], 0.0) if axis == "x" else (0.0, uv[1]), angle, b)

    # ------------------------------------------------------------------ Rectangle (R): square to the axes or an edge
    def _rect_line_up(self, xy, hint) -> str:
        """ui/freerect._rect_started, the first corner: lined up with the outline edge it is on (when that edge is
        turned from the axes), else square to the axes. Returns the hint."""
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

    def _rect_is_turned(self) -> bool:
        """The Rectangle under way is square to turned axes or to the edge it started on (ui/freerect.py asks)."""
        return self._rect_angle is not None or self.axes_turned()

    def _turned_rect_poly(self, xy):
        """ui/freerect._rect_poly: the rectangle from the first point to *xy*, square to the axes or the edge."""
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

    def _turned_rect_typed_size(self, text):
        """ui/freerect._rect_typed_size, turned: ``20,40`` after the first corner is the width along the red axis (or
        the edge it lines up with) and the height along the green, out the way the mouse is (minus turns a side
        round); from the centre: the whole size."""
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

    def _rrect_inferred(self, x, y, base, p):
        """ui/sketchup_tools._plan_point, the Any angle's first side: *p* is snapped already (corners, edges, Ortho,
        arrow keys, the red / green axis, else the grid); unless it snapped, it goes parallel to a nearby edge or
        square to it (SketchUp's inference). Other points stay as they are."""
        st = getattr(self, "_su_state", None)
        if not (self.click_mode == "rrect" and base is not None and st is not None and st.get("mode") == "rrect"
                and len(st["pts"]) == 1):
            return p
        self._rr_infer = None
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

    def _rrect_side_done(self):
        """ui/sketchup_tools._rrect_point: the first side is down; its guide goes."""
        self._rr_infer = None
        self._clear_rect_guide()

    def _side_angle(self, d) -> float:
        """Degrees of plan direction *d* from the red axis (counter-clockwise)."""
        return rd.norm_angle(math.degrees(math.atan2(d[1], d[0])) - self.draw_axes()[0])

    def _rrect_side_label(self, d) -> str:
        """ui/sketchup_tools._rrect_preview: the first side's label, its angle from the red axis and what it follows."""
        label = f"{np.linalg.norm(d):.2f} m at {self._side_angle(d):.1f}°"
        if self._rr_infer is not None:
            label += f" · {GUIDE_WORDS[self._rr_infer[0]]}"
        return label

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

    # ------------------------------------------------------------------ Turn axes / 3D Axes Tool (AXES)
    def _axes_3d_point(self, x, y, base=None):
        """Pick a 3D point for the Axes tool: snaps to 3D building/roof vertices & faces first, else ground.
        Returns ``(point_3d, is_3d_surface, surface_normal_or_None)``."""
        hit = self._model_hit(x, y) if (hasattr(self, "_model_hit") and not self._in_plan(x, y)) else None
        if hit is not None and not (hasattr(self, "_is_ground_model_hit") and self._is_ground_model_hit(hit)):
            raw_pt = hit.get("pos") if hit.get("pos") is not None else hit.get("point")
            if raw_pt is None:
                raw_pt = self._ground_point(x, y)
            if raw_pt is None:
                return None, False, None
            pt = np.asarray(raw_pt, float)[:3]
            normal = np.asarray(hit["normal"], float)[:3] if hit.get("normal") is not None else None
            if normal is not None and np.linalg.norm(normal) > 1e-9:
                normal = normal / float(np.linalg.norm(normal))
            else:
                normal = None
            tol = max(0.35, float(self._pick_tolerance((x, y))) * 1.5) if hasattr(self, "_pick_tolerance") else 0.5
            bid = hit.get("bid")
            if bid is not None:
                b = self.project.building(bid)
                if b is not None:
                    verts = []
                    from ..project import _solid_of

                    s = _solid_of(b)
                    if s is not None and len(s.vertices):
                        verts.append(np.asarray(s.vertices, float))
                    if b.roof is not None and b.roof.solid is not None and len(b.roof.solid.vertices):
                        verts.append(np.asarray(b.roof.solid.vertices, float))
                    if verts:
                        V = np.vstack(verts)
                        dists = np.linalg.norm(V - pt, axis=1)
                        k = int(np.argmin(dists))
                        if dists[k] <= tol:
                            pt = V[k].copy()
            return pt, True, normal
        p = self._plan_point(x, y, base) if hasattr(self, "_plan_point") else self._ground_point(x, y)
        if p is None:
            return None, False, None
        return np.asarray(p, float)[:3], False, None

    def _clear_axes_3d_preview(self) -> None:
        for name in AXES_PREVIEW_ACTORS:
            if hasattr(self, "plotter") and name in self.plotter.actors:
                self.plotter.remove_actor(name, render=False)

    def _show_axes_3d_preview(self, origin, x_ax, y_ax, z_ax, reach: float, label: str = "") -> None:
        o = np.asarray(origin, float)[:3]
        x_ax = np.asarray(x_ax, float)[:3]
        y_ax = np.asarray(y_ax, float)[:3]
        z_ax = np.asarray(z_ax, float)[:3]
        L = max(float(reach), 3.0)
        for name, d, colour, scale in (
            ("axes_preview_red", x_ax, GUIDE_COLOURS["x"], L),
            ("axes_preview_green", y_ax, GUIDE_COLOURS["y"], L * 0.8),
            ("axes_preview_blue", z_ax, GUIDE_COLOURS["z"], L * 0.6),
        ):
            self.plotter.add_mesh(_lines([np.array([o, o + d * scale])]), color=colour, line_width=3,
                                  pickable=False, name=name, reset_camera=False, lighting=False, render=False)
        if label:
            try:
                self.plotter.add_point_labels(
                    np.array([o + x_ax * L], float),
                    [label],
                    name="axes_preview_label",
                    font_size=11,
                    text_color="white",
                    shape_color="#1f2937",
                    shape_opacity=0.88,
                    show_points=False,
                    always_visible=True,
                    reset_camera=False,
                    render=False,
                )
            except Exception:
                pass
        else:
            self.plotter.remove_actor("axes_preview_label", render=False)
        self.plotter.render()

    def _draw_axes_click(self, x, y) -> bool:
        mode = self.click_mode if self.click_mode in ("drawaxes", "axes3d") else "drawaxes"
        st = self._su_state
        if st is None or st.get("mode") != mode:
            p, is_3d, normal = self._axes_3d_point(x, y)
            if p is None:
                return False
            self._su_state = {"mode": mode, "pts": [p], "is_3d": is_3d, "normal": normal}
            if mode == "axes3d" or is_3d:
                self._hint("3D Axes (2/3): click a point along the Red (X) axis (3D faces/vertices snap) · Esc cancels")
            else:
                self._hint("Turn axes: click a point along the new red axis, or type its angle · Esc cancels")
            return True
        pts = st["pts"]
        o = pts[0]
        if len(pts) == 1:
            q, is_3d_q, normal_q = self._axes_3d_point(x, y, o)
            if q is None:
                return False
            dx = q - o
            if float(np.linalg.norm(dx)) < 1e-6:
                return False
            # Preserve legacy 2-click flat-ground Turn axes workflow in drawaxes mode
            if mode == "drawaxes" and not st.get("is_3d") and not is_3d_q and abs(float(dx[2])) <= 1e-4:
                angle = rd.axes_from_points(o, q)
                if angle is None:
                    return False
                return self._axes_done(angle, o[:2])
            x_axis = dx / float(np.linalg.norm(dx))
            st["pts"] = [o, q]
            st["x_axis"] = x_axis
            if st.get("normal") is None and normal_q is not None:
                st["normal"] = normal_q
            self._hint("3D Axes (3/3): click a point for the Green (Y) axis (Blue Z derives automatically) · Esc cancels")
            return True
        # Click 3: Green (Y) direction -> orthogonalize in-plane & derive Blue (Z) = X × Y
        r, _is_3d_r, _normal_r = self._axes_3d_point(x, y, o)
        if r is None:
            return False
        x_axis = st["x_axis"]
        dy = r - o
        yp = dy - float(np.dot(dy, x_axis)) * x_axis
        if float(np.linalg.norm(yp)) < 1e-6:
            return False
        o3, x3, y3, z3 = orthonormal_frame(o, x_axis, dy)
        return self._axes_done_3d(o3, x3, y3, z3, next_mode="select" if mode == "axes3d" else "rect")

    def _axes_done_3d(self, origin, x_axis, y_axis, z_axis, next_mode="select") -> bool:
        self._su_state = None
        self._clear_axes_3d_preview()
        self._cancel_drawing()
        self.set_draw_axes_3d(origin, x_axis, y_axis, z_axis)
        a = self.draw_axes()[0]
        if not self.axes_turned():
            msg = "The drawing axes are back to normal"
        elif self.axes_tilted():
            tilt = math.degrees(math.acos(min(max(float(z_axis[2]), -1.0), 1.0)))
            msg = f"3D drawing axes placed (tilted {tilt:.1f}°) · right-click > Axes > Align View or Reset Axes"
        else:
            msg = f"Drawing axes turned {a:.1f}° · the Rectangle and the grid follow them · AXES 0 puts them back"
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)
        self.set_mode(next_mode)
        self._hint(msg)
        return True

    def _axes_done(self, angle, origin=None) -> bool:
        self._su_state = None
        self._clear_axes_3d_preview()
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
        mode = self.click_mode
        if mode not in ("drawaxes", "axes3d"):
            return
        st = self._su_state
        if st is None or st.get("mode") != mode:
            if mode == "axes3d":
                p, _is_3d, normal = self._axes_3d_point(x, y)
                if p is not None:
                    if normal is not None:
                        ref = np.array([1.0, 0.0, 0.0]) if abs(normal[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
                        x_tmp = np.cross(ref, normal)
                        o3, x3, y3, z3 = orthonormal_frame(p, x_tmp, z_dir=normal)
                    else:
                        o3, x3, y3, z3 = p, np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0])
                    self._show_axes_3d_preview(o3, x3, y3, z3, 4.0, "origin")
            return
        pts = st["pts"]
        o = pts[0]
        if len(pts) == 1:
            q, is_3d_q, normal_q = self._axes_3d_point(x, y, o)
            if q is None:
                return
            dx = q - o
            dist = float(np.linalg.norm(dx))
            if dist < 1e-6:
                return
            normal = st.get("normal") if st.get("normal") is not None else normal_q
            if mode == "drawaxes" and not st.get("is_3d") and not is_3d_q and abs(float(dx[2])) <= 1e-4:
                angle = rd.axes_from_points(o, q)
                if angle is None:
                    return
                rad = math.radians(angle)
                c, s = math.cos(rad), math.sin(rad)
                o3 = np.array([o[0], o[1], o[2] + 0.05], float)
                self._show_axes_3d_preview(o3, (c, s, 0.0), (-s, c, 0.0), (0.0, 0.0, 1.0),
                                           max(3.0, dist), f"red axis {angle:.1f}°")
            else:
                o3, x3, y3, z3 = orthonormal_frame(o, dx, z_dir=normal)
                self._show_axes_3d_preview(o3, x3, y3, z3, max(3.0, dist), f"Red X ({dist:.2f} m)")
            return
        r, _is_3d_r, _normal_r = self._axes_3d_point(x, y, o)
        if r is None:
            return
        x_axis = st["x_axis"]
        dy = r - o
        yp = dy - float(np.dot(dy, x_axis)) * x_axis
        if float(np.linalg.norm(yp)) < 1e-6:
            return
        o3, x3, y3, z3 = orthonormal_frame(o, x_axis, dy)
        tilt = math.degrees(math.acos(min(max(float(z3[2]), -1.0), 1.0)))
        self._show_axes_3d_preview(o3, x3, y3, z3, max(3.0, float(np.linalg.norm(dy))),
                                   f"Green Y · Blue Z tilt {tilt:.1f}°")

    def _draw_axes_typed(self, text) -> bool:
        t = text.strip().lower().rstrip("°")
        if t in ("reset", "r", "world", "w"):
            return self._axes_done(0.0, (0.0, 0.0))
        if t in ("align", "alignview", "view"):
            self.align_view()
            return True
        if t in ("3d", "axes3d"):
            self.set_mode("axes3d")
            return True
        try:
            angle = cad.parse_angle(t)
        except Exception:
            return False
        st = self._su_state
        origin = st["pts"][0][:2] if st is not None and st.get("mode") in ("drawaxes", "axes3d") else None
        if abs(rd.norm_angle(angle)) < 1e-9 and origin is None:
            origin = (0.0, 0.0)  # 0 alone: the plain axes again
        return self._axes_done(angle, origin)

    def _cmd_axes(self, rest=None):
        """AXES: turn the drawing axes by clicks; AXES 30 turns them 30°, AXES 0/RESET puts them back, AXES 3D starts 3D Axes."""
        if rest:
            if not self._draw_axes_typed(rest):
                self.cmd_bar.log("Type an angle in degrees (AXES 30), AXES 3D, AXES ALIGN, or AXES RESET / 0")
            return
        self.set_mode("drawaxes")
        self.cmd_bar.log("Turn axes: click the origin, then a point along the new red axis, or type an angle")

    def _cmd_axes3d(self, rest=None):
        """AXES3D: 3-click 3D RGB Axes placement tool (origin, Red X, Green Y -> Blue Z)."""
        self.set_mode("axes3d")
        self.cmd_bar.log("3D Axes: click origin, then Red (X), then Green (Y)")

    def _cmd_resetaxes(self, rest=None):
        """RESETAXES: restore world X/Y/Z axes at the origin."""
        self.reset_axes()

    def _cmd_alignview(self, rest=None):
        """ALIGNVIEW: align camera looking along -Z of current drawing axes with +Y screen-up."""
        self.align_view()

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
            chips.set_axes_angle(self.draw_axes()[0], tilted=self.axes_tilted())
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

    def _rect_axes_mode_changed(self, mode):
        """ui/sketchup_tools._su_tools_mode_changed: a new tool drops the lined-up edge and the guides."""
        self._rect_edge = self._rect_angle = self._rr_infer = None
        self._clear_rect_guide()
        self._clear_axes_3d_preview()
        if mode == "drawaxes":
            self._hint(AXES_HINT)
            act = getattr(self, "tool_actions", {}).get("rect")
            if act is not None:
                act.setChecked(True)  # the Rectangle stays lit on the rail
        elif mode == "axes3d":
            self._hint(AXES3D_HINT)
        self._sync_rect_chips()

    def _rect_axes_move(self, x, y) -> bool:
        """ui/sketchup_tools._su_tools_move: Turn axes / 3D Axes follows the mouse (True: nothing else to do); the
        Rectangle lights the edge it lines up with."""
        mode = self.click_mode
        if mode in ("drawaxes", "axes3d"):
            self._draw_axes_preview(x, y)
            return True
        if mode in ("rect", "rrect") and not self._in_plan(x, y):
            self._remember_hovered_edge(x, y)
        if mode == "rect":
            if self._draw_pts and self._rect_edge is not None:
                z = self.project.ground_z() + 0.05
                e = np.asarray(self._rect_edge, float).reshape(2, 2)
                self._show_rect_guide(e[0], e[1], z, edge=self._rect_edge, kind="parallel")
            else:
                self._clear_rect_guide()
        return False

    def _rect_axes_typed(self, text) -> bool:
        """ui/sketchup_tools._su_typed: an angle (or reset) typed while turning the axes."""
        return self.click_mode in ("drawaxes", "axes3d") and self._draw_axes_typed(text)


def _lines(lines):
    from ..gui import lines_mesh

    return lines_mesh(lines)
