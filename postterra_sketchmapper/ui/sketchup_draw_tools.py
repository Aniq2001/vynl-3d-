"""SketchUp's remaining Large Tool Set drawing tools: Freehand, Center-Point Arc, and Pie (a mixin for MainWindow).

* **Freehand** (``mode == "freehand"``): press and drag to sketch a smooth freehand stroke (or click points and press
  Enter to close). On the ground it simplifies jitter with Ramer-Douglas-Peucker, closes into a valid polygon and
  makes a flat face (a block when ``New height`` is set) in one undo step; on a wall or roof face it splits the face edge-to-edge or
  draws a freehand shape on the face. Type a tolerance (e.g. ``0.05`` or ``10cm``) to adjust simplification.
* **Arc** (``mode == "arc_center"``, Center-Point Arc): click the centre, click (or type) the radius/start point, then
  click (or type) the sweep angle in degrees (``90``, ``180``, ``-45``). On the ground the arc hands off to the
  Polygon outline so you can close into a curved-wall building on Enter; on a wall or roof face it splits edge-to-edge
  or draws an arc shape. Type ``24s`` any time for the segment count.
* **Pie** (``mode == "pie"``, Center-Point Pie / Sector): click the centre, click (or type) the radius/start point,
  then click (or type) the sweep angle (``90``, ``120``, ``270``). On the ground it immediately closes
  ``[centre, start, ...arc...]`` into a flat wedge (a block when ``New height`` is set) in one undo step; on a wall or roof face
  it draws a closed sector shape on the face. Type ``24s`` for the segment count.

Hooks for ``gui.py`` (every method is prefixed ``_su_draw_`` / ``commit_`` so zero name clashes with any other
MainWindow mixin, verified by ``tests/test_window_parts.py``):
``_init_su_draw_tools``, ``_su_draw_press``, ``_su_draw_move``, ``_su_draw_release``, ``_su_draw_click``,
``_su_draw_typed``, ``_su_draw_cancel``, ``_su_draw_finish``.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtGui
from shapely.geometry import MultiPolygon, Polygon

from .. import cad
from ..modeling import arc_steps
from .sketchup_tools import parse_angle
from .su_keys import parse_radius, parse_segments

SU_DRAW_MODES = ("freehand", "arc_center", "pie")
MAX_PIECES = 720
DEFAULT_FREEHAND_TOL = 0.08
_FREEHAND_MIN_STEP = 0.02
_FREEHAND_CLOSE_DIST = 0.25
_CLICK_DRAG_PX = 4

FREEHAND_LABEL = "Freehand"
ARC_CENTER_LABEL = "Arc"
PIE_LABEL = "Pie"

FREEHAND_HINT = (
    "Freehand: press and drag to sketch (or click points and press Enter to close) · on the ground makes a flat face "
    "that Push/Pull (P) pulls up; on a wall splits edge-to-edge or draws a shape · type a tolerance (e.g. 0.05) · Esc cancels"
)
ARC_CENTER_HINT = (
    "Arc: click the centre, click or type the radius, then click or type the sweep angle (90, -45) · on the ground "
    "continues as a Polygon outline (Enter closes it); on a wall splits or draws a shape · 24s: 24 pieces"
)
PIE_HINT = (
    "Pie: click the centre, click or type the radius, then click or type the sweep angle (90, 120, 270) · closes "
    "into a wedge building on the ground or a sector shape on a face · 24s: 24 pieces"
)

FREEHAND_INSTRUCTOR = (
    "Draw irregular freehand curves and closed shapes (SketchUp's Freehand).",
    [
        "Press and drag on the ground to sketch a loop, then release: a flat face. Push/Pull (P) pulls it up.",
        "Or click individual points and press Enter (or click the first point) to close.",
        "On a wall or roof: drag edge-to-edge to split the face, or sketch inside to draw a Push/Pull shape.",
    ],
    ["0.05 / 10cm: smoothing tolerance", "Enter: close & finish", "Esc: cancel"],
)
ARC_CENTER_INSTRUCTOR = (
    "Draw a circular arc from its centre, radius and sweep angle (SketchUp's Arc).",
    [
        "Click the centre point on the ground, a wall or a roof.",
        "Click the start point (or type the radius).",
        "Click the end point (or type the sweep angle in degrees, e.g. 90, 180, -45).",
        "On the ground: click more corners or press Enter to close into a building.",
        "On a wall or roof: edge-to-edge splits the face; inside draws an arc shape.",
    ],
    ["24s: 24 arc segments", "90 / -45: sweep angle", "Esc: cancel"],
)
PIE_INSTRUCTOR = (
    "Draw a closed circular wedge / pie sector from its centre (SketchUp's Pie).",
    [
        "Click the centre point on the ground, a wall or a roof.",
        "Click the start point (or type the radius).",
        "Click the end point (or type the sweep angle, e.g. 90, 120, 270).",
        "On the ground it makes a flat wedge that Push/Pull (P) pulls up; on a face it draws a sector shape.",
    ],
    ["24s: 24 arc segments", "90 / 270: sweep angle", "Esc: cancel"],
)

SU_DRAW_LABELS = {"freehand": FREEHAND_LABEL, "arc_center": ARC_CENTER_LABEL, "pie": PIE_LABEL}
SU_DRAW_HINTS = {"freehand": FREEHAND_HINT, "arc_center": ARC_CENTER_HINT, "pie": PIE_HINT}
SU_DRAW_INSTRUCTOR = {
    "freehand": FREEHAND_INSTRUCTOR,
    "arc_center": ARC_CENTER_INSTRUCTOR,
    "pie": PIE_INSTRUCTOR,
}
SU_DRAW_ICONS = {"freehand": "su-freehand", "arc_center": "su-arc", "pie": "su-pie"}


# ---------------------------------------------------------------------------------------------- pure geometry helpers
def _as3(p) -> np.ndarray:
    """Convert a 2D or 3D point-like sequence to a (3,) float64 numpy array."""
    a = np.asarray(p, float).ravel()
    if a.size < 2:
        raise ValueError("Point must have at least 2 coordinates.")
    if a.size == 2:
        return np.array([a[0], a[1], 0.0], dtype=float)
    return a[:3].astype(float, copy=True)


def _unit_normal(normal) -> np.ndarray:
    n = _as3(normal)
    nn = float(np.linalg.norm(n))
    return n / nn if nn > 1e-12 else np.array([0.0, 0.0, 1.0], dtype=float)


def _plane_fallback_axis(k: np.ndarray) -> np.ndarray:
    """A unit vector perpendicular to unit normal *k*."""
    ref = np.array([1.0, 0.0, 0.0]) if abs(k[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    v = ref - float(ref @ k) * k
    return v / max(float(np.linalg.norm(v)), 1e-12)


def simplify_freehand_points(pts, tol: float = 0.08) -> np.ndarray:
    """Ramer-Douglas-Peucker simplification (2D or 3D) removing hand jitter while preserving crisp curves.

    Uses clamped point-to-segment distances iteratively so closed loops (first == last) and very long mouse drags
    simplify cleanly without recursion limits.
    """
    arr = np.asarray(pts, dtype=float)
    if arr.size == 0:
        return arr.copy()
    if arr.ndim != 2 or len(arr) <= 2 or tol <= 0.0:
        return arr.copy()
    n = len(arr)
    keep = np.zeros(n, dtype=bool)
    keep[0] = True
    keep[-1] = True
    tol_sq = float(tol) * float(tol)
    stack = [(0, n - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a = arr[i]
        b = arr[j]
        ab = b - a
        ab_sq = float(ab @ ab)
        seg = arr[i + 1 : j]
        diff = seg - a
        if ab_sq <= 1e-24:
            d_sq = np.einsum("ij,ij->i", diff, diff)
        else:
            t = np.clip((diff @ ab) / ab_sq, 0.0, 1.0)
            proj = diff - t[:, None] * ab
            d_sq = np.einsum("ij,ij->i", proj, proj)
        idx = int(np.argmax(d_sq))
        if float(d_sq[idx]) > tol_sq:
            split = i + 1 + idx
            keep[split] = True
            stack.append((i, split))
            stack.append((split, j))
    return arr[keep].copy()


def center_arc_points(centre, start, end_or_angle, *, normal=(0, 0, 1), pieces=None, per_turn: int = 24):
    """Compute points along a circular arc centred at *centre*, starting at *start* (radius = ``||start - centre||``
    in the plane perpendicular to *normal*), sweeping to *end_or_angle* (a 3D/2D point or a signed sweep angle in
    degrees).

    Returns ``(pts, radius, sweep_deg)`` where ``pts`` is an ``(M, 3)`` array starting at *start*.
    """
    c = _as3(centre)
    s = _as3(start)
    k = _unit_normal(normal)
    v0 = s - c
    u0 = v0 - float(v0 @ k) * k
    radius = float(np.linalg.norm(u0))
    if radius < 1e-9:
        raise ValueError("Arc centre and start point must be distinct.")
    e1 = u0 / radius
    e2 = np.cross(k, e1)
    c_plane = s - u0

    if isinstance(end_or_angle, (int, float, np.integer, np.floating)) and not isinstance(end_or_angle, bool):
        sweep_deg = max(-360.0, min(360.0, float(end_or_angle)))
        sweep_rad = math.radians(sweep_deg)
    else:
        e = _as3(end_or_angle)
        v1 = e - c
        u1 = v1 - float(v1 @ k) * k
        if float(np.linalg.norm(u1)) < 1e-9:
            sweep_rad = 0.0
        else:
            sweep_rad = math.atan2(float(u1 @ e2), float(u1 @ e1))
        sweep_deg = math.degrees(sweep_rad)

    if abs(sweep_rad) < 1e-9:
        return np.array([s], dtype=float), float(radius), 0.0

    steps = int(pieces) if pieces else arc_steps(abs(sweep_rad), per_turn)
    steps = max(1, min(steps, MAX_PIECES))
    ang = np.linspace(0.0, sweep_rad, steps + 1)
    pts = c_plane + radius * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
    pts[0] = s
    return pts, float(radius), float(sweep_deg)


def pie_sector_points(centre, start, end_or_angle, *, normal=(0, 0, 1), pieces=None, per_turn: int = 24):
    """Compute closed sector / pie polygon points ``[centre, start, ...arc..., centre]`` in the plane perpendicular
    to *normal*.

    Returns ``(pts, radius, sweep_deg)`` where ``pts`` is an ``(M, 3)`` closed ring array.
    """
    arc_pts, radius, sweep_deg = center_arc_points(
        centre, start, end_or_angle, normal=normal, pieces=pieces, per_turn=per_turn
    )
    c = _as3(centre)
    s = _as3(start)
    k = _unit_normal(normal)
    c_plane = c + float((s - c) @ k) * k
    ring = np.vstack([c_plane[None, :], arc_pts, c_plane[None, :]])
    return ring, float(radius), float(sweep_deg)


def _unwrap_sweep_deg(centre, start, cur, normal, prev_sweep_deg) -> float | None:
    """Signed sweep angle in degrees from *start* to *cur* about *centre* / *normal*, continuously unwrapped from
    *prev_sweep_deg* so interactive sweeping passes smoothly beyond ±180° up to ±360°."""
    c, s, q = _as3(centre), _as3(start), _as3(cur)
    k = _unit_normal(normal)
    u0 = (s - c) - float((s - c) @ k) * k
    r0 = float(np.linalg.norm(u0))
    if r0 < 1e-9:
        return None
    e1 = u0 / r0
    e2 = np.cross(k, e1)
    u1 = (q - c) - float((q - c) @ k) * k
    if float(np.linalg.norm(u1)) < 1e-6:
        return prev_sweep_deg
    raw = math.degrees(math.atan2(float(u1 @ e2), float(u1 @ e1)))
    if prev_sweep_deg is None:
        return raw
    delta = raw - float(prev_sweep_deg)
    while delta > 180.0:
        delta -= 360.0
    while delta < -180.0:
        delta += 360.0
    return max(-360.0, min(360.0, float(prev_sweep_deg) + delta))


def _dashed_polyline(pts: np.ndarray, dash_frac: float = 0.65) -> list[np.ndarray]:
    """Turn a 3D polyline into a list of crisp dashed segments for VTK preview rendering."""
    arr = np.asarray(pts, dtype=float)
    if len(arr) < 2:
        return []
    segs: list[np.ndarray] = []
    sub = 4 if len(arr) <= 3 else 1
    for i in range(len(arr) - 1):
        a, b = arr[i], arr[i + 1]
        for s in range(sub):
            p0 = a + (b - a) * (s / sub)
            p1 = a + (b - a) * ((s + dash_frac) / sub)
            segs.append(np.vstack([p0, p1]))
    return segs


def _clean_polygon_2d(pts_xy) -> Polygon | None:
    """Build a valid simple CCW Shapely Polygon of area >= 0.01 m² from 2D coordinates, or None."""
    arr = np.asarray(pts_xy, dtype=float)
    if arr.ndim != 2 or len(arr) < 3:
        return None
    xy = arr[:, :2]
    poly = Polygon(xy)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, MultiPolygon):
        valid = [g for g in poly.geoms if isinstance(g, Polygon) and not g.is_empty]
        if not valid:
            return None
        poly = max(valid, key=lambda g: g.area)
    if not isinstance(poly, Polygon) or poly.is_empty or poly.area < 0.01:
        return None
    if not poly.exterior.is_ccw:
        poly = Polygon(list(poly.exterior.coords)[::-1])
    return poly


# ---------------------------------------------------------------------------------------------- MainWindow mixin
class SketchUpDrawTools:
    """Mixed into MainWindow for SketchUp's Freehand, Center-Point Arc, and Pie drawing tools."""

    def _init_su_draw_tools(self):
        from .. import gui as _gui
        from . import tray as _tray

        self._su_draw_pieces = None  # typed 24s: arc/pie segment count
        self._su_draw_freehand_tol = DEFAULT_FREEHAND_TOL  # typed simplify tolerance in metres
        self._su_freehand_pts = None  # active drag stroke points (list of 3D arrays)

        for mode in SU_DRAW_MODES:
            _gui.STEP_HINTS[mode] = SU_DRAW_HINTS[mode]
            _tray.INSTRUCTOR.setdefault(mode, SU_DRAW_INSTRUCTOR[mode])
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **SU_DRAW_LABELS)

        group = self.tool_actions["select"].actionGroup()
        created = {}
        for mode in SU_DRAW_MODES:
            label = SU_DRAW_LABELS[mode]
            hint = SU_DRAW_HINTS[mode]
            act = QtGui.QAction(label, self, checkable=True, toolTip=f"{label} · {hint}")
            act.setProperty("tablerIcon", SU_DRAW_ICONS[mode])
            act.triggered.connect(lambda _=False, m=mode: self._tool_chosen(m))
            if group is not None:
                group.addAction(act)
            self.tool_actions[mode] = act
            created[mode] = act

        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        tools = menus.get("Tools")
        if tools is not None:
            # Insert Freehand right after Line, and Arc + Pie right after 3 Point Arc (keeps Circle -> 3 Point Arc order)
            self._su_draw_insert_after(tools, self.tool_actions.get("line"), [created["freehand"]])
            anchor = self.tool_actions.get("arc3") or self.tool_actions.get("circle")
            self._su_draw_insert_after(tools, anchor, [created["arc_center"], created["pie"]])

    @staticmethod
    def _su_draw_insert_after(menu, anchor, actions):
        acts = menu.actions()
        idx = acts.index(anchor) if anchor in acts else -1
        before = acts[idx + 1] if 0 <= idx < len(acts) - 1 else None
        for act in actions:
            if before is not None:
                menu.insertAction(before, act)
            else:
                menu.addAction(act)

    # ------------------------------------------------------------------ command triggers
    def _cmd_freehand(self):
        self.tool_actions["freehand"].trigger()

    def _cmd_arc_center(self):
        self.tool_actions["arc_center"].trigger()

    def _cmd_pie(self):
        self.tool_actions["pie"].trigger()

    # ------------------------------------------------------------------ internal state & picking
    def _su_draw_per_turn(self) -> int:
        box = getattr(self, "circle_sides", None)
        return int(box.value()) if box is not None else 24

    def _su_draw_state(self, mode=None):
        st = getattr(self, "_su_state", None)
        if st is None:
            return None
        m = st.get("mode")
        if mode is None:
            return st if m in SU_DRAW_MODES else None
        return st if m == mode else None

    def _su_draw_pick_initial(self, x, y):
        """Pick initial point on a wall/roof face or the ground: returns ``(point, face_dict, kind)``."""
        fd = None if self._in_plan(x, y) else self._face_under(x, y)
        if fd is not None:
            p = self._on_face_plane(x, y, fd)
            q, kind = self._line_point(fd, fd["pos"] if p is None else p, None)
            if q is None:
                return None, None, None
            return np.asarray(q, float), fd, kind
        q = self._plan_point(x, y)
        if q is None:
            return None, None, None
        return np.asarray(q, float), None, None

    def _su_draw_where(self, x, y, st, base=None):
        """Pick subsequent point on the face *st* started on or the ground: returns ``(point, kind)``."""
        fd = st["face"]
        if fd is not None:
            p = self._on_face_plane(x, y, fd)
            if p is None:
                return None, None
            q, kind = self._line_point(fd, p, base)
            return (None, None) if q is None else (np.asarray(q, float), kind)
        q = self._plan_point(x, y, base)
        return (None, None) if q is None else (np.asarray(q, float), None)

    def _su_draw_lift(self, fd) -> np.ndarray:
        if fd is not None:
            return _unit_normal(fd["normal"]) * 0.02
        base_z = float(self.project.ground_z()) if hasattr(self, "project") else 0.0
        z = self._ground_overlay_z(base_z, 0.002) if hasattr(self, "_ground_overlay_z") else base_z + 0.002
        return np.array([0.0, 0.0, max(0.002, z - base_z)], dtype=float)

    def _su_draw_log(self, msg: str):
        bar = getattr(self, "cmd_bar", None)
        if bar is not None:
            bar.log(msg)

    def _su_draw_commit_polygon(self, poly: Polygon | None, label: str) -> int | None:
        """*poly* as a flat face on the ground, or a building when New height is set, in 1 undo step. Returns the
        model id of the face or the building id, or None."""
        if poly is None:
            self._hint(f"{label}: shape is too small or self-intersecting · try again")
            return None
        if not self._create_building(poly):
            return None
        if not self.new_h.value():  # a flat face
            self._su_draw_log(f"{label}: flat face ({poly.area:,.1f} m²)")
            return self.project.models[-1].id if self.project.models else 0
        bid = self.project.buildings[-1].id if self.project.buildings else None
        if bid is not None:
            self._su_draw_log(f"{label}: Building #{bid} ({poly.area:,.1f} m²)")
        return bid

    # ------------------------------------------------------------------ programmatic commit helpers
    def commit_freehand(self, pts_xy, *, tol=None) -> int | None:
        """Simplify 2D/3D ground points with Ramer-Douglas-Peucker, close into a valid polygon, and make a flat
        face (or a building of ``New height``) in 1 undo step. Returns its id or None."""
        arr = np.asarray(pts_xy, dtype=float)
        if arr.ndim != 2 or len(arr) < 3:
            self._hint("Freehand: need at least 3 points to form a building · try again")
            return None
        use_tol = float(self._su_draw_freehand_tol if tol is None else tol)
        xy = arr[:, :2]
        simp = simplify_freehand_points(xy, tol=use_tol)
        if len(simp) < 3:
            simp = xy
        poly = _clean_polygon_2d(simp)
        if poly is None and len(simp) != len(xy):
            poly = _clean_polygon_2d(xy)
        self._su_state = None
        self._su_freehand_pts = None
        self._cancel_drawing()
        return self._su_draw_commit_polygon(poly, "Freehand")

    def commit_center_arc(self, centre, start, sweep_deg, *, pieces=None) -> int | None:
        """Build and commit a ground 3D building bounded by the centre-point arc and its closing chord in 1 undo step.
        Returns the new building id or None."""
        use_pieces = self._su_draw_pieces if pieces is None else pieces
        try:
            arc_pts, r, sweep = center_arc_points(
                centre, start, float(sweep_deg), normal=(0.0, 0.0, 1.0), pieces=use_pieces,
                per_turn=self._su_draw_per_turn()
            )
        except ValueError as exc:
            self._hint(str(exc))
            return None
        self._su_state = None
        self._cancel_drawing()
        if abs(sweep) < 1e-2 or len(arc_pts) < 3:
            self._hint("Arc: sweep angle too small to form a closed building · try again")
            return None
        xy = arc_pts[:-1, :2] if abs(sweep) >= 359.5 else arc_pts[:, :2]
        poly = _clean_polygon_2d(xy)
        return self._su_draw_commit_polygon(poly, f"Arc (r={r:.2f} m, {sweep:.1f}°)")

    def commit_pie(self, centre, start, sweep_deg, *, pieces=None) -> int | None:
        """Build and commit a closed Pie / Wedge face (or building of ``New height``) in 1 undo step. Returns the
        new id or None."""
        use_pieces = self._su_draw_pieces if pieces is None else pieces
        try:
            ring, r, sweep = pie_sector_points(
                centre, start, float(sweep_deg), normal=(0.0, 0.0, 1.0), pieces=use_pieces,
                per_turn=self._su_draw_per_turn()
            )
        except ValueError as exc:
            self._hint(str(exc))
            return None
        self._su_state = None
        self._cancel_drawing()
        if abs(sweep) < 1e-2:
            self._hint("Pie: sweep angle too small · try again")
            return None
        # For a full 360° circle avoid duplicate centre pinch; otherwise use [centre, start, ...arc...]
        xy = ring[1:-2, :2] if abs(sweep) >= 359.5 else ring[:-1, :2]
        poly = _clean_polygon_2d(xy)
        return self._su_draw_commit_polygon(poly, f"Pie (r={r:.2f} m, {sweep:.1f}°)")

    # ------------------------------------------------------------------ public gui.py hooks
    def _su_draw_cancel(self) -> bool:
        """Cancel any active Freehand / Arc / Pie drawing state (Esc or tool switch)."""
        st = self._su_draw_state()
        had = st is not None or self._su_freehand_pts is not None
        if not had:
            return False
        mode = st["mode"] if st is not None else self.click_mode
        self._su_state = None
        self._su_freehand_pts = None
        self._cancel_drawing()
        if mode in SU_DRAW_HINTS:
            self._hint(SU_DRAW_HINTS[mode])
        return True

    def _su_draw_finish(self) -> bool:
        """Close & commit an in-progress Freehand stroke (called on Enter)."""
        if self.click_mode != "freehand":
            return False
        st = self._su_draw_state("freehand")
        if st is None or len(st["pts"]) < 2:
            return False
        return self._su_freehand_finish(st)

    def _su_draw_press(self, x, y) -> bool:
        """Left-mouse press hook for ``gui._on_left_press``. Captures drag strokes for Freehand."""
        if self.click_mode != "freehand":
            return False
        st = self._su_draw_state("freehand")
        if st is not None and st.get("clicking"):
            # Already in click-point fallback mode: let release -> click_at -> _su_draw_click add the next point.
            return False
        q, fd, kind = self._su_draw_pick_initial(x, y)
        if q is None:
            return False
        self._su_freehand_pts = [q]
        self._su_state = {
            "mode": "freehand",
            "face": fd,
            "pts": self._su_freehand_pts,
            "kinds": [kind],
            "last_kind": kind,
            "dragging": True,
            "clicking": False,
            "press_xy": (x, y),
        }
        self._hint("Freehand: drag to sketch, release to finish (or click points and press Enter) · Esc cancels")
        return True

    def _su_draw_release(self, x, y) -> bool:
        """Left-mouse release hook for ``gui._on_left_release``. Finishes Freehand drag strokes or enters click mode."""
        if self.click_mode != "freehand":
            return False
        st = self._su_draw_state("freehand")
        if st is None or not st.get("dragging"):
            return False
        st["dragging"] = False
        q, kind = self._su_draw_where(x, y, st, base=st["pts"][-1])
        if q is not None and float(np.linalg.norm(q - st["pts"][-1])) >= 0.01:
            st["pts"].append(q)
            st["kinds"].append(kind)
            st["last_kind"] = kind
        px, py = st.get("press_xy", (x, y))
        dragged_px = abs(x - px) + abs(y - py)
        min_pts = 2 if st["face"] is not None else 3
        if len(st["pts"]) < min_pts and dragged_px <= _CLICK_DRAG_PX:
            st["clicking"] = True
            self._hint("Freehand: click more points, then click near start or press Enter to close · Esc cancels")
            return True
        self._su_freehand_finish(st)
        return True

    def _su_draw_click(self, x, y) -> bool:
        """Click hook for ``gui.click_at`` handling Freehand (click fallback), Arc, and Pie."""
        mode = self.click_mode
        if mode == "freehand":
            return self._su_freehand_click(x, y)
        if mode in ("arc_center", "pie"):
            return self._su_radial_click(mode, x, y)
        return False

    def _su_draw_move(self, x, y) -> bool:
        """Mouse-move hook for ``gui._on_mouse_move`` updating live previews and collecting Freehand drag points."""
        mode = self.click_mode
        if mode not in SU_DRAW_MODES:
            return False
        st = self._su_draw_state(mode)
        if st is None:
            return False
        if mode == "freehand":
            return self._su_freehand_move(x, y, st)
        return self._su_radial_move(mode, x, y, st)

    def _su_draw_typed(self, text) -> bool:
        """VCB / command-line typed input hook for Freehand, Arc, and Pie."""
        mode = self.click_mode
        if mode not in SU_DRAW_MODES:
            return False
        if mode == "freehand":
            return self._su_freehand_typed(text)
        return self._su_radial_typed(mode, text)

    # ------------------------------------------------------------------ Freehand internals
    def _su_freehand_click(self, x, y) -> bool:
        st = self._su_draw_state("freehand")
        if st is None:
            q, fd, kind = self._su_draw_pick_initial(x, y)
            if q is None:
                return False
            self._su_freehand_pts = [q]
            self._su_state = {
                "mode": "freehand",
                "face": fd,
                "pts": self._su_freehand_pts,
                "kinds": [kind],
                "last_kind": kind,
                "dragging": False,
                "clicking": True,
                "press_xy": (x, y),
            }
            self._hint("Freehand: click more points, click near start or press Enter to close · Esc cancels")
            return True
        q, kind = self._su_draw_where(x, y, st, base=st["pts"][-1])
        if q is None:
            self._hint("Keep the freehand curve on the face it started on · Esc cancels")
            return False
        pts = st["pts"]
        if len(pts) >= 3 and float(np.linalg.norm(q - pts[0])) <= _FREEHAND_CLOSE_DIST:
            return self._su_freehand_finish(st)
        if float(np.linalg.norm(q - pts[-1])) < 1e-3:
            return False
        pts.append(q)
        st["kinds"].append(kind)
        st["last_kind"] = kind
        self._su_freehand_preview(st, cursor=None)
        self._hint(f"Freehand: {len(pts)} points · click more, click start or press Enter to close · Esc cancels")
        return True

    def _su_freehand_move(self, x, y, st) -> bool:
        q, kind = self._su_draw_where(x, y, st, base=st["pts"][-1])
        if q is None:
            return True
        if st.get("dragging"):
            if float(np.linalg.norm(q - st["pts"][-1])) >= _FREEHAND_MIN_STEP:
                st["pts"].append(q)
                st["kinds"].append(kind)
                st["last_kind"] = kind
            self._su_freehand_preview(st, cursor=None)
            return True
        if st.get("clicking"):
            self._su_freehand_preview(st, cursor=q)
            return True
        return False

    def _su_freehand_preview(self, st, cursor=None):
        pts = list(st["pts"])
        if cursor is not None:
            pts.append(np.asarray(cursor, float))
        if len(pts) < 2:
            return
        arr = np.vstack(pts)
        lift = self._su_draw_lift(st["face"])
        lines = [arr + lift]
        if st["face"] is None and len(arr) >= 3:
            lines.extend(_dashed_polyline(np.vstack([arr[-1], arr[0]]) + lift))
        seg_lens = np.linalg.norm(np.diff(arr, axis=0), axis=1)
        total = float(np.sum(seg_lens))
        self._show_preview(lines, [arr[-1] + lift], [f"Freehand · {total:.2f} m ({len(arr)} pts)"])

    def _su_freehand_finish(self, st) -> bool:
        pts = list(st["pts"])
        fd = st["face"]
        k0 = st["kinds"][0] if st["kinds"] else None
        k1 = st.get("last_kind", st["kinds"][-1] if st["kinds"] else None)
        self._su_state = None
        self._su_freehand_pts = None
        self._cancel_drawing()
        if fd is None:
            if len(pts) < 3:
                self._hint("Freehand: draw a larger loop (at least 3 points) · Esc cancels")
                return False
            return self.commit_freehand(np.vstack(pts)[:, :2]) is not None
        if len(pts) < 2:
            self._hint("Freehand stroke too short · try again")
            return False
        raw = np.vstack(pts)
        simp = simplify_freehand_points(raw, tol=self._su_draw_freehand_tol)
        if len(simp) < 2:
            simp = raw
        simp[0] = raw[0]
        simp[-1] = raw[-1]
        line = [np.asarray(p, float) for p in simp]
        if k0 == "edge" and k1 == "edge":
            return self._face_edit(
                lambda: self.project.split_face(fd["bid"], fd["pos"], fd["normal"], *line),
                f"Face split by a freehand curve ({len(line)} pts) · Push/Pull (P) a part in or out",
            )
        if len(line) < 3:
            self._hint("Freehand: sketch a closed loop on the face (or edge-to-edge to split it) · try again")
            return False
        return self._face_edit(
            lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], line),
            f"Freehand shape drawn on the face ({len(line)} pts) · Push/Pull (P) it in or out",
        )

    def _su_freehand_typed(self, text) -> bool:
        raw = str(text or "").strip()
        if not raw:
            return self._su_draw_finish()
        try:
            tol = cad.parse_length(raw)
        except cad.CadInputError:
            return False
        if tol <= 0:
            return False
        self._su_draw_freehand_tol = float(tol)
        msg = f"Freehand: simplify tolerance set to {tol:.3g} m"
        self._hint(msg)
        self._su_draw_log(msg)
        return True

    # ------------------------------------------------------------------ Center-Point Arc & Pie internals
    def _su_radial_click(self, mode: str, x, y) -> bool:
        st = self._su_draw_state(mode)
        label = SU_DRAW_LABELS[mode]
        if st is None:
            q, fd, _kind = self._su_draw_pick_initial(x, y)
            if q is None:
                return False
            normal = _unit_normal(fd["normal"]) if fd is not None else np.array([0.0, 0.0, 1.0], dtype=float)
            self._su_state = {
                "mode": mode,
                "face": fd,
                "normal": normal,
                "centre": q,
                "start": None,
                "start_kind": None,
                "last_sweep": None,
            }
            self._hint(f"{label}: click the start point (or type the radius) · 24s: 24 pieces · Esc cancels")
            return True

        q, kind = self._su_draw_where(x, y, st, base=st["centre"])
        if q is None:
            self._hint(f"Keep the {label.lower()} on the face it started on · Esc cancels")
            return False

        if st["start"] is None:
            k = st["normal"]
            v0 = q - st["centre"]
            u0 = v0 - float(v0 @ k) * k
            if float(np.linalg.norm(u0)) < 1e-3:
                return False
            st["start"] = q
            st["start_kind"] = kind
            st["last_sweep"] = 0.0
            self._hint(
                f"{label}: click the end point (or type the sweep angle in degrees, e.g. 90, -45) · 24s: 24 pieces"
            )
            return True

        sweep = _unwrap_sweep_deg(st["centre"], st["start"], q, st["normal"], st["last_sweep"])
        if sweep is None or abs(sweep) < 1e-2:
            self._hint(f"{label}: sweep away from the start point (or type an angle) · Esc cancels")
            return False
        if mode == "arc_center":
            return self._su_arc_center_finish(st, sweep, end_kind=kind)
        return self._su_pie_finish(st, sweep)

    def _su_radial_move(self, mode: str, x, y, st) -> bool:
        q, _kind = self._su_draw_where(x, y, st, base=st["centre"])
        if q is None:
            return True
        lift = self._su_draw_lift(st["face"])
        c = st["centre"]
        if st["start"] is None:
            r = float(np.linalg.norm((q - c) - float((q - c) @ st["normal"]) * st["normal"]))
            arm = np.vstack([c, q]) + lift
            self._show_preview([arm], [arm[1]], [f"r = {r:.2f} m"])
            return True

        sweep = _unwrap_sweep_deg(c, st["start"], q, st["normal"], st["last_sweep"])
        if sweep is None or abs(sweep) < 1e-2:
            arm = np.vstack([c, st["start"]]) + lift
            self._show_preview([arm], [arm[1]], ["0.0°"])
            return True
        st["last_sweep"] = sweep
        per_turn = self._su_draw_per_turn()

        if mode == "arc_center":
            arc_pts, r, sweep = center_arc_points(
                c, st["start"], sweep, normal=st["normal"], pieces=self._su_draw_pieces, per_turn=per_turn
            )
            arm_start = np.vstack([c, arc_pts[0]]) + lift
            arm_end = np.vstack([c, arc_pts[-1]]) + lift
            lines = [arm_start, arm_end, *_dashed_polyline(arc_pts + lift)]
            mid = arc_pts[len(arc_pts) // 2] + lift
            self._show_preview(lines, [mid], [f"r = {r:.2f} m · {sweep:.1f}°"])
            return True

        ring, r, sweep = pie_sector_points(
            c, st["start"], sweep, normal=st["normal"], pieces=self._su_draw_pieces, per_turn=per_turn
        )
        lines = [ring + lift]
        mid = ring[max(1, len(ring) // 2)] + lift
        self._show_preview(lines, [mid], [f"Pie r = {r:.2f} m · {sweep:.1f}°"])
        return True

    def _su_arc_center_finish(self, st, sweep_deg: float, end_kind=None) -> bool:
        c, s, normal = st["centre"], st["start"], st["normal"]
        try:
            arc_pts, r, sweep = center_arc_points(
                c, s, float(sweep_deg), normal=normal, pieces=self._su_draw_pieces, per_turn=self._su_draw_per_turn()
            )
        except ValueError as exc:
            self._hint(str(exc))
            return False
        if len(arc_pts) < 2:
            self._hint("Arc: sweep angle too small · try again")
            return False
        fd = st["face"]
        if fd is None:
            # Ground: hand off to Polygon outline just like 3 Point Arc (ui/arc3.py)
            self.tool_actions["poly"].trigger()
            self._draw_pts = [np.asarray(p, float)[:2].copy() for p in arc_pts]
            sign = 1.0 if sweep >= 0.0 else -1.0
            arrive = sign * np.cross(normal, arc_pts[-1] - c)
            n2 = float(np.linalg.norm(arrive[:2]))
            self._poly_arc = False
            self._poly_tangent = arrive[:2] / n2 if n2 > 1e-12 else np.array([1.0, 0.0])
            msg = (
                f"Arc drawn (radius {r:.2f} m, {sweep:.1f}°, {len(arc_pts) - 1} pieces) · click corners to close the "
                "outline, or press Enter for a straight side back to the start · Esc cancels"
            )
            self._hint(msg)
            self._su_draw_log(f"Arc: radius {r:.2f} m, {sweep:.1f}°")
            if getattr(self, "_last_mouse", None) is not None:
                self._update_preview(*self._last_mouse)
            return True

        k0, k1 = st["start_kind"], end_kind
        line = [np.asarray(p, float) for p in arc_pts]
        self._su_state = None
        self._cancel_drawing()
        if k0 == "edge" and k1 == "edge":
            return self._face_edit(
                lambda: self.project.split_face(fd["bid"], fd["pos"], fd["normal"], *line),
                f"Face split by an arc (radius {r:.2f} m, {sweep:.1f}°) · Push/Pull (P) a part in or out",
            )
        if k0 != "edge" and k1 != "edge":
            return self._face_edit(
                lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], line),
                f"Arc shape drawn on the face (radius {r:.2f} m, {sweep:.1f}°) · Push/Pull (P) it in or out",
            )
        self._hint(
            "Start and end the arc both on edges (it splits the face) or both inside the face (a shape) · try again"
        )
        return False

    def _su_pie_finish(self, st, sweep_deg: float) -> bool:
        fd = st["face"]
        c, s, normal = st["centre"], st["start"], st["normal"]
        if fd is None:
            return self.commit_pie(c, s, sweep_deg, pieces=self._su_draw_pieces) is not None
        try:
            ring, r, sweep = pie_sector_points(
                c, s, float(sweep_deg), normal=normal, pieces=self._su_draw_pieces, per_turn=self._su_draw_per_turn()
            )
        except ValueError as exc:
            self._hint(str(exc))
            return False
        self._su_state = None
        self._cancel_drawing()
        if abs(sweep) < 1e-2 or len(ring) < 4:
            self._hint("Pie: sweep angle too small · try again")
            return False
        pts = list(ring[1:-2]) if abs(sweep) >= 359.5 else list(ring[:-1])
        return self._face_edit(
            lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], pts),
            f"Pie wedge drawn on the face (radius {r:.2f} m, {sweep:.1f}°) · Push/Pull (P) it in or out",
        )

    def _su_radial_typed(self, mode: str, text) -> bool:
        """Handle typed segment counts (``24s``), radius after click 1, and sweep angle after click 2."""
        label = SU_DRAW_LABELS[mode]
        n = parse_segments(text)
        if n is not None:
            self._su_draw_pieces = max(1, min(int(n), MAX_PIECES))
            st = self._su_draw_state(mode)
            msg = (
                f"{label}: {self._su_draw_pieces} pieces · click the centre"
                if st is None
                else f"{label}: {self._su_draw_pieces} pieces"
            )
            self._hint(msg)
            self._su_draw_log(msg)
            if st is not None and getattr(self, "_last_mouse", None) is not None:
                self._su_draw_move(*self._last_mouse)
            return True

        st = self._su_draw_state(mode)
        if st is None:
            return False

        if st["start"] is None:
            radius = parse_radius(text)
            if radius is None:
                try:
                    radius = cad.parse_length(text)
                except cad.CadInputError:
                    return False
            if radius <= 0:
                return False
            k = st["normal"]
            mouse = getattr(self, "_last_mouse", None)
            q = None if mouse is None else self._su_draw_where(*mouse, st, base=st["centre"])[0]
            if q is not None:
                d = (q - st["centre"]) - float((q - st["centre"]) @ k) * k
                nd = float(np.linalg.norm(d))
                direction = d / nd if nd > 1e-6 else _plane_fallback_axis(k)
            else:
                direction = _plane_fallback_axis(k)
            st["start"] = st["centre"] + direction * float(radius)
            st["start_kind"] = "inside"
            st["last_sweep"] = 0.0
            msg = f"{label}: radius {radius:.2f} m · click the end or type the sweep angle (e.g. 90, -45)"
            self._hint(msg)
            self._su_draw_log(msg)
            if mouse is not None:
                self._su_draw_move(*mouse)
            return True

        angle = parse_angle(text)
        if angle is None or abs(angle) < 1e-2:
            return False
        if mode == "arc_center":
            return self._su_arc_center_finish(st, angle, end_kind="inside")
        return self._su_pie_finish(st, angle)
