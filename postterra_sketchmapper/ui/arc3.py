"""SketchUp's 3 Point Arc: an arc through three clicked points (where it starts, a point it passes through, where it
ends), with its own button in ☰ Tools (by Rotated Rectangle) and the typed command ARC3.

On the ground the arc becomes the first sides of an outline: the Polygon tool takes over from its end, so a few more
clicks (or Enter: a straight side back to the start) make a building with a curved wall.

On a wall or roof it is a curved line on that face. From an edge to an edge it splits the face (then Push/Pull the
part in: an arched door or window); with both ends inside the face, the arc and the straight line between its ends
become a shape of their own.

Typed (as in SketchUp's card): 12s, a number and S, makes the arc 12 pieces (until then it is as fine as the Circle
sides). A length after the first click puts the second point that far, the way the mouse points.
"""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtGui

from .. import cad
from ..modeling import arc_steps
from .su_keys import parse_segments

ARC3_LABEL = "3 Point Arc"
ARC3_HINT = ("3 Point Arc: click where the arc starts, a point it passes through, then where it ends · on the ground "
             "the outline carries on (Enter closes it); on a wall, edge to edge splits the face · 12s: 12 pieces")
ARC3_INSTRUCTOR = ("Draw an arc through three points (SketchUp's 3 Point Arc).",
                   ["Click where the arc starts.",
                    "Click a point it passes through (or type how far it is).",
                    "Click where it ends.",
                    "On the ground: click more corners, or press Enter, to close the outline into a building.",
                    "On a wall or roof: from edge to edge it splits the face (Push/Pull the part in for an arched "
                    "door); both ends inside the face make a shape."],
                   ["12s: the arc in 12 pieces", "Esc: start again"])
MAX_PIECES = 720


def arc_through(a, t, b, pieces=None, per_turn: int = 24):
    """The arc from *a* through *t* to *b* (3D points), in their plane: (the points after *a*, the last one exactly
    *b*; the centre; the radius; the direction it arrives at *b*). None when the three points are on a straight line
    (or two of them are the same). *pieces*: that many straight pieces; otherwise as fine as a circle of *per_turn*
    sides."""
    a, t, b = (np.asarray(p, float)[:3] for p in (a, t, b))
    u, v = t - a, b - a
    n = np.cross(u, v)
    nn = float(n @ n)
    lu, lv = float(u @ u), float(v @ v)
    if nn <= 1e-12 * max(lu * lv, 1e-30) or lu < 1e-12 or lv < 1e-12 or float((b - t) @ (b - t)) < 1e-12:
        return None
    centre = a + np.cross(lu * v - lv * u, n) / (2.0 * nn)
    r = float(np.linalg.norm(a - centre))
    k = n / math.sqrt(nn)  # a, t, b go round the circle anticlockwise about k
    e1 = (a - centre) / r
    e2 = np.cross(k, e1)

    def angle(p):
        q = p - centre
        return math.atan2(float(q @ e2), float(q @ e1)) % (2.0 * math.pi)

    sweep = angle(b)
    if sweep < 1e-9:
        return None
    steps = int(pieces) if pieces else arc_steps(sweep, per_turn)
    steps = max(1, min(steps, MAX_PIECES))
    ang = sweep * np.arange(1, steps + 1) / steps
    pts = centre + r * (np.cos(ang)[:, None] * e1 + np.sin(ang)[:, None] * e2)
    pts[-1] = b
    out = np.cross(k, b - centre)
    return pts, centre, r, out / max(float(np.linalg.norm(out)), 1e-12)


class ThreePointArc:
    def _init_arc3(self):
        from .. import gui as _gui
        from . import tray as _tray

        _gui.STEP_HINTS["arc3"] = ARC3_HINT
        _tray.INSTRUCTOR.setdefault("arc3", ARC3_INSTRUCTOR)
        self.tool_labels = dict(getattr(self, "tool_labels", {}), arc3=ARC3_LABEL)
        self._arc3_pieces = None  # typed 12s: the arc in that many pieces
        act = QtGui.QAction(ARC3_LABEL, self, checkable=True, toolTip=f"{ARC3_LABEL} · {ARC3_HINT}")
        act.triggered.connect(lambda _=False: self._tool_chosen("arc3"))
        group = self.tool_actions["select"].actionGroup()
        if group is not None:
            group.addAction(act)
        self.tool_actions["arc3"] = act
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        tools = menus.get("Tools")
        if tools is not None:  # right after Rotated Rectangle (ui/sketchup_tools.py), else at the end
            acts = tools.actions()
            rr = self.tool_actions.get("rrect")
            i = acts.index(rr) if rr in acts else -1
            if 0 <= i < len(acts) - 1:
                tools.insertAction(acts[i + 1], act)
            else:
                tools.addAction(act)

    def _cmd_arc3(self):
        self.tool_actions["arc3"].trigger()

    # ------------------------------------------------------------------ clicks
    def _arc3_state(self):
        st = getattr(self, "_su_state", None)  # cleared by a new tool and by Esc (sketchup_tools)
        return st if st is not None and st.get("mode") == "arc3" else None

    def _arc3_where(self, x, y, st):
        """(point, "edge" | "inside" | None) a click at (x, y) gives, on the face the arc started on or the ground."""
        if st["face"] is not None:
            fd = st["face"]
            p = self._on_face_plane(x, y, fd)
            if p is None:
                return None, None
            return self._line_point(fd, p, st["pts"][-1])
        q = self._plan_point(x, y, st["pts"][-1])
        return (None, None) if q is None else (np.asarray(q, float), None)

    def _arc3_click(self, x, y) -> bool:
        st = self._arc3_state()
        if st is None:
            fd = None if self._in_plan(x, y) else self._face_under(x, y)
            if fd is not None:
                p = self._on_face_plane(x, y, fd)
                q, kind = self._line_point(fd, fd["pos"] if p is None else p, None)
            else:
                q, kind = self._plan_point(x, y), None
            if q is None:
                return False
            self._su_state = {"mode": "arc3", "face": fd, "pts": [np.asarray(q, float)], "kinds": [kind]}
            self._hint("3 Point Arc: click a point the arc passes through (or type how far it is) · 12s: 12 pieces "
                       "· Esc cancels")
            return True
        q, kind = self._arc3_where(x, y, st)
        if q is None:
            self._hint("Keep the arc on the face it started on · Esc cancels")
            return False
        return self._arc3_add(q, kind)

    def _arc3_add(self, q, kind=None) -> bool:
        st = self._arc3_state()
        pts = st["pts"]
        q = np.asarray(q, float)
        if min(float(np.linalg.norm(q - p)) for p in pts) < 1e-3:
            return False
        pts.append(q)
        st["kinds"].append(kind)
        if len(pts) == 2:
            self._hint("3 Point Arc: click where the arc ends · Esc cancels")
            return True
        return self._arc3_finish()

    def _arc3_arc(self, a, t, b):
        return arc_through(a, t, b, self._arc3_pieces, self.circle_sides.value())

    def _arc3_finish(self) -> bool:
        st = self._arc3_state()
        a, t, b = st["pts"]
        arc = self._arc3_arc(a, t, b)
        if arc is None:
            st["pts"].pop()
            st["kinds"].pop()
            self._hint("Those three points are on a straight line: click the end off the line · Esc cancels")
            return False
        pts, _c, r, arrive = arc
        fd = st["face"]
        if fd is None:  # the ground: the outline carries on from the arc's end in the Polygon tool
            self.tool_actions["poly"].trigger()
            self._draw_pts = [np.asarray(a, float)[:2].copy(), *(np.asarray(p, float)[:2].copy() for p in pts)]
            self._poly_arc, self._poly_tangent = False, arrive[:2] / max(float(np.linalg.norm(arrive[:2])), 1e-12)
            msg = (f"Arc drawn (radius {r:.2f} m, {len(pts)} pieces) · click corners to close the outline, or press "
                   "Enter for a straight side back to the start · Esc cancels")
            self._hint(msg)
            self.cmd_bar.log(f"3 Point Arc: radius {r:.2f} m")
            if getattr(self, "_last_mouse", None) is not None:
                self._update_preview(*self._last_mouse)
            return True
        k0, k1 = st["kinds"][0], st["kinds"][2]
        line = [np.asarray(a, float), *pts]
        self._su_state = None
        self._cancel_drawing()
        if k0 == "edge" and k1 == "edge":
            return self._face_edit(lambda: self.project.split_face(fd["bid"], fd["pos"], fd["normal"], *line),
                                   f"Face split by an arc (radius {r:.2f} m) · Push/Pull (P) a part in or out, e.g. "
                                   "an arched door")
        if k0 != "edge" and k1 != "edge":
            return self._face_edit(lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], line),
                                   f"Arc shape drawn on the face (radius {r:.2f} m) · Push/Pull (P) it in or out")
        self._hint("Start and end the arc both on edges (it splits the face) or both inside the face (a shape) · "
                   "try again")
        return False

    # ------------------------------------------------------------------ the line following the mouse
    def _arc3_move(self, x, y) -> bool:
        if self.click_mode != "arc3":
            return False
        st = self._arc3_state()
        if st is None:
            return False
        q, _kind = self._arc3_where(x, y, st)
        if q is None:
            return True
        fd = st["face"]
        pts = st["pts"]
        if fd is not None:
            lift = np.asarray(fd["normal"], float) * 0.02
        else:
            base_z = float(pts[0][2])
            z = self._ground_overlay_z(base_z, 0.002) if hasattr(self, "_ground_overlay_z") else base_z + 0.002
            lift = np.array([0.0, 0.0, max(0.002, z - base_z)], dtype=float)
        if len(pts) == 1:
            line = np.array([pts[0], q]) + lift
            self._show_preview([line], [line[1]], [f"{np.linalg.norm(q - pts[0]):.2f} m"])
            return True
        arc = self._arc3_arc(pts[0], pts[1], q)
        if arc is None:
            line = np.array([pts[0], pts[1], q]) + lift
            self._show_preview([line], [line[-1]], ["on a straight line"])
            return True
        line = np.vstack([pts[0], arc[0]]) + lift
        self._show_preview([line], [line[-1]], [f"r = {arc[2]:.2f} m"])
        return True

    # ------------------------------------------------------------------ typed
    def _arc3_typed(self, text) -> bool:
        """12s: the arc in 12 pieces (for this arc and the next ones); a length after the first click: the second
        point that far, the way the mouse points."""
        if self.click_mode != "arc3":
            return False
        n = parse_segments(text)
        if n is not None:
            self._arc3_pieces = max(1, min(int(n), MAX_PIECES))
            self._hint(f"3 Point Arc: arcs in {self._arc3_pieces} pieces · click where the arc starts"
                       if self._arc3_state() is None else f"3 Point Arc: {self._arc3_pieces} pieces")
            if getattr(self, "_last_mouse", None) is not None:
                self._arc3_move(*self._last_mouse)
            return True
        st = self._arc3_state()
        if st is None or len(st["pts"]) != 1:
            return False
        try:
            length = cad.parse_length(text)
        except cad.CadInputError:
            return False
        mouse = getattr(self, "_last_mouse", None)
        q = None if mouse is None else self._arc3_where(*mouse, st)[0]
        d = None if q is None else q - st["pts"][0]
        if d is None or float(np.linalg.norm(d)) < 1e-6 or length <= 0:
            self._hint("Move the mouse the way the second point goes, then type how far it is")
            return True
        return self._arc3_add(st["pts"][0] + d / float(np.linalg.norm(d)) * length, "inside")
