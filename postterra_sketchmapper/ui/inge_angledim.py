"""The Angle Dimension as IngeTrazo's Angular Dimension (a part of the main window, in ui/more_tools.PARTS). Our own
code: IngeTrazo is GPL, only what its tool does on screen was looked at. The dimension itself is round_dims' angle
kind (drawn, picked, erased, saved and undone like every dimension).

* Key **Shift+D**. Two ways in, by the first click:
  - on the **body of an edge**: that edge is the first side; then click a **second edge**. The corner is where the two
    lines meet (past their ends when they don't touch; half-way at the closest pass when they miss each other).
  - on a **point**: that is the corner; then a point on each side.
* Then a last click **places the arc**: the mouse picks which of the four angles the two lines make (the one it is in)
  and how far out the arc goes. One undo step.
* The edge under the mouse lights blue while picking; "Click a second edge", "The edges are parallel: there is no
  angle", "The two arms are in line: there is no angle" when a click can't be used.
"""
from __future__ import annotations

import numpy as np

from .. import round_dims as rd

HINT_IDLE = "Click an edge, or the vertex of the angle"
HINT_STARTED = "Click the second edge (or the two arms), then place the arc"
HINT_PLACE = "Move to choose the angle and how far out its arc goes, then click"
HOVER = "ig_ang_hover"
FIRST = "ig_ang_first"
EDGE_INK = (0.20, 0.45, 0.95)
PARALLEL_DEG = 0.5


def corner_of(e1, e2):
    """Where the lines of edges *e1* and *e2* meet (half-way at their closest pass), or None when parallel."""
    p, q = (np.asarray(e[0], float) for e in (e1, e2))
    d1, d2 = (np.asarray(e[1], float) - np.asarray(e[0], float) for e in (e1, e2))
    d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
    if np.linalg.norm(np.cross(d1, d2)) < np.sin(np.radians(PARALLEL_DEG)):
        return None
    w = p - q
    b, d, e = float(d1 @ d2), float(d1 @ w), float(d2 @ w)
    den = 1.0 - b * b
    s, t = (b * e - d) / den, (e - b * d) / den
    return (p + s * d1 + q + t * d2) / 2.0


def far_end(e, c):
    """The end of edge *e* farther from *c* (a point on that side of the corner)."""
    a, b = (np.asarray(v, float) for v in e)
    return a if np.linalg.norm(a - c) >= np.linalg.norm(b - c) else b


def placed(c, p, q, at, owner=None, text=""):
    """The angle dimension at corner *c* between the lines to *p* and *q*: the one of the four angles the point *at* is
    in, its arc through *at*'s distance. None when *at* is on the corner."""
    c, p, q, at = (np.asarray(v, float).reshape(3) for v in (c, p, q, at))
    d1, d2 = (p - c) / np.linalg.norm(p - c), (q - c) / np.linalg.norm(q - c)
    n = np.cross(d1, d2)
    n = n / np.linalg.norm(n)
    w = at - c
    w = w - n * float(w @ n)
    r = float(np.linalg.norm(w))
    if r < 1e-6:
        return None
    (al, be), *_ = np.linalg.lstsq(np.column_stack([d1, d2]), w, rcond=None)
    s1, s2 = (1.0 if al >= 0 else -1.0), (1.0 if be >= 0 else -1.0)
    l1, l2 = float(np.linalg.norm(p - c)), float(np.linalg.norm(q - c))
    d = rd.make_angle(c, c + s1 * d1 * l1, c + s2 * d2 * l2, owner=owner, text=text)
    d["a"] = [float(v) for v in c + s1 * d1 * r]
    d["b"] = [float(v) for v in c + s2 * d2 * r]
    return d


class IngeAngleDim:
    def _install_inge_angledim(self) -> tuple:
        from PySide6 import QtGui

        act = getattr(self, "tool_actions", {}).get("mmangle")
        key = QtGui.QKeySequence("Shift+D")
        taken = any(a.shortcut() == key for a in self.findChildren(QtGui.QAction) if a is not act)
        if act is not None and not taken:
            act.setShortcut(key)
        return [], {}

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._ig_ang_clear()
        if mode == "mmangle":
            self._hint(HINT_IDLE)

    def _ig_ang_clear(self):
        for name in (HOVER, FIRST):
            if name in self.plotter.actors:
                self.plotter.remove_actor(name, render=False)

    def _ig_ang_edge(self, name, seg):
        from ..gui import lines_mesh

        self.plotter.remove_actor(name, render=False)
        if seg is not None:
            actor = self.plotter.add_mesh(lines_mesh([np.asarray(seg, float)]), color=EDGE_INK, line_width=4,
                                          name=name, pickable=False, reset_camera=False, lighting=False, render=False)
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(actor)

    def _ig_ang_state(self):
        st = self._ext_state
        return st if st is not None and st.get("mode") == "mmangle" and "ig" in st else None

    def _ig_ang_place_point(self, x, y, st):
        """The mouse on the plane of the two sides."""
        c, (p, q) = st["c"], st["arms"]
        n = np.cross(p - c, q - c)
        n = n / np.linalg.norm(n)
        o, ray = self._display_ray(x, y)
        o, ray = np.asarray(o, float), np.asarray(ray, float)
        den = float(ray @ n)
        if abs(den) < 1e-9:
            return None
        return o + ray * (float((c - o) @ n) / den)

    # ------------------------------------------------------------------ clicks
    def _mm_click(self, mode, x, y) -> bool:
        if mode != "mmangle":
            return super()._mm_click(mode, x, y)
        st = self._ig_ang_state()
        if st is None:  # the first click: an edge's body, else the corner
            seg = self._ig_dim_edge(x, y) if hasattr(self, "_ig_dim_edge") else None
            if seg is not None:
                self._ext_state = {"mode": "mmangle", "pts": [], "ig": "edges", "e1": seg}
                self._ig_ang_edge(FIRST, seg)
                self._hint(HINT_STARTED)
                self.plotter.render()
                return True
            p = self._mm_point(x, y)
            if p is None:
                self._hint(HINT_IDLE)
                return False
            self._ext_state = {"mode": "mmangle", "pts": [np.asarray(p, float)], "ig": "points"}
            self._hint(HINT_STARTED)
            return True
        if st.get("c") is not None:  # the arc's place
            at = self._ig_ang_place_point(x, y, st)
            d = None if at is None else placed(st["c"], *st["arms"], at, owner=st.get("owner"))
            if d is None:
                return False
            self._ig_ang_clear()
            self._mm_keep(d)
            self._hint(HINT_IDLE)
            return True
        if st["ig"] == "edges":
            seg = self._ig_edge_under(x, y) if hasattr(self, "_ig_edge_under") else None
            if seg is None:
                self._mm_say("Click a second edge")
                return False
            c = corner_of(st["e1"], seg)
            if c is None:
                self._mm_say("The edges are parallel: there is no angle")
                return False
            p, q = far_end(st["e1"], c), far_end(seg, c)
            if min(np.linalg.norm(p - c), np.linalg.norm(q - c)) < 1e-6:
                self._mm_say("Click a second edge")
                return False
            st.update(c=c, arms=(p, q), owner=rd.angle_owner(self.project, c, p, q))
        else:
            p = self._mm_point(x, y)
            if p is None:
                return False
            p, pts = np.asarray(p, float), st["pts"]
            if np.linalg.norm(p - pts[0]) < 1e-6:
                self._mm_say("Click a point away from the corner")
                return False
            if len(pts) == 1:
                pts.append(p)
                return True
            c, a = pts
            u, v = (a - c) / np.linalg.norm(a - c), (p - c) / np.linalg.norm(p - c)
            if np.linalg.norm(np.cross(u, v)) < 1e-6:
                self._mm_say("The two arms are in line: there is no angle")
                return False
            st.update(c=c, arms=(a, p), owner=rd.angle_owner(self.project, c, a, p))
        self._ig_ang_clear()
        self._hint(HINT_PLACE)
        self.plotter.render()
        return True

    def _mm_move(self, x, y) -> None:
        if self.click_mode != "mmangle":
            return super()._mm_move(x, y)
        st = self._ig_ang_state()
        if st is not None and st.get("c") is not None:
            at = self._ig_ang_place_point(x, y, st)
            d = None if at is None else placed(st["c"], *st["arms"], at)
            if d is not None:
                self._dimension_preview(d)
                self.statusBar().showMessage(rd.angle_text(d))
            return None
        if st is None or st["ig"] == "edges":  # the edge that a click would take
            try:
                seg = self._ig_dim_edge(x, y) if st is None else self._ig_edge_under(x, y)
            except (AttributeError, IndexError, KeyError, TypeError, ValueError):
                seg = None
            self._ig_ang_edge(HOVER, seg)
            self.plotter.render()
            return None
        pts = st["pts"]
        p = self._mm_point(x, y)
        if p is None:
            return None
        from .. import dimensions as dims

        try:
            d = dims.make_dimension(pts[0], p, (0, 0, 0)) if len(pts) == 1 else rd.make_angle(*pts, p)
        except ValueError:
            return None
        self._dimension_preview(d)
        return None
