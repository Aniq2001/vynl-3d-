"""The 2 Point Arc: one end, the other end, then the middle pulled out (a part of ui/plane_draw.py).

Near the bow that runs on smoothly from a line at either end it turns magenta and holds it. Typed: how far out the middle
is, 5r the radius, 12s the pieces. On a wall or a roof it splits the face from edge to edge, or makes a shape inside it;
anywhere else it is a line that stands alone, and a face once lines close it. A double-click at a corner of a line (or
where two lines meet) rounds that corner with the last radius."""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtGui

from .. import cad, lines3d
from .arc3 import arc_through
from .sketchup_extras import project_to_display

ARC2 = "arc2"
ARC2_LABEL = "2 Point Arc"
ARC2_HINT = ("2 Point Arc: click one end, the other end, then pull the middle out · type how far out, 5r for the "
             "radius, 12s for the pieces · double-click a corner of a line to round it")
ARC2_INSTRUCTOR = ("Draw an arc from its two ends.",
                   ["Click one end.", "Click the other end, or type how far it is.",
                    "Pull the middle out and click, or type how far out. Magenta: it runs on smoothly from a line."],
                   ["5r: the radius", "12s: 12 pieces", "Double-click a corner of a line: round it like the last arc",
                    "Right, Left or Up arrow first: choose the plane", "Esc: start again"])
MAGENTA = "#d946ef"
NEAR = 1.5  # times the eraser's few pixels: this near a special bow, or a corner


def bow_arc(a, b, h: float, n, pieces=None, per_turn: int = 24):
    """(points from *a* to *b*, radius) of the arc whose middle is *h* out from the line a-b in the plane square to
    *n* (h > 0: to the left of a-b, seen with *n* towards you); None when it would be flat."""
    a, b, n = (np.asarray(v, float) for v in (a, b, n))
    size = float(np.linalg.norm(b - a))
    if size < 1e-6 or abs(h) < 1e-5 * size:
        return None
    side = np.cross(n, (b - a) / size)
    got = arc_through(a, (a + b) / 2.0 + side * h, b, pieces, per_turn)
    return None if got is None else (np.vstack([a, got[0]]), got[2])


def bow_of_radius(size: float, r: float, wide: bool = False) -> float:
    """How far out the middle of an arc of radius *r* over a straight line *size* long is (*wide*: more than half a
    circle)."""
    if r < size / 2.0 - 1e-9:
        raise ValueError(f"The radius must be at least {size / 2.0:.2f} m to reach both ends.")
    k = math.sqrt(max(r * r - size * size / 4.0, 0.0))
    return r + k if wide else r - k


def tangent_bow(a, b, way, n) -> float | None:
    """The bow of the arc from *a* to *b* that leaves *a* the way *way* goes; None when that is the straight line."""
    a, b, way, n = (np.asarray(v, float) for v in (a, b, way, n))
    size = float(np.linalg.norm(b - a))
    way = way - n * float(way @ n)
    long = float(np.linalg.norm(way))
    if size < 1e-6 or long < 1e-6:
        return None
    e, t = (b - a) / size, way / long
    angle = math.atan2(float(t @ np.cross(n, e)), float(t @ e))
    if abs(angle) < 1e-3 or abs(abs(angle) - math.pi) < 1e-3:
        return None
    return size / 2.0 * math.tan(angle / 2.0)


def _round_one(prj, mid: int, i: int, k: int, r: float, per_turn: int) -> list:
    """Corner *k* of run *i* of the line model *mid* rounded with radius *r*. One undo step."""
    m = lines3d.line_models(prj, [mid])[0]
    runs = list(lines3d.runs_of(m))
    P, closed = np.asarray(runs[i][0], float), runs[i][1]
    a, b = P[k - 1], P[(k + 1) % len(P)]
    got = lines3d.corner_arc(a, P[k], b, r, per_turn)
    if got is None:
        raise ValueError("The line goes straight on here: there is no corner to round.")
    arc, back = got
    room = min(float(np.linalg.norm(P[k] - a)), float(np.linalg.norm(P[k] - b)))
    if back > room + 1e-9:
        raise ValueError(f"A radius of {r:g} m is too big for this corner: at most {r * room / back:.2f} m fits.")
    runs[i] = lines3d.clean_run(np.vstack([P[:k], arc, P[k + 1:]]), closed)
    return lines3d.swap_models(prj, [mid], [lines3d.line_parts(runs, lines3d._colour(m))])


class TwoPointArc:  # its entry point is PlaneDraw's START
    _arc2_pieces = None
    _arc2_radius = None  # of the last arc: a double-click at a corner uses it
    _arc2_click = None

    def _init_arc2(self):
        """Before the large tool set is made: its 2 Point Arc button is this action."""
        from .. import gui as _gui
        from . import tray as _tray

        _gui.STEP_HINTS[ARC2] = ARC2_HINT
        _tray.INSTRUCTOR.setdefault(ARC2, ARC2_INSTRUCTOR)
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **{ARC2: ARC2_LABEL})
        act = QtGui.QAction(ARC2_LABEL, self, checkable=True, toolTip=f"{ARC2_LABEL} · {ARC2_HINT}")
        act.setProperty("tablerIcon", "curve")
        act.triggered.connect(lambda *_: self._tool_chosen(ARC2))
        group = self.tool_actions["select"].actionGroup()
        if group is not None:
            group.addAction(act)
        self.tool_actions[ARC2] = act
        tools = self._menu_named("Tools")
        if tools is not None:
            acts, arc3 = tools.actions(), self.tool_actions.get("arc3")
            tools.insertAction(acts[acts.index(arc3) + 1] if arc3 in acts[:-1] else None, act)

    def _arc2_command(self) -> tuple:
        def run(text="") -> bool:
            self._tool_chosen(ARC2)
            return self._su_draw_typed(text) if str(text).strip() else self.click_mode == ARC2

        return [("arc2p", "arc2 twopointarc", "An arc from its two ends and how far it bows out: ARC2P, then click.",
                 ARC2_LABEL)], {"arc2p": run}

    # ------------------------------------------------------------------ how far it bows out
    def _arc2_ways(self, st, i) -> list:
        """The directions a line arrives at end *i* with, so the arc can run on smoothly from it."""
        p, out = st["pts"][i], []

        def along(P, closed):
            P = np.vstack([P, P[:1]]) if closed else P
            a, b = P[:-1], P[1:]
            d = b - a
            t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-18), 0.0, 1.0)
            for k in np.flatnonzero(np.linalg.norm(p - (a + t[:, None] * d), axis=1) < 1e-3):
                if t[k] > 1e-6 or (closed and len(a) > 1):
                    out.append(d[k])
                if t[k] < 1 - 1e-6 or (closed and len(a) > 1):
                    out.append(-d[k])

        for m in self._md_shown_lines():
            for P, closed in lines3d.runs_of(m):
                along(np.asarray(P, float), closed)
        if st["face"] is not None:
            poly, o, u, v = st["face"]["solid"].polygon2d(st["face"]["face"])
            for ring in (poly.exterior, *poly.interiors):
                c = np.asarray(ring.coords)
                along(o + c[:-1, :1] * u + c[:-1, 1:2] * v, True)
        return out

    def _arc2_bow(self, st, x, y) -> str:
        """The bow the mouse gives: free, half a circle, or running on smoothly from a line at either end."""
        a, b = st["pts"]
        _u, _v, n = self._pd_frame(st)
        st["tangent"] = False
        p = self._plan_point(x, y) if self._in_plan(x, y) else self._plane_point_n(*self._display_ray(x, y), a, n)
        if p is None:
            return ""
        p = np.array([p[0], p[1], a[2] if self._in_plan(x, y) else p[2]], float)
        size = float(np.linalg.norm(b - a))
        middle, side = (a + b) / 2.0, np.cross(n, (b - a) / size)
        h = float((p - middle) @ side)
        near = NEAR * self._er_px() * self._pd_metres(x, y, middle + side * h)
        bows = [tangent_bow(a, b, w, n) for w in self._arc2_ways(st, 0)]
        bows += [None if t is None else -t for t in (tangent_bow(b, a, w, n) for w in self._arc2_ways(st, 1))]
        best = min((t for t in bows if t is not None and abs(t) < 50 * size), key=lambda t: abs(t - h), default=None)
        if best is not None and abs(best - h) <= near:
            st["h"], st["tangent"] = best, True
            return "runs on smoothly"
        if abs(abs(h) - size / 2.0) <= near:
            st["h"] = math.copysign(size / 2.0, h)
            return "half a circle"
        st["h"] = self._md_stepped(h) or h
        return ""

    def _arc2_line(self, st):
        _u, _v, n = self._pd_frame(st)
        return bow_arc(*st["pts"], st["h"] or 0.0, n, self._arc2_pieces, int(self.circle_sides.value()))

    def _arc2_show(self, st, note, colour):
        got = self._arc2_line(st)
        line, r = (np.array(st["pts"]), None) if got is None else got
        label = f"{abs(st['h'] or 0.0):.2f} m out" + (f" · r = {r:.2f} m" if r else "") + (f" · {note}" if note else "")
        self._show_preview([line], [line[len(line) // 2]], [label], color=MAGENTA if st.get("tangent") else colour)

    def _arc2_typed(self, st, text, r) -> bool:
        size = float(np.linalg.norm(st["pts"][1] - st["pts"][0]))
        old = st["h"] or size / 4.0
        side = 1.0 if old >= 0 else -1.0
        h = cad.parse_length(text) if r is None else bow_of_radius(size, self._pd_size(r), abs(old) > size / 2.0)
        if abs(h) < 1e-4:
            raise ValueError("Type how far the middle is from the straight line, like 0.5")
        st["h"] = side * h
        self._arc2_finish(st)
        return True

    def _arc2_finish(self, st) -> bool:
        got = self._arc2_line(st)
        if got is None:
            self._hint("Pull the middle out, away from the straight line between the ends")
            return False
        line, r = got
        self._arc2_radius = r
        fd, (k0, k1) = st["face"], st["kinds"]
        if fd is not None and (k0 == "edge") == (k1 == "edge"):
            self._pd_drop()
            pts = [np.asarray(p, float) for p in line]
            if k0 == "edge":
                return self._face_edit(lambda: self.project.split_face(fd["bid"], fd["pos"], fd["normal"], *pts),
                                       f"Face split by an arc (radius {r:.2f} m) · Push/Pull (P) a part in or out")
            return self._face_edit(lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], pts),
                                   f"Arc shape drawn on the face (radius {r:.2f} m) · Push/Pull (P) it in or out")
        ok = self._pd_finish(line, False)
        if ok:
            self.statusBar().showMessage(f"Arc drawn (radius {r:.2f} m) · double-click a corner of a line to round it "
                                         "the same (Ctrl+Z to undo)")
        return ok

    # ------------------------------------------------------------------ a double-click rounds a corner
    def _arc2_again(self, x, y) -> bool:
        again = self._clicked_again(self._arc2_click, x, y)
        self._arc2_click = self._click_stamp(x, y)
        return again and (self._pd is None or len(self._pd["pts"]) == 1) and self._arc2_corner(x, y)

    def _arc2_corner(self, x, y) -> bool:
        ren, best = self._renderer_at(x, y), None
        rows = [(m, i, np.asarray(P, float), closed) for m in self._md_shown_lines()
                for i, (P, closed) in enumerate(lines3d.runs_of(m))]
        for m, i, P, closed in rows:
            xy, front = project_to_display(ren, P)
            gap = np.where(front, np.hypot(xy[:, 0] - x, xy[:, 1] - y), np.inf)
            k = int(np.argmin(gap))
            if gap[k] <= NEAR * self._er_px() and (best is None or gap[k] < best[0] - 1e-6):
                best = (float(gap[k]), m, i, k, P, closed)
        if best is None:
            return False
        _gap, m, i, k, P, closed = best
        if closed or 0 < k < len(P) - 1:
            corner = ("one", m.id, i, k)
        else:
            others = {m2.id for m2, _i, Q, c in rows if m2.id != m.id and not c
                      and min(np.linalg.norm(Q[0] - P[k]), np.linalg.norm(Q[-1] - P[k])) < 1e-3}
            if len(others) != 1:
                return False
            corner = ("two", m.id, others.pop())
        self._pd_drop()
        if self._arc2_radius is None:
            self._pd = {"mode": ARC2, "project": self.project, "axis": None, "face": None, "pts": [P[k]],
                        "kinds": [None], "h": None, "corner": corner}
            self._md_say("Type the radius to round this corner, like 0.5")
            return True
        return self._arc2_round(corner, self._arc2_radius)

    def _arc2_round(self, corner, r) -> bool:
        self._pd_drop()
        turn = int(self.circle_sides.value())
        try:
            ids = lines3d.fillet(self.project, list(corner[1:]), r, turn)["ids"] if corner[0] == "two" else \
                _round_one(self.project, *corner[1:], r, turn)
        except ValueError as e:
            self._md_say(str(e))
            return True
        self._arc2_radius = r
        self._md_done(ids, f"Corner rounded with a radius of {r:.2f} m")
        return True
