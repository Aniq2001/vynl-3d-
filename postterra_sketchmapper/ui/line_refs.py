"""The pencil's references: what the piece being drawn has in common with the lines already there (a part of the main
window, in ui/more_tools.PARTS). Our own code.

The owner asked: "make a dash line if that line is parallel and the same length, and put in like a reference for the
angle". So, while the Line tool draws a piece, on the ground, in the air or on a wall:

* **parallel and the same length** as an earlier line: the piece goes exactly there, a dashed line runs from the end of
  that line to the mouse, and that line is dashed over too, so it shows which one is meant. Drawing the third side of a
  rectangle back, the dashes are its fourth side. The lines looked at are the pieces of the line under way and, off
  walls, the other lines drawn with the pencil.
* **in line with an earlier corner**, whatever the shape and the length ("show it as long as the point is in a straight
  line"): the same dashed line runs from that corner when the mouse is straight along a side already drawn (that side is
  dashed over), square to a side at that corner, or along an axis. Only the corners of the shape under way count: those
  of everything else would put dashes everywhere.
* **the angle** at the corner the piece starts from: an arc with its degrees, a small square at 90 degrees.

A corner, middle or crossing under the mouse still wins, and a direction that is held (an arrow key, Shift, Down, Ortho)
stays held: then the piece only goes to a reference that lies that way.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import cad, lines3d
from ..line_align import ALIGN_COLORS
from .redraw import set_point_labels

REFS, ANGLE, ANGLE_LABEL = "preview_refs", "preview_angle", "preview_angle_label"
NEAR_PX = 10  # the mouse this close to where the piece would match: it goes there
LINE_PX = 7  # ... and this close to being in line with a corner
NEAR_SHARE = 0.15  # ... but never further than this share of the line it matches (zoomed far out)
SAME = 1e-4  # m: two points this close are one
MARK_PX = 26.0  # the angle's arc or square, from the corner
WALL_NEAR = 0.4  # m: the same on a wall, where a click is this near an edge at most (facetools._line_tol)
WORDS = "parallel, same length"
MOST_SIDES = 40  # of the shape under way, the last ones: more corners to be in line with are no help
_HARD = (cad.ENDPOINT, cad.MIDPOINT, cad.CENTER, cad.INTERSECTION, cad.PERPENDICULAR, cad.NEAREST)
_HARD_LABELS = ("Intersection", "Guide Point", "Endpoint", "Midpoint", "On Guide")


@dataclass(frozen=True)
class Match:
    """The piece base -> *end* is parallel to *line* (two points) and as long; the dashes go from *start* to *end*."""

    end: np.ndarray
    start: np.ndarray
    line: np.ndarray


def match(base, p, segs, tol, held: bool = False) -> Match | None:
    """Where a piece from *base* to about *p* matches one of *segs* (n, 2, 3), within *tol* metres: the nearest one, or
    None. *held*: the piece keeps the direction base -> p."""
    segs = np.asarray(segs, float).reshape(-1, 2, 3)
    if not len(segs):
        return None
    base, p = np.asarray(base, float)[:3], np.asarray(p, float)[:3]
    d = segs[:, 1] - segs[:, 0]
    long = np.linalg.norm(d, axis=1)
    meets = (np.linalg.norm(segs - base, axis=2) < SAME).any(axis=1)  # a neighbour: the corner's angle tells about it
    ends = np.stack([base + d, base - d])  # going the same way as the line, or back
    gap = np.linalg.norm(ends - p, axis=2)
    ok = ~meets & (long > 10 * SAME) & (gap <= np.minimum(tol, NEAR_SHARE * long))
    starts = np.stack([segs[:, 1], segs[:, 0]])
    ok &= np.linalg.norm(starts - ends, axis=2) > SAME
    # on one straight line with it the dashes would lie on the piece itself
    ok &= np.linalg.norm(np.cross(starts - base, ends - base), axis=2) > SAME * long
    way = p - base
    size = float(np.linalg.norm(way))
    if held and size > SAME:
        ok &= np.linalg.norm(np.cross(ends - base, way / size), axis=2) < SAME
    if not ok.any():
        return None
    gap = np.where(ok, gap, np.inf)
    nearest = gap <= gap.min() + SAME  # several as good: the one whose dashes are the shortest
    k, i = np.unravel_index(np.argmin(np.where(nearest, np.linalg.norm(starts - ends, axis=2), np.inf)), gap.shape)
    return Match(ends[k, i].copy(), starts[k, i].copy(), segs[i].copy())


@dataclass(frozen=True)
class Lineup:
    """A point further along *way* (length 1) from the corner *start* is in line with it; *line*: the side that goes
    the same way, or None (an axis, or square to the side at the corner)."""

    start: np.ndarray
    way: np.ndarray
    line: np.ndarray | None


def lineups(base, segs, axes, normal=None) -> list[Lineup]:
    """Every way a point can be in line with a corner of *segs* (n, 2, 3), for a piece that starts at *base*. *axes*:
    the ways of the axes; *normal*: of the flat shape, for square corners (None: not a flat one)."""
    segs = np.asarray(segs, float).reshape(-1, 2, 3)[-MOST_SIDES:]
    base = np.asarray(base, float)[:3]
    d = segs[:, 1] - segs[:, 0]
    long = np.linalg.norm(d, axis=1)
    segs, d, long = segs[long > 10 * SAME], d[long > 10 * SAME], long[long > 10 * SAME]
    sides = [(u, seg) for u, seg in zip(d / long[:, None], segs)]
    ways = []
    for u, seg in [*sides, *((np.asarray(a, float), None) for a in axes)]:  # (a side first: it is shown)
        if not any(np.linalg.norm(np.cross(u, w)) < 1e-6 for w, _s in ways):
            ways.append((u, seg))
    out, seen = [], []
    for corner in segs.reshape(-1, 3):
        if np.linalg.norm(corner - base) < SAME or any(np.linalg.norm(corner - q) < SAME for q in seen):
            continue
        seen.append(corner)
        here = list(ways)
        if normal is not None:
            here += [(np.cross(normal, u), None) for u, seg in sides if (np.linalg.norm(seg - corner, axis=1) < SAME).any()]
        to_base = (base - corner) / np.linalg.norm(base - corner)
        # along the way to the piece's own start the dashes would lie on the piece
        out += [Lineup(corner, w, seg) for w, seg in here if np.linalg.norm(np.cross(to_base, w)) > 1e-4]
    return out


def line_up(base, p, rows, tol, way=None) -> np.ndarray | None:
    """Where a piece from *base* to about *p* is in line with a corner, within *tol* metres, or None: on the nearest of
    *rows* (lineups), where two of them cross when that is near too. *way*: the piece is held in that direction."""
    if not rows:
        return None
    base, p = np.asarray(base, float)[:3], np.asarray(p, float)[:3]
    S, W = np.array([r.start for r in rows]), np.array([r.way for r in rows])

    def crossings(o, w):  # where the line o + t w meets each row (inf: it never does)
        n = np.cross(w, W)
        nn = np.einsum("ij,ij->i", n, n)
        ok = nn > 2.5e-3  # (at 3 degrees and less the crossing runs away)
        t = np.einsum("ij,ij->i", np.cross(S - o, W), n) / np.where(ok, nn, 1.0)
        at = o + t[:, None] * w
        off = np.linalg.norm(np.cross(at - S, W), axis=1)  # (not in one plane: they pass each other)
        return np.where((ok & (off < SAME))[:, None], at, np.inf)

    def nearest(at, within):
        gap = np.linalg.norm(at - p, axis=1)
        gap[np.linalg.norm(at - S, axis=1) < 3.0 * tol] = np.inf  # at the corner itself: that is an endpoint
        i = int(np.argmin(gap))
        return i if gap[i] <= within else None

    if way is not None:
        at = crossings(base, np.asarray(way, float))
        i = nearest(at, 1.5 * tol)
        return None if i is None else at[i]
    foot = S + np.einsum("ij,ij->i", p - S, W)[:, None] * W
    i = nearest(foot, tol)
    if i is None:
        return None
    at = crossings(S[i], W[i])
    k = nearest(at, 1.5 * tol)
    return foot[i] if k is None or np.linalg.norm(at[k] - S[i]) < 3.0 * tol else at[k]


def in_line(to, rows) -> list[Lineup]:
    """Those of *rows* that *to* is exactly in line with, the nearest corner for each direction, two at most."""
    to = np.asarray(to, float)[:3]
    out = []
    for r in sorted(rows, key=lambda r: float(np.linalg.norm(to - r.start))):
        v = to - r.start
        if (np.linalg.norm(v) > 10 * SAME and np.linalg.norm(np.cross(v, r.way)) < SAME
                and not any(np.linalg.norm(np.cross(r.way, o.way)) < 1e-4 for o in out)):
            out.append(r)
    return out[:2]


def angle_at(corner, a, b) -> float:
    """The angle a - corner - b in degrees (0 to 180)."""
    u, v = np.asarray(a, float) - corner, np.asarray(b, float) - corner
    return float(np.degrees(np.arctan2(np.linalg.norm(np.cross(u, v)), float(u @ v))))


def angle_text(degrees: float) -> str:
    return f"{degrees:.1f}".rstrip("0").rstrip(".") + "°"


def is_square(degrees: float) -> bool:
    return angle_text(degrees) == "90°"


def angle_mark(corner, a, b, size: float) -> np.ndarray:
    """The points of the mark at *corner* between the ways to *a* and *b*: an arc *size* from it, a square's two sides
    at 90 degrees, nothing where the two lie on one line."""
    corner = np.asarray(corner, float)
    u, v = np.asarray(a, float) - corner, np.asarray(b, float) - corner
    u, v = u / max(np.linalg.norm(u), 1e-12), v / max(np.linalg.norm(v), 1e-12)
    deg = angle_at(corner, a, b)
    if not 0.05 < deg < 179.95:
        return np.zeros((0, 3))
    if is_square(deg):
        s = 0.6 * size
        return np.array([corner + u * s, corner + (u + v) * s, corner + v * s])
    side = v - u * float(u @ v)
    side /= np.linalg.norm(side)
    t = np.radians(np.linspace(0.0, deg, max(6, int(np.ceil(deg / 6.0)) + 1)))[:, None]
    return corner + size * (np.cos(t) * u + np.sin(t) * side)


def _pieces(points) -> np.ndarray:
    P = np.asarray(points, float).reshape(-1, 3)
    return np.stack([P[:-1], P[1:]], axis=1) if len(P) > 1 else np.zeros((0, 2, 3))


class LineRefs:
    _lr_kept = None  # (what the other pencil lines were, their pieces)
    _lr_wall_end = None  # where the piece on a wall ends, as _line_point said last
    _lr_label = None  # (renderer, the angle's label actor)

    # ------------------------------------------------------------------ the lines to look at
    def _lr_others(self) -> np.ndarray:
        """(n, 2, 3): every piece of the shown lines drawn with the pencil, but for the line under way."""
        st = getattr(self, "_il", None)
        own = None if st is None else st.get("mid")
        hidden = self._hidden_now()[1]
        models = [m for m in lines3d.line_models(self.project)
                  if m.id != own and m.id not in hidden and str(getattr(m, "source", "")).startswith(lines3d.DRAWN)]
        key = tuple((m.id, id(m.parts[0]), np.asarray(m.matrix).tobytes()) for m in models)
        if self._lr_kept is None or self._lr_kept[0] != key:
            rows = [_pieces(np.vstack([P, P[:1]]) if closed else P) for m in models for P, closed in lines3d.runs_of(m)]
            self._lr_kept = (key, np.vstack(rows) if rows else np.zeros((0, 2, 3)))
        return self._lr_kept[1]

    def _lr_lines(self, pts, others: bool = True) -> np.ndarray:
        return np.vstack([_pieces(pts), self._lr_others()]) if others else _pieces(pts)

    def _lr_shape(self, pts, others: bool = True) -> np.ndarray:
        """(n, 2, 3): the pieces drawn so far and, when the line goes on from lines drawn before, those."""
        own = _pieces(pts)
        rest = self._lr_others() if others else own[:0]
        ends = np.asarray(pts, float).reshape(-1, 3)
        while len(rest):  # what touches it, what touches that ...
            on = (np.linalg.norm(rest[:, :, None] - ends[None, None], axis=3) < SAME).any(axis=(1, 2))
            if not on.any() or len(own) >= MOST_SIDES:
                break
            own, ends, rest = np.vstack([rest[on], own]), rest[on].reshape(-1, 3), rest[~on]
        return own

    def _lr_rows(self, pts, normal=None, others: bool = True) -> list[Lineup]:
        """The ways to be in line with the corners of the shape under way. *normal*: of the wall or ground it is on."""
        if normal is None:
            axes = np.eye(3)
        elif abs(float(normal[2])) > 0.999:  # flat: the drawing's red and green, which may be turned
            a = np.radians(self._infer_axes_angle())
            axes = ((np.cos(a), np.sin(a), 0.0), (-np.sin(a), np.cos(a), 0.0))
        else:  # a wall or a roof: level along it, and up it
            level = np.cross((0.0, 0.0, 1.0), normal)
            level /= np.linalg.norm(level)
            axes = (level, np.cross(normal, level))
        return lineups(pts[-1], self._lr_shape(pts, others), axes, normal)

    # ------------------------------------------------------------------ where the piece goes
    def _lr_point(self, pts, p, x, y, held: bool = False, flat: bool = False):
        """*p*, or where the piece from the last of *pts* matches an earlier line, or is in line with an earlier corner,
        when that is near."""
        if not getattr(self, "osnap_on", True):
            return p
        segs = self._lr_lines(pts)
        base = np.asarray(pts[-1], float)
        if flat:  # on the ground: only lines at its height
            segs = segs[(np.abs(segs[:, :, 2] - base[2]) < SAME).all(axis=1)]
            tol = self._pick_tolerance((x, y), NEAR_PX)
        else:
            tol = NEAR_PX * self._guide_px() * self._gpt_metres_per_px(p)
        got = match(base, p, segs, tol, held)
        if got is not None:
            end = got.end
        else:
            rows = self._lr_rows(pts, np.array([0.0, 0.0, 1.0]) if flat else None)
            held = held or (flat and self._lr_on_a_way())
            end = line_up(base, p, rows, tol * LINE_PX / NEAR_PX, np.asarray(p, float) - base if held else None)
        if end is None or self._lr_on_a_point(p, x, y, flat) or (not flat and self._lr_off_the_face(end, p, x, y, tol)):
            return p
        return end

    def _lr_off_the_face(self, end, p, x, y, tol) -> bool:
        """In the air: *p* lies on a wall, roof or model under the mouse, and *end* would leave it."""
        hit = None if self._in_plan(x, y) else self._model_hit(x, y)
        if hit is None or hit.get("normal") is None:
            return False
        at, normal = np.asarray(hit["pos"], float)[:3], np.asarray(hit["normal"], float)[:3]
        return float(np.linalg.norm(at - p)) <= tol and abs(float((end - at) @ normal)) > 1e-3

    def _lr_on_a_way(self) -> bool:
        """Did the piece snap to a direction (an axis, parallel or square to an edge)? Then it keeps it."""
        res = getattr(self, "_infer_result", None)
        return getattr(self, "_axis_hit", None) is not None or (
            res is not None and res.kind in ("axis_x", "axis_y", "parallel", "perpendicular"))

    def _lr_ground_held(self) -> bool:
        return bool(getattr(self, "ortho_on", False) or getattr(self, "_infer_lock", None) is not None)

    def _lr_on_a_point(self, p, x, y, flat: bool = True) -> bool:
        """Is *p* a corner, middle, crossing or edge the mouse is on (it wins)?"""
        if not flat:  # found in 3D (ui/more_drawing._md_point)
            if self._in_plan(x, y) or not hasattr(self, "pinpoint_pick_3d"):
                return False
            hit = self.pinpoint_pick_3d(x, y, allow_face=False, show=False)
            return (hit is not None and hit.kind != "guide"
                    and float(np.linalg.norm(np.asarray(hit.point, float) - p)) < 1e-6)
        snap = getattr(self, "_snap_hit", None)
        if snap is not None and snap.kind in _HARD:
            return True
        dot = self._shown_dot((x, y))
        return dot is not None and float(np.linalg.norm(dot - np.asarray(p, float)[:2])) < 1e-6

    def _line_point(self, fd, p, prev):
        """On a wall (ui/facetools.py, ui/sketchtools.py): the same, for the pieces drawn on it."""
        end, kind = super()._line_point(fd, p, prev)
        self._lr_wall_end = end
        path = fd.get("path") or ()
        if (end is None or prev is None or len(path) < 2 or fd.get("snap_label") in _HARD_LABELS
                or not getattr(self, "osnap_on", True)):
            return end, kind
        tol = min(WALL_NEAR, NEAR_PX * self._guide_px() * self._gpt_metres_per_px(p))
        got = match(prev, p, _pieces(path), tol) or match(prev, end, _pieces(path), tol)
        at = None if got is None else got.end
        if at is None and kind != "edge":
            normal = np.asarray(fd["normal"], float)
            way = np.asarray(end, float) - prev
            rows = self._lr_rows(path, normal, others=False)
            held = any(np.linalg.norm(np.cross(way, r.way)) < SAME for r in rows)  # level, upright, along a side
            at = line_up(prev, end, rows, tol * LINE_PX / NEAR_PX, way if held else None)
        if at is not None:
            poly, _o, _u, _v, q = self._face_2d(fd, at)
            on_edge = poly.boundary.distance(q) < 1e-6
            if on_edge == (kind == "edge") and (on_edge or poly.contains(q)):  # the wall's edge stays the wall's edge
                self._lr_wall_end = end = at
        return end, kind

    def _face_preview(self, x, y):
        self._lr_wall_end = None
        super()._face_preview(x, y)
        fd = getattr(self, "_face_draw", None)
        if fd is None or fd.get("mode") != "line" or self._lr_wall_end is None or not fd.get("path"):
            self._lr_clear()
            return
        normal = np.asarray(fd["normal"], float)
        self._lr_show(fd["path"], self._lr_wall_end, normal * 0.03, normal, others=False)
        self.plotter.render()

    # ------------------------------------------------------------------ what shows
    def _lr_clear(self):
        for name in (REFS, ANGLE, ANGLE_LABEL):
            self.plotter.remove_actor(name, render=False)

    def _lr_show(self, pts, to, lift, normal=None, others: bool = True) -> str:
        """The dashes and the angle of the piece from the last of *pts* to *to*, drawn *lift* in front; what it has in
        common with what is there, in words ("" for nothing). *normal*: of the wall or ground it is drawn on."""
        base, to = np.asarray(pts[-1], float), np.asarray(to, float)
        segs = self._lr_lines(pts, others)
        got = match(base, to, segs, SAME)
        if got is not None:
            dashes, words = [(got.start, got.end), tuple(got.line)], WORDS
        else:
            rows = in_line(to, self._lr_rows(pts, normal, others))
            dashes = [(r.start, to) for r in rows] + [tuple(r.line) for r in rows if r.line is not None]
            words = ("", "in line with a corner", "in line with 2 corners")[len(rows)]
        dashes = [(a + lift, b + lift) for a, b in dashes]
        self._guide_dashes_show(REFS, dashes, ALIGN_COLORS["parallel"], width=2.0, front=-12.0)
        self._lr_show_angle(self._lr_before(pts, segs), base, to, lift)
        return words

    @staticmethod
    def _lr_before(pts, segs):
        """The other end of the piece the corner joins: the last one drawn, or the line this one starts from."""
        if len(pts) > 1:
            return np.asarray(pts[-2], float)
        near = np.linalg.norm(segs - np.asarray(pts[-1], float), axis=2) < SAME
        i = np.flatnonzero(near.any(axis=1))
        return None if not len(i) else segs[i[-1], 0 if near[i[-1], 1] else 1]

    def _lr_show_angle(self, before, corner, to, lift):
        mark = np.zeros((0, 3))
        if before is not None:
            short = min(float(np.linalg.norm(before - corner)), float(np.linalg.norm(to - corner)))
            size = min(MARK_PX * self._guide_px() * self._gpt_metres_per_px(corner), 0.4 * short)
            if size > SAME:
                mark = angle_mark(corner, before, to, size)
        self._guide_dashes_show(ANGLE, (), self._guide_ink(), whole=list(zip(mark[:-1] + lift, mark[1:] + lift)),
                                width=1.2, front=-12.0)
        if not len(mark):
            self.plotter.remove_actor(ANGLE_LABEL, render=False)
            return
        middle = mark[len(mark) // 2] - corner if len(mark) % 2 else (mark[0] + mark[-1]) / 2.0 - corner
        at = corner + middle / max(float(np.linalg.norm(middle)), 1e-12) * size * 1.5 + lift
        text = angle_text(angle_at(corner, before, to))
        ren, label = self._lr_label or (None, None)
        if ren is not self.plotter.renderer or not ren.HasViewProp(label) or not set_point_labels(label, [at], [text]):
            label = self.plotter.add_point_labels(np.array([at]), [text], name=ANGLE_LABEL, font_size=11,
                                                  text_color="#1f2328", shape_color="#fffde7", shape_opacity=0.9,
                                                  show_points=False, always_visible=True, reset_camera=False,
                                                  render=False)
            self._lr_label = (self.plotter.renderer, label)
