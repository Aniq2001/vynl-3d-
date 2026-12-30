"""SketchUp-style face tools and the one-click Auto 3D model, for the main window (a mixin like SketchTools).

* Rectangle started on a building's face draws on that face; the rectangle becomes a face of its own.
* Line (L): click an edge of a face, then another edge: the line splits the face. Clicks inside the face between
  them bend the line (a door outline from the floor edge and back, a stepped band); clicks that come back to the
  first point close a shape of its own. Lines within a few degrees of level or upright are made exactly so. R (or
  typed R, R 9.5, R -0.6) runs a level line round every wall of the building instead. On open ground Line draws a
  new building's outline (gui.py click_at), as SketchUp's Line closes into a face.
* AROUND (☰ Tools › Line round the walls): the line round at a typed height, then the band above (or, low down,
  below) it pulled out or pushed in, all the way round.
* Offset (F): click a face, move inwards and click (or type the distance): a copy of its outline inside it.
* Push/Pull on a face of a shaped building pushes that face (its neighbours at right angles stretch). The facets of a
  curved or many-sided wall (or of a band cut round it) that fold by less than the Soften angle move with it, as one
  surface with mitred corners.
* Push/Pull pressed on a flat roof near one of its sides: dragged sideways (out from the wall or back in), that side of
  the roof comes out over the gap to the next block, or goes back in, with the top 0.3 m of the walls under it (a
  band drawn there first moves whole, for a thicker edge); it stops at the next block's wall when it comes near.
  Dragged up or down, the roof goes up or down as before.
* Move near an edge of a shaped building raises that edge (a ridge line pulled up makes a gable roof); near a point (a
  corner, or where lines drawn on the roof meet) it raises just that point: lines from the corners to the middle of
  a roof and the middle pulled up make a pyramid roof, a ridge line's two ends pulled in make a hip roof. Roofs by
  hand: draw the lines on a flat roof with Line, then lift them with Move (type the height to make it exact).
* The lines of shaped buildings are drawn as SketchUp draws them: folds and drawn lines, not the soft folds.
* Auto 3D model: the scan becomes buildings with fitted roofs, scan colours, ground and trees (automodel.py).
"""
from __future__ import annotations

import math
import re
from dataclasses import replace

import numpy as np
import shapely
from PySide6 import QtCore
from PySide6.QtCore import Qt
from shapely.geometry import LineString, Point

from ..modeling import line_ray_param
from ..solid import FaceError, Solid, face_axes, mark_key
from .push_things import PushThings
from .smooth_push import SmoothPush

EDGE_PICK_PX = 8  # how near (screen pixels) the mouse must be to grab an edge with Move
RECT_EDGE_PX = 12  # a Rectangle's corner this near an edge of the face is on it (screen pixels)
RECT_FOOT_M = 1.0  # a wall whose foot is this near the ground stands on it
POINT_PICK_PX = 7  # ... and to grab a point (it wins over the edges through it)
LINE_LOCK_DEG = 10.0  # a line on a face this near level or upright (by hand) is made exactly so
ROUND_WORDS = ("r", "round", "around")  # typed while a Line is under way: the line round every wall
ROOF_EDGE_NEAR = 0.25  # Push/Pull pressed this far into a flat roof from a side (share of its narrower size) may pull it
ROOF_EDGE_PX = 6  # the mouse moves this far (pixels) before the way it goes decides: sideways = roof edge, up = roof
ROOF_EDGE_SNAP = 0.35  # m: a pulled-out roof edge this near the next block's wall stops there (the gap closed)


def line_point_on_face(poly, prev, q, tol: float, step: float = 0.0, lock_deg: float = LINE_LOCK_DEG):
    """Where a click of the Line tool lands on a face, in the face's own axes (u level on a wall, v up):
    ((x, y), "edge") on its edges (on a corner or an edge's middle when close), ((x, y), "inside") within it, or
    (None, None) off it. From *prev*, the line's last point, a line within *lock_deg* of level or upright is made
    exactly so (it then ends where that line meets the edge), and with a snap *step* it goes in whole steps. The lock
    is judged where the mouse is, before the steps: rounded first, a door side drawn up by hand 0.3 m off upright went
    a whole 0.5 m step sideways and leant 14°."""
    q = np.asarray(q, float)
    axis = None
    if prev is None and step:  # the first point: whole steps from the face's corner (its own axes' origin)
        q = np.round(q / step) * step
    if prev is not None:
        prev = np.asarray(prev, float)
        d = q - prev
        if float(np.hypot(*d)) > 1e-9:
            ang = math.degrees(math.atan2(abs(d[1]), abs(d[0])))
            if ang <= lock_deg:
                d, axis = np.array([d[0], 0.0]), np.array([1.0, 0.0])
            elif ang >= 90.0 - lock_deg:
                d, axis = np.array([0.0, d[1]]), np.array([0.0, 1.0])
        if step:
            d = np.round(d / step) * step
        q = prev + d
    edges = poly.boundary
    if edges.distance(Point(*q)) <= tol:
        if axis is not None:  # along the locked line: where it meets an edge, the meeting nearest the click
            x0, y0, x1, y1 = poly.bounds
            far = 4.0 * max(x1 - x0, y1 - y0, 1.0)
            hits = shapely.get_coordinates(LineString([prev - axis * far, prev + axis * far]).intersection(edges))
            hits = [h for h in hits if np.hypot(*(h - prev)) > 1e-6]
            if hits:
                h = min(hits, key=lambda h: float(np.hypot(*(h - q))))
                if np.hypot(*(h - q)) <= 2.0 * tol:
                    return (float(h[0]), float(h[1])), "edge"
        s = np.asarray(edges.interpolate(edges.project(Point(*q))).coords[0][:2], float)
        rings = [np.asarray(r.coords)[:, :2] for r in [poly.exterior, *poly.interiors]]
        cands = np.vstack([np.vstack([r[:-1], (r[:-1] + r[1:]) / 2]) for r in rings])
        dist = np.hypot(cands[:, 0] - s[0], cands[:, 1] - s[1])
        k = int(np.argmin(dist))
        if dist[k] <= tol:
            s = cands[k]
        if prev is None or float(np.hypot(*(s - prev))) > 1e-6:
            return (float(s[0]), float(s[1])), "edge"
        # the edge the line starts on pulled it back to its first point (a line of 0.00 m that did not follow the
        # mouse): the point where the mouse is, inside the face, or off it
    if poly.buffer(1e-9).covers(Point(*q)):
        return (float(q[0]), float(q[1])), "inside"
    return None, None


def drawn_edges(s: Solid, soft_deg: float = 20.0) -> list:
    """The edges (a, b) of *s* that are drawn as lines (:func:`solid_edge_lines`)."""
    normals = s.normals()
    cos_soft, cos_flat = math.cos(math.radians(float(soft_deg))), math.cos(math.radians(0.5))
    keep = []
    marks = s.marks or {}  # the Eraser's Ctrl (soft: not drawn) and Alt (hard: drawn) on single lines
    for (a, b), fs in s._edge_faces().items():
        mark = marks.get(mark_key(s.vertices[a], s.vertices[b])) if marks else None
        if mark is not None:
            if mark == "hard":
                keep.append((a, b))
            continue
        if len(fs) == 2 and fs[0] != fs[1]:
            c = float(normals[fs[0]] @ normals[fs[1]])
            if cos_soft < c < cos_flat:
                continue  # a soft fold: one surface
        keep.append((a, b))
    return keep


def solid_edge_lines(s: Solid, soft_deg: float = 20.0, lift: float = 0.0) -> list:
    """The lines SketchUp draws on a shaped building: every edge where its faces fold by the Soften angle or more,
    and the lines drawn across one flat face (between two parts of a wall), but not the soft folds of a curved or
    many-sided wall. Joined into polylines, on the edges (1:1: the 3D view draws a line in front of the faces it lies
    on), or lifted *lift* off the faces (never down into the ground)."""
    if not len(s.faces):
        return []
    normals = s.normals()
    keep = drawn_edges(s, soft_deg)
    vn = np.zeros_like(s.vertices)
    for f, face in enumerate(s.faces):
        for loop in face:
            vn[loop] += normals[f]
    length = np.linalg.norm(vn, axis=1, keepdims=True)
    vn = np.where(length > 1e-9, vn / np.maximum(length, 1e-12), [0.0, 0.0, 1.0])
    vn[:, 2] = np.maximum(vn[:, 2], 0.0)
    P = s.vertices + vn * lift
    nexts = {}
    for a, b in keep:
        nexts.setdefault(a, []).append(b)
        nexts.setdefault(b, []).append(a)
    used, lines = set(), []
    for a, b in keep:  # walk each chain of edges into one polyline (far fewer pieces to draw)
        if (min(a, b), max(a, b)) in used:
            continue
        chain = [a, b]
        used.add((min(a, b), max(a, b)))
        for forward in (True, False):
            while True:
                end = chain[-1] if forward else chain[0]
                step = next((c for c in nexts[end] if (min(end, c), max(end, c)) not in used), None)
                if step is None or len(nexts[end]) != 2:
                    break
                used.add((min(end, step), max(end, step)))
                if forward:
                    chain.append(step)
                else:
                    chain.insert(0, step)
        lines.append(P[chain])
    return lines


_PUSH_ANGLE_RE = re.compile(r"^(.*?)\s*@\s*([+-]?\d+(?:\.\d+)?)\s*(?:°|deg)?\s*$", re.I)
_PUSH_VERT_RE = re.compile(r"^(.*?)(?:\s+|\b)(v|vert|vertical|up)\s*$", re.I)
_PUSH_NORM_RE = re.compile(r"^(.*?)(?:\s+|\b)(n|norm|normal|perp|perpendicular)\s*$", re.I)
_PUSH_NUM_V_RE = re.compile(r"^([+-]?\d+(?:\.\d+)?)\s*v\s*$", re.I)
_PUSH_COPY_RE = re.compile(r"\bcopy\b", re.I)


def push_direction_for_angle(normal, angle_deg: float) -> np.ndarray:
    """Unit 3D extrusion vector tilted *angle_deg* degrees from vertical (+Z, or -Z for an underside) toward the
    face's horizontal downhill direction. ``angle_deg = 0`` is straight up ``(0, 0, 1)``; on a 25° roof slope
    ``angle_deg = 25`` matches the face normal exactly. Raises :class:`FaceError` when the angle is too flat
    against the face (``direction @ normal <= 0.15``)."""
    n = np.asarray(normal, float).reshape(3)
    nn = float(np.linalg.norm(n))
    if nn < 1e-9:
        raise FaceError("Face has no normal.")
    n = n / nn
    up = np.array([0.0, 0.0, -1.0]) if float(n[2]) < -0.15 else np.array([0.0, 0.0, 1.0])
    h = np.array([n[0], n[1], 0.0], float)
    hn = float(np.linalg.norm(h))
    h = h / hn if hn > 1e-6 else np.array([1.0, 0.0, 0.0])
    rad = math.radians(float(angle_deg))
    vec = math.cos(rad) * up + math.sin(rad) * h
    vec = vec / max(float(np.linalg.norm(vec)), 1e-12)
    if float(np.dot(vec, n)) <= 0.15:
        raise FaceError(f"Push/Pull angle {angle_deg:g}° is too flat against that face.")
    return vec


def parse_push_pull_input(text: str) -> dict | None:
    """Parse VCB Push/Pull input carrying a vertical/angle direction or ``copy`` keyword:
    ``3 @0`` (3 m straight up, 0° from vertical), ``3 @25`` (3 m at 25° from vertical), ``3 v`` / ``3v`` (3 m
    vertical), ``3 n`` (perpendicular), ``3 @15 copy``, ``3 v copy``, ``3 copy``, or ``@0`` / ``@15`` (reuse
    previous distance at that angle). Returns ``None`` for plain numbers or unrelated text."""
    from .. import cad

    s = (text or "").strip()
    if not s or "," in s:
        return None
    copy_flag = None
    if _PUSH_COPY_RE.search(s):
        copy_flag = True
        s = re.sub(r"\s+", " ", _PUSH_COPY_RE.sub(" ", s)).strip()
        if not s:
            return None  # bare "copy" is the CAD COPY command, not a Push/Pull distance
    mode = None
    angle_deg = None
    dist_part = s
    m = _PUSH_ANGLE_RE.match(s)
    if m:
        dist_part = m.group(1).strip()
        mode = "angle"
        angle_deg = float(m.group(2))
    else:
        m = _PUSH_NUM_V_RE.match(s)
        if m:
            dist_part = m.group(1).strip()
            mode = "vertical"
            angle_deg = 0.0
        else:
            m = _PUSH_VERT_RE.match(s)
            if m and m.group(1).strip():
                dist_part = m.group(1).strip()
                mode = "vertical"
                angle_deg = 0.0
            else:
                m = _PUSH_NORM_RE.match(s)
                if m and m.group(1).strip():
                    dist_part = m.group(1).strip()
                    mode = "normal"
    if mode is None and copy_flag is None:
        return None  # plain distance (e.g. "3" or "2.5m") -> normal _typed_after_drag
    dist = None
    if dist_part:
        try:
            dist = float(cad.parse_length(dist_part))
        except cad.CadInputError:
            return None
    elif mode != "angle":
        return None
    return {"distance": dist, "mode": mode, "angle_deg": angle_deg, "copy": copy_flag}


def push_solid_face(s: Solid, point, normal, distance: float, soft: float | None = None,
                    copy: bool = False, direction=None) -> Solid:
    """Push/Pull the face of *s* under *point* along its normal or *direction*, updating any CutZones."""
    f = s.face_at(point, normal)
    if f is None:
        f = s.face_at(point, normal, tol=0.05)
    if f is None:
        raise FaceError("Click on a face of the building.")
    n = s.normal(f)
    targets = f if direction is not None else (s.wall_run(f, soft) if soft else f)
    out = s.push_pull(targets, distance, copy=bool(copy), direction=direction)
    if s.zones:
        from .. import wallcut

        if direction is not None:
            dv = np.asarray(direction, float)
            dv = dv / max(float(np.linalg.norm(dv)), 1e-12)
            eff_d = float(distance) * float(np.dot(dv, n))
        else:
            eff_d = float(distance)
        out = out.with_zones(wallcut.follow_push(s, f, eff_d, s.zones))
    return out


class _FacePushKeys(QtCore.QObject):
    """Up arrow or V in Push/Pull toggles Straight Up (+Z) vs Perpendicular extrusion on sloped faces."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        t = e.type()
        if t not in (QtCore.QEvent.ShortcutOverride, QtCore.QEvent.KeyPress):
            return False
        if self.win.click_mode != "pushpull" or getattr(self.win, "is_presenting", False):
            return False
        if e.modifiers() & (Qt.ControlModifier | Qt.AltModifier):
            return False
        if e.key() not in (Qt.Key_Up, Qt.Key_V):
            return False
        if t == QtCore.QEvent.ShortcutOverride:
            e.accept()
            return True
        if e.isAutoRepeat():
            return True
        return bool(self.win.toggle_push_vertical())


class FaceTools(SmoothPush, PushThings):
    def _init_faces(self):
        self._face_draw = None  # the Rectangle / Line / Offset on a face under way: {"mode", "bid", "solid", ...}
        self._push_vertical = False
        plotter = getattr(self, "plotter", None)
        interactor = getattr(plotter, "interactor", None) if plotter is not None else None
        if interactor is not None:
            self._face_push_keys = _FacePushKeys(self)
            interactor.installEventFilter(self._face_push_keys)
        orig_typed = getattr(self, "_typed_after_drag", None)
        if orig_typed is not None and not getattr(orig_typed, "_face_push_wrapped", False):
            def _wrapped_typed_after_drag(text, _orig=orig_typed):
                if self._face_push_typed_text(text):
                    return True
                return _orig(text)
            _wrapped_typed_after_drag._face_push_wrapped = True
            self._typed_after_drag = _wrapped_typed_after_drag

    # ------------------------------------------------------------------ finding faces and edges
    def _face_under(self, x, y):
        """The building face under the mouse in a 3D view: {"bid", "solid", "face", "pos", "normal"} or None."""
        if self._in_plan(x, y):
            return None
        hit = self._model_hit(x, y)
        if hit is None or hit.get("bid") is None or hit.get("mid") is not None:
            return None
        b = self.project.building(hit["bid"])
        if b is None or not getattr(self, "_loose", lambda _b: True)(b.id):  # shut inside a group
            return None
        s = self.project.view_solid(b.id)  # its walls and its roof piece (roofs.py)
        f = s.face_at(hit["pos"], hit["normal"], tol=0.1)
        if f is None:
            return None
        ray = self._display_ray(x, y)
        if ray is not None:
            f = self._face_toward(s, f, hit["pos"], ray[1])
        n = s.normal(f)
        o = s.vertices[s.faces[f][0][0]]
        pos = np.asarray(hit["pos"], float)
        pos = pos - n * float(np.dot(pos - o, n))  # exactly on the face's plane
        return {"bid": b.id, "solid": s, "face": f, "pos": pos, "normal": n}

    @staticmethod
    def _face_toward(s, f, pos, d, tol: float = 0.1) -> int:
        """Face *f*, or, when it is turned away from the eye looking along *d* (a click right on an edge can land on
        the hidden face: the floor at a wall's foot, the roof at its top), the face through the same point that is
        turned to the eye most squarely, within *tol* (the picker lands a few cm off an edge; face_at allows 0.1 m).
        Seen from inside a building every face there is turned away: *f* stays."""
        if float(np.dot(s.normal(f), d)) <= 0:
            return f
        p = np.asarray(pos, float)
        best, best_k = f, 0.0
        for g in range(len(s.faces)):
            n = s.normal(g)
            k = float(np.dot(n, d))
            if k >= best_k or abs(float(np.dot(p - s.vertices[s.faces[g][0][0]], n))) > tol:
                continue
            poly, o, u, v = s.polygon2d(g)
            q = p - o
            if poly.distance(Point(float(q @ u), float(q @ v))) <= tol:
                best, best_k = g, k
        return best

    def _on_face_plane(self, x, y, fd):
        o, d = self._display_ray(x, y)
        n = fd["normal"]
        denom = float(np.dot(d, n))
        if abs(denom) < 1e-9:
            return None
        t = float(np.dot(fd["pos"] - o, n)) / denom
        return o + t * d if t > 0 else None

    def _face_2d(self, fd, p):
        poly, o, u, v = fd["solid"].polygon2d(fd["face"])
        q = np.asarray(p, float) - o
        return poly, o, u, v, Point(float(q @ u), float(q @ v))

    def _snap_to_face_edge(self, fd, p):
        """The point on the face's edges nearest *p*, pulled onto a corner or an edge's middle when close."""
        poly, o, u, v, q = self._face_2d(fd, p)
        ring = poly.exterior
        s = ring.interpolate(ring.project(q))
        xy = np.asarray(ring.coords)
        mids = (xy[:-1] + xy[1:]) / 2
        cands = np.vstack([xy[:-1], mids])
        dist = np.hypot(cands[:, 0] - s.x, cands[:, 1] - s.y)
        k = int(np.argmin(dist))
        if dist[k] <= max(0.4, self._snap_step()):
            s = Point(*cands[k])
        return o + s.x * u + s.y * v

    def _edge_under(self, x, y, bid):
        """(a, b, at): the end points of the shaped building's edge under the mouse (within a few pixels) and the
        point on it nearest the mouse, or None. Near a point (a corner, or lines meeting) a, b and at are that point."""
        b = self.project.building(bid)
        if b is None or (b.solid is None and b.roof is None):
            return None
        ren = self._view_at(x, y).renderer
        s = self.project.view_solid(b.id)  # its walls and its roof piece (roofs.py)
        zmin = s.vertices[:, 2].min()

        def disp(p):
            ren.SetWorldPoint(*p, 1.0)
            ren.WorldToDisplay()
            return np.array(ren.GetDisplayPoint()[:2])

        m = np.array([x, y], float)
        near = None
        for i in sorted({v for e in s.edges() for v in e}):  # a point first: raise just it
            p = s.vertices[i]
            if p[2] - zmin < 1e-6:
                continue  # the ground corners stay put
            px = float(np.linalg.norm(m - disp(p)))
            if px <= POINT_PICK_PX and (near is None or px < near[0]):
                near = (px, p.copy())
        if near is not None:
            return near[1], near[1].copy(), near[1].copy()
        best = None
        for i, j in s.edges():
            pa, pb = s.vertices[i], s.vertices[j]
            if pa[2] - zmin < 1e-6 and pb[2] - zmin < 1e-6:
                continue  # edges on the ground stay put
            da, db = disp(pa), disp(pb)
            d = db - da
            t = float(np.clip(np.dot(m - da, d) / max(np.dot(d, d), 1e-9), 0, 1))
            px = float(np.linalg.norm(m - (da + t * d)))
            if px <= EDGE_PICK_PX and (best is None or px < best[0]):
                best = (px, pa.copy(), pb.copy(), pa + t * (pb - pa))
        return None if best is None else best[1:]

    # ------------------------------------------------------------------ Rectangle on a face, Line, Offset
    def _face_rect_snap(self, fd, p):
        """Snap 3D point *p* on face *fd* to coplanar wall guides & face references.

        Priority within face snap tolerance:
        1. Guide Intersection (``"Intersection"``) — Guide × Guide and Guide × Face boundary
        2. Guide Point (``"Guide Point"``)
        3. Face Endpoint / Midpoint (``"Endpoint"`` / ``"Midpoint"``)
        4. On Guide (``"On Guide"``)
        5. Fallback: raw *p* with ``None`` label (normal grid stepping applies).
        """
        from .sketchtools import face_guides_2d

        p3 = np.asarray(p, float)[:3]
        if fd is None or "solid" not in fd or "face" not in fd:
            return p3, None
        poly, o, u, v, q = self._face_2d(fd, p3)
        q2 = np.array([q.x, q.y], float)
        tol = self._line_tol(fd)
        prj = getattr(self, "project", None)
        guides = getattr(prj, "guides", None) or ()
        gpts = getattr(prj, "guide_points", None) or ()
        fg = (
            face_guides_2d(guides, gpts, o, u, v, fd["normal"], poly_bounds=poly.bounds, poly=poly)
            if (guides or gpts)
            else {"lines": [], "intersections": [], "points": []}
        )

        # 1. Guide Intersection
        best_ix = None
        for pt in fg["intersections"]:
            d = float(np.hypot(*(q2 - pt)))
            if d <= tol and (best_ix is None or d < best_ix[0]):
                best_ix = (d, pt)
        if best_ix is not None:
            pt = best_ix[1]
            return o + float(pt[0]) * u + float(pt[1]) * v, "Intersection"

        # 2. Guide Point
        best_gp = None
        for pt in fg["points"]:
            d = float(np.hypot(*(q2 - pt)))
            if d <= tol and (best_gp is None or d < best_gp[0]):
                best_gp = (d, pt)
        if best_gp is not None:
            pt = best_gp[1]
            return o + float(pt[0]) * u + float(pt[1]) * v, "Guide Point"

        # 3. Face Endpoint / Midpoint
        rings = [np.asarray(r.coords, float)[:, :2] for r in [poly.exterior, *poly.interiors]]
        tol_em = min(tol, 0.20)
        best_end = None
        best_mid = None
        for r in rings:
            if len(r) < 2:
                continue
            pts_e = r[:-1]
            ed = np.hypot(pts_e[:, 0] - q2[0], pts_e[:, 1] - q2[1])
            k = int(np.argmin(ed))
            if ed[k] <= tol_em and (best_end is None or ed[k] < best_end[0]):
                best_end = (float(ed[k]), pts_e[k])
            pts_m = (r[:-1] + r[1:]) / 2.0
            md = np.hypot(pts_m[:, 0] - q2[0], pts_m[:, 1] - q2[1])
            km = int(np.argmin(md))
            if md[km] <= tol_em and (best_mid is None or md[km] < best_mid[0]):
                best_mid = (float(md[km]), pts_m[km])
        if best_end is not None and (best_mid is None or best_end[0] <= best_mid[0] + 0.15 * tol_em):
            pt = best_end[1]
            return o + float(pt[0]) * u + float(pt[1]) * v, "Endpoint"
        if best_mid is not None:
            pt = best_mid[1]
            return o + float(pt[0]) * u + float(pt[1]) * v, "Midpoint"

        # 4. On Guide (orthogonal projection onto nearest coplanar wall guide)
        best_g = None
        for gp, gu in fg["lines"]:
            proj = gp + float(np.dot(q2 - gp, gu)) * gu
            d = float(np.hypot(*(q2 - proj)))
            if d <= tol and (best_g is None or d < best_g[0]):
                best_g = (d, proj)
        if best_g is not None:
            pt = best_g[1]
            return o + float(pt[0]) * u + float(pt[1]) * v, "On Guide"

        return p3, None

    def _rect_edges_near(self, fd, p, screen=None):
        """[(the point on the edge, the edge's direction)] of the edges of face *fd* within RECT_EDGE_PX pixels of
        the mouse (*screen*; a hand's breadth at most without it), the nearest first."""
        poly, o, u, v, q = self._face_2d(fd, p)
        x0, y0, x1, y1 = poly.bounds
        most = 0.2 * max(min(x1 - x0, y1 - y0), 0.05)  # a narrow band still has room for its own clicks
        px = RECT_EDGE_PX
        if screen is not None:
            ren = self._view_at(*screen).renderer
            px *= max(1.0, float(self.plotter.interactor.devicePixelRatioF() or 1.0))
        found = []
        for ring in (poly.exterior, *poly.interiors):
            c = np.asarray(ring.coords)[:, :2]
            for a, b in zip(c[:-1], c[1:]):
                way = b - a
                size = float(np.linalg.norm(way))
                if size < 1e-6:
                    continue
                t = float(np.clip((np.array([q.x, q.y]) - a) @ way / size**2, 0.0, 1.0))
                at = a + t * way
                off = float(np.hypot(at[0] - q.x, at[1] - q.y))
                if off > (most if screen is not None else min(most, 0.02)):
                    continue
                s = o + at[0] * u + at[1] * v
                if screen is not None:
                    ren.SetWorldPoint(*s, 1.0)
                    ren.WorldToDisplay()
                    if float(np.hypot(*(np.array(ren.GetDisplayPoint()[:2]) - np.asarray(screen, float)[:2]))) > px:
                        continue
                found.append((off, s, (way[0] * u + way[1] * v) / size))
        return [(s, way) for _off, s, way in sorted(found, key=lambda e: e[0])]

    def _rect_follow(self, x, y) -> None:
        """A rectangle started on an edge two surfaces share goes on the one the mouse is over, as in SketchUp: from
        the foot of a wall up the wall or out over the ground, from its top on the wall or on the roof."""
        fd = self._face_draw
        if self.click_mode != "rect" or self._in_plan(x, y):
            return
        ground = float(self.project.ground_z())
        if fd is not None:
            if fd.get("mode") != "rect" or not fd.get("on_edge"):
                return
            start, centre = np.asarray(fd["start"], float), bool(fd.get("centre"))
        elif len(self._draw_pts) == 1:
            start = np.array([*np.asarray(self._draw_pts[0], float)[:2], ground])
            centre = bool(getattr(self, "_rect_from_centre", False))
            key = (*start, len(self.project.buildings))
            if getattr(self, "_rect_touch", (None, False))[0] != key:
                at = Point(*start[:2])
                self._rect_touch = key, any(b.polygon.distance(at) < 0.01 and b.polygon.boundary.distance(at) < 0.01
                                            for b in self.project.buildings)
            if not self._rect_touch[1]:
                return  # on open ground: nothing to go up
        else:
            return
        other = self._face_under(x, y)
        if other is not None:
            if fd is not None and other["bid"] == fd["bid"] and other["face"] == fd["face"]:
                return
            at = start.copy()
            foot = float(other["solid"].vertices[:, 2].min())
            if fd is None and abs(foot - ground) <= RECT_FOOT_M:
                at[2] = foot  # the ground is drawn at the lowest building's foot
            poly, o, u, v = other["solid"].polygon2d(other["face"])
            n = np.asarray(other["normal"], float)
            at = at - n * np.clip(float((at - o) @ n), -0.01, 0.01)
            d = at - o
            if abs(float(d @ n)) < 1e-6 and poly.boundary.distance(Point(float(d @ u), float(d @ v))) < 0.01:
                inner = poly.representative_point()  # well inside: the face is found again from it
                other.update(mode="rect", start=at, start_snap=None, centre=centre, on_edge=True,
                             pos=o + inner.x * u + inner.y * v)
                self._draw_pts, self._face_draw = [], other
                self._hint("Click the opposite corner on the face, or type width,height · Esc cancels")
                return
        if fd is None:
            return
        n = np.asarray(fd["normal"], float)
        foot = float(fd["solid"].vertices[:, 2].min())
        if abs(float(n[2])) > 0.9 or start[2] - foot > 0.01 or abs(foot - ground) > RECT_FOOT_M:
            return  # not at the foot of a wall
        g = self._ground_point(x, y)
        if g is None or float((np.asarray(g, float)[:2] - start[:2]) @ n[:2]) <= 0:
            return  # over the sky, or what is seen behind the building
        self._face_draw, self._draw_pts = None, [start[:2].copy()]
        hint = self._rect_started(start[:2])
        self._rect_from_centre = centre
        self._hint(hint)

    def _face_rect_click(self, x, y):
        """Rectangle tool: True/False when the click was about a face, None to draw on the ground as before."""
        fd = self._face_draw
        if fd is None:
            if self._draw_pts:
                return None  # a rectangle on the ground is under way
            fd = self._face_under(x, y)
            if fd is None:
                return None
            centre = bool(getattr(self, "_alt_held", lambda: False)())  # Alt: from the centre (ui/freerect.py)
            start_pt, start_snap = self._face_rect_snap(fd, fd["pos"])
            if start_snap is None:  # right on the edge it is shown on, not a few cm inside it (a thin strip is left)
                near = self._rect_edges_near(fd, start_pt, (x, y))
                if near:
                    start_pt, start_snap = near[0][0], "On Edge"
            poly, _o, _u, _v, at = self._face_2d(fd, start_pt)
            fd.update(mode="rect", start=start_pt, start_snap=start_snap, centre=centre,
                      on_edge=poly.boundary.distance(at) < 1e-3)
            self._face_draw = fd
            self._hint(("From the centre: click a corner on the same face" if centre else
                        "Click the opposite corner on the same face") + ", or type width,height · Esc cancels")
            return True
        p = self._on_face_plane(x, y, fd)
        if p is None:
            return False
        return self._finish_face_rect(self._face_rect_size(fd, p, (x, y)))

    def _face_rect_size(self, fd, p, screen=None):
        snapped, snap_lbl = self._face_rect_snap(fd, p)
        fd["snap_label"] = snap_lbl
        fd["snap_pt"] = snapped
        u, v = face_axes(fd["normal"])
        du, dv = float(np.dot(snapped - fd["start"], u)), float(np.dot(snapped - fd["start"], v))
        if snap_lbl is None:
            step = self._snap_step()
            if step:
                du, dv = round(du / step) * step, round(dv / step) * step
            # a side near an edge of the face goes right on it, and none goes past the face (under the ground)
            got = [False, False]
            for s, way in self._rect_edges_near(fd, snapped, screen):
                at = (float((s - fd["start"]) @ u), float((s - fd["start"]) @ v))
                level, upright = abs(float(way @ v)) < 1e-6, abs(float(way @ u)) < 1e-6
                if level and not got[1]:
                    dv, got[1] = at[1], True
                elif upright and not got[0]:
                    du, got[0] = at[0], True
                elif not level and not upright and not any(got):
                    (du, dv), got = at, [True, True]
                else:
                    continue
                fd["snap_label"], fd["snap_pt"] = "On Edge", s
            ring = fd["solid"].vertices[fd["solid"].faces[fd["face"]][0]] - fd["start"]
            du = float(np.clip(du, (ring @ u).min(), (ring @ u).max()))
            dv = float(np.clip(dv, (ring @ v).min(), (ring @ v).max()))
        return du, dv

    @staticmethod
    def _face_rect_corner(fd, du, dv) -> tuple:
        """(first corner, width, height along the face's axes) of the rectangle from the first click out by (du, dv):
        corner to corner, or from the centre (Alt at the first click) twice as big each way."""
        if not fd.get("centre"):
            return fd["start"], du, dv
        u, v = face_axes(fd["normal"])
        return fd["start"] - du * u - dv * v, 2 * du, 2 * dv

    @staticmethod
    def _typed_rect_way(fd, w, h) -> list:
        """The typed *w* and *h* along the face's axes, out from the first click the way the mouse went, as on the
        ground (a minus turns that side round). A side with no room there goes the other way if it fits there: the
        mouse may be on its way to the command line. (They always went right and up: from a wall's right-hand corner
        that is off the wall, and nothing was drawn.)"""
        ring = fd["solid"].vertices[fd["solid"].faces[fd["face"]][0]] - fd["start"]
        out = []
        for size, axis, way in zip((w, h), face_axes(fd["normal"]), fd.get("mouse_way") or (0.0, 0.0)):
            along = ring @ axis
            room = {1.0: float(along.max()) + 1e-3, -1.0: -float(along.min()) + 1e-3}
            side = -1.0 if way < -1e-6 else 1.0
            if size > 0 and size > room[side] and size <= room[-side]:
                side = -side
            out.append(side * size)
        return out

    def _finish_face_rect(self, size):
        fd = self._face_draw
        du, dv = size
        if abs(du) < 0.01 or abs(dv) < 0.01:
            return False
        u, v = face_axes(fd["normal"])
        a, du, dv = self._face_rect_corner(fd, du, dv)
        corners = [a, a + du * u, a + du * u + dv * v, a + dv * v]
        self._cancel_drawing()
        return self._face_edit(lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], corners),
                               f"{abs(du):.2f} × {abs(dv):.2f} m drawn on the face · Push/Pull (P) it in or out, "
                               "or Move (M) or Rotate (Q) it on the face")

    def _face_tool_click(self, mode, x, y):
        """Line and Offset tools."""
        fd = self._face_draw
        if fd is None:
            fd = self._face_under(x, y)
            if fd is None:
                self._hint("Click on a face of a building" + (" (on one of its edges)" if mode == "line" else ""))
                return False
            fd["mode"] = mode
            if mode == "line":
                start, kind = self._line_point(fd, fd["pos"], None)
                fd["start"] = fd["pos"] if start is None else start
                fd["path"] = [fd["start"]]
                fd["from_edge"] = kind == "edge"
                self._line_hint(fd)
            else:
                self._hint("Move the mouse inwards or outwards and click, or type the distance · double-click repeats the last "
                           "Offset · Esc cancels")
                fd["click"] = self._click_stamp(x, y)
            self._face_draw = fd
            self._face_preview(x, y)
            return True
        if mode == "offset" and self._clicked_again(fd.get("click"), x, y) and getattr(self, "_last_offset", None):
            return self._finish_offset(self._last_offset)  # SketchUp: a double click repeats the last Offset
        if mode == "line":
            self._line_onto_face_under(fd, x, y)
        p = self._on_face_plane(x, y, fd)
        if p is None:
            return False
        if mode == "line":
            return self._line_click(fd, p, screen=(x, y))
        d = self._offset_distance(fd, p)
        if not d:
            return False
        return self._finish_offset(d)

    # ------------------------------------------------------------------ Line on a face: bent lines, closed shapes
    def _line_onto_face_under(self, fd, x, y) -> bool:
        """While only its first point is down, the Line goes on the face the mouse is on, as in SketchUp: a point on
        a line drawn before (or on a wall's corner) is on the edge of two faces, and the first click landed on either
        of them. Before, the line kept to that one: on the other it went back to its first point (0.00 m) and clicks
        were refused. True when it moved to another face."""
        if len(fd.get("path", ())) != 1:
            return False
        other = self._face_under(x, y)
        if other is None or other["bid"] != fd["bid"] or other["face"] == fd["face"]:
            return False
        start = np.asarray(fd["path"][0], float)
        poly, o, u, v = other["solid"].polygon2d(other["face"])
        d = start - o
        if abs(float(d @ np.asarray(other["normal"], float))) > 1e-3 or \
                poly.boundary.distance(Point(float(d @ u), float(d @ v))) > 1e-3:
            return False  # its first point is not on that face's edge
        inner = poly.representative_point()  # well inside: the face is found again from it when the line is made
        fd.update(solid=other["solid"], face=other["face"], normal=np.asarray(other["normal"], float),
                  pos=o + inner.x * u + inner.y * v, from_edge=True)
        self._line_hint(fd)
        return True

    def _line_tol(self, fd) -> float:
        """How near an edge (m) a Line click counts as on it: the snap step or 0.4 m, but at most a fifth of the
        face's smaller side (a narrow band still has room for its own clicks)."""
        x0, y0, x1, y1 = fd["solid"].polygon2d(fd["face"])[0].bounds
        return min(max(0.4, self._snap_step()), 0.2 * max(min(x1 - x0, y1 - y0), 0.05))

    def _line_lock_deg(self) -> float:
        """How near level or upright a line on a face is made exactly so; with AXIS (F6) off, never."""
        return LINE_LOCK_DEG if getattr(self, "axis_snap_on", True) else 0.0

    def _line_point(self, fd, p, prev):
        """(3D point, "edge" | "inside") where a Line click at *p* (on the face's plane) lands, or (None, None)."""
        poly, o, u, v, q = self._face_2d(fd, p)
        prev2 = None if prev is None else np.array([(prev - o) @ u, (prev - o) @ v])
        xy, kind = line_point_on_face(poly, prev2, (q.x, q.y), self._line_tol(fd), self._snap_step(),
                                      self._line_lock_deg())
        if xy is None:
            return None, None
        return o + xy[0] * u + xy[1] * v, kind

    def _line_hint(self, fd):
        wall = abs(float(fd["normal"][2])) < 0.3
        n = len(fd["path"])
        if fd["from_edge"]:
            msg = ("Click another edge to split the face (clicks inside bend the line)" if n == 1
                   else f"{n - 1} side(s) · click an edge to finish, or the first point to close a shape")
        else:
            msg = "Click corners inside the face, then the first point again: the shape becomes a face of its own"
        if wall and n == 1:
            msg += " · R: a level line round every wall at this height"
        self._hint(msg + " · Esc cancels")

    def _face_line_close_hit(self, fd, p, screen=None) -> bool:
        """True when the on-face Line cursor *p* is magnetically close to the starting point to close a loop."""
        path = fd.get("path") if fd else None
        if not path or len(path) < 3 or p is None:
            return False
        first = np.asarray(path[0], float)
        last = np.asarray(path[-1], float)
        cur = np.asarray(p, float)
        edge_world = float(np.linalg.norm(first - last))
        if edge_world < 1e-4:
            return False
        dist_world = float(np.linalg.norm(cur - first))
        dist_last = float(np.linalg.norm(cur - last))
        if dist_world <= 1e-6:
            return True

        if screen is not None and hasattr(self, "_pp_make_projector"):
            ren = self._renderer_at(*screen) if hasattr(self, "_renderer_at") else getattr(getattr(self, "plotter", None), "renderer", None)
            proj = self._pp_make_projector(ren)
            if proj is not None:
                interactor = getattr(getattr(self, "plotter", None), "interactor", None)
                dpr = max(1.0, float(interactor.devicePixelRatioF() or 1.0)) if interactor is not None else 1.0
                lift = np.asarray(fd["normal"], float) * 0.03
                world_pts = np.array([cur, first, first + lift, last + lift], dtype=np.float64)
                sxy, front = proj(world_pts)
                scr = np.asarray(screen, float)[:2]
                if (len(front) == 4 and np.all(front[:3]) and np.all(np.isfinite(sxy[:3]))
                        and float(np.linalg.norm(sxy[0] - scr)) <= 4.0 * dpr):
                    d_px = min(float(np.linalg.norm(scr - sxy[1])), float(np.linalg.norm(scr - sxy[2])))
                    if bool(front[3]) and np.all(np.isfinite(sxy[3])):
                        edge_px = float(np.linalg.norm(sxy[2] - sxy[3]))
                        d_last_px = float(np.linalg.norm(scr - sxy[3]))
                    else:
                        edge_px = 1e6
                        d_last_px = 1e6
                    max_px = min(14.0 * dpr, max(4.0 * dpr, 0.45 * edge_px))
                    return bool(d_px <= max_px and d_px < d_last_px and dist_last > 1e-4)

        max_world = min(self._line_tol(fd), 0.45 * edge_world)
        return bool(dist_world <= max_world and dist_world < dist_last)

    def _line_click(self, fd, p, screen=None):
        path = fd["path"]
        if self._face_line_close_hit(fd, p, screen=screen):  # back to the start: a shape
            self._cancel_drawing()
            return self._face_edit(lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], path),
                                   f"A {len(path)}-sided shape drawn on the face · Push/Pull (P) it in or out, or "
                                   "Move (M) or Rotate (Q) it on the face")
        q, kind = self._line_point(fd, p, path[-1])
        if q is None:
            self._hint("Keep the line on the face it started on · Esc cancels")
            return False
        if np.linalg.norm(q - path[-1]) < 1e-3:
            return False
        if len(path) >= 3 and np.linalg.norm(q - path[0]) <= self._line_tol(fd):  # back to the start: a shape
            self._cancel_drawing()
            return self._face_edit(lambda: self.project.draw_on_face(fd["bid"], fd["pos"], fd["normal"], path),
                                   f"A {len(path)}-sided shape drawn on the face · Push/Pull (P) it in or out, or "
                                   "Move (M) or Rotate (Q) it on the face")
        if kind == "edge" and fd["from_edge"]:
            line = [*path, q]
            length = sum(float(np.linalg.norm(b - a)) for a, b in zip(line, line[1:]))
            self._cancel_drawing()
            return self._face_edit(lambda: self.project.split_face(fd["bid"], fd["pos"], fd["normal"], *line),
                                   f"Face split by a {length:.2f} m line · Push/Pull (P) a part in or out, or Move "
                                   "(M) the line up for a pitched roof")
        path.append(q)
        self._line_hint(fd)
        return True

    def _face_line_key(self, mode) -> bool:
        """R (the Rectangle key) while a Line is under way on a wall: the line round every wall at the height of
        its first point, instead of changing tools (as A / L do while drawing a Polygon)."""
        fd = self._face_draw
        if mode != "rect" or fd is None or fd.get("mode") != "line" or abs(float(fd["normal"][2])) > 0.3:
            return False  # on a roof R is the Rectangle, as always
        self._line_round(fd)
        return True

    def _line_round(self, fd, height=None) -> bool:
        """A level line round every wall of the building: at the line's first point, or *height* above the ground
        floor (minus: down from the top of the walls)."""
        b = self.project.building(fd["bid"])
        if b is None:
            return False
        if abs(float(fd["normal"][2])) > 0.3:
            self._hint("A line round the walls starts on a wall: click a wall at the height you want · Esc cancels")
            return False
        if height is None:
            z = float(fd["path"][0][2])
            step = self._snap_step()
            if step:
                z = b.base_z + round((z - b.base_z) / step) * step
        else:
            z = (b.base_z + height) if height >= 0 else (b.roof_z + height)
        self._cancel_drawing()
        return self._face_edit(lambda: self.project.line_round(b.id, z),
                               f"A level line round the walls {z - b.base_z:.2f} m up · Push/Pull (P) the band above "
                               "or below it in or out (a curved wall's band moves as one)")

    def _offset_distance(self, fd, p):
        poly, o, u, v, q = self._face_2d(fd, p)
        if not poly.contains(q):
            return None
        d = float(poly.exterior.distance(q))
        step = self._snap_step()
        return round(d / step) * step if step else d

    def _finish_offset(self, d):
        self._last_offset = d
        fd = self._face_draw
        self._cancel_drawing()
        return self._face_edit(lambda: self.project.offset_face(fd["bid"], fd["pos"], fd["normal"], d),
                               f"Offset {d:.2f} m · Push/Pull (P) the inner face (a parapet, a frame, a roof light)")

    def _face_typed(self, text) -> bool:
        """A typed value for the face drawing under way: width,height for a rectangle, a distance for Offset."""
        fd = self._face_draw
        if fd is None:
            return False
        if hasattr(self, "_face_angle_typed") and self._face_angle_typed(text):
            return True
        from .. import cad

        try:
            if fd["mode"] == "rect":
                parts = [cad.parse_length(t) for t in text.replace(";", ",").split(",")]
                if len(parts) != 2:
                    raise ValueError("Type the width and height, e.g. 3,2")
                if fd.get("centre"):  # from the centre: the typed size is the whole rectangle
                    parts = [p / 2.0 for p in parts]
                else:
                    parts = self._typed_rect_way(fd, *parts)
                return self._finish_face_rect(parts) or True
            if fd["mode"] == "offset":
                return self._finish_offset(cad.parse_length(text)) or True
            if fd["mode"] == "line" and hasattr(self, "_face_line_length"):  # a length: the next point (su_keys.py)
                done = self._face_line_length(fd, text)
                if done is not None:
                    return done
            words = text.strip().split(None, 1)
            if fd["mode"] == "line" and words and words[0].lower() in ROUND_WORDS:  # R, R 9.5, R -0.6
                height = cad.parse_length(words[1]) if len(words) > 1 else None
                return self._line_round(fd, height) or True
        except ValueError as e:
            self.cmd_bar.log(str(e))
            return True
        return False

    def _face_preview(self, x, y):
        fd = self._face_draw
        if fd["mode"] == "line":
            self._line_onto_face_under(fd, x, y)
        p = self._on_face_plane(x, y, fd)
        if p is None:
            return
        lift = fd["normal"] * 0.03  # just in front of the face
        if fd["mode"] == "rect":
            du, dv = self._face_rect_size(fd, p, (x, y))
            fd["mouse_way"] = (du, dv)  # a typed size goes this way too
            a, du, dv = self._face_rect_corner(fd, du, dv)  # from the centre with Alt
            u, v = face_axes(fd["normal"])
            a = a + lift
            ring = np.array([a, a + du * u, a + du * u + dv * v, a + dv * v, a])
            snap_lbl = fd.get("snap_label")
            snap_pt = fd.get("snap_pt")
            lbl = f"{abs(du):.2f} × {abs(dv):.2f} m"
            lines = [ring]
            if snap_lbl is not None and snap_pt is not None:
                lbl = f"{lbl} · {snap_lbl}"
                c = np.asarray(snap_pt, float) + lift
                r = 0.14
                lines.append(np.array([c + r * u, c + r * v, c - r * u, c - r * v, c + r * u], float))
            self._show_preview(lines, [a + (du * u + dv * v) / 2], [lbl])
        elif fd["mode"] == "line":
            path = fd["path"]
            closing = self._face_line_close_hit(fd, p, screen=(x, y))
            if closing:
                end = path[0]
            else:
                end, _kind = self._line_point(fd, p, path[-1])
                if end is None:
                    end = p
            pts = np.vstack([*path, end]) + lift
            a, b = pts[-2], pts[-1]
            length = float(np.linalg.norm(b - a))
            label = f"Close · {length:.2f} m" if closing else f"{length:.2f} m"
            self._show_preview([pts], [(a + b) / 2], [label])
        else:
            d = self._offset_distance(fd, p)
            if not d:
                return
            poly, o, u, v, _q = self._face_2d(fd, p)
            inner = poly.buffer(-d, join_style="mitre", mitre_limit=10.0)
            rings = []
            for g in getattr(inner, "geoms", [inner]):
                if not g.is_empty:
                    xy = np.asarray(g.exterior.coords)
                    rings.append(o + lift + xy[:, :1] * u + xy[:, 1:2] * v)
            if rings:
                self._show_preview(rings, [rings[0][0]], [f"Offset {abs(d):.2f} m" + (" outwards" if d < 0 else "")])

    def _face_edit(self, fn, msg):
        roofs_before = {b.id: len(b.roof.solid.faces) for b in self.project.buildings if b.roof is not None}
        try:
            b = fn()
        except ValueError as e:
            self._hint(str(e))
            self.statusBar().showMessage(str(e))
            return False
        self._after_model_change(select=[b.id])
        self._select_drawn_roof(b, roofs_before)
        self._hint(msg)
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ drags: Push/Pull a face, Move an edge
    def _begin_face_drag(self, hit, b):
        """Push/Pull on a shaped building: the face under the mouse, along its normal (or straight up when toggled)."""
        s = self.project.view_solid(b.id)  # its walls and its roof piece (roofs.py)
        f = s.face_at(hit["pos"], hit["normal"], tol=0.1)
        if f is None:
            return None
        n = s.normal(f)
        soft = float(getattr(self, "soften_angle", 20.0))  # a curved wall's facets (or its band) move as one
        d = {"kind": "face", "ids": [b.id], "pos": np.asarray(hit["pos"], float), "normal": n, "dir": n,
             "soft": soft, "run": len(s.wall_run(f, soft))}
        mark = getattr(self, "_roof_push_marked", None)  # roof face routing (ui/roofobject.py)
        d = mark(d, b, hit) if mark is not None else d
        if d is not None and not d.get("roofpush") and getattr(self, "_push_vertical", False):
            if 0.15 < float(n[2]) < 0.999:
                d["push_vertical"] = True
                d["push_dir"] = np.array([0.0, 0.0, 1.0])
                d["dir"] = np.array([0.0, 0.0, 1.0])
                d["push_angle_deg"] = 0.0
                d["run"] = 1
        return d

    def toggle_push_vertical(self) -> bool:
        """Up arrow / V in Push/Pull: toggle Straight Up (+Z) vs Perpendicular extrusion on sloped faces."""
        d = getattr(self, "_drag", None)
        if d is not None and d.get("kind") == "face" and not d.get("roofedge"):
            n = np.asarray(d["normal"], float)
            if float(n[2]) <= 0.15:
                msg = "Straight Up (vertical) Push/Pull works on sloped roof faces · this face is vertical"
                self._hint(msg)
                self.statusBar().showMessage(msg)
                return True
            on = not bool(d.get("push_vertical", False))
            d["push_vertical"] = on
            if on:
                if d.get("roofpush"):
                    d["roofpush"] = False
                    d["roof_solid"] = True
                d["push_dir"] = np.array([0.0, 0.0, 1.0])
                d["dir"] = np.array([0.0, 0.0, 1.0])
                d["push_angle_deg"] = 0.0
                d["run"] = 1
                msg = ("Push/Pull: Straight Up (vertical, 0°) · press Up or V for Perpendicular · "
                       "or type distance @angle (e.g. 3 @0, 3 @25, 3 v)")
            else:
                d["push_dir"] = None
                d["dir"] = n
                d["push_angle_deg"] = None
                msg = "Push/Pull: Perpendicular to face · press Up or V for Straight Up (vertical)"
            if "_last_ray" in d:
                try:
                    self._face_drag_update(d, *d["_last_ray"])
                except ValueError:
                    pass
            self._hint(msg)
            self.statusBar().showMessage(msg)
            return True
        if self.click_mode != "pushpull":
            return False
        on = not bool(getattr(self, "_push_vertical", False))
        self._push_vertical = on
        msg = ("Straight Up (vertical) Push/Pull ON · drag a sloped roof face straight up · "
               "press Up or V again for Perpendicular"
               if on else "Push/Pull: Perpendicular to face · press Up or V for Straight Up (vertical)")
        self._hint(msg)
        self.statusBar().showMessage(msg)
        return True

    @staticmethod
    def _face_moved(d, t, exactly=""):
        what = f"Band of {d['run']} faces" if d.get("run", 1) > 1 else "Face"
        if d.get("push_dir") is not None:
            ang = d.get("push_angle_deg")
            if d.get("push_vertical") or (ang is not None and abs(float(ang)) < 1e-6):
                verb = "pulled straight up" if t >= 0 else "pushed straight down"
                return f"{what} {verb} {exactly}{abs(t):.2f} m (vertical, 0°)"
            if ang is not None:
                return f"{what} {'pulled out' if t >= 0 else 'pushed in'} {exactly}{abs(t):.2f} m (at {ang:g}° from vertical)"
        return f"{what} {'pulled out' if t >= 0 else 'pushed in'} {exactly}{abs(t):.2f} m"

    def _face_push_status(self, d, t) -> str:
        n = np.asarray(d["normal"], float)
        base = self._face_moved(d, t)
        if 0.15 < float(n[2]) < 0.999:
            toggle = "Up/V: perpendicular" if d.get("push_vertical") else "Up/V: vertical"
            return f"{base} · {toggle} · type e.g. 3 @0, 3 @25 or 3 v"
        return base + " · type a distance to make it exact"

    def _begin_edge_drag(self, x, y, hit):
        """Move near an edge of a building: it goes up, down or sideways (ui/edge_drags.py)."""
        e = self._edge_under(x, y, hit["bid"]) or self._edge_press(x, y, hit)
        if e is None:
            return None
        a, b, at = e
        return {"kind": "edge", "ids": [hit["bid"]], "a": a, "b": b, "pos": at, "dir": np.array([0.0, 0.0, 1.0]),
                "point": bool(np.allclose(a, b))}

    # ------------------------------------------------------------------ Push/Pull a flat roof's side out over a gap
    def _offer_roof_edge(self, drag, hit, b, x, y):
        """gui._begin_drag (Push/Pull): pressed on a flat roof near one of its sides, the drag may pull that side out
        instead; the way the mouse first goes decides (_choose_roof_edge)."""
        if drag is None or hit.get("normal") is None or float(np.asarray(hit["normal"], float)[2]) < 0.99:
            return
        if getattr(b, "roof", None) is not None:  # the walls' flat top is under a roof piece (roofs.py)
            return
        s = b.solid if b.solid is not None else Solid.from_prism(b.polygon, b.base_z, b.roof_z)
        pos = np.asarray(hit["pos"], float)
        f = s.face_at(pos, (0.0, 0.0, 1.0), tol=0.1)
        found = None if f is None else s.roof_edge(f, pos, float(getattr(self, "soften_angle", 20.0)))
        if found is None:
            return
        a, e_b, _walls = found
        pa, pb = s.vertices[a], s.vertices[e_b]
        edge = LineString([tuple(pa[:2]), tuple(pb[:2])])
        poly = s.polygon2d(f)[0]
        x0, y0, x1, y1 = poly.bounds
        if edge.distance(Point(float(pos[0]), float(pos[1]))) > max(0.4, ROOF_EDGE_NEAR * min(x1 - x0, y1 - y0)):
            return
        e = pb[:2] - pa[:2]
        n = np.array([e[1], -e[0], 0.0]) / max(float(np.hypot(*e)), 1e-12)  # outwards: the roof's loop turns left
        drag["edge_choice"] = {"x": x, "y": y, "pos": pos, "n": n, "bid": b.id}

    def _choose_roof_edge(self, d, x, y) -> bool:
        """gui._drag_update while the way is not decided: True keeps waiting (the mouse has hardly moved). Then a
        sideways move turns the drag into the roof edge's (self._drag changes); an up or down one leaves it as it was."""
        c = d["edge_choice"]
        if abs(x - c["x"]) + abs(y - c["y"]) < ROOF_EDGE_PX:
            return True
        del d["edge_choice"]
        if self._sideways(c, x, y):
            self._drag = self._held_on(d, self._roof_edge_drag(d, c))
            self._hint("Roof edge: drag it out over the gap (it stops at the next block) or back in, then type a "
                       "distance to make it exact")
        return False

    def _sideways(self, c, x, y) -> bool:
        """Did the mouse go out along the roof side's normal (rather than up or down) on the screen?"""
        ren = self._renderer_at(c["x"], c["y"]) if hasattr(self, "_renderer_at") else self.plotter.renderer
        ren = ren or self.plotter.renderer

        def at(p):
            ren.SetWorldPoint(*np.asarray(p, float), 1.0)
            ren.WorldToDisplay()
            return np.array(ren.GetDisplayPoint()[:2], float)

        p = c["pos"]
        o = at(p)
        sz, sn = at(p + np.array([0.0, 0.0, 1.0])) - o, at(p + c["n"]) - o  # pixels a metre up / out
        lz, ln = float(np.linalg.norm(sz)), float(np.linalg.norm(sn))
        m = np.array([x - c["x"], y - c["y"]], float)
        if ln < 0.2 * lz:  # looking straight at that side: out hardly shows
            return False
        if lz < 0.2 * ln:  # looking down on the roof: up hardly shows
            return True
        det = sz[0] * sn[1] - sz[1] * sn[0]
        if abs(det) < 1e-6 * lz * ln:
            return abs(float(m @ sn)) / ln > 1.2 * abs(float(m @ sz)) / lz
        up = (m[0] * sn[1] - m[1] * sn[0]) / det  # m = up * sz + out * sn
        out = (sz[0] * m[1] - sz[1] * m[0]) / det
        return abs(out) * ln > 1.2 * abs(up) * lz

    def _roof_edge_drag(self, d, c) -> dict:
        bid = c["bid"]
        return {"kind": "face", "roofedge": True, "ids": [bid], "pos": c["pos"], "normal": np.array([0.0, 0.0, 1.0]),
                "dir": c["n"], "soft": float(getattr(self, "soften_angle", 20.0)), "run": 1, "base": d["base"],
                "gaps": self.project.roof_edge_gaps(bid, c["pos"], base=d["base"])}

    def _block_name(self, bid) -> str:
        b = self.project.building(bid)
        return (getattr(b, "name", None) or f"building #{bid}") if b is not None else f"building #{bid}"

    @staticmethod
    def _roof_edge_moved(t, exactly="") -> str:
        return f"Roof edge {'pulled out' if t >= 0 else 'pushed in'} {exactly}{abs(t):.2f} m"

    def _overlap_face_static(self, d, bid: int):
        static = d.get("_overlap_static")
        if static is None and hasattr(self, "_overlap_colliders"):
            static = self._overlap_colliders(ignore_buildings=[bid])
            d["_overlap_static"] = static
        return static or []

    def _overlap_face_free(self, d, bid: int):
        """_overlap_face_static without what the building was in already before the drag (overlap.let_go)."""
        free = d.get("_overlap_free")
        if free is None:
            from .. import overlap

            static = self._overlap_face_static(d, bid)
            b0 = (d.get("base") or {}).get("buildings", {}).get(bid) or self.project.building(bid)
            c0 = overlap.collider_from_building(b0) if b0 is not None and static else None
            free = d["_overlap_free"] = static if c0 is None else overlap.let_go([c0], static)
        return free

    def _overlap_clamp_face_t(self, d, t: float) -> tuple[float, str | None]:
        """_overlap_clamp_face_now, worked out once for a distance: a mouse move inside a snap step asks for the same
        one again."""
        if not d.get("base"):
            return self._overlap_clamp_face_now(d, t)
        way = d.get("push_dir")
        key = (float(t), None if way is None else tuple(np.asarray(way, float)), d.get("soft"), id(d["base"]),
               *(bool(d.get(k)) for k in ("pushcopy", "roofedge", "roofpush", "roof_solid")))
        kept = d.get("_overlap_t")
        if kept is None or kept[0] != key:
            kept = d["_overlap_t"] = (key, self._overlap_clamp_face_now(d, t))
        return kept[1]

    def _overlap_clamp_face_now(self, d, t: float) -> tuple[float, str | None]:
        """Clamp Push/Pull face distance *t* so it never penetrates models above, below, or beside it."""
        from .. import line_erase, overlap
        from ..project import _solid_of

        if abs(float(t)) <= 1e-9 or not hasattr(self, "_overlap_colliders"):
            return float(t), None
        bid = d["ids"][0]
        static = self._overlap_face_static(d, bid)
        if not static:
            return float(t), None
        prj = self.project
        b0 = (d.get("base") or {}).get("buildings", {}).get(bid) or prj.building(bid)
        if b0 is None:
            return float(t), None

        n = np.asarray(d["normal"], float)
        # Fast exact vertical clamp for flat roofs, level sheets (drawn flat faces), and floor faces
        if (abs(float(n[2])) > 0.99 and d.get("push_dir") is None
                and not d.get("roofedge") and not d.get("roofpush") and not d.get("roof_solid")):
            s0 = _solid_of(b0)
            f = s0.face_at(d["pos"], d["normal"])
            face_poly = None
            if f is not None:
                try:
                    fc = s0.faces[f]
                    outer_xy = s0.vertices[list(fc.outer), :2]
                    holes_xy = [s0.vertices[list(h), :2] for h in fc.holes]
                    face_poly = overlap._clean_poly(shapely.Polygon(outer_xy, holes_xy))
                except Exception:
                    face_poly = None
            if face_poly is None or face_poly.is_empty:
                face_poly = b0.polygon
            moving_top = float(n[2]) > 0
            delta_z = float(t) if moving_top else -float(t)
            if line_erase.is_level_sheet(b0):
                z_sheet = float(s0.vertices[:, 2].mean()) if len(s0.vertices) else float(b0.base_z)
                fz0 = fz1 = z_sheet
            else:
                pz = float(np.asarray(d["pos"], float)[2])
                if moving_top:
                    fz0, fz1 = float(b0.base_z), pz
                else:
                    fz0, fz1 = pz, max(float(b0.roof_z), float(b0.top_z) if b0.top_z is not None else float(b0.roof_z))
            clamped_dz, blocker = overlap.clamp_push_z(face_poly, fz0, fz1, delta_z, static, moving_top=moving_top)
            if blocker is not None:
                return (clamped_dz if moving_top else -clamped_dz), blocker
            return float(t), None

        # General 3D clamp (horizontal wall faces, angled pushes, roof edges, roof solids)
        def _make_cand(val: float):
            if abs(val) <= 1e-9:
                c0 = overlap.collider_from_building(b0)
                return [c0] if c0 is not None else []
            if d.get("roofedge"):
                s0 = _solid_of(b0)
                s = prj.roof_edge_pulled(s0, d["pos"], val, soft=d.get("soft"))
                c = overlap.collider_from_solid(s, item_id=bid)
                return [c] if c is not None else []
            if d.get("roof_solid") and b0.roof is not None:
                rs = push_solid_face(b0.roof.solid, d["pos"], d["normal"], val, soft=None,
                                     copy=d.get("pushcopy", False), direction=d.get("push_dir"))
                nb = replace(b0, roof=b0.roof.with_solid(rs))
                c = overlap.collider_from_building(nb)
                return [c] if c is not None else []
            if d.get("roofpush") and b0.roof is not None:
                nb = prj.roof_pushed(bid, d["pos"], d["normal"], val, base=d.get("base"))
                c = overlap.collider_from_building(nb)
                return [c] if c is not None else []
            if d.get("push_dir") is None and b0.roof is not None:
                _v, _f, _k, s = self._push_shape(d, val)
                c = overlap.collider_from_solid(s, item_id=bid)
                return [c] if c is not None else []
            s0 = prj.view_solid(bid, base=d.get("base"))
            if d.get("push_dir") is not None:
                s = push_solid_face(s0, d["pos"], d["normal"], val, soft=None,
                                    copy=d.get("pushcopy", False), direction=d.get("push_dir"))
            else:
                s = prj.pushed_face(s0, d["pos"], d["normal"], val, d.get("soft"), copy=d.get("pushcopy", False))
            c = overlap.collider_from_solid(s, item_id=bid)
            return [c] if c is not None else []

        static = self._overlap_face_free(d, bid)
        clamped_t, clamped, blocker = overlap.clamp_param(_make_cand, float(t), static, zero=0.0)
        clamped_t, name = self._things_clamp(d, clamped_t, static)
        return clamped_t, name or (blocker if clamped else None)

    def _roof_edge_update(self, d, t) -> str:
        from .. import overlap
        from ..outlines import solid_mesh
        from ..project import _solid_of

        note = ""
        pointed = d.get("_lvl_kind") == "point"  # a point pointed at wins over the gap stop (ui/level_snap_tools.py)
        closed = False
        if d.get("gaps") and not pointed:
            gap, other = d["gaps"][0]
            if abs(t - gap) <= max(ROOF_EDGE_SNAP, 0.05 * gap):
                t, note, closed = gap, f" · meets {self._block_name(other)}: the gap is closed", True
            elif 0 < t < gap:
                note = f" · {gap - t:.2f} m more to {self._block_name(other)}"
            elif t > gap:
                note = f" · {t - gap:.2f} m into {self._block_name(other)}"
        if not pointed and not closed and hasattr(self, "_level_magnet"):  # then the magnet (a parallel face near)
            m = self._level_magnet(d, t)
            if m is not None:
                t, note = m[0], ""
                d["_lvl_kind"], d["_lvl_note"] = "magnet", self._flush_note(m[1])
        t, blocker = self._overlap_clamp_face_t(d, t)
        if blocker is not None:
            note = f" · {overlap.stopped_msg(blocker)}"
        bid = d["ids"][0]
        s0 = _solid_of(d["base"]["buildings"][bid])
        s = self.project.roof_edge_pulled(s0, d["pos"], t, soft=d.get("soft"))
        if s.zones is None and s0.zones:
            s = s.with_zones(s0.zones)
        d["t"] = t
        if t:
            d["sign"] = 1.0 if t > 0 else -1.0  # a typed distance goes the way it was dragged
        self._live_show(bid, *solid_mesh(s), solid=s)
        return self._roof_edge_moved(t) + note + " · type a distance to make it exact"

    def _roof_solid_push_update(self, d, t) -> str:
        """Live preview for true Solid.push_pull on ``b.roof.solid`` (never wipes out roof cuts/extrusions)."""
        from .. import roofs
        from ..outlines import extrude_buildings

        t, stop = self._things_stop(d, t)
        t, blocker = self._overlap_clamp_face_t(d, t)
        bid = d["ids"][0]
        b0 = d["base"]["buildings"].get(bid) if d.get("base") else self.project.building(bid)
        if b0 is None or b0.roof is None:
            raise FaceError("Click on a face of the roof.")
        hung = self._push_hung(d, b0, t)
        b0 = b0 if hung is None else hung.start
        rs = push_solid_face(b0.roof.solid, d["pos"], d["normal"], t, soft=None,
                             copy=d.get("pushcopy", False), direction=d.get("push_dir"))
        nb = replace(b0, roof=b0.roof.with_solid(rs))
        nb = nb if hung is None else hung.done(nb)
        d["t"] = t
        if t:
            d["sign"] = 1.0 if t > 0 else -1.0
        bm = extrude_buildings([nb])
        self._live_show(nb.id, bm.vertices, bm.faces, bm.kinds, solid=roofs.whole(nb))
        return self._push_says(d, t, stop, blocker)

    def _push_hung(self, d, b0, t: float):
        """What goes along with the face of *b0* that drag *d* pushes *t* (Project.hung_push), or None."""
        return self.project.hung_push(b0, self._push_sides(d), t, bool(d.get("pushcopy", False)), d.get("push_dir"),
                                      d.get("base"))

    def _push_says(self, d, t, stop, blocker) -> str:
        from .. import overlap

        notes = [stop, overlap.stopped_msg(blocker) if blocker else None]
        return " · ".join([self._face_push_status(d, t), *(x for x in notes if x)])

    def _face_drag_update(self, d, o, ray, snap):
        from .. import overlap

        prj = self.project
        d["_last_ray"] = (o, ray, snap)
        level_t = getattr(self, "_level_t", None)  # what the cursor points at gives the level (level_snap_tools)
        if d["kind"] == "edge":  # an edge or a corner has its own snap (ui/edge_drags.py)
            level_t = None
        t = (level_t(d, o, ray, snap, magnet=not d.get("roofedge")) if level_t is not None
             else snap(line_ray_param(d["pos"], d["dir"], o, ray)))
        if d.get("roofedge"):
            return self._roof_edge_update(d, t)
        if d.get("roofpush"):  # a free roof pushed or pulled alone (ui/roofobject.py)
            t, blocker = self._overlap_clamp_face_t(d, t)
            msg = self._roof_push_update(d, t)
            return f"{msg} · {overlap.stopped_msg(blocker)}" if blocker else msg
        if d.get("roof_solid"):  # solid push/pull directly on b.roof.solid (edited/cut/vertical/angled roof face)
            return self._roof_solid_push_update(d, t)
        if d["kind"] == "face":  # only drawn while the mouse moves (one building); _face_drag_commit makes it
            from ..outlines import solid_mesh
            from ..project import _solid_of

            t, stop = self._things_stop(d, t)
            if stop:
                d["_lvl_note"] = None  # not level with what was pointed at
            t, blocker = self._overlap_clamp_face_t(d, t)
            bid = d["ids"][0]
            b0 = d["base"]["buildings"].get(bid) if d.get("base") else prj.building(bid)
            if d.get("push_dir") is None and b0 is not None and b0.roof is not None:
                if self._push_same(d, t):  # the mouse moved less than a snap step (ui/smooth_push.py)
                    self.plotter.render()
                    return self._push_says(d, t, stop, blocker)
                v, f, k, s = self._push_shape(d, t)
                d["t"] = t
                if t:
                    d["sign"] = 1.0 if t > 0 else -1.0  # a typed distance goes the way the face was dragged
                self._live_show(bid, v, f, k, solid=s)
                return self._push_says(d, t, stop, blocker)
            s0 = prj.view_solid(bid, base=d["base"])  # its walls and its roof piece, as before the drag
            hung = None if b0 is None or b0.roof is not None else self._push_hung(d, b0, t)
            s1 = s0 if hung is None else _solid_of(hung.start)
            if abs(t) <= 1e-9:
                s = s0
            elif d.get("push_dir") is not None:
                s = push_solid_face(s1, d["pos"], d["normal"], t, soft=None,
                                    copy=d.get("pushcopy", False), direction=d.get("push_dir"))
            else:
                s = prj.pushed_face(s1, d["pos"], d["normal"], t, d.get("soft"), copy=d.get("pushcopy", False))
            if hung is not None:
                s = hung.done(replace(hung.start, solid=s)).solid
            if s.zones is None and s0.zones:  # the Cut tool's shapes keep their look (wallcut.py)
                s = s.with_zones(s0.zones)
            d["t"] = t
            if t:
                d["sign"] = 1.0 if t > 0 else -1.0  # a typed distance goes the way the face was dragged
            self._live_show(bid, *solid_mesh(s), solid=s)
            return self._push_says(d, t, stop, blocker)
        return self._edge_drag_to(d, o, ray, snap)

    def _apply_face_push(self, d, value: float, exactly: str = "") -> str:
        """Commit a face Push/Pull for *d* by *value* (routes edited/vertical/angled roof pushes to roof_face_edit)."""
        from .. import overlap

        value, stop = self._things_stop(d, float(value))
        if stop and abs(value) <= 1e-6:
            raise ValueError(stop)
        clamped_val, blocker = self._overlap_clamp_face_t(d, float(value))
        if blocker is not None and abs(clamped_val - float(value)) > 1e-4:
            if exactly:
                raise ValueError(f"{overlap.BLOCKED_MSG} ({blocker})")
            value = clamped_val
            if abs(value) <= 1e-6:
                raise ValueError(overlap.stopped_msg(blocker))
        bid = d["ids"][0]
        copy = bool(d.get("pushcopy", False))
        direction = d.get("push_dir")
        if d.get("roof_solid") or direction is not None:
            edit = self.project.roof_face_edit if d.get("roof_solid") else self.project._face_edit
            edit(
                bid,
                lambda s: push_solid_face(s, d["pos"], d["normal"], value, soft=None,
                                          copy=copy, direction=direction),
                checkpoint=False, base=d["base"], hung=self._push_hung(d, d["base"]["buildings"][bid], value),
            )
        else:
            self.project.push_pull_face(bid, d["pos"], d["normal"], value, checkpoint=False, base=d["base"],
                                        soft=d.get("soft"), copy=copy, roof_alone=bool(d.get("roof_alone", False)))
        d["t"] = value
        return stop or self._face_moved(d, value, exactly)

    def _commit_roof_push(self, d, value: float, exactly: str = "") -> str:
        """Commit a parametric free-roof push, falling back to solid push if parametric rebuild would drop cuts."""
        from .. import overlap

        clamped_val, blocker = self._overlap_clamp_face_t(d, float(value))
        if blocker is not None and abs(clamped_val - float(value)) > 1e-4:
            if exactly:
                raise ValueError(f"{overlap.BLOCKED_MSG} ({blocker})")
            value = clamped_val
            if abs(value) <= 1e-6:
                raise ValueError(overlap.stopped_msg(blocker))
        bid = d["ids"][0]
        nb = self.project.roof_pushed(bid, d["pos"], d["normal"], value, base=d["base"])
        preserves = getattr(self, "_roof_push_preserves_cuts", lambda _d, _nb: True)
        if not preserves(d, nb):
            d["roofpush"] = False
            d["roof_solid"] = True
            return self._apply_face_push(d, value, exactly)
        self.project.push_pull_face(bid, d["pos"], d["normal"], value, checkpoint=False, base=d["base"],
                                    soft=d.get("soft"), copy=False, roof_alone=True)
        d["t"] = value
        words = getattr(self, "_roof_push_words", None)
        return words(d, value, exactly) if words is not None else self._face_moved(d, value, exactly)

    def _face_drag_commit(self, d):
        """gui._end_drag: the face drag's one real change (the mouse moves only drew that building)."""
        self._live_clear()
        t = d.get("t")
        if not t:
            return
        try:
            if d.get("roofedge"):
                t, blocker = self._overlap_clamp_face_t(d, float(t))
                if abs(t) <= 1e-6:
                    d["t"] = 0.0
                    if blocker:
                        self._overlap_notify_blocked(blocker)
                    return
                self.project.pull_roof_edge(d["ids"][0], d["pos"], t, checkpoint=False, base=d["base"],
                                            soft=d.get("soft"))
                return
            if d.get("roofpush") and not d.get("pushcopy") and d.get("push_dir") is None:
                self._commit_roof_push(d, t)
                return
            self._apply_face_push(d, t)
        except ValueError as e:
            d["t"] = 0.0
            self.statusBar().showMessage(str(e))

    def _face_drag_typed(self, d, value):
        from .. import overlap

        if d.get("roofedge"):
            value *= d.get("sign", 1.0)  # along the drag: a side dragged in goes in, minus turns it
            clamped_val, blocker = self._overlap_clamp_face_t(d, float(value))
            if blocker is not None and abs(clamped_val - float(value)) > 1e-4:
                raise ValueError(f"{overlap.BLOCKED_MSG} ({blocker})")
            self.project.pull_roof_edge(d["ids"][0], d["pos"], value, checkpoint=False, base=d["base"],
                                        soft=d.get("soft"))
            d["t"] = value
            return self._roof_edge_moved(value, "exactly ")
        if d["kind"] == "face":
            value *= d.get("sign", 1.0)  # as SketchUp: along the drag (a face dragged in goes in), minus turns it
            if d.get("roofpush") and not d.get("pushcopy") and d.get("push_dir") is None:
                return self._commit_roof_push(d, value, "exactly ")
            return self._apply_face_push(d, value, "exactly ")
        return self._edge_drag_typed(d, value)

    def _face_push_typed_text(self, text: str) -> bool:
        """Handle angled / vertical / copy VCB input right after a face Push/Pull drag (e.g. ``3 @0``, ``3 @25``,
        ``3 v``, ``3 @15 copy``)."""
        d = getattr(self, "_last_drag", None)
        if d is None or len(self.project._undo) != getattr(self, "_last_drag_undo", -1):
            return False
        if d.get("kind") != "face" or d.get("roofedge"):
            return False
        spec = parse_push_pull_input(text)
        if spec is None:
            return False
        dist = spec["distance"]
        if dist is None:
            dist = abs(float(d.get("t", 0.0)))
            if dist < 1e-9:
                self.cmd_bar.log("Type a distance and angle, e.g. 3 @0 or 3 @25")
                return True
        dist *= d.get("sign", 1.0)
        old = (d.get("push_dir"), d.get("dir"), d.get("push_vertical"), d.get("push_angle_deg"),
               d.get("pushcopy"), d.get("roofpush"), d.get("roof_solid"))
        try:
            n = np.asarray(d["normal"], float)
            if spec["copy"] is not None:
                d["pushcopy"] = bool(spec["copy"])
            mode = spec["mode"]
            if mode == "vertical":
                vec = push_direction_for_angle(n, 0.0)
                d["push_dir"] = vec
                d["dir"] = vec
                d["push_vertical"] = True
                d["push_angle_deg"] = 0.0
                d["run"] = 1
            elif mode == "angle":
                vec = push_direction_for_angle(n, spec["angle_deg"])
                d["push_dir"] = vec
                d["dir"] = vec
                d["push_vertical"] = abs(float(spec["angle_deg"])) < 1e-6
                d["push_angle_deg"] = float(spec["angle_deg"])
                d["run"] = 1
            elif mode == "normal":
                d["push_dir"] = None
                d["dir"] = n
                d["push_vertical"] = False
                d["push_angle_deg"] = None
            if d.get("roofpush"):
                d["roofpush"] = False
                d["roof_solid"] = True
            msg = self._apply_face_push(d, dist, "exactly ")
        except ValueError as e:
            (d["push_dir"], d["dir"], d["push_vertical"], d["push_angle_deg"],
             d["pushcopy"], d["roofpush"], d["roof_solid"]) = old
            self.cmd_bar.log(str(e))
            return True
        self._note_pushpull(d)
        self._after_model_change()
        self._last_drag_undo = len(self.project._undo)
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ Auto 3D model
    def auto_model(self):
        prj = self.project
        if not prj.is_point_cloud:
            return self.error("Auto 3D model works on point clouds: open a LAS, LAZ, XYZ, PTS or BIN scan first. "
                              "(For a mesh, use Find outlines.)")
        if self.is_presenting:
            self.leave_present()
        self.cancel_command(quiet=True)
        self.run_task("Making the 3D model from the scan…", lambda: prj.auto_model(), self._auto_model_done)

    def _auto_model_done(self, report):
        self.selected_models, self.hidden_models = set(), set()
        if hasattr(self, "show_points"):
            self.show_points.setChecked(False)  # the model in front; P shows the scan again
        self._after_model_change()
        self.reset_view()
        roofs = ", ".join(f"{n} {k}" for k, n in sorted(report["roofs"].items(), key=lambda kv: -kv[1]))
        parts = [f"{report['blocks']} building(s)"]
        if roofs:
            parts.append(f"roofs: {roofs}")
        if report.get("shaped"):
            parts.append(f"{report['shaped']} with their own roof faces (Push/Pull and Move work on them)")
        if report["trees"]:
            parts.append(f"{report['trees']} tree(s)")
        msg = "Auto 3D model: " + " · ".join(parts)
        self.cmd_bar.log(msg + f" (points every {report['spacing']:.2f} m, cell {report['cell']:.2f} m)")
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        self._hint("Shape it further like SketchUp: draw on a face with Rectangle or Line, then Push/Pull (P) or "
                   "Move (M) it. The ground and trees are on their own layers.")
        if report.get("blocks", 0) > 0 and hasattr(self, "_pet_react"):
            self._pet_react("build")

    # ------------------------------------------------------------------ the lines of shaped buildings
    def _solid_outline(self, solid, soft: float) -> list:
        """gui._outline_polylines: a shaped building's lines (solid_edge_lines), kept while its faces are the same."""
        cache = self.__dict__.setdefault("_solid_line_cache", {})
        key = (id(solid), round(float(soft), 3))
        hit = cache.get(key)
        if hit is not None and hit[0] is solid:  # the Solid itself is kept, so its id can't be reused meanwhile
            return hit[1]
        if len(cache) > 2000:
            cache.clear()
        lines = solid_edge_lines(solid, soft)
        cache[key] = (solid, lines)
        return lines

    # ------------------------------------------------------------------ commands
    def _cmd_around(self):
        """AROUND: a level line round the walls of the selected building(s) at a typed height, then the band above
        it (below it, when the line is in the lower half) pulled out or pushed in, all the way round."""
        from .cadtools import _Ask
        from ..cad import CadInputError

        bids, _mids = yield from self._select_step("buildings")
        prj = self.project
        bids = [i for i in bids if prj.building(i) is not None]
        if not bids:
            raise CadInputError("AROUND works on buildings: select one first")
        h = yield _Ask("number", "Height of the line above the ground floor (minus: down from the top of the walls)",
                       default=-0.6)
        lines, why = [], ""
        for bid in bids:
            b = prj.building(bid)
            z = (b.base_z + h) if h >= 0 else (b.roof_z + h)
            try:  # one undo step for all of them
                prj.line_round(bid, z, checkpoint=not lines)
            except ValueError as e:  # no wall reaches that height (nothing changed on this one)
                why = str(e)
                continue
            lines.append((bid, z, z - b.base_z >= 0.5 * (b.roof_z - b.base_z)))
        if not lines:
            raise CadInputError(why or "No wall reaches that height")
        done = [bid for bid, _z, _up in lines]
        self._items_after_change(done, [], f"A level line round the walls of {len(done)} building(s)"
                                 + (f" ({len(bids) - len(done)} too low for it)" if len(done) < len(bids) else ""))
        above = lines[0][2]
        d = yield _Ask("number", f"Pull the band {'above' if above else 'below'} the line out (+) or push it in (-), "
                                 "metres (0 leaves it)", default=0.0)
        if not d:
            return
        moved = []
        for bid, z, up in lines:
            try:
                prj.push_pull_band(bid, z, d, above=up, checkpoint=not moved)
            except ValueError as e:
                why = str(e)
                continue
            moved.append(bid)
        if not moved:
            raise CadInputError(why)
        self._items_after_change(moved, [], f"Band {'pulled out' if d > 0 else 'pushed in'} {abs(d):.2f} m all round"
                                 + (f" on {len(moved)} building(s)" if len(moved) > 1 else ""))

    def _cmd_line(self):
        self.set_mode("line")

    def _cmd_inset(self):
        self.set_mode("offset")

    def _cmd_auto(self):
        self.auto_model()

    def _cmd_block(self):
        from ..cad import CadInputError

        bids, _mids = yield from self._select_step("buildings")
        shaped = [i for i in bids
                  if self.project.building(i) is not None and self.project.building(i).solid is not None]
        if not shaped:
            raise CadInputError("BLOCK works on shaped buildings (sloping roofs or face edits): select one first")
        for bid in shaped:
            self.project.make_block(bid)
        self._items_after_change(shaped, [], f"{len(shaped)} building(s) back to plain blocks")
