"""GeoPath: a road or a path traced over the base map, as a strip of a given width (no Qt; the window part is
ui/geopath_part.py).

The points clicked in plan make the path's centre line; the strip is that line widened to each side by half the width,
with square ends and mitred corners (a very sharp turn is cut off). It is one face, as the faces the drawing tools make
(face_make.py), so Push/Pull, Paint and the Eraser treat it as theirs; the centre line is a line of its own
(lines3d.py).

Heights: with no terrain the strip lies level at the height it is given. Over a terrain or a map with hills
(*heights*(xy) says how high the surface is, NaN where there is none) each corner sits just over the surface; when they
all still lie in one plane (a level or evenly sloping terrain) the strip is a flat face, else it is cut where the
terrain's triangles meet and lies on each of them (a face that bends, which Paint and the Eraser take as any face).
Where there is no terrain under a part of the strip, that part lies level at the height given.

A loop (a ring road) runs all the way round, mitred at its start too: a face with a hole, and a closed centre line.

What the road was made from stays with it, so that its points can be moved later (ui/geopath_part.py): the face's
and the centre line's ``source`` is ``face:geopath:`` (``lines:geopath:``) followed by a small JSON record: the
points and the level height in the model's own coordinates (so Move and Rotate carry them along), the width, whether
it is a loop, a key shared by the face and its line, and the face's area in plan (a face changed by another tool no
longer matches it, and is a plain face from then on). The source is saved with the design and undone with it."""
from __future__ import annotations

import json
import math
import re
import uuid

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient

from . import cad, face_make
from . import lines3d as ln
from .loaders import MeshPart
from .outlines import triangulate_polygon

NAME = "GeoPath"
LINE_NAME = "GeoPath centre line"
DEFAULT_WIDTH = 3.0  # m
MIN_WIDTH, MAX_WIDTH = 0.05, 1000.0
SAME = 1e-3  # m: points this near in plan are one
STEP = 1.0  # m: on a terrain, the strip has a corner at least this often along its sides
LIFT = 0.03  # m: over a terrain or a map, so the strip shows over its picture
LINE_LIFT = 0.005  # m: the centre line over a strip that bends
MITRE = 3.0  # a corner sharper than this many half-widths out is cut off
MAX_POINTS = 200_000  # corners of a strip that bends

FACE_TAG = face_make.SOURCE + "geopath:"
LINE_TAG = ln.SOURCE + "geopath:"

_WIDTH = re.compile(r"^\s*(.*\S)\s*w\s*$", re.I)


# ---------------------------------------------------------------------------------------------- typed values
def parse_width(text) -> float | None:
    """4.0 from "4w" (also "4 w", "350cmw", "4m w"), None for anything else. Raises ValueError for a width out of
    range."""
    m = _WIDTH.match(str(text or ""))
    if not m:
        return None
    try:
        w = float(cad.parse_length(m.group(1)))
    except (cad.CadInputError, ValueError):
        return None
    if not math.isfinite(w) or w < MIN_WIDTH or w > MAX_WIDTH:
        raise ValueError(f"Type a width from {MIN_WIDTH:g} m to {MAX_WIDTH:g} m, like 4w")
    return w


def parse_point(text) -> tuple | None:
    """(x, y, relative) from "10,5" (where it is) or "@5,0" (that far from the last point); a third number (a height)
    is left out. None for anything else."""
    s = str(text or "").strip()
    rel = s.startswith("@")
    parts = [t.strip() for t in re.split(r"[,;]", s[1:] if rel else s)]
    if len(parts) not in (2, 3) or not all(parts):
        return None
    try:
        x, y = (float(cad.parse_length(t)) for t in parts[:2])
    except (cad.CadInputError, ValueError):
        return None
    return (x, y, rel) if math.isfinite(x) and math.isfinite(y) else None


def parse_length(text) -> float | None:
    """A typed segment length (12, 12m, 850cm), None when *text* is not one."""
    s = str(text or "").strip()
    if not s or s[0].isalpha():
        return None
    try:
        d = float(cad.parse_length(s))
    except (cad.CadInputError, ValueError):
        return None
    return d if math.isfinite(d) else None


# ---------------------------------------------------------------------------------------------- the path
def clean_path(points, closed: bool = False) -> np.ndarray:
    """(N, 2) plan points of the path without a point twice in a row (nearer than SAME); a loop also without its
    first point again at its end."""
    P = np.asarray(points, float)
    if not P.size:
        return np.zeros((0, 2))
    P = np.atleast_2d(P)[:, :2]
    keep = [0]
    for i in range(1, len(P)):
        if float(np.linalg.norm(P[i] - P[keep[-1]])) >= SAME:
            keep.append(i)
    P = P[keep]
    if closed and len(P) > 1 and float(np.linalg.norm(P[-1] - P[0])) < SAME:
        P = P[:-1]
    return P


def path_length(points, closed: bool = False) -> float:
    P = clean_path(points, closed)
    if len(P) < 2:
        return 0.0
    Q = np.vstack([P, P[:1]]) if closed else P
    return float(np.linalg.norm(np.diff(Q, axis=0), axis=1).sum())


def along(last, aim, length: float):
    """The plan point *length* from *last* towards *aim*; None when *aim* is on *last*."""
    a, b = np.asarray(last, float)[:2], np.asarray(aim, float)[:2]
    d = b - a
    n = float(np.linalg.norm(d))
    if n < 1e-9:
        return None
    return a + d / n * float(length)


def strip_polygon(points, width: float, closed: bool = False) -> Polygon:
    """The path widened to *width*: square ends, mitred corners. A path crossing itself leaves the holes it rings; a
    loop goes all the way round (the hole in the middle is its inside)."""
    P = clean_path(points, closed)
    if len(P) < (3 if closed else 2):
        raise ValueError("A loop needs three points in different places." if closed else
                         "A path needs two points in different places.")
    if not (math.isfinite(width) and width > 0):
        raise ValueError("The width has to be more than 0.")
    line = shapely.LinearRing(P) if closed else LineString(P)
    shape = line.buffer(width / 2.0, cap_style="flat", join_style="mitre", mitre_limit=MITRE)
    parts = [g for g in shapely.get_parts(shape) if isinstance(g, Polygon) and not g.is_empty]
    if not parts:
        raise ValueError("This path has no area.")
    poly = max(parts, key=lambda g: g.area)
    poly = orient(poly, 1.0)
    if poly.area < 1e-6:
        raise ValueError("This path has no area.")
    return poly


# ---------------------------------------------------------------------------------------------- terrain heights
class Surface:
    """Triangles to ask how high the surface is over plan points (the topmost one where they overlap)."""

    def __init__(self, V, F):
        T = np.asarray(V, float)[np.asarray(F, np.int64).reshape(-1, 3)]
        a, b, c = T[:, 0, :2], T[:, 1, :2], T[:, 2, :2]
        area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
        keep = np.abs(area) > 1e-12  # upright triangles have no height of their own
        self.T, self.area = T[keep], area[keep]
        lo, hi = self.T[:, :, :2].min(axis=1), self.T[:, :, :2].max(axis=1)
        self.tree = shapely.STRtree(shapely.box(lo[:, 0], lo[:, 1], hi[:, 0], hi[:, 1])) if len(self.T) else None

    def __bool__(self) -> bool:
        return self.tree is not None

    def z_at(self, xy) -> np.ndarray:
        """Heights under the plan points *xy* (N, 2); NaN where no triangle is under a point."""
        xy = np.atleast_2d(np.asarray(xy, float))[:, :2]
        out = np.full(len(xy), np.nan)
        if self.tree is None or not len(xy):
            return out
        pi, ti = self.tree.query(shapely.points(xy), predicate="intersects")
        if not len(pi):
            return out
        T, p = self.T[ti], xy[pi]
        A, B, C = T[:, 0], T[:, 1], T[:, 2]
        d = self.area[ti]
        l1 = ((B[:, 0] - p[:, 0]) * (C[:, 1] - p[:, 1]) - (B[:, 1] - p[:, 1]) * (C[:, 0] - p[:, 0])) / d
        l2 = ((C[:, 0] - p[:, 0]) * (A[:, 1] - p[:, 1]) - (C[:, 1] - p[:, 1]) * (A[:, 0] - p[:, 0])) / d
        l3 = 1.0 - l1 - l2
        inside = (l1 >= -1e-9) & (l2 >= -1e-9) & (l3 >= -1e-9)
        z = l1 * A[:, 2] + l2 * B[:, 2] + l3 * C[:, 2]
        pi, z = pi[inside], z[inside]
        if len(pi):
            best = np.full(len(xy), -np.inf)
            np.maximum.at(best, pi, z)
            got = np.isfinite(best)
            out[got] = best[got]
        return out

    def ray_hit(self, origin, way):
        """(distance, point) where the ray from *origin* along *way* first meets the surface; None if it misses."""
        if self.tree is None:
            return None
        o, d = np.asarray(origin, float), np.asarray(way, float)
        zlo, zhi = float(self.T[:, :, 2].min()), float(self.T[:, :, 2].max())
        if abs(d[2]) > 1e-12:  # only where the ray is as high as the surface
            t0, t1 = sorted(((zlo - 1e-6 - o[2]) / d[2], (zhi + 1e-6 - o[2]) / d[2]))
        elif zlo - 1e-6 <= o[2] <= zhi + 1e-6:
            t0, t1 = 0.0, 1e7
        else:
            return None
        t0, t1 = max(t0, 0.0), min(t1, 1e7)
        if t1 < t0:
            return None
        a, b = (o + d * t0)[:2], (o + d * t1)[:2]
        span = shapely.LineString([a, b]) if np.linalg.norm(b - a) > 1e-9 else shapely.Point(a)
        idx = self.tree.query(span)
        if not len(idx):
            return None
        T = self.T[idx]  # Moller and Trumbore, for all of them at once
        e1, e2 = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
        p = np.cross(d, e2)
        det = (e1 * p).sum(axis=1)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
        s = o - T[:, 0]
        u = (s * p).sum(axis=1) * inv
        q = np.cross(s, e1)
        v = (q * d).sum(axis=1) * inv
        t = (e2 * q).sum(axis=1) * inv
        good = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t > 0)
        if not good.any():
            return None
        t = float(t[good].min())
        return t, o + d * t

    def cover(self, poly) -> tuple:
        """([(piece of *poly*, the (3, 3) triangle it lies on)], the triangles' plan area together, or None)."""
        if self.tree is None:
            return [], None
        idx = self.tree.query(poly, predicate="intersects")
        if not len(idx):
            return [], None
        T = self.T[idx]
        tris = shapely.polygons(np.concatenate([T[:, :, :2], T[:, :1, :2]], axis=1))
        cut = shapely.intersection(tris, poly)
        pieces = [(g, t) for c, t in zip(cut, T) for g in shapely.get_parts(c)
                  if isinstance(g, Polygon) and g.area > 1e-8]
        return pieces, shapely.union_all(tris)


class Heights:
    """heights(xy) of several surfaces: where they overlap, the first one that is there (a terrain before the map)."""

    def __init__(self, surfaces):
        self.surfaces = list(surfaces)

    def __call__(self, xy) -> np.ndarray:
        out = None
        for s in self.surfaces:
            z = s.z_at(xy)
            out = z if out is None else np.where(np.isnan(out), z, out)
        return out

    def ray_hit(self, origin, way):
        """The nearest point where the ray meets one of the surfaces; None if it misses them all."""
        hits = [h for h in (s.ray_hit(origin, way) for s in self.surfaces) if h is not None]
        return min(hits, key=lambda h: h[0])[1] if hits else None


def heights_of(surfaces) -> Heights | None:
    """Heights of the surfaces (in that order); None when there are none."""
    surfaces = [s for s in surfaces if s]
    return Heights(surfaces) if surfaces else None


def surface_z(heights, z: float, lift: float = LIFT):
    """xy -> heights: *lift* over the surface where there is one, else level at *z*."""
    if heights is None:
        return lambda xy: np.full(len(np.atleast_2d(xy)), float(z))

    def at(xy):
        h = np.asarray(heights(np.atleast_2d(np.asarray(xy, float))[:, :2]), float)
        return np.where(np.isfinite(h), h + lift, float(z))

    return at


def _with_z(xy, zs) -> np.ndarray:
    xy = np.asarray(xy, float)[:, :2]
    return np.column_stack([xy, zs(xy)])


def _plane_z(t, xy) -> np.ndarray:
    """Heights of the plane of the triangle *t* (3, 3) over the plan points *xy*."""
    n = np.cross(t[1] - t[0], t[2] - t[0])
    return t[0, 2] - ((xy[:, 0] - t[0, 0]) * n[0] + (xy[:, 1] - t[0, 1]) * n[1]) / n[2]


def _mesh(pieces, z: float, lift: float) -> tuple:
    """(V, F) of the pieces [(plan polygon, triangle or None)]: each on its triangle's plane (*lift* over it), or level
    at *z*. Corners in the same place are one."""
    V, F, k = [], [], 0
    for g, t in pieces:
        tri = triangulate_polygon(orient(g, 1.0))
        if not len(tri):
            continue
        xy = tri.reshape(-1, 2)
        zz = np.full(len(xy), float(z)) if t is None else _plane_z(t, xy) + lift
        V.append(np.column_stack([xy, zz]))
        F.append(np.arange(len(xy)).reshape(-1, 3) + k)
        k += len(xy)
    if not V:
        raise ValueError("This path has no area.")
    Q, inv = np.unique(np.round(np.vstack(V), 7), axis=0, return_inverse=True)
    F = np.asarray(inv).reshape(-1)[np.vstack(F)].astype(np.int64)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return Q, F


def _draped(poly, heights, z: float, lift: float, step: float) -> tuple:
    """(V, F, edges): the strip on the surfaces, cut where their triangles meet so it lies on them exactly (only a
    heights(xy) of another kind is asked every *step* along the sides); *edges*: where the centre line bends too."""
    surfaces = getattr(heights, "surfaces", None)
    if surfaces is None:
        dense = shapely.segmentize(poly, max(step, 1e-3))
        if len(shapely.get_coordinates(dense)) > MAX_POINTS:
            raise ValueError("This path is too long to follow the terrain: draw it in parts.")
        tris = triangulate_polygon(dense)
        if not len(tris):
            raise ValueError("This path has no area.")
        Q, inv = np.unique(np.round(tris.reshape(-1, 2), 9), axis=0, return_inverse=True)
        F = np.asarray(inv).reshape(-1, 3).astype(np.int64)
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
        return _with_z(Q, surface_z(heights, z, lift)), F, None
    left, pieces = poly, []
    for s in surfaces:
        got, covered = s.cover(left)
        pieces += got
        if covered is not None:
            left = left.difference(covered)
        if left.is_empty or len(pieces) > MAX_POINTS:
            break
    if len(pieces) > MAX_POINTS:
        raise ValueError("This path is too long to follow the terrain: draw it in parts.")
    pieces += [(g, None) for g in shapely.get_parts(left) if isinstance(g, Polygon) and g.area > 1e-6]
    V, F = _mesh(pieces, z, lift)
    return V, F, shapely.boundary(np.array([g for g, _t in pieces], dtype=object))


def _centre(P, edges, zs, closed: bool = False) -> np.ndarray:
    """The centre line, with a corner wherever it crosses *edges* (the drape's pieces' sides), on the surface (a loop:
    without its start again at the end)."""
    out = [P[:1]]
    Q = np.vstack([P, P[:1]]) if closed else P
    for a, b in zip(Q, Q[1:]):
        ts = [1.0]
        if edges is not None:
            hits = shapely.get_coordinates(shapely.intersection(LineString([a, b]), edges))
            d = b - a
            if len(hits):
                ts += list(((hits - a) @ d) / float(d @ d))
        ts = np.unique(np.clip(ts, 0.0, 1.0))
        ts = ts[ts > 1e-9]
        out.append(a + ts[:, None] * (b - a))
    xy = np.vstack(out)
    xy = xy[np.concatenate([[True], np.linalg.norm(np.diff(xy, axis=0), axis=1) > 1e-6])]
    if closed and len(xy) > 1 and float(np.linalg.norm(xy[-1] - xy[0])) <= 1e-6:
        xy = xy[:-1]
    C = _with_z(xy, zs)
    C[:, 2] += LINE_LIFT
    return C


# ---------------------------------------------------------------------------------------------- the strip
def make_strip(points, width: float = DEFAULT_WIDTH, heights=None, z: float = 0.0, lift: float = LIFT,
               step: float = STEP, color=face_make.COLOUR, closed: bool = False) -> dict:
    """The strip of the path *points* (plan), *width* wide (*closed*: a loop): {"polygon" (plan), "plane" and "flat"
    (its polygon in the plane) when it is flat, else "parts" (a surface that bends), "centre" (N, 3), "length",
    "area", and what it was made from: "points", "z", "width", "closed"}."""
    P = clean_path(points, closed)
    poly = strip_polygon(P, width, closed)
    zs = surface_z(heights, z, lift)
    lifted = [_with_z(np.asarray(r.coords)[:-1], zs) for r in (poly.exterior, *poly.interiors)]
    out = {"polygon": poly, "length": path_length(P, closed), "area": float(poly.area), "width": float(width),
           "points": P, "z": float(z), "closed": bool(closed)}
    V = F = edges = None
    if heights is None:
        plane = face_make.plane_of(lifted[0])
    else:
        V, F, edges = _draped(poly, heights, z, lift, step)
        plane = face_make.plane_of(np.vstack([V, *lifted]))
    if plane is not None:
        flat = Polygon(plane.flat(lifted[0]), [plane.flat(r) for r in lifted[1:]])
        n, o = plane.n, plane.origin
        cz = o[2] - ((P[:, 0] - o[0]) * n[0] + (P[:, 1] - o[1]) * n[1]) / n[2]
        out.update(plane=plane, flat=flat, centre=np.column_stack([P, cz]))
        return out
    out.update(plane=None, parts=[MeshPart(vertices=V, faces=F, color=color, name="face")],
               centre=_centre(P, edges, zs, closed))
    return out


def add_strip(prj, s: dict, key: str | None = None) -> tuple:
    """(face model, centre line model) of make_strip's answer *s*, added to *prj* (no undo step of their own), each
    with the record of what it was made from (*key*: the one they share; a new one when None)."""
    if s["plane"] is not None:
        face = face_make.add_face(prj, s["plane"], s["flat"], name=NAME)
    else:
        face = prj._add_geo_model(NAME, s["parts"], face_make.SOURCE)
    line = ln.add_lines(prj, [(s["centre"], s.get("closed", False))], name=LINE_NAME)
    key = key or uuid.uuid4().hex[:12]
    face.source = FACE_TAG + _record_text(face, s, key)
    line.source = LINE_TAG + _record_text(line, s, key)
    return face, line


def add_geopath(prj, points, width: float = DEFAULT_WIDTH, heights=None, z: float = 0.0, lift: float = LIFT,
                step: float = STEP, closed: bool = False) -> tuple:
    """(the strip's face model, its centre line model, make_strip's answer), added to *prj* (no undo step of their
    own)."""
    s = make_strip(points, width, heights, z, lift, step, closed=closed)
    return (*add_strip(prj, s), s)


# ---------------------------------------------------------------------------------------------- what a road remembers
def _record_text(m, s: dict, key: str) -> str:
    P = np.column_stack([s["points"], np.full(len(s["points"]), s["z"])])
    local = (np.column_stack([P, np.ones(len(P))]) @ np.linalg.inv(np.asarray(m.matrix, float)).T)[:, :3]
    rec = {"v": 1, "key": key, "w": round(float(s["width"]), 6), "loop": bool(s["closed"]),
           "p": np.round(local, 5).tolist(), "a": round(float(s["area"]), 4)}
    return json.dumps(rec, separators=(",", ":"))


def plan_area(m) -> float:
    """How much ground the model's triangles cover, counted once each (in plan)."""
    V, F = m.world_mesh()
    if not len(F):
        return 0.0
    T = np.asarray(V, float)[np.asarray(F, np.int64)][:, :, :2]
    a, b = T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]
    return float(np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]).sum() / 2.0)


_kept: dict = {}  # (source, parts, matrix) -> record: asked at each selection and redraw


def record_of(m) -> dict | None:
    """What the road model *m* (its face or its centre line) was made from, in the design's coordinates: {"key",
    "kind" ("face" or "line"), "points" (N, 2), "z", "width", "closed"}; None when it is no road, or a face another
    tool has changed since."""
    src = str(getattr(m, "source", "") or "")
    if not src.startswith((FACE_TAG, LINE_TAG)):
        return None
    k = (src, tuple(id(p) for p in m.parts), np.asarray(m.matrix, float).tobytes())
    if k not in _kept:
        if len(_kept) > 200:
            _kept.clear()
        _kept[k] = (list(m.parts), _record_of(m, src))  # (the parts held: their ids stay theirs)
    got = _kept[k][1]
    return None if got is None else {**got, "points": got["points"].copy()}


def _record_of(m, src) -> dict | None:
    kind = "face" if src.startswith(FACE_TAG) else "line"
    try:
        rec = json.loads(src[len(FACE_TAG if kind == "face" else LINE_TAG):])
        P = np.asarray(rec["p"], float).reshape(-1, 3)
        width, closed, key = float(rec["w"]), bool(rec["loop"]), str(rec["key"])
    except (ValueError, KeyError, TypeError):
        return None
    if len(P) < (3 if closed else 2) or not np.all(np.isfinite(P)) or not (MIN_WIDTH <= width <= MAX_WIDTH):
        return None
    W = (np.column_stack([P, np.ones(len(P))]) @ np.asarray(m.matrix, float).T)[:, :3]
    if kind == "face":
        try:
            area = float(rec["a"])
        except (KeyError, TypeError, ValueError):
            return None
        if abs(plan_area(m) - area) > 1e-3 * max(area, 1.0):
            return None  # changed by another tool (scaled, cut, a side erased): a plain face now
    return {"key": key, "kind": kind, "points": W[:, :2], "z": float(W[:, 2].mean()), "width": width,
            "closed": closed}


def road_of(prj, mids) -> dict | None:
    """The one road the models *mids* belong to (its face, maybe its centre line too): its face's record with "face"
    and "line" (model ids; "line" None when it is gone); None when they are not one road with its face."""
    recs = [(m, record_of(m)) for m in (prj.model(i) for i in mids) if m is not None]
    keys = {r["key"] for _m, r in recs if r is not None}
    if not recs or len(keys) != 1 or any(r is None for _m, r in recs):
        return None
    key = keys.pop()
    face = line = None
    for m in prj.models:
        src = str(m.source or "")
        if src.startswith(FACE_TAG) or src.startswith(LINE_TAG):
            r = record_of(m)
            if r is not None and r["key"] == key:
                if r["kind"] == "face" and face is None:
                    face = (m, r)
                elif r["kind"] == "line" and line is None:
                    line = m
    if face is None:
        return None
    return dict(face[1], face=face[0].id, line=None if line is None else line.id)


def move_point(points, i: int, xy) -> np.ndarray:
    P = np.array(points, float)
    P[int(i)] = np.asarray(xy, float)[:2]
    return P


def insert_point(points, k: int, closed: bool) -> tuple:
    """(new points, its number): a point in the middle of side *k* (from point k to the next)."""
    P = np.asarray(points, float)
    a, b = P[k], P[(k + 1) % len(P)] if closed else P[k + 1]
    return np.insert(P, k + 1, (a + b) / 2.0, axis=0), k + 1


def remove_point(points, i: int, closed: bool) -> np.ndarray:
    """Without point *i*; ValueError when the road would be too short (2 points, a loop 3)."""
    P = np.delete(np.asarray(points, float), int(i), axis=0)
    if len(clean_path(P, closed)) < (3 if closed else 2):
        raise ValueError("A loop keeps three points at least" if closed else "A road keeps two points at least")
    return P


def sides(points, closed: bool) -> np.ndarray:
    """The middle of each side, where a point can be added."""
    P = np.asarray(points, float)
    Q = np.vstack([P, P[:1]]) if closed else P
    return (Q[:-1] + Q[1:]) / 2.0
