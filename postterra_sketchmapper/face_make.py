"""Faces made of free lines (lines3d.py), and surfaces given a thickness (no Qt; the window part is ui/more_drawing.py).

A face is a ModelObject whose one part is a flat polygon cut into triangles (source SOURCE), so Paint, Move, groups,
tags and exports treat it as any model. Closing a flat loop of lines makes one by itself (``auto_face``); a loop drawn
inside a face cuts its own face out of it, and a line from edge to edge of a face splits it.

``thicken`` turns a face, or any open surface, into a closed solid.
"""
from __future__ import annotations

import heapq
import math
from dataclasses import dataclass, replace

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient

from . import lines3d as ln
from .loaders import MeshPart
from .outlines import triangulate_polygon
from .solid import _polygons, face_axes

SOURCE = "face:"
NAME = "Face"
FLAT = 1e-3  # m: points this near one plane are flat
TOUCH = 1e-3  # m: ends this close are one corner
GRID = 1e-5  # m: lines crossing in a plane are joined to this
COLOUR = (255, 255, 255)
MAX_SEGMENTS = 3000  # in one Make Face
MAX_PLANES = 400


# ---------------------------------------------------------------------------------------------- planes
@dataclass(frozen=True)
class Plane:
    origin: np.ndarray
    u: np.ndarray
    v: np.ndarray
    n: np.ndarray

    @classmethod
    def of(cls, origin, normal) -> "Plane":
        n = np.asarray(normal, float)
        n = n / np.linalg.norm(n)
        if n[2] < -1e-6 or (abs(n[2]) <= 1e-6 and tuple(np.round(-n[:2], 6)) > tuple(np.round(n[:2], 6))):
            n = -n  # faces look up; upright ones to the same side whichever way they were drawn
        u, v = face_axes(n)
        return cls(np.asarray(origin, float), u, v, n)

    def flat(self, P) -> np.ndarray:
        d = np.asarray(P, float) - self.origin
        return np.column_stack([d @ self.u, d @ self.v])

    def world(self, Q) -> np.ndarray:
        Q = np.asarray(Q, float).reshape(-1, 2)
        return self.origin + Q[:, :1] * self.u + Q[:, 1:2] * self.v

    def off(self, P) -> np.ndarray:
        return np.abs((np.asarray(P, float) - self.origin) @ self.n)

    def same(self, other, at, tol: float = FLAT) -> bool:
        """Do both planes lie on each other round the points *at*?"""
        return abs(float(self.n @ other.n)) > 0.99996 and float(self.off(at).max()) <= tol


def plane_of(points, tol: float = FLAT) -> Plane | None:
    """The plane the points lie in; None when they are not flat, or all on one line."""
    P = np.asarray(points, float)
    if len(P) < 3:
        return None
    c = P.mean(axis=0)
    _u, s, vt = np.linalg.svd(P - c, full_matrices=False)
    if s[1] <= 1e-7 * max(s[0], 1e-12) or s[1] < 1e-7:
        return None
    p = Plane.of(c, vt[2])
    return p if float(p.off(P).max()) <= max(tol, 1e-6 * s[0]) else None


# ---------------------------------------------------------------------------------------------- faces as models
def face_parts(plane: Plane, poly: Polygon, color=COLOUR) -> list:
    """The polygon (in the plane's own coordinates) as mesh parts in world coordinates."""
    t = triangulate_polygon(orient(poly, 1.0))
    if not len(t):
        raise ValueError("This outline has no area.")
    Q, inv = np.unique(np.round(t.reshape(-1, 2), 9), axis=0, return_inverse=True)
    F = inv.reshape(-1, 3).astype(np.int64)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    return [MeshPart(vertices=plane.world(Q), faces=F, color=color, name="face")]


def add_face(prj, plane: Plane, poly: Polygon, name: str = NAME, color=COLOUR):
    """A new face (no undo step of its own)."""
    return prj._add_geo_model(name, face_parts(plane, poly, color), SOURCE)


_kept: dict = {}  # (parts, matrix) -> (the parts, what face_of said): hovering asks often


def face_of(m) -> tuple | None:
    """(plane, Polygon) of a model that is one flat surface, else None."""
    if not m.parts or ln.is_lines(m) or sum(len(p.faces) for p in m.parts) > 20_000:
        return None
    key = (tuple(id(p) for p in m.parts), m.matrix.tobytes())
    got = _kept.get(key)
    if got is None:
        if len(_kept) > 500:
            _kept.clear()
        got = _kept[key] = (list(m.parts), _face_of(m))
    return got[1]


def _face_of(m):
    V, F = m.world_mesh()
    if not len(F):
        return None
    used = np.unique(F)
    plane = plane_of(V[used])
    if plane is None:
        return None
    T = plane.flat(V)[F]
    a = T[:, 1] - T[:, 0]
    b = T[:, 2] - T[:, 0]
    T = T[np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]) > 1e-12]
    if not len(T):
        return None
    shape = shapely.unary_union(shapely.polygons(T))
    polys = _polygons(shape)
    return (plane, polys[0]) if len(polys) == 1 else None


def _with_polygon(m, poly: Polygon):
    """The flat model *m* with another outline in the same plane, its paint and picture kept in place."""
    plane, _old = face_of(m)
    part = m.parts[0]
    new = face_parts(plane, poly, part.color)[0]
    uv = None
    if part.uv is not None and part.image is not None:  # the picture lies evenly on a flat face: fit and reuse
        A = np.column_stack([plane.flat(m._to_world(part.vertices)), np.ones(len(part.vertices))])
        k, *_ = np.linalg.lstsq(A, np.asarray(part.uv, float), rcond=None)
        uv = np.column_stack([plane.flat(new.vertices), np.ones(len(new.vertices))]) @ k
    new = replace(part, vertices=new.vertices, faces=new.faces, uv=uv, image=part.image if uv is not None else None)
    parts, place = ln._based([new])
    return replace(m, parts=parts, matrix=place)


def _put(prj, m):
    prj.models = [m if x.id == m.id else x for x in prj.models]


# ---------------------------------------------------------------------------------------------- loops from lines
def _joined(A, B, tol: float = TOUCH) -> tuple:
    """(corners, pairs): ends within *tol* are one corner; pieces shorter than that are dropped."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    P = np.vstack([A, B])
    near = cKDTree(P).query_pairs(tol, output_type="ndarray")
    k = len(P)
    graph = coo_matrix((np.ones(len(near)), (near[:, 0], near[:, 1])), shape=(k, k))
    _n, label = connected_components(graph, directed=False)
    _u, first = np.unique(label, return_index=True)
    E = label.reshape(2, -1).T
    E = E[E[:, 0] != E[:, 1]]
    return P[first], np.unique(np.sort(E, axis=1), axis=0)


def _cells(plane: Plane, P, E) -> list:
    """The closed areas the pieces *E* between corners *P* make in the plane (shapely Polygons in its coordinates)."""
    Q = plane.flat(P)
    lines = shapely.linestrings(Q[E])
    net = shapely.unary_union(lines, grid_size=GRID)
    out = []
    from scipy.spatial import cKDTree

    tree = cKDTree(Q)
    for cell in shapely.get_parts(shapely.polygonize([net])):
        def back(ring):
            xy = np.asarray(ring.coords)[:-1]
            d, i = tree.query(xy)
            return np.where((d < 4 * GRID)[:, None], Q[i], xy)  # the drawn corner, not the joining grid's

        fixed = Polygon(back(cell.exterior), [back(r) for r in cell.interiors])
        if not fixed.is_valid:
            fixed = cell
        if fixed.area > 1e-6:
            out.append(fixed)
    return out


def _without_filled_holes(cells) -> list:
    """Even-odd: an area that only fills the hole of another one is left open."""
    out = []
    for i, c in enumerate(cells):
        at = c.representative_point()
        depth = sum(1 for j, d in enumerate(cells) if j != i and d.interiors and Polygon(d.exterior).contains(at)
                    and not d.contains(at))
        if depth % 2 == 0:
            out.append(c)
    return out


def faces_in(runs, holes: bool = True) -> list:
    """[(plane, Polygon)] of every flat closed loop the runs make together, whichever way they lie. With *holes* a
    loop inside another one is a hole in it; else it is a face of its own as well."""
    A, B = ln.segments(runs)
    if len(A) > MAX_SEGMENTS:
        raise ValueError(f"That is {len(A):,} pieces of line, more than {MAX_SEGMENTS:,}: select fewer.")
    if not len(A):
        return []
    P, E = _joined(A, B)
    if len(E) < 3:
        return []
    u = P[E[:, 1]] - P[E[:, 0]]
    u /= np.linalg.norm(u, axis=1)[:, None]
    at: dict = {}
    for k, (i, j) in enumerate(E):
        at.setdefault(int(i), []).append(k)
        at.setdefault(int(j), []).append(k)
    planes, on = [], []

    def take(plane):
        for _ in range(2):  # the first guess comes from two short pieces: fit it to all that lie in it
            flat = (plane.off(P) <= FLAT)
            mine = flat[E].all(axis=1)
            better = plane_of(P[np.unique(E[mine])]) if mine.any() else None
            if better is None:
                break
            plane = better
        mine = (plane.off(P) <= FLAT)[E].all(axis=1)
        planes.append(plane)
        on.append(mine)

    for points, closed in ln.weld_runs(runs) if len(runs) < 200 else []:
        plane = plane_of(points) if closed else None
        if plane is not None and not any(plane.same(p, points) for p in planes):
            take(plane)
    for ks in at.values():
        for x in range(len(ks)):
            for y in range(x + 1, len(ks)):
                a, b = ks[x], ks[y]
                n = np.cross(u[a], u[b])
                if float(n @ n) < 1e-8 or any(m[a] and m[b] for m in on):
                    continue
                if len(planes) >= MAX_PLANES:
                    raise ValueError("These lines lie in too many planes: select the lines of one face.")
                take(Plane.of(P[E[a, 0]], n))
    out = []
    for plane, mine in zip(planes, on):
        if mine.sum() < 3:
            continue
        cells = _cells(plane, P, E[mine])
        out += [(plane, c) for c in (_without_filled_holes(cells) if holes else cells)]
    return out


def make_faces(prj, ids) -> dict:
    """Faces from the selected lines; lines used up by a face go away, the others stay. One undo step.
    {"faces": ids, "lines_left": number}."""
    from .solid_ops import _OneStep

    models = ln.line_models(prj, ids)
    if not models:
        raise ValueError("Select 3D lines that make a closed, flat shape first.")
    ln._need_free(prj, [m.id for m in models])
    runs = [r for m in models for r in ln.runs_of(m)]
    found = faces_in(runs)
    if not found:
        loops = [P for P, closed in ln.weld_runs(runs) if closed]
        raise ValueError("This loop is not flat: all its corners must be in one plane. Loft makes a skin over "
                         "curves that are not flat." if any(plane_of(P) is None for P in loops) else
                         "These lines do not close: their ends must touch to go round a face.")
    edges = [(plane, shapely.union_all([c.boundary for p, c in found if p is plane]))
             for plane in {id(p): p for p, _c in found}.values()]
    used = []
    for m in models:
        a, b = ln.segments(ln.runs_of(m))
        mids = np.vstack([a, b, (a + b) / 2])
        if all(any(p.off(q[None])[0] <= FLAT and shapely.distance(shapely.points(p.flat(q[None])[0]), edge) <= TOUCH
                   for p, edge in edges) for q in mids):
            used.append(m.id)
    with _OneStep(prj):
        owner = prj.group(prj.owner_of("model", models[0].id))
        layer = models[0].layer
        new = []
        for plane, poly in found:
            m = add_face(prj, plane, poly)
            m.layer = layer
            new.append(m.id)
        if owner is not None:
            owner.models = list(owner.models) + new
        if used:
            prj.remove_items([], used)
    return {"faces": new, "lines_left": len(models) - len(used)}


# ---------------------------------------------------------------------------------------------- while drawing
def _own_faces(prj, hidden=()) -> list:
    """[(model, plane, polygon)] of the drawn faces that may change."""
    off = set(hidden) | prj.hidden_items()[1] | prj.locked_items()[1]
    out = []
    for m in prj.models:
        if m.id in off or not str(m.source).startswith(SOURCE):
            continue
        got = face_of(m)
        if got is not None:
            out.append((m, *got))
    return out


def _split_face(prj, P, faces) -> dict | None:
    """The open run *P* goes across a drawn face from edge to edge: the face becomes two."""
    for m, plane, poly in faces:
        if float(plane.off(P).max()) > FLAT:
            continue
        line = LineString(plane.flat(P))
        edge = poly.boundary
        ends = [shapely.Point(line.coords[0]), shapely.Point(line.coords[-1])]
        if max(edge.distance(e) for e in ends) > TOUCH or not poly.buffer(TOUCH).covers(line):
            continue
        inside = line.difference(edge.buffer(2 * TOUCH))
        if inside.is_empty or inside.length < 5 * TOUCH:
            continue
        q = plane.flat(P).copy()
        for k, step in ((0, 1), (-1, -2)):  # a little past the edge, so the cut goes right through
            d = q[k] - q[step]
            q[k] = q[k] + d / np.linalg.norm(d) * 2 * TOUCH
        net = shapely.unary_union([edge, LineString(q)])
        pieces = [c for c in shapely.get_parts(shapely.polygonize(shapely.get_parts(net)))
                  if c.area > 1e-6 and poly.contains(c.representative_point())]
        if len(pieces) < 2:
            continue
        pieces = sorted((_snapped(c, np.vstack([plane.flat(P), _corners(poly)])) for c in pieces),
                        key=lambda c: -c.area)
        new = [m.id]
        base = _with_polygon(m, pieces[0])
        _put(prj, base)
        owner = prj.group(prj.owner_of("model", m.id))
        for c in pieces[1:]:
            x = replace(_with_polygon(m, c), id=prj._next_model_id(), name=prj._unique_model_name(m.name))
            prj.models.append(x)
            new.append(x.id)
        if owner is not None:
            owner.models = list(owner.models) + new[1:]
        return {"faces": new, "what": "split"}
    return None


def _on_plane(plane, other, poly: Polygon) -> Polygon:
    """*poly* of the plane *other*, in the coordinates of *plane* (the same plane)."""
    return Polygon(plane.flat(other.world(np.asarray(poly.exterior.coords))),
                   [plane.flat(other.world(np.asarray(r.coords))) for r in poly.interiors])


def _crossed(prj, plane, poly, faces) -> tuple | None:
    """A new outline that lies partly over a drawn face, as SketchUp does it: the part they share becomes a face of
    its own, cut out of both. ([ids of the new faces], [what is left of the outline]), or None when none is crossed."""
    for m, other, shape in faces:
        if not other.same(plane, plane.world(_corners(poly))):
            continue
        mine = _on_plane(plane, other, shape)
        both = [c for c in _polygons(shapely.intersection(mine, poly, grid_size=GRID)) if c.area > 1e-5]
        size = sum(c.area for c in both)
        if not both or size > poly.area * (1 - 1e-6) or size > mine.area * (1 - 1e-6):
            continue
        corners = np.vstack([_corners(mine), _corners(poly)])
        kept = sorted((c for c in _polygons(shapely.difference(mine, poly, grid_size=GRID)) if c.area > 1e-5),
                      key=lambda c: -c.area)
        rest = [_snapped(c, corners) for c in _polygons(shapely.difference(poly, mine, grid_size=GRID))
                if c.area > 1e-5]
        if not kept or not rest:
            continue
        pieces = [_on_plane(other, plane, _snapped(c, corners)) for c in kept + both]
        _put(prj, _with_polygon(m, pieces[0]))
        owner, ids = prj.group(prj.owner_of("model", m.id)), []
        for c in pieces[1:]:
            x = replace(_with_polygon(m, c), id=prj._next_model_id(), name=prj._unique_model_name(m.name))
            prj.models.append(x)
            ids.append(x.id)
        if owner is not None:
            owner.models = list(owner.models) + ids
        return ids, rest
    return None


def _corners(poly) -> np.ndarray:
    return np.vstack([np.asarray(r.coords)[:-1] for r in (poly.exterior, *poly.interiors)])


def _snapped(poly, corners, tol: float = 3 * TOUCH) -> Polygon:
    """*poly* with its corners on the nearest of *corners* within *tol*."""
    def fix(ring):
        xy = np.asarray(ring.coords)[:-1]
        d = np.linalg.norm(xy[:, None] - corners[None], axis=2)
        i = d.argmin(axis=1)
        return np.where((d[np.arange(len(xy)), i] < tol)[:, None], corners[i], xy)

    out = Polygon(fix(poly.exterior), [fix(r) for r in poly.interiors])
    return out if out.is_valid and out.area > 0 else poly


def _closing_path(P, A, B) -> list:
    """Ways back from the end of the open run *P* to its start along the pieces A-B, in one plane with the run:
    [(length, plane, points between the two ends)], the shortest first."""
    start, end = P[0], P[-1]
    for q in (start, end):  # an end on the middle of a piece cuts it there
        d = B - A
        t = np.clip(np.einsum("ij,ij->i", q - A, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-30), 0, 1)
        on = A + t[:, None] * d
        cut = np.flatnonzero((np.linalg.norm(on - q, axis=1) <= TOUCH) & (np.linalg.norm(A - q, axis=1) > TOUCH)
                             & (np.linalg.norm(B - q, axis=1) > TOUCH))
        if len(cut):
            A, B = np.vstack([A, np.repeat(q[None], len(cut), axis=0)]), np.vstack([B, B[cut]])
            B[cut] = q
    if not len(A):
        return []
    C, E = _joined(A, B)
    s, e = (int(np.argmin(np.linalg.norm(C - q, axis=1))) for q in (start, end))
    if np.linalg.norm(C[s] - start) > TOUCH or np.linalg.norm(C[e] - end) > TOUCH or s == e:
        return []
    joins: dict = {}
    for i, j in E:
        size = float(np.linalg.norm(C[i] - C[j]))
        joins.setdefault(int(i), []).append((int(j), size))
        joins.setdefault(int(j), []).append((int(i), size))
    line = P[-1] - P[0]
    own = plane_of(P)
    if own is None and len(P) > 2 and np.linalg.svd(P - P.mean(axis=0))[1][1] > FLAT:
        return []  # the run itself is not flat
    planes = [own] if own is not None else []
    if own is None:
        for node in (s, e):
            for j, _size in joins.get(node, ()):
                n = np.cross(line, C[j] - C[node])
                if np.linalg.norm(n) > 1e-6 * np.linalg.norm(line) * max(np.linalg.norm(C[j] - C[node]), 1e-12):
                    p = Plane.of(start, n)
                    if not any(p.same(x, P) for x in planes):
                        planes.append(p)
    out = []
    for plane in planes:
        ok = plane.off(C) <= FLAT
        best, todo, came = {e: 0.0}, [(0.0, e)], {}
        while todo:
            d, i = heapq.heappop(todo)
            if i == s:
                break
            if d > best[i]:
                continue
            for j, size in joins.get(i, ()):
                if ok[j] and d + size < best.get(j, math.inf):
                    best[j], came[j] = d + size, i
                    heapq.heappush(todo, (d + size, j))
        if s not in came:
            continue
        path, i = [], s
        while i != e:
            path.append(i)
            i = came[i]
        out.append((best[s], plane, C[path[1:]][::-1]))
    return sorted(out, key=lambda r: r[0])


def auto_face(prj, points, closed: bool = False, hidden=()) -> dict | None:
    """What a run of lines just drawn does by itself: closed and flat, it is a face; from edge to edge of a drawn
    face, it splits that; closing a flat loop with lines and faces already there, it makes the face between them.
    The run and the lines it used up are gone then. None: it stays lines (nothing was changed). No undo step."""
    P, closed = ln.clean_run(points, closed)
    faces = _own_faces(prj, hidden)
    new, gone = [], []
    if closed:
        new = faces_in([(P, True)], holes=False)
    else:
        if np.linalg.norm(P[0] - P[-1]) > TOUCH:
            got = _split_face(prj, P, faces)
            if got is not None:
                return got
        off = set(hidden) | prj.hidden_items()[1] | prj.locked_items()[1]
        lines = [(m, ln.segments(ln.runs_of(m))) for m in ln.line_models(prj) if m.id not in off]
        rows = [s for _m, s in lines]
        for _m, plane, poly in faces:
            for ring in (poly.exterior, *poly.interiors):
                q = plane.world(np.asarray(ring.coords))
                rows.append((q[:-1], q[1:]))
        if rows and sum(len(a) for a, _b in rows) <= 20_000:
            for _d, plane, back in _closing_path(P, np.vstack([a for a, _b in rows]), np.vstack([b for _a, b in rows])):
                loop = np.vstack([P, back]) if len(back) else P
                shape = Polygon(plane.flat(loop)) if len(loop) > 2 else Polygon()
                if not shape.is_valid or shape.area < 1e-6:
                    continue
                new = [(plane, shape)]
                edge = shape.exterior
                for m, (a, b) in lines:
                    q = np.vstack([a, b, (a + b) / 2])
                    if plane.off(q).max() <= FLAT and shapely.distance(
                            shapely.points(plane.flat(q)), edge).max() <= TOUCH:
                        gone.append(m.id)
                break
    if not new:
        return None
    made, cut, drawn, todo = [], 0, 0, list(new)
    while todo:
        plane, poly = todo.pop(0)
        left = _crossed(prj, plane, poly, faces)
        if left is not None:  # it lay partly over a drawn face: that part is a face of its own now
            extra, rest = left
            made += extra
            cut += 1
            todo = [(plane, c) for c in rest] + todo
            faces = _own_faces(prj, hidden)
            continue
        within = []
        for m, other, shape in faces:
            if not other.same(plane, plane.world(_corners(poly))):
                continue
            mine = Polygon(plane.flat(other.world(np.asarray(shape.exterior.coords))),
                           [plane.flat(other.world(np.asarray(r.coords))) for r in shape.interiors])
            both = mine.intersection(poly).area
            if both < 1e-6:
                continue
            if both > max(mine.area, poly.area) * (1 - 1e-6):
                poly = None  # this face is there already
                drawn += 1
                break
            if both > poly.area * (1 - 1e-6):  # inside that face: cut out of it
                here = Polygon(other.flat(plane.world(np.asarray(poly.exterior.coords))),
                               [other.flat(plane.world(np.asarray(r.coords))) for r in poly.interiors])
                left = _polygons(shape.difference(here))
                if len(left) == 1:
                    _put(prj, _with_polygon(prj.model(m.id), _snapped(left[0], np.vstack([_corners(shape),
                                                                                          _corners(here)]))))
                    cut += 1
            elif both > mine.area * (1 - 1e-6):  # round that face: a hole where it is
                within.append(mine)
        if poly is not None and within:
            rim = poly.exterior
            left = [c for c in _polygons(poly.difference(shapely.union_all(within)))
                    if c.boundary.intersection(rim).length > TOUCH]  # (a hole inside one of those faces stays open)
            if len(left) == 1:
                poly = left[0]
                cut += 1
        if poly is not None:
            made.append(add_face(prj, plane, poly).id)
    if not made:
        return {"faces": [], "what": "there"} if drawn else None
    if gone:
        prj.models = [m for m in prj.models if m.id not in gone]
        prj._tidy_groups()
    return {"faces": made, "what": "cut" if cut else "face"}


# ---------------------------------------------------------------------------------------------- edges as lines
def edges_of(prj, kind: str, iid: int, angle: float = 1.0) -> list:
    """The edges of a building or model as runs: where its faces fold by more than *angle* degrees, and where a
    surface ends."""
    from .roofs import whole

    if kind == "b":
        s = whole(prj.building(iid))
        return _chained(s.vertices, [p[:2] for p in s.feature_edges(angle)])
    m = prj.model(iid)
    if ln.is_lines(m):
        return ln.runs_of(m)
    flat = face_of(m)
    if flat is not None:
        plane, poly = flat
        return [(plane.world(np.asarray(r.coords)[:-1]), True) for r in (poly.exterior, *poly.interiors)]
    V, F = m.world_mesh()
    return _chained(*mesh_edges(V, F, angle))


def mesh_edges(V, F, angle: float = 1.0) -> tuple:
    """(welded vertices, pairs): the edges where the mesh folds by more than *angle* degrees, ends or splits."""
    from .solid_ops import _welded

    V, F = _welded(V, F)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    if not len(F):
        return V, np.zeros((0, 2), np.int64)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    own = np.tile(np.arange(len(F)), 3)
    U, inv, count = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    order = np.argsort(inv, kind="stable")
    first = np.concatenate([[0], np.cumsum(count)[:-1]])
    keep = count != 2
    two = np.flatnonzero(count == 2)
    a, b = own[order[first[two]]], own[order[first[two] + 1]]
    keep[two] = np.einsum("ij,ij->i", n[a], n[b]) < math.cos(math.radians(angle))
    return V, U[keep]


def _chained(V, pairs) -> list:
    """Runs through the corner pairs, going on as straight as possible where more than two meet."""
    V = np.asarray(V, float)
    pairs = [(int(a), int(b)) for a, b in pairs]
    at: dict = {}
    for k, (a, b) in enumerate(pairs):
        at.setdefault(a, []).append(k)
        at.setdefault(b, []).append(k)
    left = set(range(len(pairs)))
    runs = []

    def follow(node, came):
        path = []
        while True:
            ks = [k for k in at[node] if k in left]
            if len(at[node]) != 2 or not ks:
                return path
            k = ks[0]
            left.discard(k)
            node = pairs[k][0] + pairs[k][1] - node
            path.append(node)

    for k in range(len(pairs)):
        if k not in left:
            continue
        left.discard(k)
        a, b = pairs[k]
        ahead = follow(b, a)
        behind = follow(a, b)
        path = behind[::-1] + [a, b] + ahead
        closed = len(path) > 3 and path[0] == path[-1]
        runs.append((V[path[:-1] if closed else path], closed))
    return runs


# ---------------------------------------------------------------------------------------------- a thickness
def _one_way(V, F) -> np.ndarray:
    """Neighbouring triangles all turned the same way (welded mesh)."""
    import trimesh

    t = trimesh.Trimesh(V, F, process=False)
    trimesh.repair.fix_winding(t)
    out = np.asarray(t.faces, np.int64)
    return out if len(out) == len(F) else F


def thicken_mesh(V, F, d: float) -> tuple:
    """A closed solid from an open surface: (vertices, faces, for each face the surface triangle it comes from, for
    each face 0 the surface itself, 1 its moved copy, 2 a side). The copy is *d* metres along the normals (less than
    0: the other way), every flat stretch at exactly that distance."""
    d = float(d)
    if not math.isfinite(d) or abs(d) < 1e-4:
        raise ValueError("Type a thickness bigger than 0.")
    F = _one_way(V, F)
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-300)[:, None]
    half = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _u, inv, count = np.unique(half, axis=0, return_inverse=True, return_counts=True)
    rim = np.flatnonzero(count[inv.reshape(-1)] == 1)
    if not len(rim):
        raise ValueError("This is a closed solid already: it has no open edge to give a thickness.")
    if (count > 2).any():
        raise ValueError("Three or more faces meet on one edge here: give each surface its thickness on its own.")
    users: dict = {}
    for f, tri in enumerate(F):
        for i in tri:
            users.setdefault(int(i), []).append(f)
    off = np.zeros_like(V)
    for i, fs in users.items():
        N = n[fs]
        kinds = []
        for row in N:
            if not any(row @ k > 0.99999 for k in kinds):
                kinds.append(row)
        mean = np.sum(kinds, axis=0)
        size = np.linalg.norm(mean)
        o = np.linalg.lstsq(np.array(kinds), np.ones(len(kinds)), rcond=1e-3)[0]
        if np.linalg.norm(o) > 4.0 or size < 1e-6:  # folded nearly flat on itself: no endless spike
            o = (mean / size if size > 1e-6 else kinds[0])
        off[i] = o
    k = len(V)
    W = np.vstack([V, V + off * d])
    a = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])[rim]
    src = np.tile(np.arange(len(F)), 3)[rim]
    side = np.vstack([np.column_stack([a[:, 0], a[:, 1], a[:, 1] + k]), np.column_stack([a[:, 0], a[:, 1] + k,
                                                                                        a[:, 0] + k])])
    G = np.vstack([F[:, ::-1], F + k, side])
    if d < 0:
        G = G[:, ::-1]
    what = np.concatenate([np.zeros(len(F), int), np.ones(len(F), int), np.full(len(side), 2)])
    return W, G, np.concatenate([np.arange(len(F)), np.arange(len(F)), src, src]), what


def thicken(prj, ids, d: float) -> dict:
    """The selected faces and open surfaces become solids *d* metres thick. One undo step. {"ids", "skipped"}."""
    from .solid_ops import _OneStep, _unique_for, _welded

    models = [m for m in ln._need_free(prj, ids) if not ln.is_lines(m)]
    if not models:
        raise ValueError("Select a face or an open surface first (a closed loop of 3D lines makes a face).")
    done, problem = [], None
    for m in models:
        V, F, uv, tag = _mesh(m)
        W, G = _welded(V, F)
        ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
        try:
            if not ok.any():
                raise ValueError(f"'{m.name}' has no surface.")
            T, H, src, what = thicken_mesh(W, G[ok], d)
        except ValueError as e:
            problem = str(e)
            continue
        done.append((m, _solid_parts(m, V, F[ok], uv, tag[ok], G[ok], T, H, src, what)))
    if not done:
        raise ValueError(problem)
    with _OneStep(prj):
        _unique_for(prj, mids=[m.id for m, _p in done])
        for m, parts in done:
            parts, place = ln._based(parts)
            _put(prj, replace(prj.model(m.id), parts=parts, matrix=place, source="solid"))
    return {"ids": [m.id for m, _p in done], "skipped": len(models) - len(done), "problem": problem}


def _mesh(m) -> tuple:
    from .solid_ops import mesh_of_model

    return mesh_of_model(m)


def _solid_parts(m, V, F, uv, tag, G, T, H, src, what) -> list:
    """The thick solid's parts: top and bottom as the surface was (colour, picture), the sides in its colour."""
    parts = []
    for t in np.unique(tag):
        old = m.parts[int(t)]
        mine = tag[src] == t
        flat = mine & (what < 2)
        if old.image is not None and uv is not None:
            corner: dict = {}  # (surface triangle, welded corner) -> picture position
            for f in np.flatnonzero(tag == t):
                for c in range(3):
                    corner[(f, int(G[f, c]))] = uv[F[f, c]]
            k = len(T) // 2
            tri = H[flat].reshape(-1)
            own = np.repeat(src[flat], 3)
            at = np.array([corner[(int(f), int(i) % k)] for f, i in zip(own, tri)])
            rows, inv = np.unique(np.column_stack([tri, at]), axis=0, return_inverse=True)
            parts.append(replace(old, vertices=T[rows[:, 0].astype(int)], faces=inv.reshape(-1, 3).astype(np.int64),
                                 uv=rows[:, 1:]))
        else:
            parts.append(_piece(T, H[flat], old.color, old.name or "face"))
        side = mine & (what == 2)
        if side.any():
            colour = old.color
            if old.image is not None:
                colour = tuple(int(c) for c in np.asarray(old.image)[..., :3].reshape(-1, 3).mean(axis=0))
            parts.append(_piece(T, H[side], colour, "sides"))
    return parts


def _piece(V, F, colour, name) -> MeshPart:
    used, inv = np.unique(F, return_inverse=True)
    return MeshPart(vertices=V[used], faces=inv.reshape(-1, 3).astype(np.int64), color=colour, name=name)
