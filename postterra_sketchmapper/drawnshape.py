"""A shape drawn flat on a face (a Rectangle on a wall or roof, a closed Line shape, an Offset's inner face) moved or
turned on that face afterwards, as in SketchUp: the face it was drawn on heals where it was and opens where it goes.

* is_drawn_shape(s, f): face *f* is such a shape. It lies on the plane of a neighbouring face it shares edges with
  running two or more ways (a band split off by one straight Line is not a shape), and its outline is the shorter
  of the two (the window, not the wall round it).
* move_drawn(s, f, delta, angle, centre): the solid with shape *f* moved by *delta* (along its face) and turned by
  *angle* degrees (counter-clockwise seen from outside) about *centre* (its middle when None). It must stay on the
  faces it was drawn on; once Push/Pull has made it part of the building's shape it no longer moves this way.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from .solid import FaceError, Solid, _pairs, _polygons

COPLANAR_COS = math.cos(math.radians(0.5))  # faces this near parallel ...
COPLANAR_DIST = 1e-3  # ... and this near the same plane (m) are one face split by drawing (as merged_coplanar)
OFF_FACE = 1e-6  # m²: how much of a moved shape may stick out of its face (rounding) before it is refused
NOT_FLAT = ("Only a shape drawn flat on a face moves on it: Push/Pull made this one part of the building's shape "
            "(undo the Push/Pull to move it)")
OFF_THE_FACE = "Keep the shape on the face it was drawn on"


def _coplanar(s: Solid, f: int, g: int) -> bool:
    N = s.normals()
    if float(N[f] @ N[g]) < COPLANAR_COS:
        return False
    of = float(N[f] @ s.vertices[s.faces[f][0][0]])
    og = float(N[g] @ s.vertices[s.faces[g][0][0]])
    return abs(of - og) < COPLANAR_DIST


def drawn_neighbours(s: Solid, f: int) -> dict:
    """{face: [(a, b) shared edges]}: the faces on *f*'s plane that share an edge with it."""
    ef = s._edge_faces()
    out = {}
    for loop in s.faces[f]:
        for a, b in _pairs(loop):
            for g in ef.get((min(a, b), max(a, b)), []):
                if g != f and _coplanar(s, f, g):
                    out.setdefault(g, []).append((a, b))
    return out


def _ways(s: Solid, edges) -> int:
    """How many different ways the edges run (two edges along one line run one way)."""
    dirs = []
    for a, b in edges:
        d = s.vertices[b] - s.vertices[a]
        length = float(np.linalg.norm(d))
        if length < 1e-9:
            continue
        d = d / length
        if all(abs(float(d @ e)) < 0.999 for e in dirs):
            dirs.append(d)
    return len(dirs)


def _outline_length(s: Solid, f: int) -> float:
    return float(s.polygon2d(f)[0].length)  # outer edge and holes


def is_drawn_shape(s: Solid, f) -> bool:
    """Is face *f* a shape drawn flat on a face (see the module docstring)?"""
    if f is None or not 0 <= int(f) < len(s.faces):
        return False
    f = int(f)
    mine = _outline_length(s, f)
    return any(_ways(s, edges) >= 2 and mine < _outline_length(s, g) - 1e-9
               for g, edges in drawn_neighbours(s, f).items())


def _shared_length(s: Solid, edges) -> float:
    return sum(float(np.linalg.norm(s.vertices[b] - s.vertices[a])) for a, b in edges)


def move_drawn(s: Solid, f: int, delta=(0.0, 0.0, 0.0), angle: float = 0.0, centre=None) -> Solid:
    """Solid *s* with shape *f* (drawn flat on a face) moved by *delta* along its face and turned *angle* degrees
    about *centre* (3D; its middle when None). Raises FaceError when it is not flat on a face any more or would leave
    the faces it was drawn on."""
    hosts = drawn_neighbours(s, f)
    if not hosts:
        raise FaceError(NOT_FLAT)
    shape, o, u, v = s.polygon2d(f)

    def flat(face) -> Polygon:
        rings = [np.column_stack([(P - o) @ u, (P - o) @ v]) for P in (s.vertices[loop] for loop in s.faces[face])]
        p = Polygon(rings[0], rings[1:])
        return p if p.is_valid else max(_polygons(p.buffer(0), 1e-12) or [p], key=lambda q: q.area)

    shape = flat(f)
    parts = {g: flat(g) for g in hosts}
    main = max(hosts, key=lambda g: _shared_length(s, hosts[g]))  # the shape's old place heals into this one
    parts[main] = shapely.union_all([parts[main], shape])
    region = shapely.union_all(list(parts.values()))
    d = np.asarray(delta, float)
    if centre is None:
        c = shape.centroid
    else:
        q = np.asarray(centre, float) - o
        c = Point(float(q @ u), float(q @ v))
    moved = affinity.rotate(shape, float(angle), origin=c) if angle else shape
    moved = affinity.translate(moved, float(d @ u), float(d @ v))
    out_of = moved.difference(region).area
    if out_of > OFF_FACE:
        raise FaceError(OFF_THE_FACE)
    if out_of > 0:  # a rounding error past the face's edge: trimmed to the edge
        moved = max(_polygons(moved.intersection(region), 1e-12), key=lambda q: q.area)
    V = [s.vertices]
    count = len(s.vertices)

    def loops(p: Polygon) -> list:
        nonlocal count
        p = orient(p, 1.0)  # counter-clockwise in (u, v): facing out along the normal (face_axes)
        out = []
        for ring in [p.exterior, *p.interiors]:
            xy = np.asarray(ring.coords)[:-1]
            V.append(o + xy[:, :1] * u + xy[:, 1:2] * v)
            out.append(list(range(count, count + len(xy))))
            count += len(xy)
        return out

    faces = [list(face) for face in s.faces]
    faces[f] = loops(moved)
    extra, gone = [], set()
    for g, p in parts.items():
        rest = _polygons(p.difference(moved), 1e-9)
        if not rest:
            gone.add(g)
            continue
        faces[g] = loops(rest[0])
        extra += [loops(q) for q in rest[1:]]
    faces = [face for k, face in enumerate(faces) if k not in gone] + extra
    out = Solid._cleaned(np.vstack(V), faces)
    n = s.normal(f)
    N = out.normals()
    if len(out.faces) and any(float(N[k] @ n) < 0.9 for k in range(len(out.faces))
                              if _coplanar_point(out, k, o, n)):
        raise FaceError(OFF_THE_FACE)
    if s.is_closed() and not out.is_closed():
        raise FaceError("Move it a little further onto the face: it would leave a gap at the edge")
    return out


def _coplanar_point(s: Solid, k: int, o, n) -> bool:
    """Does face *k* lie on the plane through *o* facing *n* (either way)?"""
    m = s.normals()[k]
    return abs(float(m @ n)) >= COPLANAR_COS and abs(float(n @ (s.vertices[s.faces[k][0][0]] - o))) < COPLANAR_DIST
