"""Offset outwards from a face of a solid, and lines parallel to free lines."""
from __future__ import annotations

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from . import face_make, lines3d
from .solid import FaceError, Solid, _polygons, face_axes

FLAT = 1e-3


class NoRoom(FaceError):
    """The faces round this one, in its plane, do not reach that far."""


def outline_out(poly: Polygon, d: float) -> Polygon:
    """The outline *d* outside the polygon, its corners kept sharp."""
    return Polygon(Polygon(poly.exterior).buffer(abs(float(d)), join_style="mitre", mitre_limit=10.0).exterior)


def offset_out(s: Solid, f: int, d: float) -> Solid:
    """Face *f*'s outline drawn *d* outside it on the faces round it in the same plane (the wall round a window).
    NoRoom when they do not reach that far."""
    poly, o, u, v = s.polygon2d(f)
    n = s.normal(f)
    band = outline_out(poly, d).difference(Polygon(poly.exterior))
    parts, left = {}, band
    for g in range(len(s.faces)):
        if g == f or float(s.normal(g) @ n) < 0.9999 or abs(float((s.vertices[s.faces[g][0][0]] - o) @ n)) > FLAT:
            continue
        there, o2, _u, _v = s.polygon2d(g)
        shift = o2 - o
        mine = shapely.affinity.translate(band, -float(shift @ u), -float(shift @ v))
        inside = _polygons(there.intersection(mine))
        if not inside:
            continue
        parts[g] = inside + _polygons(there.difference(mine))
        left = left.difference(shapely.affinity.translate(there.buffer(1e-6), float(shift @ u), float(shift @ v)))
    if not parts or left.area > 1e-4 * max(band.area, 1e-9):
        raise NoRoom("There is no face round this one that reaches that far.")
    return s._replace_faces(parts)


def face_round(prj, s: Solid, f: int, d: float):
    """A flat face that stands alone, *d* wide, round face *f* in its plane. One undo step."""
    poly, o, u, v = s.polygon2d(f)
    ring = outline_out(poly, d)
    plane = face_make.Plane.of(o, s.normal(f))

    def flat(r):
        c = np.asarray(r.coords)[:-1]
        return plane.flat(o + c[:, :1] * u + c[:, 1:2] * v)

    prj.checkpoint()
    return face_make.add_face(prj, plane, Polygon(flat(ring.exterior), [flat(poly.exterior)]))


# ---------------------------------------------------------------------------------------------- lines
def chains(prj, ids) -> list:
    """[(points, closed)] of the line models *ids*, pieces whose ends meet joined into one run."""
    return lines3d.weld_runs(lines3d.picked_runs(prj, ids))


def line_plane(points, view=None):
    """(origin, u, v, normal) of the plane a run lies in. A straight one: level, or facing the eye (*view*) when it
    goes straight up. ValueError when it is not flat."""
    P = np.asarray(points, float)
    plane = face_make.plane_of(P)
    if plane is not None:
        return plane.origin, plane.u, plane.v, plane.n
    way = P[np.argmax(np.linalg.norm(P - P[0], axis=1))] - P[0]
    size = float(np.linalg.norm(way))
    if size < 1e-9 or float(np.max(np.linalg.norm(np.cross(P - P[0], way / size), axis=1))) > FLAT:
        raise ValueError("This line is not flat: Offset needs a line that lies in one plane.")
    way = way / size
    n = np.array([0.0, 0.0, 1.0]) - way * way[2]
    if float(np.linalg.norm(n)) < 1e-3:
        n = np.array([0.0, 1.0, 0.0]) if view is None else np.asarray(view, float)
        n = n - way * float(n @ way)
    n = n / np.linalg.norm(n)
    return (P[0], *face_axes(n), n)


def side_distance(run, plane, p) -> float:
    """How far *p* (in the plane) is from the run: more than 0 on its left (outside, when it is closed)."""
    P, closed = run
    o, u, v, _n = plane
    Q = np.column_stack([(np.asarray(P, float) - o) @ u, (np.asarray(P, float) - o) @ v])
    q = shapely.Point(float((p - o) @ u), float((p - o) @ v))
    if closed:
        poly = Polygon(Q)
        return float(poly.exterior.distance(q)) * (-1.0 if poly.contains(q) else 1.0)
    line = LineString(Q)
    a, b = Q[:-1], Q[1:]
    at = np.asarray(line.interpolate(line.project(q)).coords[0])
    d = b - a
    t = np.clip(np.einsum("ij,ij->i", at - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-18), 0.0, 1.0)
    near = np.flatnonzero(np.linalg.norm(at - (a + t[:, None] * d), axis=1) < 1e-6)
    w = np.array([q.x, q.y]) - at
    cross = [(d[k, 0] * w[1] - d[k, 1] * w[0]) / max(float(np.hypot(*d[k])), 1e-12) for k in near]
    side = max(cross, key=abs) if cross else 0.0
    return float(line.distance(q)) * (1.0 if side >= 0 else -1.0)


def parallel(run, plane, d: float) -> list:
    """[(points, closed)] *d* beside the run (the sides as in side_distance); corners stay sharp."""
    P, closed = run
    o, u, v, _n = plane
    Q = np.column_stack([(np.asarray(P, float) - o) @ u, (np.asarray(P, float) - o) @ v])
    if closed:
        got = _polygons(Polygon(Q).buffer(0).buffer(float(d), join_style="mitre", mitre_limit=10.0))
        rings = [np.asarray(g.exterior.coords)[:-1] for g in got]
    else:
        got = LineString(Q).offset_curve(float(d), join_style="mitre", mitre_limit=10.0)
        rings = [np.asarray(g.coords) for g in getattr(got, "geoms", [got]) if not g.is_empty and g.length > 1e-3]
    if not rings:
        raise ValueError(f"There is no room for an offset of {abs(d):.2f} m on that side.")
    out = []
    for c in rings:
        if not closed and (c[-1] - c[0]) @ (Q[-1] - Q[0]) < 0 and len(rings) == 1:
            c = c[::-1]
        out.append((o + c[:, :1] * u + c[:, 1:2] * v, closed))
    return out
