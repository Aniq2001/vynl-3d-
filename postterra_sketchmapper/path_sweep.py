"""Follow Me along lines and edges that are there already, and carving with it (no Qt; the window part is
ui/shape_tools.py). The sweep itself is followme.py."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from . import followme as fm
from . import lines3d as ln

PAST = 2e-3  # m: a carving shape reaches this far past the ends of its path and past its own outline (no thin skins)


def one_path(runs) -> tuple:
    """(points, closed) of runs that make one line; ValueError when they don't."""
    got = ln.weld_runs([(np.asarray(P, float), bool(c)) for P, c in runs])
    if not got:
        raise ValueError("Choose the path first: 3D lines, or edges.")
    if len(got) > 1:
        raise ValueError(f"The path is in {len(got)} separate pieces: it has to be one line whose ends touch.")
    P, closed = got[0]
    if not closed and len(P) > 3 and np.linalg.norm(P[0] - P[-1]) < 1e-3:
        P, closed = P[:-1], True
    return P, closed


def _reach(poly, o, u, v, q) -> float:
    from shapely.geometry import Point

    d = np.asarray(q, float) - o
    return float(poly.distance(Point(float(d @ u), float(d @ v))))


def prepared(poly, origin, u, v, normal, points, closed, at=None) -> tuple:
    """(Shape, path points) ready to run: the path starts where it goes through the shape (or beside it), and that
    point of the shape's plane rides on it. With no such place the shape's corner nearest *at* (or the path) does."""
    o, u, v, n = (np.asarray(a, float) for a in (origin, u, v, normal))
    n = n / np.linalg.norm(n)
    P = np.asarray(points, float)
    size = float(np.hypot(*np.subtract(poly.bounds[2:], poly.bounds[:2])))
    near = 0.5 + 2.0 * size
    if closed:
        Q = np.vstack([P, P[:1]])
        best = None
        for j in range(len(P)):
            a, b = float((Q[j] - o) @ n), float((Q[j + 1] - o) @ n)
            if abs(a) < 1e-4:
                t = 0.0
            elif a * b < 0 and abs(b) >= 1e-4:
                t = a / (a - b)
            else:
                continue
            q = Q[j] + t * (Q[j + 1] - Q[j])
            way = (Q[j + 1] - Q[j]) / max(np.linalg.norm(Q[j + 1] - Q[j]), 1e-12)
            far = _reach(poly, o, u, v, q) + size * (1.0 - abs(float(way @ n)))
            if far <= near and (best is None or far < best[0]):
                best = (far, j, t, q)
        if best is not None:
            _far, j, t, q = best
            P = np.roll(P, -j, axis=0) if t == 0.0 else np.vstack([[q], np.roll(P, -(j + 1), axis=0)])
            return fm.Shape.from_face(poly, o, u, v, n, q), P
    else:
        ends = [(_reach(poly, o, u, v, P[k]), k) for k in (0, -1) if abs(float((P[k] - o) @ n)) < 1e-3]
        if ends and min(ends)[0] <= near:
            k = min(ends)[1]
            P = P if k == 0 else P[::-1]
            return fm.Shape.from_face(poly, o, u, v, n, P[0]), P
        for j in range(len(P) - 1):  # drawn across a straight path, somewhere along it: it runs where it was drawn
            a, b = float((P[j] - o) @ n), float((P[j + 1] - o) @ n)
            way = (P[j + 1] - P[j]) / max(np.linalg.norm(P[j + 1] - P[j]), 1e-12)
            if len(P) == 2 and a * b < 0 and abs(float(way @ n)) > 0.999:
                q = P[j] + a / (a - b) * (P[j + 1] - P[j])
                if _reach(poly, o, u, v, q) <= near:
                    return fm.Shape.from_face(poly, o, u, v, n, q), P
        c = o + poly.centroid.x * u + poly.centroid.y * v
        if np.linalg.norm(P[-1] - c) < np.linalg.norm(P[0] - c):
            P = P[::-1]
    return fm.Shape.from_face(poly, o, u, v, n, fm.nearest_corner(poly, o, u, v, P[0] if at is None else at)), P


def swept(shape, points, closed, scale: float = 1.0, flip: bool = False) -> fm.Made:
    """The shape run along the path. A path that leaves the shape squarely keeps it exactly as it was drawn."""
    d = np.asarray(points[1], float) - np.asarray(points[0], float)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    if abs(float(d @ shape.normal)) > 0.999:
        return fm._along(shape, points, closed, shape.axes, scale, flip)
    return fm.follow(shape, points, closed, scale, flip)


def carver(poly, origin, u, v, normal, points, closed, at=None) -> fm.Made:
    """The swept shape a little bigger all round, so that what it cuts away leaves no skin."""
    shape, P = prepared(poly, origin, u, v, normal, points, closed, at)
    fat = poly.buffer(PAST, join_style="mitre")
    big = fm.Shape.from_face(fat, origin, u, v, normal, shape.anchor)
    if not closed:
        P = np.array(P, float)
        a, b = P[0] - P[1], P[-1] - P[-2]
        P[0] = P[0] + a / np.linalg.norm(a) * PAST
        P[-1] = P[-1] + b / np.linalg.norm(b) * PAST
        big = replace(big, anchor=P[0])
    return swept(big, P, closed)


def carve(prj, made: fm.Made, target, colour=(200, 200, 200)) -> dict:
    """The swept shape taken away from *target* ("b" or "m", id). One undo step; nothing changes when it fails."""
    from .loaders import MeshPart
    from .solid_ops import _OneStep, solid_op

    try:
        with _OneStep(prj):
            part = MeshPart(vertices=made.vertices, faces=made.faces, color=colour, name="Carving")
            m = prj._add_geo_model("Carving", [part], "followme:carve")
            return solid_op(prj, "subtract", ("m", m.id), target)
    except ValueError as e:
        prj.undo()
        prj._redo.pop()
        if "overlap" in str(e):
            raise ValueError("The shape does not run through it, so there is nothing to carve away.") from None
        raise
