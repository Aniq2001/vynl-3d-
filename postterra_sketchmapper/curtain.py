"""Curtain walls and lattices on a face (the Curtain wall and Lattice tools, ui/extension_tools.py).

The face's outline is laid flat in its own (u, v) frame (u along the face, v up it), a frame strip runs round the
outline and round any opening in it, bars run along the grid lines (or at ±45° for a diagonal lattice), and the
spaces between are glass panes. Everything is lifted a little off the face (``gap``) so it never fights with it,
and comes back as mesh parts: ("Frame", V, F, colour) and ("Glass", V, F, colour).
"""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import LineString, MultiPolygon, Polygon
from shapely.ops import unary_union

GLASS_COLOUR = (170, 196, 210)
FRAME_COLOUR = (64, 68, 74)
GLASS_THICKNESS = 0.02  # m


def _unit(v) -> np.ndarray:
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def face_frame(outline3d, normal) -> tuple:
    """(origin, u, v): u runs along the face (level on a wall; along the longest edge on a roof), v = n × u."""
    P = np.asarray(outline3d, float).reshape(-1, 3)
    n = _unit(normal)
    u = np.cross((0.0, 0.0, 1.0), n)
    if abs(n[2]) > 0.3 or np.linalg.norm(u) < 1e-9:
        edges = np.roll(P, -1, axis=0) - P
        e = edges[int(np.argmax(np.linalg.norm(edges, axis=1)))]
        u = e - np.dot(e, n) * n
    u = _unit(u)
    return P[0].copy(), u, np.cross(n, u)


def cells_for_sizes(width: float, height: float, size_u: float, size_v: float) -> tuple:
    """(columns, rows) for panes of about size_u × size_v on a face of width × height."""
    if size_u <= 0 or size_v <= 0:
        raise ValueError("Pane sizes must be above 0.")
    return max(1, int(round(width / size_u))), max(1, int(round(height / size_v)))


def _polys(geom) -> list:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    if isinstance(geom, MultiPolygon):
        return list(geom.geoms)
    return [g for g in getattr(geom, "geoms", []) if isinstance(g, Polygon)]


def frame_shape(poly: Polygon, cols: int, rows: int, frame: float, pattern: str = "square"):
    """The frame in the face's flat (u, v) frame: a strip round the outline and its openings, and the bars."""
    cols, rows = max(1, int(cols)), max(1, int(rows))
    u0, v0, u1, v1 = poly.bounds
    w, h = u1 - u0, v1 - v0
    border = poly.difference(poly.buffer(-frame, join_style=2))
    lines = []
    if pattern == "diagonal":
        s = w / cols
        reach = w + h + 1.0
        for k in range(-int(math.ceil(h / s)) - 1, cols + 2):
            c = u0 + k * s
            lines.append(LineString([(c - reach, v0 - reach), (c + reach, v0 + reach)]))
            lines.append(LineString([(c - reach, v0 + reach), (c + reach, v0 - reach)]))
    else:
        lines += [LineString([(u0 + w * i / cols, v0 - 1.0), (u0 + w * i / cols, v1 + 1.0)]) for i in range(1, cols)]
        lines += [LineString([(u0 - 1.0, v0 + h * j / rows), (u1 + 1.0, v0 + h * j / rows)]) for j in range(1, rows)]
    bars = unary_union([ln.buffer(frame / 2.0, cap_style=2, join_style=2) for ln in lines])
    return unary_union([border, bars.intersection(poly)])


def _prisms(polys, O, u, v, n, w0, w1) -> tuple:
    """The flat (u, v) polygons as slabs from w0 to w1 off the face, in world coordinates (outward faces)."""
    from .solid import Solid

    Vs, Fs, k = [], [], 0
    for p in polys:
        if p.area < 1e-8:
            continue
        try:
            V, F, _faces = Solid.from_prism(p, w0, w1).triangles()
        except Exception:  # a sliver the solid can't hold: leave it out
            continue
        Vs.append(O + V[:, :1] * u + V[:, 1:2] * v + V[:, 2:3] * n)
        Fs.append(np.asarray(F, np.int64) + k)
        k += len(V)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.vstack(Vs), np.vstack(Fs)


def curtain_parts(outline3d, normal, cols: int, rows: int, frame: float = 0.1, depth: float = 0.12,
                  gap: float = 0.01, glass: bool = True, pattern: str = "square", holes=(),
                  frame_colour=FRAME_COLOUR) -> list:
    """[("Frame", V, F, rgb), ("Glass", V, F, rgb)] for a curtain wall (or a lattice: glass=False) on the face with
    this outline (and openings *holes*), *cols* × *rows* panes, lifted *gap* off the face."""
    O, u, v = face_frame(outline3d, normal)
    n = np.cross(u, v)

    def flat(points):
        P = np.asarray(points, float).reshape(-1, 3) - O
        return [(float(p @ u), float(p @ v)) for p in P]

    poly = Polygon(flat(outline3d), [flat(h) for h in holes]).buffer(0)
    if poly.is_empty or poly.area < 1e-6:
        raise ValueError("That face is too small for a curtain wall.")
    if isinstance(poly, MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)
    shape = frame_shape(poly, cols, rows, frame, pattern)
    parts = []
    V, F = _prisms(_polys(shape), O, u, v, n, gap, gap + depth)
    if len(F):
        parts.append(("Frame", V, F, tuple(frame_colour)))
    if glass:
        mid = gap + depth / 2.0
        panes = [p for p in _polys(poly.difference(shape)) if p.area > 1e-6]
        V, F = _prisms(panes, O, u, v, n, mid - GLASS_THICKNESS / 2.0, mid + GLASS_THICKNESS / 2.0)
        if len(F):
            parts.append(("Glass", V, F, GLASS_COLOUR))
    return parts
