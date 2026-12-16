"""Follow Me with a shape and a path of your own (ui/followme_own.py is its mouse).

A ``Shape`` is a flat outline, holes and all, taken from a face, with the point of it that rides on the path.
``follow`` runs it along a path of points; ``follow_round`` runs it round the edge of a face. At a bend the sections
are mitred (they lie in the plane halfway between the two directions), so both legs keep the full shape; the ends of
an open path are capped and a closed one has none.

How the shape is turned at the start: one drawn on an upright face stays upright and turns the short way to face the
path, so a path that leaves it squarely keeps it exactly as drawn. One drawn lying on the ground is stood up: what
was to its right goes to the right of the way you travel, what was up the page goes up.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon

from .pathtools import MITRE_LIMIT, _carry, _clean, _first_normal, _unit

Z = np.array([0.0, 0.0, 1.0])
_PARALLEL = 0.999  # cosine: two directions count as the same
CORNER_DEG = 30.0  # a smaller turn is a curve drawn in pieces, not a corner


@dataclass
class Shape:
    """Corners as offsets (metres, world axes) from the point that rides on the path."""

    offsets: np.ndarray  # (N, 3), the loops one after another
    loops: list  # (start, end) of each loop in offsets, the outline first
    caps: np.ndarray  # (T, 3) triangles covering the shape
    normal: np.ndarray
    anchor: np.ndarray

    @classmethod
    def from_face(cls, poly: Polygon, origin, u, v, normal, anchor) -> "Shape":
        """*poly* in the plane at *origin* with axes *u*, *v*; *anchor* (a world point) rides on the path."""
        from .outlines import triangulate_polygon

        if poly.is_empty or not poly.is_valid or poly.area < 1e-8:
            raise ValueError("That shape crosses itself or has no area: pick another face.")
        rings = [np.asarray(r.coords, float)[:-1, :2] for r in (poly.exterior, *poly.interiors)]
        rings = [r[np.linalg.norm(r - np.roll(r, 1, 0), axis=1) > 1e-7] for r in rings]
        rings = [r for r in rings if len(r) >= 3]
        loops, start = [], 0
        for r in rings:
            loops.append((start, start + len(r)))
            start += len(r)
        xy = np.vstack(rings)
        tri = np.asarray(triangulate_polygon(Polygon(rings[0], rings[1:])), float)
        # the triangles' corners are corners of the rings: use the same points, so the ends join the sides
        far = np.linalg.norm(tri.reshape(-1, 1, 2) - xy[None], axis=2)
        o, u, v = (np.asarray(a, float) for a in (origin, u, v))
        anchor = np.asarray(anchor, float)
        world = (o - anchor) + xy[:, :1] * u + xy[:, 1:] * v
        return cls(world, loops, far.argmin(1).reshape(-1, 3), _unit(np.asarray(normal, float)), anchor)

    @property
    def size(self) -> float:
        return float(np.linalg.norm(np.ptp(self.offsets, axis=0)))

    def flat(self) -> bool:
        """Lying on the ground (or a flat roof), not standing up."""
        return abs(float(self.normal[2])) > _PARALLEL

    def axes(self, travel=None) -> tuple:
        """(right, up) of the shape as drawn, seen along *travel* (the side of it the path leaves from)."""
        if self.flat():
            return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
        t = self.normal
        if travel is not None and float(t @ travel) < -1e-9:
            t = -t
        right = _unit(np.cross(t, Z))
        return right, np.cross(right, t)


@dataclass
class Made:
    vertices: np.ndarray
    faces: np.ndarray
    folds: bool = False  # the shape is wider than a bend: it runs into itself there
    rings: list = field(default_factory=list)  # the sections along the path (world points), for the preview


def _start(shape: Shape, d) -> tuple:
    """(right, up) the shape's own axes turn to at the start of a path going *d*."""
    right, up = shape.axes(d)
    if float(np.linalg.norm(np.cross(d, Z))) > 1e-6:
        r = _unit(np.cross(d, Z))
        return r, np.cross(r, d)
    if shape.flat():  # straight up or down: as it lies
        return right, up
    return right, np.cross(right, d)


def _along(shape: Shape, path, closed: bool, start, scale: float, flip: bool) -> Made:
    p = _clean(path)
    if closed and len(p) > 2 and np.linalg.norm(p[0] - p[-1]) < 1e-9:
        p = p[:-1]
    if len(p) < 2 or (closed and len(p) < 3):
        raise ValueError("Pick at least two different points for the path (three to close it).")
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Type a size above 0, like 1.5.")
    n = len(p)
    n_seg = n if closed else n - 1
    d = np.array([_unit(p[(j + 1) % n] - p[j]) for j in range(n_seg)])
    own_right, own_up = shape.axes(d[0])
    a = (shape.offsets @ own_right) * scale * (-1.0 if flip else 1.0)
    b = (shape.offsets @ own_up) * scale
    right, up = start(d[0])
    frames = [(right, up)]
    for j in range(1, n_seg):  # carried round each bend without twisting
        axis = _first_normal(d[j - 1])
        frames.append(tuple(_carry(f, d[j - 1], d[j], axis) for f in frames[-1]))
    if closed:  # going up and down on the way round can leave it turned: share that out along the path
        back = _carry(frames[-1][0], d[-1], d[0], _first_normal(d[-1]))
        turn = float(np.arctan2(np.dot(np.cross(right, back), d[0]), np.dot(right, back)))
        if abs(turn) > 1e-9:
            length = np.linalg.norm(np.roll(p, -1, 0) - p, axis=1)
            share = np.cumsum(length) / length.sum()
            for j in range(1, n_seg):
                c, s = np.cos(-turn * share[j - 1]), np.sin(-turn * share[j - 1])
                frames[j] = tuple(f * c + np.cross(d[j], f) * s for f in frames[j])

    def section(j):
        return a[:, None] * frames[j][0] + b[:, None] * frames[j][1]

    rings = []
    for i in range(n):
        j_out = i % n_seg if closed or i < n - 1 else None
        j_in = (i - 1) % n_seg if closed or i > 0 else None
        w = section(j_out if j_in is None or (closed and i == 0) else j_in)
        if j_in is not None and j_out is not None:
            run = d[j_out] if (closed and i == 0) else d[j_in]
            m = d[j_in] + d[j_out]
            if np.linalg.norm(m) > 1e-9:
                m = _unit(m)
                mitred = w - ((w @ m) / float(run @ m))[:, None] * run
                was, now = np.linalg.norm(w, axis=1), np.linalg.norm(mitred, axis=1)
                w = mitred * np.minimum(1.0, MITRE_LIMIT * was / np.where(now > 0, now, 1.0))[:, None]
        rings.append(p[i] + w)
    folds = any(bool(np.any((rings[(j + 1) % n] - rings[j]) @ d[j] < -1e-6)) for j in range(n_seg))

    k = len(shape.offsets)
    tris = []
    for j in range(n_seg):
        r0, r1 = j * k, ((j + 1) % n) * k
        for lo, hi in shape.loops:
            i0 = np.arange(lo, hi)
            i1 = np.roll(i0, -1)
            tris += [np.stack([r0 + i0, r0 + i1, r1 + i1], 1), np.stack([r0 + i0, r1 + i1, r1 + i0], 1)]
    if not closed:
        # the side's first edge runs i0 -> i1: the start cap must run it the other way
        lo, hi = shape.loops[0]
        edges = {(int(t[q]), int(t[(q + 1) % 3])) for t in shape.caps for q in range(3)}
        caps = shape.caps[:, ::-1] if any((i, i + 1) in edges for i in range(lo, hi - 1)) else shape.caps
        tris += [caps, caps[:, ::-1] + (n - 1) * k]
    V, F = np.vstack(rings), np.vstack(tris).astype(np.int64)
    near = V - V.mean(0)  # big map coordinates would swamp the volume's sign
    x, y, z = near[F[:, 0]], near[F[:, 1]], near[F[:, 2]]
    if float(np.einsum("ij,ij->i", x, np.cross(y, z)).sum()) < 0:
        F = F[:, ::-1].copy()
    return Made(V, F, folds, rings)


def follow(shape: Shape, path, closed: bool = False, scale: float = 1.0, flip: bool = False) -> Made:
    """*shape* run along *path*; *flip* puts it on the other side of the path."""
    return _along(shape, path, closed, lambda d: _start(shape, d), scale, flip)


def follow_round(shape: Shape, ring, normal, scale: float = 1.0, flip: bool = False) -> Made:
    """*shape* run all the way round *ring*, the edge of a face that looks along *normal*. One drawn by an edge,
    squarely across it, goes round as it was drawn; any other goes with its right side out from the face and its
    top the way the face looks."""
    p = _clean(ring)
    if len(p) > 2 and np.linalg.norm(p[0] - p[-1]) < 1e-9:
        p = p[:-1]
    if len(p) < 3:
        raise ValueError("Pick at least two different points for the path (three to close it).")
    normal = _unit(np.asarray(normal, float))
    if float(np.cross(p - p[0], np.roll(p, -1, 0) - p[0]).sum(0) @ normal) < 0:
        p = p[::-1]
    if not shape.flat():
        e = np.roll(p, -1, 0) - p
        length = np.linalg.norm(e, axis=1)
        t = np.clip(np.einsum("ij,ij->i", shape.anchor - p, e) / length ** 2, 0.0, 1.0)
        away = np.linalg.norm(p + e * t[:, None] - shape.anchor, axis=1)
        away[np.abs(e @ shape.normal) / length < _PARALLEL] = np.inf
        j = int(np.argmin(away))
        if away[j] <= 0.5 + 2.0 * shape.size:
            return _along(shape, np.roll(p, -j, 0), True, lambda d: shape.axes(d), scale, flip)
    return _along(shape, p, True, lambda d: (np.cross(d, normal), normal), scale, flip)


def nearest_corner(poly: Polygon, origin, u, v, at) -> np.ndarray:
    """The point of the shape that rides on the path: of the face's corners and its middle, the one nearest the world
    point *at*. The points along a drawn curve are not corners."""
    o, u, v, at = (np.asarray(a, float) for a in (origin, u, v, at))
    q = np.array([float((at - o) @ u), float((at - o) @ v)])
    cands = []
    for r in (poly.exterior, *poly.interiors):
        xy = np.asarray(r.coords, float)[:-1, :2]
        a, b = xy - np.roll(xy, 1, 0), np.roll(xy, -1, 0) - xy
        turn = np.abs(np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], np.einsum("ij,ij->i", a, b)))
        cands.append(xy[turn > np.radians(CORNER_DEG)])
    c = poly.centroid
    if poly.contains(c) or any(Polygon(r).contains(c) for r in poly.interiors):  # a tube rides by its middle too
        cands.append(np.array([[c.x, c.y]]))
    xy = np.vstack(cands)
    if not len(xy):
        xy = np.asarray(poly.exterior.coords, float)[:-1, :2]
    c = xy[int(np.argmin(np.linalg.norm(xy - q, axis=1)))]
    return o + c[0] * u + c[1] * v
