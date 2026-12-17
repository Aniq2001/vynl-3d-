"""Hatch patterns for what a plan or section cuts (no Qt): lines clipped to polygons, in view mm.

``lines(name, polygons)`` gives polylines (N, 2). Every pattern starts from one common origin (but the insulation,
which follows each polygon's own long side), so neighbouring cuts run on in line. A pattern that would draw too many
lines is made wider apart.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon

from .. import plan as _plan

NAMES = {"lines": "45° lines", "concrete": "Concrete", "brick": "Brick", "timber": "Timber", "earth": "Earth",
         "insulation": "Insulation", "none": "None"}
MAX_PIECES = 20000


def valid(polys) -> list:
    out = []
    for p in polys:
        p = p if p.is_valid else p.buffer(0)
        out += [g for g in shapely.get_parts(p) if g.geom_type == "Polygon" and g.area > 1e-6]
    return out


def _diagonals(polys, spacing) -> list:
    rings = [(np.asarray(p.exterior.coords), [np.asarray(h.coords) for h in p.interiors]) for p in polys]
    return [np.array(s) for s in _plan.hatch_lines(rings, spacing)]


def _clip(polys, strokes) -> list:
    """The parts of the strokes (list of (N, 2)) inside the polygons."""
    if not strokes:
        return []
    g = np.array([LineString(s) for s in strokes], dtype=object)
    tree = shapely.STRtree(g)
    out = []
    for p in polys:
        shapely.prepare(p)
        for piece in shapely.get_parts(shapely.intersection(g[tree.query(p, predicate="intersects")], p)):
            if piece.geom_type == "LineString" and piece.length > 0.05:
                out.append(np.asarray(piece.coords))
    return out


def _cells(polys, size: float):
    """(x, y, a random number generator of its own) of every cell of a square grid touching a polygon."""
    while True:
        n = sum(((b[2] - b[0]) / size + 2) * ((b[3] - b[1]) / size + 2) for b in (p.bounds for p in polys))
        if n <= MAX_PIECES:
            break
        size *= 1.5
    seen = set()
    for p in polys:
        x0, y0, x1, y1 = p.bounds
        for j in range(math.floor(y0 / size), math.ceil(y1 / size) + 1):
            for i in range(math.floor(x0 / size), math.ceil(x1 / size) + 1):
                if (i, j) not in seen:
                    seen.add((i, j))
                    yield i * size, j * size, np.random.default_rng((abs(i) * 2 + (i < 0), abs(j) * 2 + (j < 0))), size


def _concrete(polys) -> list:
    """Small stones (triangles) among dots."""
    out = []
    for x, y, rnd, size in _cells(polys, 3.2):
        r = rnd.random(12)
        if (int(round(x / size)) + int(round(y / size))) % 2 == 0:
            c = np.array([x + r[0] * size, y + r[1] * size])
            a = r[2] * 2 * math.pi + np.array([0.0, 2.0, 4.1, 0.0])
            out.append(c + (0.45 + 0.35 * r[3]) * np.column_stack([np.cos(a), np.sin(a)]))
        for k in (4, 7, 10):
            q = np.array([x + r[k] * size, y + r[k + 1] * size])
            out.append(np.array([q, q + (0.12, 0.0)]))
    return _clip(polys, out)


def _brick(polys) -> list:
    """Pairs of 45 degree lines."""
    first = _diagonals(polys, 3.0)
    shift = np.array([0.8, 0.0])  # the second line of each pair, cut from the polygons moved the other way
    moved = [shapely.affinity.translate(p, -shift[0], 0.0) for p in polys]
    return first + [s + shift for s in _diagonals(moved, 3.0)]


def strips(polys) -> list:
    """The polygons taken apart into the walls they are made of: (polygon, origin, unit vector along, unit vector
    across, length, thickness) each, the longest side first. A plain rectangle is one strip."""
    out = []
    for whole in polys:
        todo, n = [whole], 0
        while todo and n < 300:
            p = shapely.geometry.polygon.orient(todo.pop(), 1.0)
            n += 1
            best = None
            for ring in (p.exterior, *p.interiors):
                c = np.asarray(ring.coords)
                d = np.diff(c, axis=0)
                ln = np.hypot(d[:, 0], d[:, 1])
                i = int(np.argmax(ln))
                if best is None or ln[i] > best[2]:
                    best = (c[i], d[i] / ln[i], float(ln[i]))
            o, u, L = best
            v = np.array([-u[1], u[0]])  # the inside is on the left
            mid, far = o + u * L / 2, float(np.hypot(p.bounds[2] - p.bounds[0], p.bounds[3] - p.bounds[1])) + 1.0
            hit = [g for g in shapely.get_parts(LineString([mid + v * 1e-4, mid + v * far]).intersection(p))
                   if g.geom_type == "LineString"]
            W = min((np.hypot(*(np.asarray(g.coords)[-1] - mid)) for g in hit
                     if np.hypot(*(np.asarray(g.coords)[0] - mid)) < 0.01), default=0.0)
            if W < 1e-3:
                continue
            band = Polygon([o, o + u * L, o + u * L + v * (W + 1e-4), o + v * (W + 1e-4)])
            out += [(q, o, u, v, L, W) for q in valid([p.intersection(band)])]
            todo += [q for q in valid([p.difference(band.buffer(1e-3, join_style="mitre"))]) if q.area > 0.05]
    return out


def _timber(polys) -> list:
    """The grain: wavy lines along."""
    out = []
    for p, o, u, v, L, W in strips(polys):
        step = max(0.9, W * L / (MAX_PIECES * 2))
        s = np.linspace(-1.0, L + 1.0, max(8, min(400, int(L / 1.5))))
        strokes = []
        for i, w in enumerate(np.arange(step / 2, W, step)):
            wave = 0.28 * np.sin(s / 4.5 + 0.9 * math.sin(i * 1.7)) + 0.12 * np.sin(s / 1.9 + i)
            strokes.append(o + np.outer(s, u) + np.outer(w + wave, v))
        out += _clip([p], strokes)
    return out


def _earth(polys) -> list:
    """Groups of three short strokes, lying one way and the other in turn."""
    out = []
    for x, y, _rnd, size in _cells(polys, 4.0):
        odd = (int(round(x / size)) + int(round(y / size))) % 2
        u = np.array([1.0, 1.0 if odd else -1.0]) * 0.36 * size
        n = np.array([-u[1], u[0]]) * 0.42
        c = np.array([x, y]) + size / 2
        out += [np.array([c + n * k - u, c + n * k + u]) for k in (-1, 0, 1)]
    return _clip(polys, out)


def _insulation(polys) -> list:
    """One row of loops filling the thickness of each piece, along it."""
    out = []
    for p, o, u, v, L, W in strips(polys):
        if W < 0.2:
            continue
        rows = max(1, round(W / 12.0))  # a very thick cut: several rows
        h = W / rows
        half = min(max(h * 0.3, 0.6), 3.0)  # along, from one turn to the next
        n = max(2, int(L / half))
        turns = np.linspace(0.0, L, n + 1)
        t = np.linspace(0.0, math.pi, 9)
        for r in range(rows):
            s, w = [], []
            for i in range(n):
                s.append(turns[i] + (turns[i + 1] - turns[i]) * (t / math.pi + 0.22 * np.sin(2 * t)))
                w.append(h / 2 * (1 - 0.94 * np.cos(t)) if i % 2 == 0 else h / 2 * (1 + 0.94 * np.cos(t)))
            out += _clip([p], [o + np.outer(np.concatenate(s), u) + np.outer(r * h + np.concatenate(w), v)])
    return out


def lines(name: str, polys, spacing: float = 1.5) -> list:
    """The pattern's polylines inside shapely polygons (view mm); an unknown name gives the 45 degree lines."""
    polys = valid(polys)
    if not polys or name == "none":
        return []
    if isinstance(name, str) and name.startswith("pat:"):  # from a .pat file
        from .hatchrules import pattern_lines

        got = pattern_lines(name, polys)
        if got is not None:
            return got
    make = {"concrete": _concrete, "brick": _brick, "timber": _timber, "earth": _earth,
            "insulation": _insulation}.get(name)
    return _diagonals(polys, spacing) if make is None else make(polys)


def rect(x0, y0, x1, y1) -> Polygon:
    return Polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])
