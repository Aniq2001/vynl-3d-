"""A building's walls, named by the way they face ("South wall", "North wall 2", "Courtyard"), and which wall a
sticker is on.

Edges of the outline that face the same compass direction one after another make one wall, so a round tower has
eight walls rather than one per edge. All the edges round the holes of a building make one "Courtyard" wall.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry.polygon import orient

ROOF = -1
DIRECTIONS = ("North", "North-east", "East", "South-east", "South", "South-west", "West", "North-west")


@dataclass
class Wall:
    index: int
    name: str
    direction: int  # 0..7 into DIRECTIONS; -1 for the courtyard
    length: float
    segments: list = field(repr=False)  # [(start xy, end xy)], in ring order with the solid on the left
    normal: np.ndarray = field(repr=False)  # XY unit vector away from the solid (zeros for a closed courtyard)
    courtyard: bool = False


def _edges(points):
    """Starts, ends, outward normals and lengths of a closed ring's edges (zero-length edges dropped)."""
    P = np.asarray(points, float)[:, :2]
    if len(P) > 1 and np.allclose(P[0], P[-1]):
        P = P[:-1]
    A, B = P, np.roll(P, -1, axis=0)
    d = B - A
    L = np.hypot(d[:, 0], d[:, 1])
    keep = L > 1e-9
    A, B, d, L = A[keep], B[keep], d[keep], L[keep]
    N = np.column_stack([d[:, 1], -d[:, 0]]) / L[:, None]  # right-hand normal: outward for CCW, into a CW hole
    return A, B, N, L


def _mean_normal(N, L):
    m = (N * L[:, None]).sum(axis=0)
    n = float(np.hypot(*m))
    return m / n if n > 1e-9 else np.zeros(2)


def _runs(D):
    """Index lists of the runs of equal directions round a ring; the run holding edge 0 comes first."""
    n = len(D)
    breaks = [i for i in range(n) if D[i] != D[i - 1]]
    if not breaks:
        return [list(range(n))]
    runs = []
    for k, b in enumerate(breaks):
        e = breaks[(k + 1) % len(breaks)]
        runs.append([(b + j) % n for j in range((e - b) % n or n)])
    return sorted(runs, key=lambda r: -1 if 0 in r else r[0])


def building_walls(polygon) -> list[Wall]:
    poly = orient(polygon, 1.0)  # exterior counter-clockwise, holes clockwise
    P = np.asarray(poly.exterior.coords, float)[:-1, :2]
    if len(P) < 3:
        return []
    P = np.roll(P, -int(np.lexsort((P[:, 0], P[:, 1]))[0]), axis=0)  # start at the lowest, then leftmost, corner
    A, B, N, L = _edges(P)
    if len(A) == 0:
        return []
    bearing = np.degrees(np.arctan2(N[:, 0], N[:, 1])) % 360
    D = ((bearing + 22.5) // 45).astype(int) % 8

    parts = []  # (direction, ring order, segment indices)
    for order, run in enumerate(_runs(D)):
        parts.append((int(D[run[0]]), order, run))
    per_dir = {}
    for d, _o, _r in parts:
        per_dir[d] = per_dir.get(d, 0) + 1
    seen = {}
    named = []
    for d, order, run in parts:  # number in ring order
        seen[d] = seen.get(d, 0) + 1
        name = f"{DIRECTIONS[d]} wall" + (f" {seen[d]}" if per_dir[d] > 1 else "")
        named.append((d, order, name, run))
    named.sort(key=lambda t: (t[0], t[1]))

    walls = [Wall(i, name, d, float(L[run].sum()), [(A[k].copy(), B[k].copy()) for k in run],
                  _mean_normal(N[run], L[run])) for i, (d, _o, name, run) in enumerate(named)]

    holes = [_edges(r.coords) for r in poly.interiors]
    holes = [h for h in holes if len(h[0])]
    if holes:
        HA, HB, HN, HL = (np.concatenate(x) for x in zip(*holes))
        walls.append(Wall(len(walls), "Courtyard", -1, float(HL.sum()),
                          [(a.copy(), b.copy()) for a, b in zip(HA, HB)], _mean_normal(HN, HL), courtyard=True))
    return walls


def sticker_wall(walls: list[Wall], center, normal, tol: float = 1.0) -> int | None:
    """The index of the wall a sticker is on, ``ROOF`` for one that faces up, or None when it is on no wall
    (too far from every wall that faces the same way as the sticker)."""
    n = np.asarray(normal, float)[:3]
    size = float(np.linalg.norm(n))
    if size < 1e-9:
        return None
    n = n / size
    if n[2] > 0.7:
        return ROOF
    h = n[:2]
    hs = float(np.hypot(*h))
    if hs < 1e-9:
        return None
    h = h / hs
    c = np.asarray(center, float)[:2]
    best, best_dist = None, float(tol)
    for w in walls:
        for a, b in w.segments:
            d = b - a
            l2 = float(d @ d)
            if l2 <= 0:
                continue
            if (d[1] * h[0] - d[0] * h[1]) / np.sqrt(l2) <= 0.7:  # the edge must face the way the sticker faces
                continue
            t = min(1.0, max(0.0, float((c - a) @ d) / l2))
            dist = float(np.hypot(*(c - (a + t * d))))
            if dist <= best_dist:
                best, best_dist = w.index, dist
    return best


def wall_counts(walls: list[Wall], stickers_on_building: list) -> dict[int, int]:
    """How many of the stickers are on each wall and on the roof (every wall and ``ROOF`` has a key)."""
    counts = {w.index: 0 for w in walls}
    counts[ROOF] = 0
    for st in stickers_on_building:
        k = sticker_wall(walls, st.center, st.normal)
        if k is not None:
            counts[k] += 1
    return counts


def nearest_wall(buildings, xy, max_dist: float, skip=()) -> tuple[int, int] | None:
    """(building id, wall index) of the wall edge nearest to the ground point *xy*, if it is within *max_dist*.
    Only buildings whose bounds come that near are looked at, so a click stays quick in a big scene. Buildings
    whose id is in *skip* (hidden ones) are left out."""
    p = np.asarray(xy, float)[:2]
    x, y = float(p[0]), float(p[1])
    best = None
    for b in buildings:
        if b.id in skip:
            continue
        x0, y0, x1, y1 = b.polygon.bounds
        if x < x0 - max_dist or x > x1 + max_dist or y < y0 - max_dist or y > y1 + max_dist:
            continue
        for w in building_walls(b.polygon):
            for a, c in w.segments:
                d = c - a
                t = min(1.0, max(0.0, float((p - a) @ d) / max(float(d @ d), 1e-12)))
                dist = float(np.hypot(*(p - (a + t * d))))
                if dist <= max_dist and (best is None or dist < best[0]):
                    best = (dist, b.id, w.index)
    return None if best is None else (best[1], best[2])
