"""Section cuts for drawing sheets: where a plane slices the meshes (no Qt).

The method (chain the cut segments into loops, then nest the loops so a loop inside an odd number of others is a
hole) follows SketchCraft's ``core/src/section.rs`` (MIT, see LICENSE-sketchcraft.txt). The code is our own, written
for triangle meshes with NumPy and shapely.

A region is per item (one building or model), so two buildings that touch stay two regions. A region that vanishes
when shrunk by ``THIN_HALF`` metres is a wall (drawn solid); anything thicker is mass (drawn hatched).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Point, Polygon

ON_PLANE = 1e-9  # m: a corner this close to the plane counts as on the positive side
KEY_ROUND = 1e-6  # m: corners closer than this are one point when chaining
THIN_HALF = 0.4  # m: a region that vanishes when shrunk by this is a wall


@dataclass
class Region:
    key: tuple
    polygon: Polygon  # view mm
    thin: bool


@dataclass
class Cut:
    lines: list = field(default_factory=list)  # (N, 2) view mm: every closed loop and open chain
    regions: list = field(default_factory=list)


def plane_segments(tris, origin, normal) -> np.ndarray:
    """(S, 2, 3): where the plane cuts each triangle. A corner within ON_PLANE counts as on the positive side."""
    tris = np.asarray(tris, float).reshape(-1, 3, 3)
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    if len(tris) == 0:
        return np.zeros((0, 2, 3))
    d = (tris - np.asarray(origin, float)) @ n  # (T, 3)
    d = np.where(np.abs(d) < ON_PLANE, 0.0, d)
    neg = d < 0
    cross = neg.any(axis=1) & ~neg.all(axis=1)
    tris, d, neg = tris[cross], d[cross], neg[cross]
    if len(tris) == 0:
        return np.zeros((0, 2, 3))
    # the lone corner (the one on its own side) and the two others; the crossings are on its two edges
    count = neg.sum(axis=1)
    lone_is_neg = count == 1
    lone = np.where(lone_is_neg, np.argmax(neg, axis=1), np.argmax(~neg, axis=1))
    r = np.arange(len(tris))
    a = tris[r, lone]
    da = d[r, lone]
    pts = []
    for off in (1, 2):
        j = (lone + off) % 3
        b = tris[r, j]
        db = d[r, j]
        t = (da / (da - db))[:, None]
        pts.append(a + (b - a) * t)
    seg = np.stack(pts, axis=1)
    keep = np.linalg.norm(seg[:, 0] - seg[:, 1], axis=1) > ON_PLANE
    return seg[keep]


def _key(p):
    return tuple(np.round(np.asarray(p) / KEY_ROUND).astype(np.int64).tolist())


def chain_loops(segments):
    """Join segments end to end: (closed loops, open chains), each a list of (N, 3). Loops do not repeat the start."""
    segs = np.asarray(segments, float).reshape(-1, 2, 3)
    n = len(segs)
    keys = [(_key(s[0]), _key(s[1])) for s in segs]
    adj: dict = {}
    for i, (ka, kb) in enumerate(keys):
        adj.setdefault(ka, []).append(i)
        adj.setdefault(kb, []).append(i)
    used = [False] * n

    def other(i, k):
        return 1 if keys[i][0] == k else 0

    def walk(i, end):
        """Follow from segment i's end `end` (0/1); returns (points after it, key reached, closed-on-key)."""
        pts = []
        k = keys[i][end]
        while True:
            nxt = next((j for j in adj.get(k, ()) if not used[j]), None)
            if nxt is None:
                return pts, k
            used[nxt] = True
            e = other(nxt, k)
            if keys[nxt][e] == k:  # zero-length after rounding
                continue
            pts.append(segs[nxt][e])
            k = keys[nxt][e]
            if k == start_key:
                return pts, k

    loops, opens = [], []
    for s0 in range(n):
        if used[s0]:
            continue
        used[s0] = True
        if keys[s0][0] == keys[s0][1]:
            continue
        start_key = keys[s0][0]
        fwd, kend = walk(s0, 1)
        pts = [segs[s0][0], segs[s0][1]] + fwd
        if kend == start_key and len(pts) >= 4:
            loops.append(np.array(pts[:-1]))  # last point repeats the first
            continue
        if kend == start_key:  # went back and forth: not a loop
            opens.append(np.array(pts[:-1]))
            continue
        # open: continue backwards from the start
        start_key = None
        back, _ = walk(s0, 0)
        pts = back[::-1] + pts
        opens.append(np.array(pts))
    return loops, opens


def _polygon(ring) -> Polygon | None:
    if len(ring) < 3:
        return None
    p = Polygon(ring)
    if not p.is_valid:
        p = p.buffer(0)
    if p.is_empty or p.area < 1e-9:
        return None
    return p


def _regions(key, loops2d, k) -> list:
    polys = [_polygon(r) for r in loops2d]
    polys = [p for p in polys if p is not None]
    # a part of a MultiPolygon from buffer(0) is kept as its own loop
    flat = []
    for p in polys:
        flat.extend(p.geoms if p.geom_type == "MultiPolygon" else [p])
    polys = [Polygon(p.exterior) for p in flat if p.geom_type == "Polygon" and not p.is_empty]
    m = len(polys)
    if m == 0:
        return []
    # a loop is inside another when its first corner or the middle of its first edge is (as SketchCraft does)
    probes = []
    for p in polys:
        c = p.exterior.coords
        probes.append((Point(c[0]), Point((c[0][0] + c[1][0]) / 2, (c[0][1] + c[1][1]) / 2)))
    inside = [[i != j and any(polys[j].contains(q) for q in probes[i]) for j in range(m)] for i in range(m)]
    depth = [sum(row) for row in inside]
    out = []
    for i in range(m):
        if depth[i] % 2:
            continue
        holes = [polys[h].exterior.coords[:] for h in range(m)
                 if depth[h] % 2 == 1 and inside[h][i] and depth[h] == depth[i] + 1]
        poly = Polygon(polys[i].exterior.coords[:], holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        for part in (poly.geoms if poly.geom_type == "MultiPolygon" else [poly]):
            if part.is_empty or part.area < 1e-9:
                continue
            out.append(Region(key, part, part.buffer(-THIN_HALF * k).is_empty))
    return out


def cut(items, origin, normal, proj) -> Cut:
    """Cut every item with the plane; lines are every loop and chain (view mm), regions are per item."""
    res = Cut()
    for it in items:
        segs = plane_segments(it.tris, origin, normal)
        if len(segs) == 0:
            continue
        loops, opens = chain_loops(segs)
        loops2d = [np.asarray(proj.to_view(l), float) for l in loops]
        for l in loops2d:
            res.lines.append(np.vstack([l, l[:1]]))
        for o in opens:
            res.lines.append(np.asarray(proj.to_view(o), float))
        res.regions.extend(_regions(it.key, loops2d, proj.k))
    return res
