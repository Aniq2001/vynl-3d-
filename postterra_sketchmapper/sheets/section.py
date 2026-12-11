"""Section cuts for drawing sheets: where a plane slices the meshes (no Qt).

The method (chain the cut segments into loops, then nest the loops so a loop inside an odd number of others is a
hole) follows SketchCraft's ``core/src/section.rs`` (MIT, see LICENSE-sketchcraft.txt). The code is our own, written
for triangle meshes with NumPy and shapely. A loop counts as inside another only when that one holds (almost) all of
it: loops that merely overlap, such as a buttress modelled as its own solid against a wall of the same model, are
both solid.

A region is per item (one building or model), so two buildings that touch stay two regions. A region that vanishes
when shrunk by ``THIN_HALF`` metres is a wall (drawn solid); anything thicker is mass (drawn hatched).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from shapely.geometry import Polygon

ON_PLANE = 1e-9  # m: a corner this close to the plane counts as on the positive side
KEY_ROUND = 1e-6  # m: corners closer than this are one point when chaining
THIN_HALF = 0.4  # m: a region that vanishes when shrunk by this is a wall
INSIDE_SHARE = 0.999  # a loop is inside another (a hole, when once inside) when that one holds this share of its area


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
    seg = seg[keep]
    if len(seg) == 0:
        return seg
    # identical segments (same rounded ends, either way round) are one: two faces can emit the same in-plane edge
    ends = np.round(seg / KEY_ROUND).astype(np.int64)
    a, b = ends[:, 0], ends[:, 1]
    swap = np.array([tuple(x) > tuple(y) for x, y in zip(a, b)])
    lo = np.where(swap[:, None], b, a)
    hi = np.where(swap[:, None], a, b)
    _, first = np.unique(np.hstack([lo, hi]), axis=0, return_index=True)
    return seg[np.sort(first)]


def _key(p):
    return tuple(np.round(np.asarray(p) / KEY_ROUND).astype(np.int64).tolist())


def chain_loops(segments):
    """Join segments end to end: (closed loops, open chains), each a list of (N, 3). Loops do not repeat the start.

    Where more than two segments meet, the walk keeps each key's place on its current path; coming back to a key
    cuts that sub-loop out as its own loop, so rings touching at a point stay separate rings whatever the order.
    """
    segs = np.asarray(segments, float).reshape(-1, 2, 3)
    n = len(segs)
    keys = [(_key(s[0]), _key(s[1])) for s in segs]
    adj: dict = {}
    for i, (ka, kb) in enumerate(keys):
        adj.setdefault(ka, []).append(i)
        adj.setdefault(kb, []).append(i)
    used = [False] * n
    seen = set()
    for i, (ka, kb) in enumerate(keys):  # a doubled segment (either way round) is one
        pair = (ka, kb) if ka <= kb else (kb, ka)
        if pair in seen:
            used[i] = True
        seen.add(pair)
    loops: list = []

    def extend(pts, pkeys):
        """Walk on from the last point of the path, cutting out every sub-loop that closes."""
        where = {k: i for i, k in enumerate(pkeys)}
        while True:
            k = pkeys[-1]
            nxt = next((j for j in adj.get(k, ()) if not used[j]), None)
            if nxt is None:
                return
            used[nxt] = True
            e = 1 if keys[nxt][0] == k else 0
            nk = keys[nxt][e]
            if nk == k:  # zero length after rounding
                continue
            if nk in where:
                at = where[nk]
                ring = pts[at:]
                if len(ring) >= 3:
                    loops.append(np.array(ring))
                for gone in pkeys[at + 1:]:
                    where.pop(gone, None)
                del pts[at + 1:], pkeys[at + 1:]
            else:
                where[nk] = len(pts)
                pts.append(segs[nxt][e])
                pkeys.append(nk)

    opens = []
    for s0 in range(n):
        if used[s0]:
            continue
        used[s0] = True
        if keys[s0][0] == keys[s0][1]:
            continue
        pts = [segs[s0][0], segs[s0][1]]
        pkeys = [keys[s0][0], keys[s0][1]]
        extend(pts, pkeys)
        pts.reverse()
        pkeys.reverse()
        extend(pts, pkeys)
        if len(pts) >= 2:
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
    # each loop's polygon; a part of a MultiPolygon from buffer(0) becomes its own shell and keeps its interiors
    shells, own = [], []
    for r in loops2d:
        p = _polygon(r)
        if p is None:
            continue
        for part in (p.geoms if p.geom_type == "MultiPolygon" else [p]):
            if part.geom_type == "Polygon" and not part.is_empty:
                shells.append(Polygon(part.exterior))
                own.append([list(h.coords) for h in part.interiors])
    m = len(shells)
    if m == 0:
        return []
    # a loop is inside another that is bigger and holds (almost) all of it; loops that only overlap (separate solids
    # of one model, e.g. a buttress against its wall) are each solid, never a hole in the other
    areas = [p.area for p in shells]
    probes = [p.representative_point() for p in shells]
    inside = [[i != j and areas[i] < areas[j] and shells[j].contains(probes[i])
               and shells[j].intersection(shells[i]).area >= INSIDE_SHARE * areas[i] for j in range(m)]
              for i in range(m)]
    depth = [sum(row) for row in inside]
    out = []
    for i in range(m):
        if depth[i] % 2:
            continue
        holes = own[i] + [list(shells[h].exterior.coords) for h in range(m)
                          if depth[h] % 2 == 1 and inside[h][i] and depth[h] == depth[i] + 1]
        poly = Polygon(shells[i].exterior.coords, holes)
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
