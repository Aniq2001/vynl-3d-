"""Section cuts for drawing sheets: where a plane slices the meshes (no Qt).

The method (chain the cut segments into loops, then nest the loops so a loop inside an odd number of others is a
hole) follows SketchCraft's ``core/src/section.rs`` (MIT, see LICENSE-sketchcraft.txt). The code is our own, written
for triangle meshes with NumPy and shapely. The nesting is done per *body*: the triangles of an item joined across
edges that exactly two of them share (corners welded at ``edges.WELD``). The separate solids of one model (a wall, a
buttress or pier against it or inside it, a cross wall, two boxes that touch) are separate bodies; each is filled on
its own and the item's bodies are then joined, so one solid is never a hole in another. Only a body that is closed
on its own (each of its edges used by exactly two of its triangles) is filled alone; the others (open surfaces, faces
stitched at edges three or more triangles share, doubled faces) are cut together with whatever they touch (share a
corner with), as one.

Every cut is taken ``NUDGE`` into the side the view removes, so a face lying in the stated plane (a window sill at
the plan's cut height) is under the cut, not in it. The open surfaces of every touching group whose cut does not
close there are cut again, all those groups together, ``NUDGE`` on the kept side of the stated plane (groups whose
cut closed are not), and a loop that closes there is filled too when the first cut runs along at least half of its
outline (a wall whose skin is open at its windows above the sill, as St Peter's annex walls are; not a slab or
counter whose top is at the cut height).

A region is per item (one building or model), so two buildings that touch stay two regions. After the join, the
parts of a filled shape that are thicker than twice ``THIN_HALF`` metres (what is left of it after shrinking by
``THIN_HALF`` and growing back) are mass (drawn hatched); the rest are walls (drawn solid), so a buttress or a pier
joined to a thin wall does not turn the whole wall into mass.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import shapely
from shapely.geometry import Polygon

from .edges import WELD

ON_PLANE = 1e-9  # m: a corner this close to the plane counts as on the positive side
KEY_ROUND = 1e-6  # m: corners closer than this are one point when chaining
THIN_HALF = 0.4  # m: a region that vanishes when shrunk by this is a wall
SLIVER = 1e-6  # m: a wall piece thinner than twice this, left between mass and the shape's edge, is float noise
NUDGE = 0.0005  # m: how far into the removed side a cut is taken (and, for open surfaces, a retry on the kept side)
ALONG = 0.1  # view mm: a retried loop's outline counts as followed by the first cut within this distance of it
ALONG_SHARE = 0.5  # the share of a retried loop's outline the first cut must follow for the loop to be filled


@dataclass
class Region:
    key: tuple
    polygon: Polygon  # view mm
    thin: bool


@dataclass
class Cut:
    lines: list = field(default_factory=list)  # (N, 2) view mm: every closed loop and open chain
    regions: list = field(default_factory=list)
    keys: list = field(default_factory=list)  # the key of the item each line belongs to


def _crossings(tris, origin, normal):
    """(segments (S, 2, 3), triangle index (S,)): where the plane cuts each triangle, doubles kept. A corner within
    ON_PLANE counts as on the positive side."""
    tris = np.asarray(tris, float).reshape(-1, 3, 3)
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    if len(tris) == 0:
        return np.zeros((0, 2, 3)), np.zeros(0, np.int64)
    d = (tris - np.asarray(origin, float)) @ n  # (T, 3)
    d = np.where(np.abs(d) < ON_PLANE, 0.0, d)
    neg = d < 0
    cross = neg.any(axis=1) & ~neg.all(axis=1)
    which = np.flatnonzero(cross)
    tris, d, neg = tris[cross], d[cross], neg[cross]
    if len(tris) == 0:
        return np.zeros((0, 2, 3)), np.zeros(0, np.int64)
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
    return seg[keep], which[keep]


def plane_segments(tris, origin, normal) -> np.ndarray:
    """(S, 2, 3): where the plane cuts each triangle. A corner within ON_PLANE counts as on the positive side."""
    seg, _which = _crossings(tris, origin, normal)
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


def _corners(T) -> np.ndarray:
    """(T, 3) an id per triangle corner; corners closer than WELD (as edges.py) share one."""
    q = np.round(T.reshape(-1, 3) / WELD)
    bad = ~np.isfinite(q).all(axis=1)
    if bad.any():  # a corner that is not a number joins nothing
        q[bad] = np.column_stack([np.full(bad.sum(), np.inf), np.arange(bad.sum()), np.zeros(bad.sum())])
    _, inv = np.unique(q, axis=0, return_inverse=True)
    return np.asarray(inv).reshape(-1, 3)


def _components(n, a, b) -> np.ndarray:
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    return connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)[1]


def _edge_keys(corners):
    """(key (E,), triangle (E,)): every triangle edge between two different corners, one int per corner pair."""
    e = np.sort(np.concatenate([corners[:, [0, 1]], corners[:, [1, 2]], corners[:, [2, 0]]]), axis=1).astype(np.int64)
    tri = np.tile(np.arange(len(corners)), 3)
    ok = e[:, 0] != e[:, 1]
    return e[ok, 0] * (int(corners.max()) + 1) + e[ok, 1], tri[ok]


def bodies(tris, corners=None, edges=None) -> np.ndarray:
    """(T,) the body of each triangle: triangles are one body when joined, through other triangles, across edges that
    exactly two triangles share. Solids that only touch (at a corner, or along an edge more than two triangles use)
    stay separate bodies."""
    T = np.asarray(tris, float).reshape(-1, 3, 3)
    if len(T) == 0:
        return np.zeros(0, np.int64)
    c = _corners(T) if corners is None else corners
    key, tri = _edge_keys(c) if edges is None else edges
    order = np.argsort(key, kind="stable")
    key, tri = key[order], tri[order]
    _, start, count = np.unique(key, return_index=True, return_counts=True)
    two = start[count == 2]
    return _components(len(c), tri[two], tri[two + 1]).astype(np.int64)


def _closed(body, key, tri) -> np.ndarray:
    """(B,) whether each body is closed on its own: every edge of it used by exactly two of its own triangles."""
    ok = np.ones(int(body.max()) + 1 if len(body) else 0, bool)
    if len(key) == 0:
        return ok
    b = body[tri]
    order = np.lexsort((key, b))
    b, k = b[order], key[order]
    start = np.flatnonzero(np.r_[True, (b[1:] != b[:-1]) | (k[1:] != k[:-1])])
    count = np.diff(np.r_[start, len(b)])
    ok[b[start[count != 2]]] = False
    return ok


def _touching(corners) -> np.ndarray:
    """(T,) a group per triangle: triangles that share a corner, directly or through others."""
    n = int(corners.max()) + 1
    lab = _components(n, np.concatenate([corners[:, 0], corners[:, 1]]), np.concatenate([corners[:, 1], corners[:, 2]]))
    return lab[corners[:, 0]].astype(np.int64)


def _filled(loops2d) -> list:
    """The polygons one body's loops fill (view mm): a loop inside an odd number of the others is a hole."""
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
    # a loop is inside another that is bigger and holds a point of it (its representative point); the loops of one
    # body do not cross, so the point decides. The pairs (inner, outer) come from an STRtree, not from m x m tests.
    areas = np.array([p.area for p in shells])
    probes = [p.representative_point() for p in shells]
    inner, outer = shapely.STRtree(shells).query(probes, predicate="within") if m > 1 else np.zeros((2, 0), np.int64)
    ok = (inner != outer) & (areas[inner] < areas[outer])
    inner, outer = inner[ok], outer[ok]
    depth = np.bincount(inner, minlength=m)
    holes_of = [[] for _ in range(m)]  # each loop's holes, in loop order
    for h, i in sorted(zip(inner.tolist(), outer.tolist())):
        if depth[h] % 2 == 1 and depth[h] == depth[i] + 1:
            holes_of[i].append(h)
    out = []
    for i in range(m):
        if depth[i] % 2:
            continue
        holes = own[i] + [list(shells[h].exterior.coords) for h in holes_of[i]]
        poly = Polygon(shells[i].exterior.coords, holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        out += [part for part in (poly.geoms if poly.geom_type == "MultiPolygon" else [poly])
                if not part.is_empty and part.area >= 1e-9]
    return out


def _thin(poly, k) -> bool:
    return poly.buffer(-THIN_HALF * k).is_empty


def _regions(key, loops2d, k) -> list:
    """The regions of one body's loops (view mm, k paper mm per metre), each classed whole."""
    return [Region(key, p, _thin(p, k)) for p in _filled(loops2d)]


def _classed(key, poly, k) -> list:
    """The regions of one filled shape: its parts thicker than 2 * THIN_HALF are mass, the rest walls."""
    core = poly.buffer(-THIN_HALF * k, join_style="mitre")
    if core.is_empty:
        return [Region(key, poly, True)]
    thick = core.buffer((THIN_HALF + SLIVER) * k, join_style="mitre").intersection(poly)
    rest = poly.difference(thick)
    out = [Region(key, g, False) for g in shapely.get_parts(thick) if g.geom_type == "Polygon" and g.area >= 1e-9]
    out += [Region(key, g, True) for g in shapely.get_parts(rest)
            if g.geom_type == "Polygon" and g.area >= 1e-9 and not g.buffer(-SLIVER * k).is_empty]
    return out


def _runs(idx, label):
    """idx split into runs of equal label (a stable sort: each run keeps idx's order)."""
    idx = idx[np.argsort(label[idx], kind="stable")]
    return np.split(idx, np.flatnonzero(np.diff(label[idx])) + 1)


def _retried(T, open_tri, first, retry, normal, proj) -> list:
    """The polygons the open surfaces T[open_tri] fill when cut through *retry*, all together: only loops whose
    outline the first cut's segments (*first*, (S, 2, 3)) follow for at least ALONG_SHARE of its length. A loop is
    measured against only the segments within ALONG of one of its edges (found with an STRtree): the others are too
    far to follow it, so the share is the same as against them all."""
    loops, _opens = chain_loops(plane_segments(T[open_tri], retry, normal))
    if not loops or len(first) == 0:
        return []
    lines = shapely.linestrings(np.asarray(proj.to_view(first.reshape(-1, 3)), float).reshape(-1, 2, 2))
    tree = shapely.STRtree(lines)
    keep = []
    for l in loops:
        v = np.asarray(proj.to_view(l), float)
        if len(v) < 3:
            continue
        ring = shapely.LinearRing(v)
        if ring.length <= 0:
            continue
        edges = shapely.linestrings(np.stack([v, np.roll(v, -1, axis=0)], axis=1))
        near = np.unique(tree.query(edges, predicate="dwithin", distance=ALONG)[1])
        if len(near) and ring.intersection(shapely.union_all(lines[near]).buffer(ALONG)).length >= \
                ALONG_SHARE * ring.length:
            keep.append(v)
    return _filled(keep)


def _item_regions(it, origin, normal, proj, retry=None) -> list:
    """An item's regions (the plane through *origin*): each closed body filled on its own, every other body cut as
    one with what it touches, then all joined and classed. The open bodies of every touching group whose cut does
    not close are cut again through *retry* (a parallel plane), all of those groups as one (see _retried)."""
    T = np.asarray(it.tris, float).reshape(-1, 3, 3)
    seg, tri = _crossings(T, origin, normal)  # in the item's order
    if len(seg) == 0:
        return []

    def fill(segs):
        loops, opens = chain_loops(segs)
        return _filled([np.asarray(proj.to_view(l), float) for l in loops]), bool(opens)

    corners = _corners(T)
    edges = _edge_keys(corners)
    body = bodies(T, corners, edges)
    closed = _closed(body, *edges)
    polys = []
    pooled = ~closed[body[tri]]
    alone = np.flatnonzero(~pooled)
    if len(alone):
        for part in _runs(alone, body[tri]):
            got, opens = fill(seg[part])
            if opens:  # closed, yet its cut is not (a degenerate face): cut with the others
                pooled[part] = True
            else:
                polys += got
    if pooled.any():
        group = _touching(corners)
        unclosed = np.zeros(int(group.max()) + 1, bool)  # per group: its own cut left an open chain
        for part in _runs(np.flatnonzero(pooled), group[tri]):
            got, opens = fill(seg[part])
            polys += got
            unclosed[group[tri[part[0]]]] = opens
        open_tri = ~closed[body]
        again = open_tri & unclosed[group]  # only the groups that did not close are cut again (all in one cut)
        if retry is not None and again.any():
            polys += _retried(T, again, seg[open_tri[tri]], retry, normal, proj)
    if len(polys) > 1:
        polys = [g for g in shapely.get_parts(shapely.union_all(polys))
                 if g.geom_type == "Polygon" and g.area >= 1e-9]
    return [r for p in polys for r in _classed(it.key, p, proj.k)]


def cut(items, origin, normal, proj) -> Cut:
    """Cut every item with the plane; lines are every loop and chain (view mm), regions are per item. The plane is
    taken NUDGE into the side the normal points away from (the removed side)."""
    res = Cut()
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    stated = np.asarray(origin, float)
    at, retry = stated - n * NUDGE, stated + n * NUDGE
    for it in items:
        segs = plane_segments(it.tris, at, n)
        if len(segs) == 0:
            continue
        loops, opens = chain_loops(segs)
        for l in loops:
            l2 = np.asarray(proj.to_view(l), float)
            res.lines.append(np.vstack([l2, l2[:1]]))
        for o in opens:
            res.lines.append(np.asarray(proj.to_view(o), float))
        res.keys += [it.key] * (len(res.lines) - len(res.keys))
        res.regions.extend(_item_regions(it, at, n, proj, retry))
    return res
