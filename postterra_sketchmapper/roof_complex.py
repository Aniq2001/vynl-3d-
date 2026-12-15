"""Complex real-life roof geometry engine: true 2D straight-skeleton hip roofs for arbitrary
multi-wing footprints (L/T/U/H/cross/octagon/courtyard), Dutch gables, multi-tier Sarawak/civic
roofs, architectural add-ons (gable dormers, hip dormers, cupolas), and SketchUp-style Autofold
vertex/ridge sculpting.

Pure Python / NumPy / Shapely / SciPy — ZERO Qt, ZERO AI."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import LineString, MultiPolygon, Point, Polygon
from shapely.geometry.polygon import orient

from .solid import FaceError, Solid, _polygons

ADDON_KINDS = ("gable_dormer", "hip_dormer", "cupola")
ADDON_LABELS = {
    "gable_dormer": "Gable Dormer",
    "hip_dormer": "Hip Dormer",
    "cupola": "Cupola",
}


# =========================================================================== footprint helpers
def is_complex_footprint(F: Polygon) -> bool:
    """True when *F* is non-rectangular (L/T/U/H/cross/octagon/courtyard/irregular)."""
    if F is None or F.is_empty:
        return False
    if F.interiors:
        return True
    mrr = F.minimum_rotated_rectangle
    if mrr.area <= 1e-9:
        return False
    if F.area < 0.96 * mrr.area:
        return True
    simp = F.simplify(1e-3, preserve_topology=True)
    if isinstance(simp, Polygon) and len(simp.exterior.coords) - 1 > 4:
        return True
    return False


def _clean_ring(coords: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Drop consecutive duplicates and collinear redundant vertices from a closed ring."""
    pts = [np.asarray(p, float)[:2] for p in coords[:-1]]
    dedup = []
    for p in pts:
        if not dedup or np.hypot(*(p - dedup[-1])) > tol:
            dedup.append(p)
    while len(dedup) > 1 and np.hypot(*(dedup[0] - dedup[-1])) <= tol:
        dedup.pop()
    if len(dedup) < 3:
        return np.zeros((0, 2), float)
    # Remove collinear consecutive vertices
    changed = True
    while changed and len(dedup) >= 3:
        changed = False
        n = len(dedup)
        for i in range(n):
            a = dedup[(i - 1) % n]
            b = dedup[i]
            c = dedup[(i + 1) % n]
            v1 = b - a
            v2 = c - b
            l1 = float(np.hypot(*v1))
            l2 = float(np.hypot(*v2))
            if l1 <= tol or l2 <= tol:
                del dedup[i]
                changed = True
                break
            v1 /= l1
            v2 /= l2
            if abs(v1[0] * v2[1] - v1[1] * v2[0]) < 1e-6 and float(v1 @ v2) > 0.0:
                del dedup[i]
                changed = True
                break
    return np.asarray(dedup, float) if len(dedup) >= 3 else np.zeros((0, 2), float)


def _signed_area(pts: np.ndarray) -> float:
    x, y = pts[:, 0], pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _plane_from_edge(p: np.ndarray, n: np.ndarray, slope: float, eave: float) -> tuple[float, float, float]:
    a = float(slope * n[0])
    b = float(slope * n[1])
    c = float(eave - (a * p[0] + b * p[1]))
    return (a, b, c)


def _halfplane_poly(a: float, b: float, c: float, cx: float, cy: float, big: float) -> Polygon:
    """Large polygon representing a*x + b*y + c >= 0."""
    norm = math.hypot(a, b)
    nx, ny = a / norm, b / norm  # points into >= 0 half-plane
    d = -(a * cx + b * cy + c) / norm
    px, py = cx + nx * d, cy + ny * d
    tx, ty = -ny, nx
    return Polygon([
        (px - tx * big, py - ty * big),
        (px + tx * big, py + ty * big),
        (px + tx * big + nx * big, py + ty * big + ny * big),
        (px - tx * big + nx * big, py - ty * big + ny * big),
    ])


# =========================================================================== 2D straight-skeleton wavefront solver
def _run_straight_skeleton(F: Polygon, stop_t: float | None = None):
    """Exact 2D wavefront straight-skeleton solver handling edge collapses, reflex splits,
    simultaneous symmetric events, and courtyard holes.

    Returns ``(edge_meta, facet_polys, remaining_cycles, max_t)`` where:
    - ``edge_meta``: list of ``(p0, p1, n_in, t_dir)`` for each original input edge ``eid``
    - ``facet_polys``: dict ``eid -> list[Polygon]`` of swept trapezoids/triangles up to ``stop_t``
    - ``remaining_cycles``: list of active wavefront rings (each a list of ``(xy, eid)``) at ``stop_t``
    - ``max_t``: maximum wavefront time reached
    """
    poly = orient(F, 1.0)
    rings_raw = [poly.exterior, *poly.interiors]

    edge_meta = []  # (p0, p1, n_in, t_dir)
    cycles = []     # list of [(xy, eid), ...]

    for ring in rings_raw:
        pts = _clean_ring(np.asarray(ring.coords, float))
        if len(pts) < 3:
            continue
        cyc = []
        n = len(pts)
        for i in range(n):
            p0 = pts[i]
            p1 = pts[(i + 1) % n]
            d = p1 - p0
            L = float(np.hypot(*d))
            if L < 1e-7:
                continue
            t_dir = d / L
            n_in = np.array([-t_dir[1], t_dir[0]], float)
            eid = len(edge_meta)
            edge_meta.append((p0.copy(), p1.copy(), n_in, t_dir))
            cyc.append((p0.copy(), eid))
        if len(cyc) >= 3:
            cycles.append(cyc)

    if not cycles:
        return edge_meta, {}, [], 0.0

    facet_polys: dict[int, list[Polygon]] = {i: [] for i in range(len(edge_meta))}
    t_curr = 0.0
    max_iters = max(250, 12 * len(edge_meta))
    eps_len = 1e-6
    eps_weld = 1e-5
    eps_split = 1e-5

    def vertex_velocity(eid_prev: int, eid_next: int) -> tuple[np.ndarray, bool]:
        n1 = edge_meta[eid_prev][2]
        n2 = edge_meta[eid_next][2]
        det = float(n1[0] * n2[1] - n1[1] * n2[0])
        if abs(det) < 1e-9:
            return n1.copy(), False
        ux = (n2[1] - n1[1]) / det
        uy = (n1[0] - n2[0]) / det
        return np.array([ux, uy], float), (det < -1e-7)

    def intersect_shifted(eid1: int, eid2: int, t_val: float, fallback: np.ndarray) -> np.ndarray:
        p1, _, n1, _ = edge_meta[eid1]
        p2, _, n2, _ = edge_meta[eid2]
        det = float(n1[0] * n2[1] - n1[1] * n2[0])
        if abs(det) < 1e-9:
            return fallback
        rhs1 = float(p1 @ n1) + t_val
        rhs2 = float(p2 @ n2) + t_val
        x = (rhs1 * n2[1] - rhs2 * n1[1]) / det
        y = (n1[0] * rhs2 - n2[0] * rhs1) / det
        pt = np.array([x, y], float)
        if np.hypot(*(pt - fallback)) > 0.05:
            return fallback
        return pt

    for _it in range(max_iters):
        if not cycles:
            break
        if stop_t is not None and t_curr >= stop_t - 1e-9:
            break

        # Compute velocities and reflex flags for every vertex in every active cycle
        cyc_vel = []
        cyc_ref = []
        all_edges = []   # (ci, idx, v0, v1, u0, u1, eid)
        all_reflex = []  # (ci, idx, v, u, eid_prev, eid_next)

        for ci, cyc in enumerate(cycles):
            m = len(cyc)
            vels = []
            refs = []
            for i in range(m):
                eid_prev = cyc[(i - 1) % m][1]
                eid_next = cyc[i][1]
                u, is_ref = vertex_velocity(eid_prev, eid_next)
                vels.append(u)
                refs.append(is_ref)
                if is_ref:
                    all_reflex.append((ci, i, cyc[i][0], u, eid_prev, eid_next))
            cyc_vel.append(vels)
            cyc_ref.append(refs)
            for i in range(m):
                j = (i + 1) % m
                all_edges.append((ci, i, cyc[i][0], cyc[j][0], vels[i], vels[j], cyc[i][1]))

        # Find earliest positive event time dt_min
        dt_min = float("inf")
        if stop_t is not None:
            dt_min = max(0.0, stop_t - t_curr)

        # 1. Edge collapse events
        for _ci, _i, v0, v1, u0, u1, eid in all_edges:
            t_dir = edge_meta[eid][3]
            L0 = float((v1 - v0) @ t_dir)
            dL = float((u1 - u0) @ t_dir)
            if dL < -1e-11:
                dt = max(0.0, -L0 / dL)
                if dt < dt_min:
                    dt_min = dt

        # 2. Reflex vertex vs non-adjacent edge split events
        for r_ci, r_i, vr, ur, _ep, _en in all_reflex:
            m_r = len(cycles[r_ci])
            prev_idx = (r_i - 1) % m_r
            for e_ci, e_i, v0, v1, u0, u1, eid in all_edges:
                if e_ci == r_ci and (e_i == r_i or e_i == prev_idx):
                    continue
                _, _, n_j, t_j = edge_meta[eid]
                D0 = float((vr - v0) @ n_j)
                dD = float(ur @ n_j) - 1.0
                if D0 >= -1e-5 and dD < -1e-11:
                    dt = max(0.0, -D0 / dD)
                    if dt <= dt_min + 1e-6:
                        P = vr + dt * ur
                        A = v0 + dt * u0
                        B = v1 + dt * u1
                        L_at = float((B - A) @ t_j)
                        if L_at >= -1e-4:
                            sA = float((P - A) @ t_j)
                            sB = float((B - P) @ t_j)
                            if sA >= -1e-4 and sB >= -1e-4:
                                if dt < dt_min:
                                    dt_min = dt

        # 3. Direct reflex-reflex vertex collisions
        n_ref = len(all_reflex)
        for a in range(n_ref):
            _, _, va, ua, _, _ = all_reflex[a]
            for b in range(a + 1, n_ref):
                _, _, vb, ub, _, _ = all_reflex[b]
                dv = vb - va
                du = ub - ua
                du2 = float(du @ du)
                if du2 > 1e-12:
                    dt = -float(dv @ du) / du2
                    if 0.0 <= dt <= dt_min + 1e-6:
                        if float(np.hypot(*(dv + dt * du))) < 1e-4:
                            if dt < dt_min:
                                dt_min = dt

        if not math.isfinite(dt_min):
            break

        t_next = t_curr + dt_min

        # Advance all vertices to t_next and record swept facet strips
        new_edges = []  # (A1, B1, eid)
        for ci, cyc in enumerate(cycles):
            m = len(cyc)
            vels = cyc_vel[ci]
            pts_next = []
            for i in range(m):
                p_est = cyc[i][0] + dt_min * vels[i]
                eid_prev = cyc[(i - 1) % m][1]
                eid_next = cyc[i][1]
                pts_next.append(intersect_shifted(eid_prev, eid_next, t_next, p_est))

            for i in range(m):
                j = (i + 1) % m
                A0, B0 = cyc[i][0], cyc[j][0]
                A1, B1 = pts_next[i], pts_next[j]
                eid = cyc[i][1]
                if dt_min > 1e-9:
                    ring_pts = [tuple(A0), tuple(B0)]
                    if np.hypot(*(B1 - B0)) > 1e-9:
                        ring_pts.append(tuple(B1))
                    if np.hypot(*(A1 - B1)) > 1e-9 and np.hypot(*(A1 - A0)) > 1e-9:
                        ring_pts.append(tuple(A1))
                    if len(ring_pts) >= 3:
                        p = Polygon(ring_pts)
                        if not p.is_valid:
                            p = p.buffer(0)
                        for part in _polygons(p, 1e-10):
                            facet_polys[eid].append(part)
                t_dir = edge_meta[eid][3]
                if float((B1 - A1) @ t_dir) > eps_len:
                    new_edges.append((A1, B1, eid))

        t_curr = t_next

        if stop_t is not None and t_curr >= stop_t - 1e-9:
            cycles = _rebuild_cycles(new_edges, edge_meta, eps_weld, eps_split)
            break

        if not new_edges:
            cycles = []
            break

        next_cycles = _rebuild_cycles(new_edges, edge_meta, eps_weld, eps_split)
        if dt_min <= 1e-9 and len(next_cycles) == len(cycles) and sum(len(c) for c in next_cycles) == sum(len(c) for c in cycles):
            # Degenerate zero-time event produced no topology change; step past safely
            break
        cycles = next_cycles

    return edge_meta, facet_polys, cycles, t_curr


def _rebuild_cycles(raw_edges: list, edge_meta: list, eps_weld: float, eps_split: float) -> list:
    """Weld coincident vertices, split edges at touching vertices, cancel opposite overlapping
    edges, and trace the remaining planar boundary into valid wavefront cycles."""
    if not raw_edges:
        return []

    # 1. Weld endpoints within eps_weld using union-find
    pts = []
    for A, B, _eid in raw_edges:
        pts.append(A)
        pts.append(B)
    P = np.asarray(pts, float)
    n_pts = len(P)
    parent = list(range(n_pts))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n_pts):
        pi = P[i]
        for j in range(i + 1, n_pts):
            if abs(pi[0] - P[j, 0]) <= eps_weld and abs(pi[1] - P[j, 1]) <= eps_weld:
                if math.hypot(pi[0] - P[j, 0], pi[1] - P[j, 1]) <= eps_weld:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[max(ri, rj)] = min(ri, rj)

    clusters: dict[int, list[int]] = {}
    for i in range(n_pts):
        clusters.setdefault(find(i), []).append(i)
    root_to_node = {r: k for k, r in enumerate(sorted(clusters))}
    node_xy = np.array([P[clusters[r]].mean(axis=0) for r in sorted(clusters)], float)
    n_nodes = len(node_xy)

    edges = []  # (u, v, eid)
    for k, (_A, _B, eid) in enumerate(raw_edges):
        u = root_to_node[find(2 * k)]
        v = root_to_node[find(2 * k + 1)]
        if u != v:
            edges.append((u, v, eid))

    if not edges:
        return []

    # 2. Split any edge (u -> v, eid) at any node w lying strictly on segment u -> v
    split_edges = []
    for u, v, eid in edges:
        pu, pv = node_xy[u], node_xy[v]
        d = pv - pu
        L = float(np.hypot(*d))
        if L <= eps_weld:
            continue
        t_dir = d / L
        n_dir = np.array([-t_dir[1], t_dir[0]], float)
        mids = []
        for w in range(n_nodes):
            if w == u or w == v:
                continue
            rel = node_xy[w] - pu
            proj = float(rel @ t_dir)
            if eps_split < proj < L - eps_split:
                perp = abs(float(rel @ n_dir))
                if perp < eps_split:
                    mids.append((proj, w))
        if not mids:
            split_edges.append((u, v, eid))
        else:
            mids.sort(key=lambda item: item[0])
            chain = [u] + [w for _, w in mids] + [v]
            for a, b in zip(chain[:-1], chain[1:]):
                if a != b:
                    split_edges.append((a, b, eid))

    # 3. Cancel opposite directed edges (u -> v) and (v -> u) 1-to-1
    buckets: dict[tuple[int, int], list[int]] = {}
    for u, v, eid in split_edges:
        buckets.setdefault((u, v), []).append(eid)

    surviving = []
    visited_pairs = set()
    for (u, v), eids_uv in list(buckets.items()):
        key = (min(u, v), max(u, v))
        if key in visited_pairs:
            continue
        visited_pairs.add(key)
        eids_vu = buckets.get((v, u), [])
        cancel = min(len(eids_uv), len(eids_vu))
        for eid in eids_uv[cancel:]:
            surviving.append((u, v, eid))
        for eid in eids_vu[cancel:]:
            surviving.append((v, u, eid))

    if not surviving:
        return []

    # 4. Pair incoming and outgoing edges at every node by clockwise sweep from back-ray
    inc: dict[int, list[int]] = {}
    out: dict[int, list[int]] = {}
    for idx, (u, v, _eid) in enumerate(surviving):
        out.setdefault(u, []).append(idx)
        inc.setdefault(v, []).append(idx)

    next_edge: dict[int, int] = {}
    for v, in_list in inc.items():
        out_list = out.get(v, [])
        if not out_list:
            continue
        pv = node_xy[v]
        if len(in_list) == 1 and len(out_list) == 1:
            next_edge[in_list[0]] = out_list[0]
            continue
        used_out = set()
        # Sort incoming edges deterministically
        for ei in in_list:
            u = surviving[ei][0]
            back_ang = math.atan2(node_xy[u, 1] - pv[1], node_xy[u, 0] - pv[0])
            best_eo = None
            best_cw = float("inf")
            for eo in out_list:
                if eo in used_out:
                    continue
                w = surviving[eo][1]
                out_ang = math.atan2(node_xy[w, 1] - pv[1], node_xy[w, 0] - pv[0])
                cw = (back_ang - out_ang) % (2.0 * math.pi)
                if cw < 1e-9:
                    cw = 2.0 * math.pi
                if cw < best_cw:
                    best_cw = cw
                    best_eo = eo
            if best_eo is not None:
                next_edge[ei] = best_eo
                used_out.add(best_eo)

    # 5. Extract closed cycles, merge consecutive same-eid edges, filter degenerate cycles
    visited = set()
    cycles = []
    for start in range(len(surviving)):
        if start in visited or start not in next_edge:
            continue
        chain = []
        curr = start
        while curr not in visited and curr in next_edge:
            visited.add(curr)
            chain.append(curr)
            curr = next_edge[curr]
        if curr != start or len(chain) < 3:
            continue
        # Merge consecutive edges with identical eid
        merged = []
        for idx in chain:
            u, _v, eid = surviving[idx]
            if merged and merged[-1][1] == eid:
                continue
            merged.append((node_xy[u].copy(), eid))
        if len(merged) >= 2 and merged[0][1] == merged[-1][1]:
            merged.pop(0)
        if len(merged) < 3:
            continue
        pts_c = np.array([p for p, _ in merged], float)
        if abs(_signed_area(pts_c)) > 1e-7:
            cycles.append(merged)

    # If only holes (negative area) remain with no exterior (positive area), stop
    if cycles and not any(_signed_area(np.array([p for p, _ in c], float)) > 0 for c in cycles):
        return []
    return cycles


def _extend_facets_outward(F: Polygon, facets: list[tuple[Polygon, tuple[float, float, float]]],
                           edge_meta: list, grow: float) -> list[tuple[Polygon, tuple[float, float, float]]]:
    """Extend straight-skeleton facets outward past *F* by *grow*, resolving concave/U-notch
    overlaps cleanly by keeping the higher plane (closer eave wall) in every overlap zone."""
    if grow <= 0.0 or not facets:
        return facets

    F = orient(F, 1.0)
    x0, y0, x1, y1 = F.bounds
    cx, cy = (x0 + x1) * 0.5, (y0 + y1) * 0.5
    big = max(x1 - x0, y1 - y0, grow) * 6.0 + 20.0
    reach = float(grow) * 1.5

    # Map each edge of F's rings to its corresponding facet index
    strips: list[list[Polygon]] = [[] for _ in facets]
    for ring in [F.exterior, *F.interiors]:
        pts = _clean_ring(np.asarray(ring.coords, float))
        n = len(pts)
        if n < 3:
            continue
        e = np.roll(pts, -1, axis=0) - pts
        lens = np.hypot(e[:, 0], e[:, 1])
        out_n = np.column_stack([e[:, 1], -e[:, 0]]) / np.maximum(lens[:, None], 1e-12)
        miter = []
        for k in range(n):
            a, b = out_n[k - 1], out_n[k]
            m = (a + b) / max(1e-9, 1.0 + float(a @ b))
            ln = float(np.hypot(*m))
            miter.append(m * min(1.0, 3.0 / ln) if ln > 0 else b)
        for k in range(n):
            p, q = pts[k], pts[(k + 1) % n]
            pe, qe = p + miter[k] * reach, q + miter[(k + 1) % n] * reach
            cross = LineString([p, pe]).intersection(LineString([q, qe]))
            if not cross.is_empty and cross.geom_type == "Point":
                quad = Polygon([p, q, (cross.x, cross.y)])
            else:
                quad = Polygon([p, q, qe, pe])
            if not quad.is_valid:
                quad = quad.buffer(0)
            quad = quad.difference(F)
            if quad.is_empty or quad.area < 1e-10:
                continue
            mid = Point(*((p + q) * 0.5))
            seg = LineString([p, q])
            shared = [f.boundary.intersection(seg).length if f.distance(mid) < 1e-5 else 0.0 for f, _ in facets]
            idx = int(np.argmax(shared)) if max(shared) > 0 else int(np.argmin([f.distance(mid) for f, _ in facets]))
            strips[idx].extend(_polygons(quad, 1e-10))

    # Merge each facet's own outward strips
    ext_geom = [shapely.unary_union(s) if s else Polygon() for s in strips]

    # Resolve any overlap between two exterior strips: closer wall has HIGHER plane z outside F
    m = len(facets)
    for i in range(m):
        if ext_geom[i].is_empty:
            continue
        ai, bi, ci = facets[i][1]
        for j in range(i + 1, m):
            if ext_geom[j].is_empty or not ext_geom[i].intersects(ext_geom[j]):
                continue
            ov = ext_geom[i].intersection(ext_geom[j])
            if ov.is_empty or ov.area < 1e-9:
                continue
            aj, bj, cj = facets[j][1]
            da, db, dc = ai - aj, bi - bj, ci - cj
            if math.hypot(da, db) < 1e-12:
                if dc >= 0:
                    ext_geom[j] = ext_geom[j].difference(ov)
                else:
                    ext_geom[i] = ext_geom[i].difference(ov)
                continue
            hp_i = _halfplane_poly(da, db, dc, cx, cy, big)
            win_i = ov.intersection(hp_i)
            win_j = ov.difference(hp_i)
            ext_geom[i] = ext_geom[i].difference(win_j)
            ext_geom[j] = ext_geom[j].difference(win_i)

    out = []
    for (poly, abc), ext in zip(facets, ext_geom):
        combined = shapely.unary_union([poly, ext]) if not ext.is_empty else poly
        for part in _polygons(combined, 1e-8):
            out.append((orient(part, 1.0), abc))
    return out


def straight_skeleton_facets(F: Polygon, eave: float, pitch_deg: float,
                             grow: float = 0.0) -> list[tuple[Polygon, tuple[float, float, float]]]:
    """True 2D straight-skeleton uniform-pitch hip roof facets over simple polygon *F* (with optional
    courtyard holes), rising from *eave* at *pitch_deg* degrees, extended outward by *grow*."""
    F = orient(F, 1.0)
    if F.is_empty or F.area < 1e-6:
        raise FaceError("The walls have no top to put a roof on.")
    pitch = float(pitch_deg)
    if not 0.0 < pitch < 89.0:
        raise FaceError("The pitch has to be between 0° and 89°.")
    slope = math.tan(math.radians(pitch))
    eave = float(eave)

    edge_meta, facet_polys, _rem, _max_t = _run_straight_skeleton(F)
    inside_facets = []
    for eid, polys in facet_polys.items():
        if not polys:
            continue
        merged = shapely.unary_union(polys)
        p0, _p1, n_in, _t_dir = edge_meta[eid]
        abc = _plane_from_edge(p0, n_in, slope, eave)
        for part in _polygons(merged, 1e-8):
            clipped = part.intersection(F)
            for cpart in _polygons(clipped, 1e-8):
                inside_facets.append((orient(cpart, 1.0), abc))

    total_area = sum(p.area for p, _ in inside_facets)
    if not inside_facets or abs(total_area - F.area) > 0.03 * max(1.0, F.area):
        raise FaceError("Could not build a straight-skeleton roof on that footprint.")

    if grow > 0.0:
        return _extend_facets_outward(F, inside_facets, edge_meta, grow)
    return inside_facets


def _cycles_to_polygons(cycles: list) -> list[Polygon]:
    """Convert wavefront cycles (exterior CCW + optional hole CW) into valid Shapely Polygons."""
    outers = []
    holes = []
    for cyc in cycles:
        pts = np.array([p for p, _ in cyc], float)
        if len(pts) < 3:
            continue
        sa = _signed_area(pts)
        if sa > 1e-7:
            outers.append(pts)
        elif sa < -1e-7:
            holes.append(pts)
    result = []
    for o in outers:
        op = Polygon(o)
        if not op.is_valid:
            op = op.buffer(0)
        my_holes = []
        for h in holes:
            hp = Polygon(h)
            if not hp.is_empty and op.buffer(1e-6).contains(hp.representative_point()):
                my_holes.append(h)
        poly = Polygon(o, my_holes)
        if not poly.is_valid:
            poly = poly.buffer(0)
        result.extend(orient(p, 1.0) for p in _polygons(poly, 1e-6))
    return result


# =========================================================================== Dutch Gable & Multi-Tier
def dutch_gable_facets(spec, F: Polygon, eave: float, grow: float) -> list[tuple[Polygon, tuple[float, float, float]]]:
    """Dutch Gable roof facets: hipped lower skirt (straight-skeleton on complex footprints,
    standard hip on rectangles) transitioning at ~65% rise to a recessed gablet + upper gable roof."""
    from .designs import _plane_through
    from .roofs import _axes, _ext, _poly

    F = orient(F, 1.0)
    c, a, b, L, Wd = _axes(F, spec.turn, spec.flip)
    rise = float(spec.rise)
    s = float(spec.shift)
    frac = float(np.clip(spec.extra.get("break", 0.65), 0.25, 0.85))
    pitch_deg = math.degrees(math.atan(rise / max(Wd, 1e-6)))

    # Complex footprint path: straight-skeleton lower skirt + recessed wing-end gablets / upper gable
    if is_complex_footprint(F) and abs(s) < 1e-6:
        try:
            edge_meta_f, fp_full, _rem_full, t_max = _run_straight_skeleton(F)
            if t_max > 0.35:
                t_break = frac * t_max
                edge_meta_b, fp_skirt, rem_cycles, _ = _run_straight_skeleton(F, stop_t=t_break)
                inners = _cycles_to_polygons(rem_cycles)
                if inners and sum(p.area for p in inners) > 0.08 * F.area:
                    slope = math.tan(math.radians(pitch_deg))
                    z_break = eave + slope * t_break
                    skirt_inside = []
                    for eid, polys in fp_skirt.items():
                        if not polys:
                            continue
                        p0, _p1, n_in, _t_dir = edge_meta_b[eid]
                        abc = _plane_from_edge(p0, n_in, slope, eave)
                        merged = shapely.unary_union(polys)
                        for part in _polygons(merged.intersection(F), 1e-8):
                            skirt_inside.append((orient(part, 1.0), abc))
                    inner_union = shapely.unary_union(inners)
                    if skirt_inside and abs(sum(p.area for p, _ in skirt_inside) + inner_union.area - F.area) < 0.04 * F.area:
                        skirt_ext = _extend_facets_outward(F, skirt_inside, edge_meta_b, grow) if grow > 0 else skirt_inside
                        facets = []
                        for sp, abc in skirt_ext:
                            diff = sp.difference(inner_union)
                            for part in _polygons(diff, 1e-8):
                                facets.append((orient(part, 1.0), abc))

                        # Build full-skeleton upper pieces clipped to inner_union and convert wing-end hip
                        # triangles into recessed Dutch gablets by extending their two opposing wing slopes!
                        full_planes = {
                            eid: _plane_from_edge(edge_meta_f[eid][0], edge_meta_f[eid][2], slope, eave)
                            for eid in range(len(edge_meta_f))
                        }
                        upper_pieces: dict[int, Polygon] = {}
                        for eid, polys in fp_full.items():
                            if not polys:
                                continue
                            u_geom = shapely.unary_union(polys).intersection(inner_union)
                            parts = _polygons(u_geom, 1e-7)
                            if parts:
                                upper_pieces[eid] = shapely.unary_union(parts)

                        # Detect wing-end hip triangles inside inner_union:
                        # an end-hip touches exactly 2 opposing side-slope facets (n1 @ n2 < -0.5),
                        # and extending those 2 slopes over the end-hip stays cleanly in [z_break, z_max].
                        z_max = eave + slope * t_max
                        x0, y0, x1, y1 = F.bounds
                        cx_f, cy_f = (x0 + x1) * 0.5, (y0 + y1) * 0.5
                        big_f = max(x1 - x0, y1 - y0) * 6.0 + 20.0
                        replaced = set()
                        gablet_facets = []
                        eids_up = list(upper_pieces.keys())
                        up_buf = {eid: upper_pieces[eid].buffer(1e-3) for eid in eids_up}

                        def _plane_in_range(parts, abc) -> bool:
                            pa, pb, pc = abc
                            for poly in parts:
                                for x, y in np.asarray(poly.exterior.coords, float):
                                    zv = pa * x + pb * y + pc
                                    if zv < z_break - 2e-3 or zv > z_max + 2e-3:
                                        return False
                            return True

                        for eid in eids_up:
                            g = upper_pieces[eid]
                            gb = up_buf[eid]
                            nbrs = [
                                other for other in eids_up
                                if other != eid and gb.intersects(up_buf[other])
                                and gb.intersection(up_buf[other]).area > 2e-5
                            ]
                            if len(nbrs) == 2:
                                n1 = edge_meta_f[nbrs[0]][2]
                                n2 = edge_meta_f[nbrs[1]][2]
                                ne = edge_meta_f[eid][2]
                                if float(n1 @ n2) < -0.5 and abs(float(ne @ n1)) < 0.5 and abs(float(ne @ n2)) < 0.5:
                                    # Split end-hip triangle along ridge where plane(nbr0) == plane(nbr1)
                                    # Lower plane wins on its own side of the ridge: p1 <= p2 <=> (p2 - p1) >= 0
                                    p1, p2 = full_planes[nbrs[0]], full_planes[nbrs[1]]
                                    da, db, dc = p2[0] - p1[0], p2[1] - p1[1], p2[2] - p1[2]
                                    if math.hypot(da, db) > 1e-12:
                                        hp1 = _halfplane_poly(da, db, dc, cx_f, cy_f, big_f)
                                        parts1 = [orient(part, 1.0) for part in _polygons(g.intersection(hp1), 1e-8)]
                                        parts2 = [orient(part, 1.0) for part in _polygons(g.difference(hp1), 1e-8)]
                                        if parts1 and parts2 and _plane_in_range(parts1, p1) and _plane_in_range(parts2, p2):
                                            gablet_facets.extend((part, p1) for part in parts1)
                                            gablet_facets.extend((part, p2) for part in parts2)
                                            replaced.add(eid)

                        if replaced:
                            for eid, g in upper_pieces.items():
                                if eid in replaced:
                                    continue
                                abc = full_planes[eid]
                                for part in _polygons(g, 1e-8):
                                    facets.append((orient(part, 1.0), abc))
                            facets.extend(gablet_facets)
                            return facets

                        # Fallback for round/octagon/star shapes with no wing ends: 2-slope gablet cap
                        up_rise = slope * max(0.1, t_max - t_break)
                        for pin in inners:
                            ci, ai, bi, Li, Wi = _axes(pin, spec.turn, spec.flip)
                            if Wi < 0.05 or Li < 0.05:
                                continue
                            pad = max(Li, Wi) + 2.0
                            north_box = Polygon([tuple(ci + x * ai + y * bi)
                                                 for x, y in ((-pad, 0.0), (pad, 0.0), (pad, pad), (-pad, pad))])
                            south_box = Polygon([tuple(ci + x * ai + y * bi)
                                                 for x, y in ((-pad, -pad), (pad, -pad), (pad, 0.0), (-pad, 0.0))])
                            sl_cap = up_rise / max(Wi, 1e-6)
                            pl_n = _plane_through(ci + Wi * bi, -bi, sl_cap, z_break)
                            pl_s = _plane_through(ci - Wi * bi, bi, sl_cap, z_break)
                            for part in _polygons(pin.intersection(north_box), 1e-8):
                                facets.append((orient(part, 1.0), pl_n))
                            for part in _polygons(pin.intersection(south_box), 1e-8):
                                facets.append((orient(part, 1.0), pl_s))
                        if facets:
                            return facets
        except (FaceError, ValueError):
            pass

    # Rectangular / fallback Dutch gable
    def P(*pts):
        return Polygon([tuple(c + x * a + y * b) for x, y in _poly(pts)])

    def pl(pt, inward, slope_v, z0):
        return _plane_through(c + pt[0] * a + pt[1] * b, inward[0] * a + inward[1] * b, slope_v, z0)

    d = min(frac * Wd, L - 0.15)
    if d <= 0.05 or Wd - d <= 0.05:
        raise FaceError("The building is too small for a Dutch gable roof.")
    frac_eff = d / Wd
    z_break = eave + frac_eff * rise
    Wi_n = s + (1.0 - frac_eff) * (Wd - s)
    Wi_s = s - (1.0 - frac_eff) * (Wd + s)
    Li = L - d
    if Wi_n - Wi_s < 0.1 or Li < 0.1:
        raise FaceError("The building is too small for a Dutch gable roof.")

    far = 4.0 * (grow + L + Wd)
    NE, NW, SE, SW = (L, Wd), (-L, Wd), (L, -Wd), (-L, -Wd)
    BNE, BNW, BSE, BSW = (Li, Wi_n), (-Li, Wi_n), (Li, Wi_s), (-Li, Wi_s)
    o = lambda B, C: _ext(B, C, far)  # noqa: E731

    sl_n = rise / (Wd - s)
    sl_s = rise / (Wd + s)
    sl_e = (z_break - eave) / d

    p_n = pl((0, Wd), (0, -1), sl_n, eave)
    p_s = pl((0, -Wd), (0, 1), sl_s, eave)
    p_e = pl((L, 0), (-1, 0), sl_e, eave)
    p_w = pl((-L, 0), (1, 0), sl_e, eave)

    north = P(o(BNW, NW), BNW, (-Li, s), (Li, s), BNE, o(BNE, NE))
    south = P(o(BSE, SE), BSE, (Li, s), (-Li, s), BSW, o(BSW, SW))
    east = P(o(BNE, NE), BNE, BSE, o(BSE, SE))
    west = P(o(BSW, SW), BSW, BNW, o(BNW, NW))
    return [(north, p_n), (south, p_s), (east, p_e), (west, p_w)]


def build_multi_tier_solid(spec, F: Polygon, O: Polygon, eave: float, over: float, thick: float) -> Solid:
    """Two-tier Sarawak / civic roof: lower hipped/straight-skeleton skirt with generous overhang +
    raised recessed vertical clerestory band (WALL) + overhanging upper hipped roof cap (ROOF)."""
    from .designs import _plane_through
    from .roofs import _axes, _ext, _layered, _poly, joined

    F = orient(F, 1.0)
    c, a, b, L, Wd = _axes(F, spec.turn, spec.flip)
    rise = float(spec.rise)
    pitch_deg = math.degrees(math.atan(rise / max(Wd, 1e-6)))
    slope = math.tan(math.radians(pitch_deg))
    lower_frac = float(np.clip(spec.extra.get("lower_frac", 0.42), 0.2, 0.6))
    band_frac = float(np.clip(spec.extra.get("band_frac", 0.24), 0.12, 0.4))

    # Determine lower inset & inner clerestory footprint F2
    complex_fp = is_complex_footprint(F) and abs(float(spec.shift)) < 1e-6
    F2_list: list[Polygon] = []
    lower_facets = None
    z1 = eave + lower_frac * rise

    if complex_fp:
        try:
            edge_meta, _fp_full, _rem_full, t_max = _run_straight_skeleton(F)
            if t_max > 0.5:
                t1 = lower_frac * t_max
                edge_meta1, fp_skirt, rem_cycles, _ = _run_straight_skeleton(F, stop_t=t1)
                inners = _cycles_to_polygons(rem_cycles)
                inners = [p for p in inners if p.area > 0.25]
                if inners:
                    z1 = eave + slope * t1
                    skirt_inside = []
                    for eid, polys in fp_skirt.items():
                        if not polys:
                            continue
                        p0, _p1, n_in, _t_dir = edge_meta1[eid]
                        abc = _plane_from_edge(p0, n_in, slope, eave)
                        merged = shapely.unary_union(polys)
                        for part in _polygons(merged.intersection(F), 1e-8):
                            skirt_inside.append((orient(part, 1.0), abc))
                    inner_union = shapely.unary_union(inners)
                    if skirt_inside and abs(sum(p.area for p, _ in skirt_inside) + inner_union.area - F.area) < 0.04 * F.area:
                        skirt_ext = _extend_facets_outward(F, skirt_inside, edge_meta1, over + 1.0)
                        lower_facets = []
                        for sp, abc in skirt_ext:
                            diff = sp.difference(inner_union)
                            for part in _polygons(diff, 1e-8):
                                lower_facets.append((orient(part, 1.0), abc))
                        F2_list = inners
        except (FaceError, ValueError):
            lower_facets = None
            F2_list = []

    if not F2_list:
        d1 = min(lower_frac * Wd, L - 0.35, Wd - 0.35)
        if d1 <= 0.15:
            raise FaceError("The building is too small for a multi-tier roof.")
        Li, Wi = L - d1, Wd - d1
        z1 = eave + slope * d1
        far = 4.0 * (over + 1.0 + L + Wd)

        def P(*pts):
            return Polygon([tuple(c + x * a + y * b) for x, y in _poly(pts)])

        def pl(pt, inward, sl, z0):
            return _plane_through(c + pt[0] * a + pt[1] * b, inward[0] * a + inward[1] * b, sl, z0)

        NE, NW, SE, SW = (L, Wd), (-L, Wd), (L, -Wd), (-L, -Wd)
        BNE, BNW, BSE, BSW = (Li, Wi), (-Li, Wi), (Li, -Wi), (-Li, -Wi)
        o = lambda B, C: _ext(B, C, far)  # noqa: E731
        F2_rect = orient(P(BSW, BSE, BNE, BNW).intersection(F), 1.0)
        F2_polys = [p for p in _polygons(F2_rect, 0.20)]
        if not F2_polys:
            raise FaceError("The building is too small for a multi-tier roof.")
        F2_list = [max(F2_polys, key=lambda p: p.area)]
        lower_facets = [
            (P(o(BNW, NW), BNW, BNE, o(BNE, NE)), pl((0, Wd), (0, -1), slope, eave)),
            (P(o(BSE, SE), BSE, BSW, o(BSW, SW)), pl((0, -Wd), (0, 1), slope, eave)),
            (P(o(BNE, NE), BNE, BSE, o(BSE, SE)), pl((L, 0), (-1, 0), slope, eave)),
            (P(o(BSW, SW), BSW, BNW, o(BNW, NW)), pl((-L, 0), (1, 0), slope, eave)),
        ]

    # Build lower tier with flat plateau over F2_list so the clerestory drum welds cleanly on top
    sec = math.sqrt(1.0 + slope * slope)
    z_plateau = z1 + thick * sec
    inner_union = shapely.unary_union(F2_list)

    top_lower = []
    bot_lower = [(F, (0.0, 0.0, eave))]
    strip = O.difference(F) if O is not F else None
    for p, (pa, pb, pc) in lower_facets:
        part = p.intersection(O).difference(inner_union)
        for g in _polygons(part, 1e-8):
            top_lower.append((g, (pa, pb, pc + thick * math.sqrt(1.0 + pa * pa + pb * pb))))
        if strip is not None and not strip.is_empty:
            under = p.intersection(strip)
            for g in _polygons(under, 1e-8):
                bot_lower.append((g, (pa, pb, pc)))
    for F2 in F2_list:
        top_lower.append((F2, (0.0, 0.0, z_plateau)))

    solid = Solid.from_layers(O, top_lower, bot_lower)

    # Clerestory height: ensure tall enough to read clearly as WALL when rise permits
    band_h = max(0.55 if rise >= 1.2 else 0.25 * rise, band_frac * rise)
    z2 = z_plateau + band_h
    over2 = min(over, 0.35) if over > 0 else 0.0
    upper_thick = min(thick, 0.2)

    for F2 in F2_list:
        drum = Solid.from_prism(F2, z_plateau, z2)
        O2 = F2 if over2 <= 0 else orient(F2.buffer(over2, join_style="mitre", mitre_limit=3.0), 1.0)
        # Upper hipped roof cap
        upper_facets = None
        if is_complex_footprint(F2):
            try:
                upper_facets = straight_skeleton_facets(F2, z2, pitch_deg, grow=over2 + 1.0)
            except (FaceError, ValueError):
                upper_facets = None
        if upper_facets is None:
            c2, a2, b2, L2, W2 = _axes(F2, spec.turn, spec.flip)
            r2 = max(0.0, L2 - W2)
            up2 = max(0.2, slope * W2)
            far2 = 4.0 * (over2 + 1.0 + L2 + W2)
            P2 = lambda *pts: Polygon([tuple(c2 + x * a2 + y * b2) for x, y in _poly(pts)])  # noqa: E731
            pl2 = lambda pt, inw, sl: _plane_through(c2 + pt[0] * a2 + pt[1] * b2, inw[0] * a2 + inw[1] * b2, sl, z2)  # noqa: E731
            R1, R2 = (-r2, 0.0), (r2, 0.0)
            NE2, NW2, SE2, SW2 = (L2, W2), (-L2, W2), (L2, -W2), (-L2, -W2)
            o2 = lambda R, C: _ext(R, C, far2)  # noqa: E731
            se2 = up2 / max(L2 - r2, 1e-6)
            upper_facets = [
                (P2(o2(R1, NW2), R1, R2, o2(R2, NE2)), pl2((0, W2), (0, -1), up2 / max(W2, 1e-6))),
                (P2(o2(R2, SE2), R2, R1, o2(R1, SW2)), pl2((0, -W2), (0, 1), up2 / max(W2, 1e-6))),
                (P2(o2(R2, NE2), R2, o2(R2, SE2)), pl2((L2, 0), (-1, 0), se2)),
                (P2(o2(R1, SW2), R1, o2(R1, NW2)), pl2((-L2, 0), (1, 0), se2)),
            ]
        upper_cap = _layered(F2, O2, z2, upper_thick, upper_facets)
        tier_top = joined(drum, upper_cap)
        solid = joined(solid, tier_top)

    if not solid.is_closed() or solid.volume() <= 0:
        raise FaceError("The building is too small for a multi-tier roof.")
    return solid


# =========================================================================== Roof surface sampling
def roof_surface_z(solid: Solid, x: float, y: float, fallback: float) -> float:
    """Highest upward-facing roof surface z at world plan point *(x, y)*, or *fallback*."""
    N = solid.normals()
    V = solid.vertices
    pt = Point(float(x), float(y))
    best_z = None
    for f, face in enumerate(solid.faces):
        n = N[f]
        if n[2] <= 0.05:
            continue
        ring = V[face[0]]
        lo = ring[:, :2].min(axis=0)
        hi = ring[:, :2].max(axis=0)
        if x < lo[0] - 1e-5 or x > hi[0] + 1e-5 or y < lo[1] - 1e-5 or y > hi[1] + 1e-5:
            continue
        poly = Polygon(ring[:, :2], [V[h, :2] for h in face[1:]])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.buffer(1e-5).covers(pt):
            o = ring[0]
            z = float(o[2] - (n[0] * (x - o[0]) + n[1] * (y - o[1])) / n[2])
            if best_z is None or z > best_z:
                best_z = z
    if best_z is not None:
        return best_z
    # Fallback to nearest upward-facing vertex
    up_v = [i for f, face in enumerate(solid.faces) if N[f][2] > 0.05 for i in face[0]]
    if up_v:
        pts = V[sorted(set(up_v))]
        k = int(np.argmin(np.hypot(pts[:, 0] - x, pts[:, 1] - y)))
        return float(pts[k, 2])
    return float(fallback)


# =========================================================================== Architectural Roof Add-Ons
def _combine_solids(base: Solid, additions: list[Solid]) -> Solid:
    """Combine *base* and closed *additions* into a single closed Solid (preserving base zones/marks)."""
    if not additions:
        return base
    verts = [base.vertices]
    faces = [list(face) for face in base.faces]
    offset = len(base.vertices)
    for add in additions:
        verts.append(add.vertices)
        faces.extend([[[i + offset for i in loop] for loop in face] for face in add.faces])
        offset += len(add.vertices)
    return Solid(np.vstack(verts), faces, base.zones, base.marks)


def build_addon_solid(piece, addon: dict) -> Solid:
    """Build crisp closed 3D Solid for one roof add-on dict (gable_dormer / hip_dormer / cupola)
    seated solidly into *piece*'s roof surface with zero floating gap."""
    from .designs import _plane_through
    from .roofs import _ext, _layered, _poly, joined

    kind = str(addon["kind"])
    if kind not in ADDON_KINDS:
        raise FaceError(f"Unknown roof add-on kind: {kind}.")
    cx, cy = float(addon["xy"][0]), float(addon["xy"][1])
    heading = float(addon.get("heading", 0.0))
    width = max(0.4, float(addon.get("width", 2.4)))
    depth = max(0.4, float(addon.get("depth", 2.6)))
    height = max(0.5, float(addon.get("height", 1.6)))
    over = max(0.0, float(addon.get("overhang", 0.25)))
    pitch = addon.get("pitch")

    c = np.array([cx, cy], float)
    u = np.array([math.cos(heading), math.sin(heading)], float)   # forward (outward)
    v = np.array([-math.sin(heading), math.cos(heading)], float)  # left (right-handed: u x v = +z)
    hw, hd = width * 0.5, depth * 0.5
    thick = min(0.16, max(0.08, float(piece.spec.thickness) * 0.8))

    def to_world(lx: float, ly: float) -> tuple[float, float]:
        p = c + lx * u + ly * v
        return (float(p[0]), float(p[1]))

    def P(*pts):
        return orient(Polygon([to_world(x, y) for x, y in _poly(pts)]), 1.0)

    def pl(pt, inw, sl, z0):
        return _plane_through(c + pt[0] * u + pt[1] * v, inw[0] * u + inw[1] * v, sl, z0)

    B = P((-hd, -hw), (hd, -hw), (hd, hw), (-hd, hw))
    sample_pts = [
        to_world(0.0, 0.0),
        to_world(hd, 0.0),
        to_world(-hd, 0.0),
        to_world(hd, hw),
        to_world(hd, -hw),
        to_world(-hd, hw),
        to_world(-hd, -hw),
    ]
    fallback_z = piece.eave + float(piece.spec.thickness)
    zs = [roof_surface_z(piece.solid, x, y, fallback_z) for x, y in sample_pts]
    z_front = float(min(zs[1], zs[3], zs[4]))
    z_min_roof = float(min(zs))
    z_max_roof = float(max(zs))

    # Seat base strictly above piece.eave (so joined(walls, roof) never mistakes addon base for eave seat)
    # and strictly below the roof top surface so there is zero floating gap.
    eave_floor = float(piece.eave) + 0.02

    if kind == "cupola":
        z_bot = max(eave_floor, z_min_roof - 0.35)
        z_lantern_eave = max(z_max_roof + 0.55 * height, z_bot + max(0.55, 2.0 * float(piece.spec.thickness) + 0.06))
        if pitch is not None and 5.0 <= float(pitch) <= 75.0:
            cap_rise = math.tan(math.radians(float(pitch))) * min(hw, hd)
        else:
            cap_rise = 0.45 * height
        cap_rise = max(0.2, cap_rise)

        B_over = P((-hd - over, -hw - over), (hd + over, -hw - over),
                   (hd + over, hw + over), (-hd - over, hw + over)) if over > 0 else B
        far = 4.0 * (over + width + depth)
        r = max(0.0, hd - hw)
        if hd >= hw:
            R1, R2 = (-r, 0.0), (r, 0.0)
            se = cap_rise / max(hd - r, 1e-6)
            NE, NW, SE, SW = (hd, hw), (-hd, hw), (hd, -hw), (-hd, -hw)
            o = lambda R, C: _ext(R, C, far)  # noqa: E731
            cap_facets = [
                (P(o(R1, NW), R1, R2, o(R2, NE)), pl((0, hw), (0, -1), cap_rise / hw, z_lantern_eave)),
                (P(o(R2, SE), R2, R1, o(R1, SW)), pl((0, -hw), (0, 1), cap_rise / hw, z_lantern_eave)),
                (P(o(R2, NE), R2, o(R2, SE)), pl((hd, 0), (-1, 0), se, z_lantern_eave)),
                (P(o(R1, SW), R1, o(R1, NW)), pl((-hd, 0), (1, 0), se, z_lantern_eave)),
            ]
        else:
            r = max(0.0, hw - hd)
            R1, R2 = (0.0, -r), (0.0, r)
            se = cap_rise / max(hw - r, 1e-6)
            NE, NW, SE, SW = (hd, hw), (-hd, hw), (hd, -hw), (-hd, -hw)
            o = lambda R, C: _ext(R, C, far)  # noqa: E731
            cap_facets = [
                (P(o(R2, NW), R2, o(R2, NE)), pl((0, hw), (0, -1), se, z_lantern_eave)),
                (P(o(R1, SE), R1, o(R1, SW)), pl((0, -hw), (0, 1), se, z_lantern_eave)),
                (P(o(R1, SE), R1, R2, o(R2, NE)), pl((hd, 0), (-1, 0), cap_rise / hd, z_lantern_eave)),
                (P(o(R2, NW), R2, R1, o(R1, SW)), pl((-hd, 0), (1, 0), cap_rise / hd, z_lantern_eave)),
            ]
        body = Solid.from_prism(B, z_bot, z_lantern_eave)
        cap = _layered(B, B_over, z_lantern_eave, thick, cap_facets)
        return joined(body, cap)

    # Gable Dormer or Hip Dormer
    z_bot = max(eave_floor, z_min_roof - 0.40)
    if z_bot > z_min_roof - 0.02 and z_min_roof > eave_floor + 0.05:
        z_bot = max(eave_floor, z_min_roof - 0.05)
    min_wall_h = max(0.55, 2.0 * float(piece.spec.thickness) + 0.06)
    z_dormer_eave = max(z_front + 0.55 * height, z_bot + min_wall_h)
    if pitch is not None and 5.0 <= float(pitch) <= 75.0:
        roof_rise = math.tan(math.radians(float(pitch))) * hw
    else:
        roof_rise = 0.45 * height
    roof_rise = max(0.2, roof_rise)

    # Overhang on front and left/right sides (back seats into main roof)
    B_over = P((-hd, -hw - over), (hd + over, -hw - over),
               (hd + over, hw + over), (-hd, hw + over)) if over > 0 else B
    x_lo, x_hi = -hd - 1.0, hd + over + 1.0
    y_hi = hw + over + 1.0

    body = Solid.from_prism(B, z_bot, z_dormer_eave)
    if kind == "gable_dormer":
        sl = roof_rise / hw
        cap_facets = [
            (P((x_lo, 0.0), (x_hi, 0.0), (x_hi, y_hi), (x_lo, y_hi)), pl((0, hw), (0, -1), sl, z_dormer_eave)),
            (P((x_lo, -y_hi), (x_hi, -y_hi), (x_hi, 0.0), (x_lo, 0.0)), pl((0, -hw), (0, 1), sl, z_dormer_eave)),
        ]
    else:  # hip_dormer: 3-slope hip (front hip slope + left/right slopes, ridge running straight back)
        hip_run = min(hw, depth * 0.45)
        Rf = (hd - hip_run, 0.0)
        far = 4.0 * (over + width + depth)
        NE, SE = (hd, hw), (hd, -hw)
        o_ne = _ext(Rf, NE, far)
        o_se = _ext(Rf, SE, far)
        sl_side = roof_rise / hw
        sl_front = roof_rise / max(hip_run, 1e-6)
        cap_facets = [
            (P((x_lo, 0.0), Rf, o_ne, (x_lo, y_hi)), pl((0, hw), (0, -1), sl_side, z_dormer_eave)),
            (P((x_lo, -y_hi), o_se, Rf, (x_lo, 0.0)), pl((0, -hw), (0, 1), sl_side, z_dormer_eave)),
            (P(o_se, o_ne, Rf), pl((hd, 0), (-1, 0), sl_front, z_dormer_eave)),
        ]
    cap = _layered(B, B_over, z_dormer_eave, thick, cap_facets)
    return joined(body, cap)


def apply_addons(piece):
    """Apply all add-ons listed in ``piece.spec.extra['addons']`` onto *piece*'s solid."""
    addons = piece.spec.extra.get("addons")
    if not addons:
        return piece
    solids = [build_addon_solid(piece, a) for a in addons]
    combined = _combine_solids(piece.solid, solids)
    return replace(piece, solid=combined)


def transform_addons(addons: list, a) -> list:
    """Transform stored addon dicts under 4x4 matrix *a* (translation, rotation, mirror, scale)."""
    a = np.asarray(a, float)
    m = a[:2, :2]
    t = a[:2, 3]
    sxy = math.sqrt(abs(float(np.linalg.det(m))))
    sz = abs(float(a[2, 2]))
    out = []
    for item in addons:
        d = dict(item)
        xy = np.asarray(d["xy"], float)[:2]
        xy_new = m @ xy + t
        d["xy"] = [float(xy_new[0]), float(xy_new[1])]
        h = float(d.get("heading", 0.0))
        vdir = m @ np.array([math.cos(h), math.sin(h)], float)
        if np.hypot(*vdir) > 1e-12:
            d["heading"] = float(math.atan2(vdir[1], vdir[0]))
        if abs(sxy - 1.0) > 1e-12:
            for k in ("width", "depth", "overhang"):
                if k in d and d[k] is not None:
                    d[k] = float(d[k]) * sxy
        if abs(sz - 1.0) > 1e-12 and "height" in d and d["height"] is not None:
            d["height"] = float(d["height"]) * sz
        if abs(sxy - sz) > 1e-12 and d.get("pitch") is not None and sxy > 1e-12:
            d["pitch"] = float(math.degrees(math.atan(math.tan(math.radians(float(d["pitch"]))) * sz / sxy)))
        out.append(d)
    return out


def add_roof_addon(piece, kind: str, xy, heading: float = 0.0, width: float = 2.4, depth: float = 2.6,
                   height: float = 1.6, overhang: float = 0.25, pitch: float | None = None):
    """Add an architectural add-on (``gable_dormer``, ``hip_dormer``, or ``cupola``) to *piece*,
    storing it in ``spec.extra['addons']`` and returning a closed updated RoofPiece."""
    from .roofs import build as build_roof

    if kind not in ADDON_KINDS:
        raise FaceError(f"Unknown roof add-on kind '{kind}': choose gable_dormer, hip_dormer, or cupola.")
    xy_list = [float(xy[0]), float(xy[1])]
    width = max(0.4, float(width))
    depth = max(0.4, float(depth))
    height = max(0.5, float(height))
    overhang = max(0.0, float(overhang))
    if pitch is None:
        ref_half = min(width, depth) * 0.5 if kind == "cupola" else width * 0.5
        pitch = math.degrees(math.atan((0.45 * height) / max(ref_half, 1e-6)))
    entry = {
        "kind": str(kind),
        "xy": xy_list,
        "heading": float(heading),
        "width": width,
        "depth": depth,
        "height": height,
        "overhang": overhang,
        "pitch": float(pitch),
    }
    prev_addons = [dict(a, xy=list(a["xy"])) for a in (piece.spec.extra.get("addons") or ())]
    new_extra = {**piece.spec.extra, "addons": prev_addons + [entry]}
    new_spec = replace(piece.spec, extra=new_extra)

    if piece.parametric:
        return build_roof(new_spec, piece.outline, piece.eave)

    # Custom (hand-edited / autofolded) roof: append addon solid directly
    addon_solid = build_addon_solid(piece, entry)
    combined = _combine_solids(piece.solid, [addon_solid])
    return replace(piece, spec=new_spec, solid=combined)


def clear_roof_addons(piece):
    """Remove all architectural add-ons from *piece* cleanly."""
    from .roofs import build as build_roof

    if not piece.spec.extra.get("addons"):
        return piece
    new_extra = {k: v for k, v in piece.spec.extra.items() if k != "addons"}
    new_spec = replace(piece.spec, extra=new_extra)
    if piece.parametric:
        return build_roof(new_spec, piece.outline, piece.eave)
    # For a custom piece, keep the primary shell (the connected component touching eave / largest volume)
    shells = _split_shells(piece.solid)
    if len(shells) > 1:
        primary = max(shells, key=lambda s: s.volume())
        return replace(piece, spec=new_spec, solid=primary)
    return replace(piece, spec=new_spec)


def _split_shells(solid: Solid) -> list[Solid]:
    """Split a multi-shell Solid into its connected vertex components."""
    nv = len(solid.vertices)
    if nv == 0 or not solid.faces:
        return [solid]
    parent = list(range(nv))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for face in solid.faces:
        first = face[0][0]
        r0 = find(first)
        for loop in face:
            for v in loop:
                rv = find(v)
                if rv != r0:
                    parent[max(r0, rv)] = min(r0, rv)
                    r0 = min(r0, rv)
    groups: dict[int, list] = {}
    for face in solid.faces:
        r = find(face[0][0])
        groups.setdefault(r, []).append(face)
    if len(groups) <= 1:
        return [solid]
    return [Solid(solid.vertices, flist, solid.zones, solid.marks)._compact() for flist in groups.values()]


def snap_addon_to_roof(piece, xy, kind: str) -> tuple[tuple[float, float], float]:
    """Snap dormers perpendicular to the nearest eave edge (returning ``(snapped_xy, outward_heading_rad)``)
    and snap cupolas onto the ridge line or roof peak."""
    px, py = float(xy[0]), float(xy[1])
    pt = np.array([px, py], float)
    c, along, _across, _L, Wd = piece.axes()
    along_ang = float(math.atan2(along[1], along[0]))

    if kind == "cupola":
        ridge = piece.ridge_line()
        if ridge is not None and len(ridge) >= 1:
            rxy = np.asarray(ridge, float)[:, :2]
            if len(rxy) == 1:
                return (float(rxy[0, 0]), float(rxy[0, 1])), along_ang
            best = None
            for i in range(len(rxy) - 1):
                a, b = rxy[i], rxy[i + 1]
                d = b - a
                l2 = float(d @ d)
                if l2 < 1e-12:
                    continue
                t = float(np.clip((pt - a) @ d / l2, 0.0, 1.0))
                q = a + t * d
                dist = float(np.hypot(*(pt - q)))
                if best is None or dist < best[0]:
                    best = (dist, (float(q[0]), float(q[1])), float(math.atan2(d[1], d[0])))
            if best is not None:
                return best[1], best[2]
        # Fallback for complex hip / flat / custom roofs: snap to highest top edges or peak
        top_z = piece.top()
        V = piece.solid.vertices
        best = None
        for a, b in piece.solid.edges():
            pa, pb = V[a], V[b]
            if pa[2] >= top_z - 0.1 and pb[2] >= top_z - 0.1:
                d = pb[:2] - pa[:2]
                l2 = float(d @ d)
                if l2 < 1e-12:
                    continue
                t = float(np.clip((pt - pa[:2]) @ d / l2, 0.0, 1.0))
                q = pa[:2] + t * d
                dist = float(np.hypot(*(pt - q)))
                if best is None or dist < best[0]:
                    best = (dist, (float(q[0]), float(q[1])), float(math.atan2(d[1], d[0])))
        if best is not None:
            return best[1], best[2]
        rp = piece.outline.representative_point()
        return (float(rp.x), float(rp.y)), along_ang

    # Dormers: snap perpendicular to nearest eave edge
    edges = piece.eave_edges()
    candidates = []
    for p, q, out in edges:
        a2 = np.asarray(p, float)[:2]
        b2 = np.asarray(q, float)[:2]
        o2 = np.asarray(out, float)[:2]
        on = float(np.hypot(*o2))
        if on > 1e-9:
            candidates.append((a2, b2, o2 / on))

    if not candidates:
        ring = np.asarray(orient(piece.outline, 1.0).exterior.coords, float)[:-1, :2]
        for i in range(len(ring)):
            a2, b2 = ring[i], ring[(i + 1) % len(ring)]
            d = b2 - a2
            L = float(np.hypot(*d))
            if L > 1e-6:
                o2 = np.array([d[1], -d[0]], float) / L
                candidates.append((a2, b2, o2))

    best = None
    for a2, b2, o2 in candidates:
        d = b2 - a2
        L = float(np.hypot(*d))
        if L < 1e-6:
            continue
        t = float(np.clip(((pt - a2) @ d) / (L * L), 0.0, 1.0))
        q = a2 + t * d
        dist = float(np.hypot(*(pt - q)))
        if best is None or dist < best[0]:
            best = (dist, a2, b2, q, o2, L)

    if best is None:
        return (px, py), 0.0

    _dist, a2, b2, q, o2, L = best
    # Keep dormer seated nicely inside the roof slope (inset from eave edge along -o2)
    over = float(piece.spec.overhang or 0.0)
    inward = -o2
    # Project original click inward distance, clamped into a sensible slope band
    raw_in = float((pt - q) @ inward)
    min_in = min(over + 0.85, max(0.35, Wd * 0.45))
    max_in = max(min_in, min(over + Wd * 0.75, over + 3.0))
    use_in = float(np.clip(raw_in, min_in, max_in))
    snapped = q + inward * use_in
    # Ensure snapped point lies inside outline (fallback toward centroid if narrow wing)
    if not piece.outline.buffer(1e-3).covers(Point(float(snapped[0]), float(snapped[1]))):
        snapped = q + inward * min(over + 0.5, Wd * 0.35)
    heading = float(math.atan2(o2[1], o2[0]))
    return (float(snapped[0]), float(snapped[1])), heading


# =========================================================================== SketchUp-style Autofold Sculpting
def _triangulate_face_with_point(poly2d: Polygon, pt_uv: np.ndarray) -> list[np.ndarray]:
    """Triangulate 2D polygon *poly2d* inserting interior point *pt_uv*, with edge-flipping so
    *pt_uv* radiates cleanly to visible boundary corners (making crisp roof slopes without cracks)."""
    poly2d = orient(poly2d, 1.0)
    # Fast clean fan for convex polygons without holes
    if not poly2d.interiors:
        ring = np.asarray(poly2d.exterior.coords, float)[:-1]
        if len(ring) >= 3:
            e = np.roll(ring, -1, axis=0) - ring
            cross = e[:, 0] * np.roll(e, -1, axis=0)[:, 1] - e[:, 1] * np.roll(e, -1, axis=0)[:, 0]
            if np.all(cross > -1e-9):
                tris = []
                n = len(ring)
                for i in range(n):
                    a, b = ring[i], ring[(i + 1) % n]
                    area2 = (b[0] - a[0]) * (pt_uv[1] - a[1]) - (b[1] - a[1]) * (pt_uv[0] - a[0])
                    if area2 > 1e-10:
                        tris.append(np.array([a, b, pt_uv], float))
                if tris:
                    return tris

    # General polygon (concave or with holes): CDT + insert point + radiate edge-flips
    cdt = list(shapely.get_parts(shapely.constrained_delaunay_triangles(poly2d)))
    verts: list[np.ndarray] = []
    vmap: dict[tuple[float, float], int] = {}

    def vid(xy) -> int:
        k = (round(float(xy[0]), 7), round(float(xy[1]), 7))
        if k not in vmap:
            vmap[k] = len(verts)
            verts.append(np.array([float(xy[0]), float(xy[1])], float))
        return vmap[k]

    tris_idx: list[tuple[int, int, int]] = []
    for t in cdt:
        t = orient(t, 1.0)
        xy = np.asarray(t.exterior.coords, float)[:3]
        tris_idx.append((vid(xy[0]), vid(xy[1]), vid(xy[2])))

    pid = vid(pt_uv)
    if pid >= len(verts) - 1:
        # Point is new: split containing triangle(s)
        pt_geom = Point(float(pt_uv[0]), float(pt_uv[1]))
        new_tris = []
        inserted = False
        for a, b, c in tris_idx:
            tp = Polygon([verts[a], verts[b], verts[c]])
            if not inserted and tp.buffer(1e-7).covers(pt_geom):
                inserted = True
                for u, v in ((a, b), (b, c), (c, a)):
                    pa, pb, pc = verts[u], verts[v], verts[pid]
                    if (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) > 1e-10:
                        new_tris.append((u, v, pid))
            else:
                new_tris.append((a, b, c))
        tris_idx = new_tris

    # Flip opposite interior diagonals so pid fans out to all visible corners
    changed = True
    guard = 0
    while changed and guard < 200:
        changed = False
        guard += 1
        # Map directed edges to triangle index
        edge_tri = {}
        for ti, (a, b, c) in enumerate(tris_idx):
            edge_tri[(a, b)] = (ti, c)
            edge_tri[(b, c)] = (ti, a)
            edge_tri[(c, a)] = (ti, b)
        for ti, (a, b, c) in enumerate(tris_idx):
            if pid not in (a, b, c):
                continue
            if a == pid:
                u, v = b, c
            elif b == pid:
                u, v = c, a
            else:
                u, v = a, b
            opp = edge_tri.get((v, u))
            if opp is None:
                continue
            tj, w = opp
            if w == pid or tj == ti:
                continue
            # Check strict convexity of quad (pid, u, w, v)
            p_p, p_u, p_w, p_v = verts[pid], verts[u], verts[w], verts[v]
            c1 = (p_u[0] - p_p[0]) * (p_w[1] - p_u[1]) - (p_u[1] - p_p[1]) * (p_w[0] - p_u[0])
            c2 = (p_w[0] - p_u[0]) * (p_v[1] - p_w[1]) - (p_w[1] - p_u[1]) * (p_v[0] - p_w[0])
            c3 = (p_v[0] - p_w[0]) * (p_p[1] - p_v[1]) - (p_v[1] - p_w[1]) * (p_p[0] - p_v[0])
            c4 = (p_p[0] - p_v[0]) * (p_u[1] - p_p[1]) - (p_p[1] - p_v[1]) * (p_u[0] - p_p[0])
            if c1 > 1e-8 and c2 > 1e-8 and c3 > 1e-8 and c4 > 1e-8:
                tris_idx[ti] = (pid, u, w)
                tris_idx[tj] = (pid, w, v)
                changed = True
                break

    return [np.array([verts[a], verts[b], verts[c]], float) for a, b, c in tris_idx]


def _triangulate_face_with_segment(poly2d: Polygon, p_uv: np.ndarray, q_uv: np.ndarray) -> list[np.ndarray]:
    """Triangulate 2D polygon *poly2d* with exact constrained edge ``p_uv -> q_uv`` present."""
    poly2d = orient(poly2d, 1.0)
    seg = LineString([tuple(p_uv), tuple(q_uv)])

    # Start by inserting p_uv into CDT, then q_uv into the resulting triangulation
    tris_arr = _triangulate_face_with_point(poly2d, p_uv)
    verts: list[np.ndarray] = []
    vmap: dict[tuple[float, float], int] = {}

    def vid(xy) -> int:
        k = (round(float(xy[0]), 7), round(float(xy[1]), 7))
        if k not in vmap:
            vmap[k] = len(verts)
            verts.append(np.array([float(xy[0]), float(xy[1])], float))
        return vmap[k]

    tris_idx = [(vid(t[0]), vid(t[1]), vid(t[2])) for t in tris_arr]
    pid = vid(p_uv)
    qid = vid(q_uv)

    # Insert q_uv if not already a vertex of the triangulation
    if not any(qid in tri for tri in tris_idx):
        q_geom = Point(float(q_uv[0]), float(q_uv[1]))
        new_tris = []
        for a, b, c in tris_idx:
            tp = Polygon([verts[a], verts[b], verts[c]])
            if tp.buffer(1e-7).covers(q_geom):
                for u, v in ((a, b), (b, c), (c, a)):
                    pa, pb, pc = verts[u], verts[v], verts[qid]
                    if (pb[0] - pa[0]) * (pc[1] - pa[1]) - (pb[1] - pa[1]) * (pc[0] - pa[0]) > 1e-10:
                        new_tris.append((u, v, qid))
            else:
                new_tris.append((a, b, c))
        tris_idx = new_tris

    # Check whether edge (pid, qid) already exists
    has_edge = any((pid in tri and qid in tri) for tri in tris_idx)
    if not has_edge:
        # Remove triangles whose interior is crossed by segment p_uv -> q_uv
        keep = []
        cavity_polys = []
        for a, b, c in tris_idx:
            tp = Polygon([verts[a], verts[b], verts[c]])
            inter = tp.intersection(seg)
            # Crosses interior if intersection length > eps and seg is not merely a boundary edge
            if inter.length > 1e-7 and not (pid in (a, b, c) and qid in (a, b, c)):
                cavity_polys.append(tp)
            else:
                keep.append((a, b, c))

        if cavity_polys:
            cav = shapely.unary_union(cavity_polys)
            d = q_uv - p_uv
            dn = max(float(np.hypot(*d)), 1e-12)
            ext_seg = LineString([tuple(p_uv - d / dn * 1e-3), tuple(q_uv + d / dn * 1e-3)])
            from shapely.ops import split as shapely_split
            halves = _polygons(shapely_split(cav, ext_seg), 1e-9)
            for h in halves:
                for t in shapely.get_parts(shapely.constrained_delaunay_triangles(orient(h, 1.0))):
                    t = orient(t, 1.0)
                    xy = np.asarray(t.exterior.coords, float)[:3]
                    keep.append((vid(xy[0]), vid(xy[1]), vid(xy[2])))
            tris_idx = keep

    return [np.array([verts[a], verts[b], verts[c]], float) for a, b, c in tris_idx]


def _replace_face_with_tris(solid: Solid, f: int, tris_uv: list[np.ndarray]) -> Solid:
    """Replace face *f* of *solid* with 2D triangles *tris_uv* (in face *f*'s local axes)."""
    _poly, o, u, v = solid.polygon2d(f)
    polys = [orient(Polygon(t), 1.0) for t in tris_uv if Polygon(t).area > 1e-10]
    if not polys:
        raise FaceError("Could not auto-fold that roof face.")
    return solid._replace_face(f, polys)


def _find_top_face_at(solid: Solid, xy: np.ndarray) -> int | None:
    """Find the highest upward-facing face of *solid* covering plan point *xy*."""
    N = solid.normals()
    V = solid.vertices
    pt = Point(float(xy[0]), float(xy[1]))
    best = None
    for f, face in enumerate(solid.faces):
        n = N[f]
        if n[2] <= 0.05:
            continue
        ring = V[face[0]]
        poly = Polygon(ring[:, :2], [V[h, :2] for h in face[1:]])
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.buffer(1e-5).covers(pt):
            o = ring[0]
            z = float(o[2] - (n[0] * (xy[0] - o[0]) + n[1] * (xy[1] - o[1])) / n[2])
            if best is None or z > best[0]:
                best = (z, f)
    return None if best is None else best[1]


def autofold_lift_vertex(piece, vertex_xy, dz: float, dxy=(0.0, 0.0)):
    """SketchUp-style Move + Autofold on a roof vertex: lifts/moves the nearest top roof vertex
    (or inserts a new peak vertex into the top roof face and auto-folds surrounding triangles),
    returning a valid closed custom RoofPiece."""
    solid = piece.solid
    target = np.asarray(vertex_xy, float)[:2]
    delta = np.array([float(dxy[0]), float(dxy[1]), float(dz)], float)
    if float(np.linalg.norm(delta)) < 1e-9:
        return piece.with_solid(solid.copy())

    N = solid.normals()
    V = solid.vertices
    top_vids = sorted({i for f, face in enumerate(solid.faces) if N[f][2] > 0.05 for i in face[0]})
    if not top_vids:
        raise FaceError("This roof has no top faces to sculpt.")

    # Check if target is near an existing top roof vertex
    dists = [float(np.hypot(V[i, 0] - target[0], V[i, 1] - target[1])) for i in top_vids]
    k_near = int(np.argmin(dists))
    snap_tol = 0.55

    if dists[k_near] <= snap_tol:
        vid_hit = top_vids[k_near]
        # Prefer highest vertex at that XY column (in case fascia shares XY)
        col = [i for i in top_vids if math.hypot(V[i, 0] - V[vid_hit, 0], V[i, 1] - V[vid_hit, 1]) < 1e-5]
        vid_hit = max(col, key=lambda i: float(V[i, 2]))
        out = solid.move_vertices([vid_hit], delta).merged_coplanar()
        if not out.is_closed() or out.volume() <= 0:
            raise FaceError("Can't move that roof vertex that far.")
        return piece.with_solid(out)

    # Otherwise: insert the new vertex into the top face under target and auto-fold!
    f = _find_top_face_at(solid, target)
    if f is None:
        # Nearest top vertex fallback if point is outside roof plan
        vid_hit = top_vids[k_near]
        out = solid.move_vertices([vid_hit], delta).merged_coplanar()
        if not out.is_closed() or out.volume() <= 0:
            raise FaceError("Can't move that roof vertex that far.")
        return piece.with_solid(out)

    poly2d, o, u, v = solid.polygon2d(f)
    n = solid.normal(f)
    z0 = float(o[2] - (n[0] * (target[0] - o[0]) + n[1] * (target[1] - o[1])) / n[2])
    p3 = np.array([target[0], target[1], z0], float)
    pt_uv = np.array([float((p3 - o) @ u), float((p3 - o) @ v)], float)

    tris_uv = _triangulate_face_with_point(poly2d, pt_uv)
    split_solid = _replace_face_with_tris(solid, f, tris_uv)

    # Locate the newly inserted vertex and lift it
    d3 = np.linalg.norm(split_solid.vertices - p3, axis=1)
    new_vid = int(np.argmin(d3))
    if d3[new_vid] > 1e-3:
        raise FaceError("Could not insert the sculpted vertex on that roof face.")
    out = split_solid.move_vertices([new_vid], delta).merged_coplanar()
    if not out.is_closed() or out.volume() <= 0:
        raise FaceError("Can't lift that roof point that far.")
    return piece.with_solid(out)


def autofold_lift_edge(piece, p_xy, q_xy, dz: float, dxy=(0.0, 0.0)):
    """SketchUp-style Move + Autofold on a roof ridge/edge: lifts/moves an existing top roof edge
    matching *p_xy -> q_xy*, or splits a flat/sloped roof face along *p_xy -> q_xy* and auto-folds
    both sides upward into a pitched ridge, returning a valid closed custom RoofPiece."""
    solid = piece.solid
    p2 = np.asarray(p_xy, float)[:2]
    q2 = np.asarray(q_xy, float)[:2]
    if float(np.hypot(*(q2 - p2))) < 1e-5:
        raise FaceError("Pick two distinct points to form a roof ridge edge.")
    delta = np.array([float(dxy[0]), float(dxy[1]), float(dz)], float)
    if float(np.linalg.norm(delta)) < 1e-9:
        return piece.with_solid(solid.copy())

    N = solid.normals()
    V = solid.vertices
    top_faces = [f for f in range(len(solid.faces)) if N[f][2] > 0.05]
    if not top_faces:
        raise FaceError("This roof has no top faces to sculpt.")

    # 1. Check if p_xy -> q_xy matches an existing top edge
    snap_tol = 0.55
    top_edges = set()
    for f in top_faces:
        for loop in solid.faces[f]:
            m = len(loop)
            for i in range(m):
                a, b = loop[i], loop[(i + 1) % m]
                top_edges.add((min(a, b), max(a, b)))

    best_edge = None
    for a, b in top_edges:
        pa, pb = V[a, :2], V[b, :2]
        d_same = max(float(np.hypot(*(pa - p2))), float(np.hypot(*(pb - q2))))
        d_swap = max(float(np.hypot(*(pa - q2))), float(np.hypot(*(pb - p2))))
        err = min(d_same, d_swap)
        if err <= snap_tol and (best_edge is None or err < best_edge[0]):
            best_edge = (err, a, b)

    if best_edge is not None:
        _, a, b = best_edge
        out = solid.move_vertices([a, b], delta).merged_coplanar()
        if not out.is_closed() or out.volume() <= 0:
            raise FaceError("Can't move that roof edge that far.")
        return piece.with_solid(out)

    # 2. Split the top face containing the midpoint of p_xy -> q_xy and auto-fold!
    mid = (p2 + q2) * 0.5
    f = _find_top_face_at(solid, mid)
    if f is None:
        f = _find_top_face_at(solid, p2) or _find_top_face_at(solid, q2)
    if f is None:
        raise FaceError("Draw the ridge edge on top of the roof.")

    poly2d, o, u, v = solid.polygon2d(f)
    n = solid.normal(f)

    def to_3d_on_face(xy2: np.ndarray) -> np.ndarray:
        z0 = float(o[2] - (n[0] * (xy2[0] - o[0]) + n[1] * (xy2[1] - o[1])) / n[2])
        return np.array([float(xy2[0]), float(xy2[1]), z0], float)

    def to_uv(p3: np.ndarray) -> np.ndarray:
        return np.array([float((p3 - o) @ u), float((p3 - o) @ v)], float)

    p3 = to_3d_on_face(p2)
    q3 = to_3d_on_face(q2)
    p_uv = to_uv(p3)
    q_uv = to_uv(q3)

    # Clip segment to poly2d if endpoints extend past face boundary
    seg_uv = LineString([tuple(p_uv), tuple(q_uv)])
    clipped = poly2d.intersection(seg_uv)
    if clipped.is_empty or clipped.length < 1e-4:
        raise FaceError("The ridge edge must pass across the top of the roof.")
    if hasattr(clipped, "geoms"):
        clipped = max((g for g in clipped.geoms if g.length > 0), key=lambda g: g.length)
    coords = np.asarray(clipped.coords, float)
    p_uv, q_uv = coords[0], coords[-1]
    p3 = o + p_uv[0] * u + p_uv[1] * v
    q3 = o + q_uv[0] * u + q_uv[1] * v

    # Subcase A: both endpoints lie on the face boundary -> clean split_face + lift (gable fold!)
    bdy = poly2d.boundary
    on_bdy_p = bdy.distance(Point(*p_uv)) < 1e-3
    on_bdy_q = bdy.distance(Point(*q_uv)) < 1e-3
    if on_bdy_p and on_bdy_q:
        try:
            split_solid = solid.split_face(f, p3, q3)
            # Find all vertices lying on the split segment p3 -> q3
            d_seg = q3 - p3
            L_seg = float(np.linalg.norm(d_seg))
            d_unit = d_seg / max(L_seg, 1e-12)
            rel = split_solid.vertices - p3
            proj = rel @ d_unit
            off = np.linalg.norm(rel - proj[:, None] * d_unit, axis=1)
            move_ids = [int(i) for i in np.flatnonzero((off < 1e-4) & (proj >= -1e-4) & (proj <= L_seg + 1e-4))]
            if len(move_ids) >= 2:
                out = split_solid.move_vertices(move_ids, delta).merged_coplanar()
                if out.is_closed() and out.volume() > 0:
                    return piece.with_solid(out)
        except FaceError:
            pass

    # Subcase B: interior ridge segment (or mixed boundary/interior) -> constrained triangulation + Autofold!
    tris_uv = _triangulate_face_with_segment(poly2d, p_uv, q_uv)
    split_solid = _replace_face_with_tris(solid, f, tris_uv)

    d_seg = q3 - p3
    L_seg = float(np.linalg.norm(d_seg))
    d_unit = d_seg / max(L_seg, 1e-12)
    rel = split_solid.vertices - p3
    proj = rel @ d_unit
    off = np.linalg.norm(rel - proj[:, None] * d_unit, axis=1)
    move_ids = [int(i) for i in np.flatnonzero((off < 1e-3) & (proj >= -1e-3) & (proj <= L_seg + 1e-3))]
    if len(move_ids) < 2:
        raise FaceError("Could not auto-fold the roof along that ridge line.")
    out = split_solid.move_vertices(move_ids, delta).merged_coplanar()
    if not out.is_closed() or out.volume() <= 0:
        raise FaceError("Can't lift that roof ridge that far.")
    return piece.with_solid(out)


# Alias for ergonomic imports
autofold_lift_ridge = autofold_lift_edge
