"""Pure-geometry 3D Section Cut Fill (poche) and Leader-Arrow Callout measurement helpers.

Zero AI, zero Qt, zero VTK dependencies — built strictly on NumPy and Shapely.

Capabilities
------------
1. **Live 3D Section Cut Fill**:
   - Slices closed solid meshes (rectangular, L-shaped, courtyard-with-holes, shaped solids,
     pitched roofs) against an arbitrary 3D section plane ``(origin, normal)``.
   - Chains intersection segments in the plane's orthonormal 2D basis into closed planar loops.
   - Resolves outer boundaries, holes, and nested islands via exact even-odd parity.
   - Merges overlapping/adjacent solid parts (e.g., walls + pitched roof) with ``unary_union``
     so there is no Z-fighting between coplanar fill caps.
   - Triangulates polygons with holes using constrained Delaunay triangulation (with an
     ear-clipping fallback) and lifts the resulting cap mesh back to 3D offset slightly along
     ``+normal`` (the kept side) to prevent Z-fighting and self-clipping.

2. **SketchUp-style Leader-Arrow Callout Auto-Measurements**:
   - Classifies a 3D pick on building geometry into ``vertex`` (3D coordinates),
     ``edge`` (exact 3D length), ``face`` (exact planar area in m²), or ``note`` (empty space).
   - Builds crisp 3D arrowhead geometry at the anchor end of a leader line.
"""
from __future__ import annotations

import math
from collections import defaultdict

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import unary_union

from . import group_tags

DEFAULT_SECTION_FILL_COLOR = "#262b33"  # dark architectural poche
DEFAULT_FILL_OFFSET = 0.004  # 4 mm toward the kept side (+normal) to avoid Z-fighting & self-clipping


# =========================================================================== plane basis
def unit_normal(normal) -> np.ndarray:
    """Return a unit 3D float64 vector (raises ValueError on zero vector)."""
    n = np.asarray(normal, dtype=np.float64).reshape(-1)[:3]
    norm = float(np.linalg.norm(n))
    if not math.isfinite(norm) or norm < 1e-12:
        raise ValueError("Section plane normal cannot be zero.")
    return n / norm


def plane_basis(normal) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return right-handed orthonormal ``(u, v, n)`` for a plane with normal ``n``."""
    n = unit_normal(normal)
    helper = np.array([0.0, 0.0, 1.0]) if abs(n[2]) < 0.95 else np.array([1.0, 0.0, 0.0])
    u = np.cross(helper, n)
    u_len = float(np.linalg.norm(u))
    if u_len < 1e-12:
        u = np.cross(np.array([0.0, 1.0, 0.0]), n)
        u_len = float(np.linalg.norm(u))
    u = u / u_len
    v = np.cross(n, u)
    v = v / max(float(np.linalg.norm(v)), 1e-12)
    return u, v, n


# =========================================================================== triangle-plane slicing
def slice_mesh_segments_2d(
    vertices: np.ndarray,
    faces: np.ndarray,
    origin,
    normal,
    *,
    eps: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray]:
    """Intersect a triangle mesh ``(V, F)`` with plane ``(origin, normal)``.

    Returns ``(seg_a, seg_b)`` of shape ``(K, 2)`` in the plane's ``(u, v)`` coordinates.
    """
    empty = np.zeros((0, 2), dtype=np.float64)
    V = np.asarray(vertices, dtype=np.float64)
    F = np.asarray(faces, dtype=np.int64)
    if V.ndim != 2 or V.shape[1] < 3 or len(F) == 0:
        return empty, empty
    V = V[:, :3]
    o = np.asarray(origin, dtype=np.float64).reshape(-1)[:3]
    u, v, n = plane_basis(normal)

    d = (V - o) @ n
    # Plane must strictly cross the interior of the solid; grazing/outside planes yield empty cut
    if float(d.min()) >= -eps or float(d.max()) <= eps:
        return empty, empty

    # Strict half-space split (d >= 0 vs d < 0) ensures shared manifold edges produce watertight loops
    # even when vertices sit exactly on the section plane.
    df = d[F]  # (M, 3)
    pos = df >= 0.0
    cnt = pos.sum(axis=1)
    mask = (cnt == 1) | (cnt == 2)
    if not np.any(mask):
        return empty, empty

    F_hit = F[mask]
    df_hit = df[mask]
    pos_hit = pos[mask]
    cnt_hit = cnt[mask]

    # Identify the lone vertex on its side of the plane for each straddling triangle
    lone_mask = np.where(cnt_hit[:, None] == 1, pos_hit, ~pos_hit)
    lone_col = np.argmax(lone_mask, axis=1)  # 0, 1, or 2
    rows = np.arange(len(F_hit))
    col1 = (lone_col + 1) % 3
    col2 = (lone_col + 2) % 3

    i0 = F_hit[rows, lone_col]
    i1 = F_hit[rows, col1]
    i2 = F_hit[rows, col2]

    d0 = df_hit[rows, lone_col]
    d1 = df_hit[rows, col1]
    d2 = df_hit[rows, col2]

    denom1 = d0 - d1
    denom2 = d0 - d2
    valid = (np.abs(denom1) > 1e-15) & (np.abs(denom2) > 1e-15)
    if not np.any(valid):
        return empty, empty

    i0, i1, i2 = i0[valid], i1[valid], i2[valid]
    t1 = (d0[valid] / denom1[valid])[:, None]
    t2 = (d0[valid] / denom2[valid])[:, None]

    p1 = V[i0] + t1 * (V[i1] - V[i0])
    p2 = V[i0] + t2 * (V[i2] - V[i0])

    rel1 = p1 - o
    rel2 = p2 - o
    a2 = np.column_stack([rel1 @ u, rel1 @ v])
    b2 = np.column_stack([rel2 @ u, rel2 @ v])

    seg_len = np.hypot(b2[:, 0] - a2[:, 0], b2[:, 1] - a2[:, 1])
    keep = seg_len > 1e-6
    if not np.any(keep):
        return empty, empty
    return a2[keep], b2[keep]


# =========================================================================== loop chaining
def _simplify_collinear_loop(pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Remove redundant collinear vertices along a closed 2D loop."""
    if len(pts) < 4:
        return pts
    out = list(pts)
    changed = True
    while changed and len(out) >= 4:
        changed = False
        nxt = []
        n = len(out)
        for i in range(n):
            p_prev = out[(i - 1) % n]
            p_cur = out[i]
            p_next = out[(i + 1) % n]
            v1 = p_cur - p_prev
            v2 = p_next - p_cur
            l1 = math.hypot(float(v1[0]), float(v1[1]))
            l2 = math.hypot(float(v2[0]), float(v2[1]))
            if l1 < 1e-9 or l2 < 1e-9:
                changed = True
                continue
            cross = abs(float(v1[0] * v2[1] - v1[1] * v2[0])) / (l1 * l2)
            dot = float(v1[0] * v2[0] + v1[1] * v2[1]) / (l1 * l2)
            if cross < tol and dot > 0.0:
                changed = True
                continue
            nxt.append(p_cur)
        out = nxt
    return np.asarray(out, dtype=np.float64)


def chain_segments_to_loops(
    seg_a: np.ndarray,
    seg_b: np.ndarray,
    *,
    snap: float = 1e-4,
) -> list[np.ndarray]:
    """Chain unordered 2D intersection segments into closed 2D vertex loops."""
    if len(seg_a) == 0:
        return []
    inv = 1.0 / float(snap)

    def _key(pt):
        return (int(round(float(pt[0]) * inv)), int(round(float(pt[1]) * inv)))

    # Map quantized vertex keys to representative coordinates and incident edge indices
    coords: dict[tuple[int, int], list[np.ndarray]] = defaultdict(list)
    edges: list[tuple[tuple[int, int], tuple[int, int]]] = []
    adj: dict[tuple[int, int], list[int]] = defaultdict(list)

    for a, b in zip(seg_a, seg_b):
        ka, kb = _key(a), _key(b)
        if ka == kb:
            continue
        coords[ka].append(a)
        coords[kb].append(b)
        ei = len(edges)
        edges.append((ka, kb))
        adj[ka].append(ei)
        adj[kb].append(ei)

    if not edges:
        return []

    rep = {k: np.mean(vs, axis=0) for k, vs in coords.items()}
    used = [False] * len(edges)
    loops: list[np.ndarray] = []

    for start_ei in range(len(edges)):
        if used[start_ei]:
            continue
        used[start_ei] = True
        k0, k1 = edges[start_ei]
        chain = [k0, k1]
        cur = k1
        prev = k0
        closed = False

        # Walk forward until we close back on k0 or hit a dead end
        for _ in range(len(edges) + 2):
            if cur == k0:
                closed = True
                break
            cands = [ei for ei in adj[cur] if not used[ei]]
            if not cands:
                break
            if len(cands) == 1:
                chosen = cands[0]
            else:
                # At a shared vertex (e.g. touching corners), pick the sharpest turn to keep loops simple
                d_in = rep[cur] - rep[prev]
                ang_in = math.atan2(float(d_in[1]), float(d_in[0]))

                def _turn_score(ei):
                    ea, eb = edges[ei]
                    nxt_k = eb if ea == cur else ea
                    d_out = rep[nxt_k] - rep[cur]
                    ang_out = math.atan2(float(d_out[1]), float(d_out[0]))
                    return (ang_out - ang_in + math.pi) % (2.0 * math.pi)

                chosen = min(cands, key=_turn_score)
            used[chosen] = True
            ea, eb = edges[chosen]
            nxt_k = eb if ea == cur else ea
            prev = cur
            cur = nxt_k
            chain.append(cur)

        if not closed and len(chain) >= 3:
            # Allow near-closure within small snap multiple for slight numerical drift
            if float(np.linalg.norm(rep[chain[-1]] - rep[chain[0]])) <= snap * 10.0:
                closed = True
        if closed:
            ring_keys = chain[:-1] if chain[-1] == chain[0] else chain
            if len(ring_keys) >= 3:
                pts = np.array([rep[k] for k in ring_keys], dtype=np.float64)
                pts = _simplify_collinear_loop(pts)
                if len(pts) >= 3:
                    loops.append(pts)
    return loops


# =========================================================================== polygon assembly & triangulation
def _extract_polygons(geom, min_area: float = 1e-5) -> list[Polygon]:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom] if geom.area >= min_area else []
    if hasattr(geom, "geoms"):
        out = []
        for g in geom.geoms:
            out.extend(_extract_polygons(g, min_area=min_area))
        return out
    return []


def loops_to_polygons(loops: list[np.ndarray], *, min_area: float = 1e-5) -> list[Polygon]:
    """Assemble closed 2D loops into valid Shapely Polygons with holes using exact even-odd parity."""
    loop_polys: list[Polygon] = []
    for pts in loops:
        if len(pts) < 3:
            continue
        p = Polygon(pts)
        if not p.is_valid:
            p = p.buffer(0)
        for part in _extract_polygons(p, min_area=min_area):
            loop_polys.append(orient(part, 1.0))
    if not loop_polys:
        return []
    # Exact even-odd parity via symmetric difference:
    # outer ^ hole = outer with hole; outer ^ hole ^ island = outer with hole + island.
    acc = loop_polys[0]
    for p in loop_polys[1:]:
        acc = acc.symmetric_difference(p)
        if not acc.is_valid:
            acc = acc.buffer(0)
    return [orient(p, 1.0) for p in _extract_polygons(acc, min_area=min_area)]


def _ear_clip_simple(ring_xy: np.ndarray) -> np.ndarray:
    """Pure-NumPy ear-clipping triangulation for a simple CCW 2D polygon ring. Returns ``(T, 3, 2)``."""
    pts = np.asarray(ring_xy, dtype=np.float64)
    if len(pts) < 3:
        return np.zeros((0, 3, 2), dtype=np.float64)
    # Ensure CCW
    area2 = float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
    if area2 < 0:
        pts = pts[::-1].copy()
    idx = list(range(len(pts)))
    tris = []

    def _point_in_tri(p, a, b, c):
        v0, v1, v2 = c - a, b - a, p - a
        d00, d01, d02 = float(v0 @ v0), float(v0 @ v1), float(v0 @ v2)
        d11, d12 = float(v1 @ v1), float(v1 @ v2)
        denom = d00 * d11 - d01 * d01
        if abs(denom) < 1e-15:
            return False
        u = (d11 * d02 - d01 * d12) / denom
        v = (d00 * d12 - d01 * d02) / denom
        return u >= -1e-9 and v >= -1e-9 and (u + v) <= 1.0 + 1e-9

    guard = len(idx) * len(idx) + 16
    while len(idx) > 3 and guard > 0:
        guard -= 1
        ear_found = False
        n = len(idx)
        for k in range(n):
            ia, ib, ic = idx[(k - 1) % n], idx[k], idx[(k + 1) % n]
            a, b, c = pts[ia], pts[ib], pts[ic]
            cross = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
            if cross <= 1e-12:
                continue
            inside = False
            for j in idx:
                if j in (ia, ib, ic):
                    continue
                if _point_in_tri(pts[j], a, b, c):
                    inside = True
                    break
            if not inside:
                tris.append((a, b, c))
                del idx[k]
                ear_found = True
                break
        if not ear_found:
            break
    if len(idx) == 3:
        tris.append((pts[idx[0]], pts[idx[1]], pts[idx[2]]))
    if not tris:
        return np.zeros((0, 3, 2), dtype=np.float64)
    return np.asarray(tris, dtype=np.float64)


def triangulate_polygon_2d(poly: Polygon) -> tuple[np.ndarray, np.ndarray]:
    """Triangulate a 2D Shapely ``Polygon`` (respecting holes) into indexed ``(verts_2d, faces)``."""
    if poly is None or poly.is_empty or poly.area < 1e-7:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    poly = orient(poly, 1.0)
    tri_coords = None
    if hasattr(shapely, "constrained_delaunay_triangles"):
        try:
            parts = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
            if len(parts):
                t = shapely.get_coordinates(parts).reshape(len(parts), 4, 2)[:, :3]
                # Keep only triangles strictly inside the polygon (safety check for degenerate holes)
                e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
                areas = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
                good = areas > 1e-9
                t = t[good]
                if len(t):
                    cw = (e1[good, 0] * e2[good, 1] - e1[good, 1] * e2[good, 0]) < 0
                    t[cw] = t[cw][:, ::-1]
                    tri_coords = t
        except Exception:
            tri_coords = None

    if tri_coords is None or len(tri_coords) == 0:
        if not poly.interiors:
            tri_coords = _ear_clip_simple(np.asarray(poly.exterior.coords)[:-1, :2])
        else:
            return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    if len(tri_coords) == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)

    nt = len(tri_coords)
    verts_2d = tri_coords.reshape(nt * 3, 2)
    faces = np.arange(nt * 3, dtype=np.int64).reshape(nt, 3)
    return verts_2d, faces


def slice_mesh_to_polygons(
    vertices: np.ndarray,
    faces: np.ndarray,
    origin,
    normal,
    *,
    snap: float = 1e-4,
    min_area: float = 1e-5,
) -> list[Polygon]:
    """Slice one closed solid triangle mesh against ``(origin, normal)`` into 2D planar polygons."""
    seg_a, seg_b = slice_mesh_segments_2d(vertices, faces, origin, normal)
    if len(seg_a) == 0:
        return []
    loops = chain_segments_to_loops(seg_a, seg_b, snap=snap)
    if not loops:
        return []
    return loops_to_polygons(loops, min_area=min_area)


def compute_section_fill_mesh(
    meshes: list[tuple[np.ndarray, np.ndarray]],
    origin,
    normal,
    *,
    offset: float = DEFAULT_FILL_OFFSET,
    snap: float = 1e-4,
    min_area: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Slice a list of closed solid ``(V, F)`` meshes and build a merged 3D poche fill cap mesh.

    Parameters
    ----------
    meshes : list[(V, F)]
        Closed solid triangle meshes (e.g. building walls, building solids, pitched roofs).
    origin, normal : array-like (3,)
        Section plane origin and normal pointing toward the *kept* half-space.
    offset : float
        Small shift along ``+normal`` (kept side) to prevent Z-fighting and self-clipping.

    Returns
    -------
    verts_3d : (N, 3) float64
        3D vertices of the triangulated fill caps.
    faces : (M, 3) int64
        Triangle indices oriented to face ``-normal`` (visible from the cut side).
    boundary_loops_3d : list[(L, 3) float64]
        Closed 3D boundary polylines (outer rings and holes) for crisp architectural section edges.
    """
    empty_v = np.zeros((0, 3), dtype=np.float64)
    empty_f = np.zeros((0, 3), dtype=np.int64)
    if not meshes:
        return empty_v, empty_f, []

    o = np.asarray(origin, dtype=np.float64).reshape(-1)[:3]
    u, v, n = plane_basis(normal)
    base = o + n * float(offset)

    all_polys: list[Polygon] = []
    for V, F in meshes:
        all_polys.extend(slice_mesh_to_polygons(V, F, o, n, snap=snap, min_area=min_area))
    if not all_polys:
        return empty_v, empty_f, []

    merged = unary_union(all_polys)
    if not merged.is_valid:
        merged = merged.buffer(0)
    final_polys = _extract_polygons(merged, min_area=min_area)
    if not final_polys:
        return empty_v, empty_f, []

    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    loops_3d: list[np.ndarray] = []
    v_offset = 0

    def _lift(xy: np.ndarray) -> np.ndarray:
        return base[None, :] + xy[:, 0:1] * u[None, :] + xy[:, 1:2] * v[None, :]

    for poly in final_polys:
        v2, f2 = triangulate_polygon_2d(poly)
        if len(f2):
            v3 = _lift(v2)
            # Flip winding so cap faces -normal (toward the viewer on the cut side)
            f3 = f2[:, ::-1].copy() + v_offset
            verts_list.append(v3)
            faces_list.append(f3)
            v_offset += len(v3)
        for ring in [poly.exterior, *poly.interiors]:
            rc = np.asarray(ring.coords, dtype=np.float64)[:, :2]
            if len(rc) >= 4:
                loops_3d.append(_lift(rc))

    if not verts_list:
        return empty_v, empty_f, loops_3d
    return np.vstack(verts_list), np.vstack(faces_list).astype(np.int64), loops_3d


# =========================================================================== project mesh extraction
def _building_solid_parts(b) -> list[tuple[np.ndarray, np.ndarray]]:
    """Extract separate closed solid ``(V, F)`` blocks for one Building (walls/solid + pitched roof)."""
    from .outlines import _triangulate

    parts: list[tuple[np.ndarray, np.ndarray]] = []
    if getattr(b, "solid", None) is not None:
        v, f, _owner = b.solid.triangles()
        if len(f):
            parts.append((np.asarray(v, dtype=np.float64), np.asarray(f, dtype=np.int64)))
    elif getattr(b, "polygon", None) is not None and not b.polygon.is_empty:
        poly = orient(b.polygon, 1.0)
        z0, z1 = float(b.base_z), float(b.roof_z)
        if z1 > z0 + 1e-6:
            V_list, F_list = [], []
            v_base = 0
            for ring in [poly.exterior, *poly.interiors]:
                p = np.asarray(ring.coords, dtype=np.float64)[:-1, :2]
                if len(p) < 3:
                    continue
                q = np.roll(p, -1, axis=0)
                n_e = len(p)
                quads = np.stack([
                    np.column_stack([p, np.full(n_e, z0)]),
                    np.column_stack([q, np.full(n_e, z0)]),
                    np.column_stack([q, np.full(n_e, z1)]),
                    np.column_stack([p, np.full(n_e, z1)]),
                ], axis=1).reshape(-1, 3)
                idx = 4 * np.arange(n_e, dtype=np.int64)
                faces = np.vstack([
                    np.column_stack([idx, idx + 1, idx + 2]),
                    np.column_stack([idx, idx + 2, idx + 3]),
                ]) + v_base
                V_list.append(quads)
                F_list.append(faces)
                v_base += len(quads)
            tri = _triangulate(poly)
            if len(tri):
                nt = len(tri)
                t_idx = np.arange(nt * 3, dtype=np.int64).reshape(nt, 3)
                roof_v = np.column_stack([tri.reshape(-1, 2), np.full(nt * 3, z1)])
                V_list.append(roof_v)
                F_list.append(t_idx + v_base)
                v_base += len(roof_v)
                floor_v = np.column_stack([tri.reshape(-1, 2), np.full(nt * 3, z0)])
                V_list.append(floor_v)
                F_list.append(t_idx[:, ::-1].copy() + v_base)
                v_base += len(floor_v)
            if V_list:
                parts.append((np.vstack(V_list), np.vstack(F_list)))

    roof = getattr(b, "roof", None)
    if roof is not None and getattr(roof, "solid", None) is not None:
        rv, rf, _ro = roof.solid.triangles()
        if len(rf):
            parts.append((np.asarray(rv, dtype=np.float64), np.asarray(rf, dtype=np.int64)))
    return parts


def project_solid_meshes(project, *, hidden_bids=()) -> list[tuple[np.ndarray, np.ndarray]]:
    """Collect closed solid building/wall/roof meshes from *project*, skipping hidden buildings/layers."""
    hidden_set = set(hidden_bids or ())
    hidden_layers = {lay.name for lay in getattr(project, "layers", ()) if not getattr(lay, "visible", True)}
    meshes: list[tuple[np.ndarray, np.ndarray]] = []
    if hidden_layers and getattr(project, "groups", None):  # what is in groups on hidden tags
        hidden_set |= group_tags.flagged(project, hidden_layers)[0]
    for b in getattr(project, "buildings", ()):
        if b.id in hidden_set or getattr(b, "layer", "0") in hidden_layers:
            continue
        meshes.extend(_building_solid_parts(b))
    return meshes


def project_section_fill(
    project,
    origin,
    normal,
    *,
    hidden_bids=(),
    offset: float = DEFAULT_FILL_OFFSET,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Compute the 3D solid poche fill cap mesh for *project* sliced by ``(origin, normal)``."""
    meshes = project_solid_meshes(project, hidden_bids=hidden_bids)
    return compute_section_fill_mesh(meshes, origin, normal, offset=offset)


# =========================================================================== callout auto-measurements & leader arrows
def _solid_face_area(solid, face_idx: int) -> float:
    from .solid import _newell

    loops = solid.faces[face_idx]
    outer = 0.5 * float(np.linalg.norm(_newell(solid.vertices[loops[0]])))
    holes = sum(0.5 * float(np.linalg.norm(_newell(solid.vertices[h]))) for h in loops[1:])
    return max(0.0, outer - holes)


def _solid_edges(solid) -> list[tuple[np.ndarray, np.ndarray]]:
    seen = set()
    out = []
    V = solid.vertices
    for loops in solid.faces:
        for loop in loops:
            n = len(loop)
            for k in range(n):
                ia, ib = int(loop[k]), int(loop[(k + 1) % n])
                key = (ia, ib) if ia < ib else (ib, ia)
                if key in seen:
                    continue
                seen.add(key)
                out.append((V[ia], V[ib]))
    return out


def _building_vertices_and_edges(b) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
    verts: list[np.ndarray] = []
    edges: list[tuple[np.ndarray, np.ndarray]] = []
    if getattr(b, "solid", None) is not None:
        verts.extend(np.asarray(b.solid.vertices, dtype=np.float64))
        edges.extend(_solid_edges(b.solid))
    elif getattr(b, "polygon", None) is not None and not b.polygon.is_empty:
        poly = orient(b.polygon, 1.0)
        z0, z1 = float(b.base_z), float(b.roof_z)
        for ring in [poly.exterior, *poly.interiors]:
            pts = np.asarray(ring.coords, dtype=np.float64)[:-1, :2]
            n = len(pts)
            for i in range(n):
                p0 = np.array([pts[i, 0], pts[i, 1], z0], dtype=np.float64)
                p1 = np.array([pts[i, 0], pts[i, 1], z1], dtype=np.float64)
                q0 = np.array([pts[(i + 1) % n, 0], pts[(i + 1) % n, 1], z0], dtype=np.float64)
                q1 = np.array([pts[(i + 1) % n, 0], pts[(i + 1) % n, 1], z1], dtype=np.float64)
                verts.append(p0)
                verts.append(p1)
                edges.append((p0, q0))
                edges.append((p1, q1))
                edges.append((p0, p1))
    roof = getattr(b, "roof", None)
    if roof is not None and getattr(roof, "solid", None) is not None:
        verts.extend(np.asarray(roof.solid.vertices, dtype=np.float64))
        edges.extend(_solid_edges(roof.solid))
    return verts, edges


def _closest_point_on_segment(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, float, float]:
    ab = b - a
    L2 = float(ab @ ab)
    if L2 < 1e-12:
        return a.copy(), float(np.linalg.norm(p - a)), 0.0
    t = float(np.clip(((p - a) @ ab) / L2, 0.0, 1.0))
    q = a + t * ab
    return q, float(np.linalg.norm(p - q)), math.sqrt(L2)


def _building_face_area_at(b, point: np.ndarray, normal=None, tol: float = 0.25) -> tuple[float | None, np.ndarray | None]:
    """Return ``(area_m2, face_normal)`` for the face of building *b* at *point*, or ``(None, None)``."""
    n_hint = None
    if normal is not None:
        nv = np.asarray(normal, dtype=np.float64).reshape(-1)[:3]
        ln = float(np.linalg.norm(nv))
        if ln > 1e-9:
            n_hint = nv / ln

    def _check_solid(s):
        if n_hint is not None:
            fi = s.face_at(point, n_hint, tol=tol)
            if fi is not None:
                return _solid_face_area(s, fi), np.asarray(s.normals()[fi], dtype=np.float64)
        # Fallback without normal hint: find nearest face whose plane contains point
        normals = s.normals()
        best = None
        for fi, loops in enumerate(s.faces):
            fn = normals[fi]
            v0 = s.vertices[loops[0][0]]
            dist = abs(float((point - v0) @ fn))
            if dist > tol:
                continue
            if s.face_at(point, fn, tol=tol) == fi:
                if best is None or dist < best[0]:
                    best = (dist, _solid_face_area(s, fi), np.asarray(fn, dtype=np.float64))
        return (best[1], best[2]) if best is not None else (None, None)

    # Check pitched roof piece first if present
    roof = getattr(b, "roof", None)
    if roof is not None and getattr(roof, "solid", None) is not None:
        area, fn = _check_solid(roof.solid)
        if area is not None:
            return area, fn

    if getattr(b, "solid", None) is not None:
        return _check_solid(b.solid)

    poly = getattr(b, "polygon", None)
    if poly is None or poly.is_empty:
        return None, None
    poly = orient(poly, 1.0)
    z0, z1 = float(b.base_z), float(b.roof_z)
    h = max(0.0, z1 - z0)
    pt2 = Point(float(point[0]), float(point[1]))

    # Top roof face
    if abs(float(point[2]) - z1) <= tol and (n_hint is None or n_hint[2] > 0.5):
        if poly.buffer(tol).covers(pt2):
            return float(poly.area), np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Bottom floor face
    if abs(float(point[2]) - z0) <= tol and (n_hint is not None and n_hint[2] < -0.5):
        if poly.buffer(tol).covers(pt2):
            return float(poly.area), np.array([0.0, 0.0, -1.0], dtype=np.float64)
    # Vertical wall faces
    if z0 - tol <= float(point[2]) <= z1 + tol:
        best_wall = None
        for ring_idx, ring in enumerate([poly.exterior, *poly.interiors]):
            pts = np.asarray(ring.coords, dtype=np.float64)[:-1, :2]
            for i in range(len(pts)):
                p0, p1 = pts[i], pts[(i + 1) % len(pts)]
                d = p1 - p0
                L = float(np.hypot(d[0], d[1]))
                if L < 1e-9:
                    continue
                # For CCW exterior ring, outward normal is (dy, -dx)/L; for CW interior ring, same formula points into hole
                wn = np.array([d[1] / L, -d[0] / L, 0.0], dtype=np.float64)
                if n_hint is not None and float(wn @ n_hint) < 0.35:
                    continue
                t = float(np.clip(((point[:2] - p0) @ d) / (L * L), 0.0, 1.0))
                proj = p0 + t * d
                dist = float(np.hypot(point[0] - proj[0], point[1] - proj[1]))
                if dist <= tol and (best_wall is None or dist < best_wall[0]):
                    best_wall = (dist, L * h, wn)
        if best_wall is not None:
            return best_wall[1], best_wall[2]
    return None, None


def inspect_callout_target(
    project,
    point,
    *,
    bid: int | None = None,
    normal=None,
    snap_kind: str | None = None,
    vertex_tol: float = 0.18,
    edge_tol: float = 0.18,
) -> dict:
    """Inspect a 3D click point on *project* and compute SketchUp-style callout auto-measurement text.

    Priority (matching SketchUp's Text Callout tool):
    1. **Vertex / Corner** -> ``auto_kind="vertex"``, text ``"x.xx, y.yy, z.zz m"``
    2. **Building Edge** -> ``auto_kind="edge"``, text ``"L.LL m"``
    3. **Building Face** -> ``auto_kind="face"``, text ``"A.AA m²"``
    4. **Empty space / Ground** -> ``auto_kind="note"``, text ``""``
    """
    pt = np.asarray(point, dtype=np.float64).reshape(-1)[:3]
    n_out = None
    if normal is not None:
        nv = np.asarray(normal, dtype=np.float64).reshape(-1)[:3]
        if float(np.linalg.norm(nv)) > 1e-9:
            n_out = nv / float(np.linalg.norm(nv))

    hidden_layers = {lay.name for lay in getattr(project, "layers", ()) if not getattr(lay, "visible", True)}
    candidates = []
    if bid is not None:
        b = project.building(bid)
        if b is not None:
            candidates = [b]
    else:
        inside = group_tags.flagged(project, hidden_layers)[0] if getattr(project, "groups", None) else set()
        candidates = [b for b in getattr(project, "buildings", ())
                      if getattr(b, "layer", "0") not in hidden_layers and b.id not in inside]

    if not candidates:
        return {
            "auto_kind": "note",
            "anchor": pt.tolist(),
            "text": "",
            "value": None,
            "normal": (n_out if n_out is not None else np.array([0.0, 0.0, 1.0])).tolist(),
            "owner": None,
        }

    # 1. Vertex / Corner check
    best_v = None
    for b in candidates:
        verts, _edges = _building_vertices_and_edges(b)
        for v in verts:
            d = float(np.linalg.norm(pt - v))
            if d <= vertex_tol and (best_v is None or d < best_v[0]):
                best_v = (d, v, b)
    if best_v is not None and snap_kind not in ("on_face",):
        _d, v, b = best_v
        vn = n_out if n_out is not None else np.array([0.0, 0.0, 1.0])
        return {
            "auto_kind": "vertex",
            "anchor": [float(v[0]), float(v[1]), float(v[2])],
            "text": f"{v[0]:.2f}, {v[1]:.2f}, {v[2]:.2f} m",
            "value": (float(v[0]), float(v[1]), float(v[2])),
            "normal": vn.tolist(),
            "owner": ["b", int(b.id)],
        }

    # 2. Edge check
    best_e = None
    for b in candidates:
        _verts, edges = _building_vertices_and_edges(b)
        for a, e_b in edges:
            q, d, L = _closest_point_on_segment(pt, a, e_b)
            if L > 1e-6 and d <= edge_tol and (best_e is None or d < best_e[0]):
                best_e = (d, q, L, b)
    if best_e is not None and snap_kind not in ("on_face",):
        _d, q, L, b = best_e
        en = n_out if n_out is not None else np.array([0.0, 0.0, 1.0])
        return {
            "auto_kind": "edge",
            "anchor": [float(q[0]), float(q[1]), float(q[2])],
            "text": f"{L:.2f} m",
            "value": float(L),
            "normal": en.tolist(),
            "owner": ["b", int(b.id)],
        }

    # 3. Face check
    for b in candidates:
        area, fn = _building_face_area_at(b, pt, normal=n_out, tol=max(0.25, edge_tol))
        if area is not None and area > 1e-6:
            return {
                "auto_kind": "face",
                "anchor": [float(pt[0]), float(pt[1]), float(pt[2])],
                "text": f"{area:.2f} m²",
                "value": float(area),
                "normal": (fn if fn is not None else np.array([0.0, 0.0, 1.0])).tolist(),
                "owner": ["b", int(b.id)],
            }

    return {
        "auto_kind": "note",
        "anchor": pt.tolist(),
        "text": "",
        "value": None,
        "normal": (n_out if n_out is not None else np.array([0.0, 0.0, 1.0])).tolist(),
        "owner": None,
    }


def default_leader_end(anchor, normal=None, *, length: float = 2.0) -> np.ndarray:
    """Compute a sensible default 3D leader endpoint offset outward and slightly upward from *anchor*."""
    a = np.asarray(anchor, dtype=np.float64).reshape(-1)[:3]
    if normal is not None:
        d = np.asarray(normal, dtype=np.float64).reshape(-1)[:3]
        ln = float(np.linalg.norm(d))
        d = d / ln if ln > 1e-9 else np.array([0.6, -0.6, 0.8], dtype=np.float64)
    else:
        d = np.array([0.6, -0.6, 0.8], dtype=np.float64)
    # Add slight upward tilt so horizontal wall leaders don't sit flat on the wall plane
    if abs(d[2]) < 0.85:
        d = d + np.array([0.0, 0.0, 0.55], dtype=np.float64)
    else:
        d = d + np.array([0.45, -0.45, 0.0], dtype=np.float64)
    d = d / max(float(np.linalg.norm(d)), 1e-12)
    return a + d * float(length)


def build_leader_arrowhead(
    anchor,
    leader_end,
    *,
    head_len: float | None = None,
    head_width: float | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Build a crisp 3D pyramid arrowhead ``(verts, faces)`` with its tip at *anchor* pointing along the leader."""
    a = np.asarray(anchor, dtype=np.float64).reshape(-1)[:3]
    b = np.asarray(leader_end, dtype=np.float64).reshape(-1)[:3]
    vec = b - a
    L = float(np.linalg.norm(vec))
    if L < 1e-6:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0, 3), dtype=np.int64)
    d = vec / L  # points from anchor toward leader_end
    hlen = min(0.32, L * 0.28) if head_len is None else min(float(head_len), L * 0.45)
    hw = hlen * 0.36 if head_width is None else float(head_width)
    u, v, _n = plane_basis(d)
    base_c = a + d * hlen
    # 4-sided slender architectural arrowhead pyramid (tip at index 0)
    verts = np.array([
        a,
        base_c + u * hw,
        base_c + v * hw,
        base_c - u * hw,
        base_c - v * hw,
    ], dtype=np.float64)
    faces = np.array([
        [0, 1, 2],
        [0, 2, 3],
        [0, 3, 4],
        [0, 4, 1],
        [1, 4, 3],
        [1, 3, 2],
    ], dtype=np.int64)
    return verts, faces
