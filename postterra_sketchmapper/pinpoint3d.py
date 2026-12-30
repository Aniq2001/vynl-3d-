"""SketchUp-style 3D Inference Pinpoint Snap Engine (pure 3D geometry + NumPy, zero Qt/VTK/AI).

Extracts exact 3D snap targets (endpoints, edge midpoints, 3D edges, face/roof/circle centers,
guide points, and 3D guide/edge intersections) from a :class:`Project`, and resolves the highest-priority
SketchUp inference hit near a cursor ray or screen coordinate:

1. ``endpoint`` (green ``#22c55e``)
2. ``midpoint`` (cyan ``#06b6d4``)
3. ``guide`` (magenta ``#d946ef``)
4. ``intersection`` (dark ``#111827``)
5. ``center`` (sky blue ``#0284c7``)
6. ``on_edge`` (red ``#ef4444``)
7. ``on_face`` (blue ``#2563eb``)

Works both in screen-space pixel mode (given a ``world_to_screen(pts_Nx3)`` projector + ``cursor_xy``)
and in pure 3D ray/world-distance mode (for headless tests and non-GUI geometry calls).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

PINPOINT_COLORS: dict[str, str] = {
    "endpoint": "#22c55e",      # green
    "midpoint": "#06b6d4",      # cyan
    "intersection": "#111827",  # black / dark
    "center": "#0284c7",        # sky blue
    "on_edge": "#ef4444",       # red
    "on_face": "#2563eb",       # blue
    "guide": "#d946ef",         # magenta
}

PINPOINT_LABELS: dict[str, str] = {
    "endpoint": "Endpoint",
    "midpoint": "Midpoint",
    "intersection": "Intersection",
    "center": "Center",
    "on_edge": "On Edge",
    "on_face": "On Face",
    "guide": "Guide Point",
}

MODEL_MESH_VERTEX_LIMIT = 2000
GUIDE_SNAP_REACH = 200.0
_EDGE_MIN_LEN = 1e-6
_INTERSECT_3D_TOL = 1e-3
_COPLANAR_DOT = 0.99985  # ~1.0 deg: filter flat triangulation diagonals on clean imported meshes
_SCREEN_DEPTH_TIE_PX = 3.0  # prefer nearer-to-camera point when two hits are within ~3 px of each other

_EMPTY_PTS = np.zeros((0, 3), dtype=np.float64)


def _empty_pts() -> np.ndarray:
    return np.zeros((0, 3), dtype=np.float64)


@dataclass(frozen=True)
class PinpointHit:
    """Resolved 3D inference pinpoint snap."""

    point: np.ndarray            # exact 3D coordinate (3,) float64
    kind: str                    # "endpoint"|"midpoint"|"intersection"|"center"|"on_edge"|"on_face"|"guide"
    label: str                   # "Endpoint"|"Midpoint"|"Intersection"|"Center"|"On Edge"|"On Face"|"Guide Point"
    color: str                   # SketchUp hex color
    screen_dist_px: float        # distance in screen pixels (or world metres when no projector)
    owner_key: tuple | None = None
    along: np.ndarray | None = None  # "on_edge": from one end of that edge to the other


@dataclass
class SceneSnap3D:
    """Pre-extracted 3D snap targets for an entire scene."""

    endpoints: np.ndarray = field(default_factory=_empty_pts)      # (N, 3) float64
    midpoints: np.ndarray = field(default_factory=_empty_pts)      # (M, 3) float64
    edges_a: np.ndarray = field(default_factory=_empty_pts)        # (E, 3) float64
    edges_b: np.ndarray = field(default_factory=_empty_pts)        # (E, 3) float64
    centers: np.ndarray = field(default_factory=_empty_pts)        # (C, 3) float64
    guide_pts: np.ndarray = field(default_factory=_empty_pts)      # (G, 3) float64
    intersections: np.ndarray = field(default_factory=_empty_pts)  # (I, 3) float64
    endpoint_owners: tuple = ()
    midpoint_owners: tuple = ()
    edge_owners: tuple = ()
    center_owners: tuple = ()
    guide_owners: tuple = ()
    detailed: tuple = ()  # owners of the models of many points: here only as their boxes (model_snap.near_scene)
    detailed_boxes: np.ndarray = field(default_factory=lambda: np.zeros((0, 8, 3)))  # (D, 8, 3) their corners


# --------------------------------------------------------------------------- geometry helpers
def _as_vec3(v) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    if len(arr) == 2:
        return np.array([arr[0], arr[1], 0.0], dtype=np.float64)
    return arr[:3].astype(np.float64, copy=True)


def _unit3(v) -> np.ndarray:
    vec = _as_vec3(v)
    n = float(np.linalg.norm(vec))
    if not math.isfinite(n) or n < 1e-12:
        return np.array([0.0, 0.0, -1.0], dtype=np.float64)
    return vec / n


def _dedup_points(
    pts_list: list[np.ndarray],
    owners_list: list[tuple | None],
    quant: float = 1e-5,
) -> tuple[np.ndarray, tuple]:
    """Deduplicate 3D points within *quant* m while preserving exact first float64 coordinates."""
    if not pts_list:
        return _empty_pts(), ()
    pts = np.vstack(pts_list).astype(np.float64, copy=False).reshape(-1, 3)
    if len(pts) == 0:
        return _empty_pts(), ()
    finite = np.all(np.isfinite(pts), axis=1)
    if not np.all(finite):
        pts = pts[finite]
        owners_list = [o for o, ok in zip(owners_list, finite) if ok]
    if len(pts) == 0:
        return _empty_pts(), ()
    inv_q = 1.0 / float(quant)
    keys = np.round(pts * inv_q).astype(np.int64)
    # np.unique returns lexicographically sorted first indices; preserve deterministic order
    _, first_idx = np.unique(keys, axis=0, return_index=True)
    first_idx.sort()
    out_pts = np.ascontiguousarray(pts[first_idx], dtype=np.float64)
    out_owners = tuple(owners_list[i] for i in first_idx) if len(owners_list) == len(pts) else ()
    return out_pts, out_owners


def _dedup_edges(
    a_list: list[np.ndarray],
    b_list: list[np.ndarray],
    owners_list: list[tuple | None],
    quant: float = 1e-5,
) -> tuple[np.ndarray, np.ndarray, tuple]:
    """Deduplicate undirected 3D segments and drop degenerate zero-length edges."""
    if not a_list:
        return _empty_pts(), _empty_pts(), ()
    A = np.vstack(a_list).astype(np.float64, copy=False).reshape(-1, 3)
    B = np.vstack(b_list).astype(np.float64, copy=False).reshape(-1, 3)
    if len(A) == 0:
        return _empty_pts(), _empty_pts(), ()
    valid = (
        np.all(np.isfinite(A), axis=1)
        & np.all(np.isfinite(B), axis=1)
        & (np.linalg.norm(B - A, axis=1) > _EDGE_MIN_LEN)
    )
    if not np.all(valid):
        A = A[valid]
        B = B[valid]
        owners_list = [o for o, ok in zip(owners_list, valid) if ok]
    if len(A) == 0:
        return _empty_pts(), _empty_pts(), ()
    inv_q = 1.0 / float(quant)
    ka = np.round(A * inv_q).astype(np.int64)
    kb = np.round(B * inv_q).astype(np.int64)
    # Canonical undirected key: smaller endpoint first lexicographically
    swap = (
        (ka[:, 0] > kb[:, 0])
        | ((ka[:, 0] == kb[:, 0]) & (ka[:, 1] > kb[:, 1]))
        | ((ka[:, 0] == kb[:, 0]) & (ka[:, 1] == kb[:, 1]) & (ka[:, 2] > kb[:, 2]))
    )
    k0 = np.where(swap[:, None], kb, ka)
    k1 = np.where(swap[:, None], ka, kb)
    ekey = np.hstack([k0, k1])
    _, first_idx = np.unique(ekey, axis=0, return_index=True)
    first_idx.sort()
    out_a = np.ascontiguousarray(A[first_idx], dtype=np.float64)
    out_b = np.ascontiguousarray(B[first_idx], dtype=np.float64)
    out_owners = tuple(owners_list[i] for i in first_idx) if len(owners_list) == len(A) else ()
    return out_a, out_b, out_owners


def _face_centroid_3d(ring: np.ndarray) -> np.ndarray | None:
    """Area-weighted 3D centroid of a planar face outer ring (equals vertex mean for rectangles & circles)."""
    n = len(ring)
    if n < 3:
        return None
    if n <= 4:
        return ring.mean(axis=0)
    # Compute planar normal via Newell's method, project onto face plane for exact polygon centroid
    nxt = np.concatenate([ring[1:], ring[:1]], axis=0)
    normal = np.array([
        np.sum((ring[:, 1] - nxt[:, 1]) * (ring[:, 2] + nxt[:, 2])),
        np.sum((ring[:, 2] - nxt[:, 2]) * (ring[:, 0] + nxt[:, 0])),
        np.sum((ring[:, 0] - nxt[:, 0]) * (ring[:, 1] + nxt[:, 1])),
    ], dtype=np.float64)
    nlen = float(np.linalg.norm(normal))
    if nlen < 1e-12:
        return ring.mean(axis=0)
    nh = normal / nlen
    if abs(nh[2]) < 0.99:
        u = np.array([-nh[1], nh[0], 0.0], dtype=np.float64)
    else:
        u = np.array([1.0, 0.0, 0.0], dtype=np.float64) - nh * nh[0]
    u /= max(float(np.linalg.norm(u)), 1e-12)
    v = np.cross(nh, u)
    origin = ring[0]
    rel = ring - origin
    x = rel @ u
    y = rel @ v
    x1 = np.roll(x, -1)
    y1 = np.roll(y, -1)
    cross = x * y1 - x1 * y
    area2 = float(np.sum(cross))
    if abs(area2) < 1e-12:
        return ring.mean(axis=0)
    cx = float(np.sum((x + x1) * cross)) / (3.0 * area2)
    cy = float(np.sum((y + y1) * cross)) / (3.0 * area2)
    return origin + cx * u + cy * v


def _box_corners_and_edges(lo: np.ndarray, hi: np.ndarray, matrix: np.ndarray | None = None):
    """Return (8 corners, 12 edges_a, 12 edges_b, 1 center) for a local/world AABB."""
    x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
    x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
    corners = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64)
    if matrix is not None:
        m = np.asarray(matrix, dtype=np.float64)
        corners = corners @ m[:3, :3].T + m[:3, 3]
    idx_a = np.array([0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3], dtype=np.int64)
    idx_b = np.array([1, 2, 3, 0, 5, 6, 7, 4, 4, 5, 6, 7], dtype=np.int64)
    center = corners.mean(axis=0).reshape(1, 3)
    return corners, corners[idx_a], corners[idx_b], center


def _is_detailed(m) -> bool:
    """Too many points to have them all in the scene: the models under the mouse give theirs (model_snap.py)."""
    return sum(len(getattr(p, "vertices", ())) for p in getattr(m, "parts", None) or ()) > MODEL_MESH_VERTEX_LIMIT


def _extract_model_snap(m, owner: tuple):
    """Extract (endpoints, edges_a, edges_b, centers) for a ModelObject with smart huge-mesh cap."""
    parts = getattr(m, "parts", None) or ()
    n_verts = sum(len(getattr(p, "vertices", ())) for p in parts)
    if n_verts == 0:
        lo, hi = m.bounds()
        return _box_corners_and_edges(lo, hi)

    if n_verts > MODEL_MESH_VERTEX_LIMIT:
        # Oriented bounding corners from local parts transformed by model.matrix (instant even for 500k-tri scans)
        local_pts = [np.asarray(p.vertices, dtype=np.float64).reshape(-1, 3) for p in parts if len(p.vertices)]
        if local_pts:
            all_local = np.vstack(local_pts)
            return _box_corners_and_edges(all_local.min(axis=0), all_local.max(axis=0), matrix=m.matrix)
        lo, hi = m.bounds()
        return _box_corners_and_edges(lo, hi)

    V, F = m.world_mesh()
    V = np.asarray(V, dtype=np.float64).reshape(-1, 3)
    F = np.asarray(F, dtype=np.int64).reshape(-1, 3)
    if len(V) == 0:
        return _empty_pts(), _empty_pts(), _empty_pts(), _empty_pts()
    if len(F) == 0:
        return V, _empty_pts(), _empty_pts(), V.mean(axis=0).reshape(1, 3)

    # Weld identical vertices (e.g. split normals on imported cubes/images) so adjacency works cleanly
    keys = np.round(V * 1e5).astype(np.int64)
    _, uniq_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    Vw = V[uniq_idx]
    Fw = inv[F]
    # Drop degenerate triangles
    ok_tri = (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 2] != Fw[:, 0])
    Fw = Fw[ok_tri]
    if len(Fw) == 0:
        return Vw, _empty_pts(), _empty_pts(), Vw.mean(axis=0).reshape(1, 3)

    # Compute unit triangle normals to suppress coplanar interior triangulation diagonals
    e1 = Vw[Fw[:, 1]] - Vw[Fw[:, 0]]
    e2 = Vw[Fw[:, 2]] - Vw[Fw[:, 0]]
    fn = np.cross(e1, e2)
    fn_len = np.linalg.norm(fn, axis=1)
    valid_n = fn_len > 1e-12
    fn[valid_n] /= fn_len[valid_n, None]
    fn[~valid_n] = 0.0

    # Collect undirected triangle edges -> incident face normals
    edge_faces: dict[tuple[int, int], list[int]] = {}
    for fi in range(len(Fw)):
        i0, i1, i2 = int(Fw[fi, 0]), int(Fw[fi, 1]), int(Fw[fi, 2])
        for a, b in ((i0, i1), (i1, i2), (i2, i0)):
            ek = (a, b) if a < b else (b, a)
            edge_faces.setdefault(ek, []).append(fi)

    feat_edges = []
    for (a, b), fis in edge_faces.items():
        if len(fis) == 1:
            feat_edges.append((a, b))  # boundary edge
        elif len(fis) > 2:
            feat_edges.append((a, b))  # non-manifold crease
        else:
            f0, f1 = fis[0], fis[1]
            if float(np.dot(fn[f0], fn[f1])) < _COPLANAR_DOT:
                feat_edges.append((a, b))

    if feat_edges:
        E = np.asarray(feat_edges, dtype=np.int64).reshape(-1, 2)
        used_v = np.unique(E)
        endpoints = Vw[used_v]
        ea, eb = Vw[E[:, 0]], Vw[E[:, 1]]
    else:
        # Smooth closed mesh (e.g. sphere): keep vertices and bounding center
        endpoints = Vw
        ea, eb = _empty_pts(), _empty_pts()

    lo, hi = Vw.min(axis=0), Vw.max(axis=0)
    center = (0.5 * (lo + hi)).reshape(1, 3)
    if bool(np.all(np.abs(fn @ fn[int(np.argmax(fn_len))]) > _COPLANAR_DOT)):
        # a flat face: its own middle, not its box's (a triangle's box has its middle on the side or past it)
        center = np.average(Vw[Fw].mean(axis=1), axis=0, weights=fn_len).reshape(1, 3)
    return endpoints, ea, eb, center


def _segment_segment_intersection_3d(
    a0: np.ndarray,
    a1: np.ndarray,
    b0: np.ndarray,
    b1: np.ndarray,
    tol: float = _INTERSECT_3D_TOL,
    interior_only: bool = False,
) -> np.ndarray | None:
    """Return exact 3D crossing point if segments a0-a1 and b0-b1 come within *tol* metres, else None."""
    u = a1 - a0
    v = b1 - b0
    w = a0 - b0
    a = float(np.dot(u, u))
    b = float(np.dot(u, v))
    c = float(np.dot(v, v))
    if a < 1e-12 or c < 1e-12:
        return None
    denom = a * c - b * b
    # Reject nearly parallel segments
    if denom <= 1e-10 * a * c:
        return None
    d = float(np.dot(u, w))
    e = float(np.dot(v, w))
    s = (b * e - c * d) / denom
    t = (a * e - b * d) / denom
    eps = 1e-4 if interior_only else -1e-6
    hi = 1.0 - 1e-4 if interior_only else 1.0 + 1e-6
    if s < eps or s > hi or t < eps or t > hi:
        return None
    s = min(1.0, max(0.0, s))
    t = min(1.0, max(0.0, t))
    pa = a0 + s * u
    pb = b0 + t * v
    if float(np.linalg.norm(pa - pb)) <= tol:
        return 0.5 * (pa + pb)
    return None


def _guide_intersections_3d(
    guide_a: np.ndarray,
    guide_b: np.ndarray,
    edge_a: np.ndarray,
    edge_b: np.ndarray,
    tol: float = _INTERSECT_3D_TOL,
) -> np.ndarray:
    """Compute exact 3D intersections of guide lines with each other and with scene edges."""
    hits: list[np.ndarray] = []
    ng = len(guide_a)
    if ng == 0:
        return _empty_pts()

    # Guide x Guide
    for i in range(ng):
        for j in range(i + 1, ng):
            pt = _segment_segment_intersection_3d(guide_a[i], guide_b[i], guide_a[j], guide_b[j], tol=tol)
            if pt is not None:
                hits.append(pt)

    # Guide x Scene Edge (vectorized per guide line)
    if len(edge_a):
        v = edge_b - edge_a                     # (E, 3)
        c = np.einsum("ij,ij->i", v, v)         # (E,)
        valid_e = c > 1e-12
        for i in range(ng):
            a0 = guide_a[i]
            u = guide_b[i] - a0
            a = float(np.dot(u, u))
            if a < 1e-12:
                continue
            w = a0 - edge_a                     # (E, 3)
            b = v @ u                           # (E,)
            denom = a * c - b * b
            ok = valid_e & (denom > 1e-10 * a * c)
            if not np.any(ok):
                continue
            idx = np.nonzero(ok)[0]
            b_k = b[idx]
            c_k = c[idx]
            den_k = denom[idx]
            w_k = w[idx]
            v_k = v[idx]
            d_k = w_k @ u
            e_k = np.einsum("ij,ij->i", v_k, w_k)
            s_k = (b_k * e_k - c_k * d_k) / den_k
            t_k = (a * e_k - b_k * d_k) / den_k
            in_bounds = (s_k >= -1e-6) & (s_k <= 1.0 + 1e-6) & (t_k >= -1e-6) & (t_k <= 1.0 + 1e-6)
            if not np.any(in_bounds):
                continue
            sel = np.nonzero(in_bounds)[0]
            s_sel = np.clip(s_k[sel], 0.0, 1.0)
            t_sel = np.clip(t_k[sel], 0.0, 1.0)
            pa = a0 + s_sel[:, None] * u[None, :]
            pb = edge_a[idx[sel]] + t_sel[:, None] * v_k[sel]
            dist = np.linalg.norm(pa - pb, axis=1)
            close = dist <= tol
            if np.any(close):
                mid = 0.5 * (pa[close] + pb[close])
                for row in mid:
                    hits.append(row)

    if not hits:
        return _empty_pts()
    pts, _ = _dedup_points([np.asarray(hits, dtype=np.float64)], [None] * len(hits))
    return pts


# --------------------------------------------------------------------------- scene extraction
def _is_flat_ground_model(m) -> bool:
    """True when *m* is a flat ground photo (GeoTIFF / image) or map ground plate."""
    if m is None:
        return False
    if str(getattr(m, "source", "") or "").startswith("map-photo:"):
        return True
    parts = getattr(m, "parts", None)
    if not parts or len(parts) != 1:
        return False
    p = parts[0]
    if getattr(p, "name", "") != "photo" or getattr(p, "image", None) is None:
        return False
    verts = np.asarray(getattr(p, "vertices", ()), dtype=np.float64)
    faces = np.asarray(getattr(p, "faces", ()), dtype=np.int64)
    if verts.shape != (4, 3) or len(faces) != 2:
        return False
    if not np.all(np.isfinite(verts)):
        return False
    return float(np.max(np.abs(verts[:, 2]))) <= 1e-3


def extract_scene_snap_3d(project, hidden_bids=(), hidden_mids=()) -> SceneSnap3D:
    """Extract all 3D pinpoint snap targets from *project* (buildings, roofs, models, guides)."""
    from .roofs import whole

    if project is None:
        return SceneSnap3D()

    hb = {int(i) for i in (hidden_bids or ())}
    hm = {int(i) for i in (hidden_mids or ())}

    ep_chunks: list[np.ndarray] = []
    ep_owners: list[tuple | None] = []
    mp_chunks: list[np.ndarray] = []
    mp_owners: list[tuple | None] = []
    ea_chunks: list[np.ndarray] = []
    eb_chunks: list[np.ndarray] = []
    edge_owners: list[tuple | None] = []
    cen_chunks: list[np.ndarray] = []
    cen_owners: list[tuple | None] = []
    gp_chunks: list[np.ndarray] = []
    gp_owners: list[tuple | None] = []
    guide_ea_list: list[np.ndarray] = []
    guide_eb_list: list[np.ndarray] = []

    # 1. Buildings (walls + roofs + dormers + carved edges via roofs.whole(b))
    for b in getattr(project, "buildings", ()) or ():
        bid = getattr(b, "id", None)
        if bid in hb:
            continue
        owner = ("b", int(bid)) if bid is not None else ("b", 0)
        try:
            solid = whole(b)
        except Exception:
            solid = getattr(b, "solid", None)
        if solid is None or len(getattr(solid, "vertices", ())) == 0:
            continue

        V = np.asarray(solid.vertices, dtype=np.float64).reshape(-1, 3)
        edges_set = {
            (min(i, j), max(i, j))
            for face in solid.faces
            for loop in face
            for i, j in zip(loop, loop[1:] + loop[:1])
            if i != j
        }
        if edges_set:
            E = np.asarray(sorted(edges_set), dtype=np.int64).reshape(-1, 2)
            A = V[E[:, 0]]
            B = V[E[:, 1]]
            used = np.unique(E)
            verts = V[used]
            mids = 0.5 * (A + B)

            ep_chunks.append(verts)
            ep_owners.extend([owner] * len(verts))
            mp_chunks.append(mids)
            mp_owners.extend([owner] * len(mids))
            ea_chunks.append(A)
            eb_chunks.append(B)
            edge_owners.extend([owner] * len(A))

        # Face centers (walls, flat roofs, sloped roof facets, circular/polygonal tops)
        face_centers = []
        for face in solid.faces:
            if not face or len(face[0]) < 3:
                continue
            c = _face_centroid_3d(V[face[0]])
            if c is not None and np.all(np.isfinite(c)):
                face_centers.append(c)
        if face_centers:
            fc_arr = np.asarray(face_centers, dtype=np.float64).reshape(-1, 3)
            cen_chunks.append(fc_arr)
            cen_owners.extend([owner] * len(fc_arr))

    # 2. Imported 3D models (full feature edges for clean meshes <= 2000 verts; oriented box for huge meshes)
    detailed, boxes = [], []
    # (models of many points last: a real corner at the same place as a box's is then the one that is kept)
    for m in sorted(getattr(project, "models", ()) or (), key=_is_detailed):
        mid = getattr(m, "id", None)
        if mid in hm or _is_flat_ground_model(m):
            continue
        owner = ("m", int(mid)) if mid is not None else ("m", 0)
        try:
            m_ep, m_ea, m_eb, m_cen = _extract_model_snap(m, owner)
        except Exception:
            continue
        if _is_detailed(m) and len(m_ep) == 8:
            detailed.append(owner)
            boxes.append(m_ep)
        if len(m_ep):
            ep_chunks.append(m_ep)
            ep_owners.extend([owner] * len(m_ep))
        if len(m_ea):
            ea_chunks.append(m_ea)
            eb_chunks.append(m_eb)
            edge_owners.extend([owner] * len(m_ea))
            m_mids = 0.5 * (m_ea + m_eb)
            mp_chunks.append(m_mids)
            mp_owners.extend([owner] * len(m_mids))
        if len(m_cen):
            cen_chunks.append(m_cen)
            cen_owners.extend([owner] * len(m_cen))

    # Deduplicate scene edges before computing guide x scene intersections
    scene_ea, scene_eb, scene_edge_owners = _dedup_edges(ea_chunks, eb_chunks, edge_owners)

    # 3. Guides (both 2D {"p", "u", "z"} and 3D {"p3", "u3"} guide lines + guide_points)
    for idx, g in enumerate(getattr(project, "guides", ()) or ()):
        if not isinstance(g, dict):
            continue
        owner = ("g", int(idx))
        try:
            if g.get("p3") is not None and g.get("u3") is not None:
                p3 = _as_vec3(g["p3"])
                u3 = _unit3(g["u3"])
            else:
                p2 = np.asarray(g["p"], dtype=np.float64).ravel()[:2]
                u2 = np.asarray(g["u"], dtype=np.float64).ravel()[:2]
                un = float(np.linalg.norm(u2))
                if un < 1e-12:
                    continue
                z = float(g.get("z", 0.0))
                p3 = np.array([p2[0], p2[1], z], dtype=np.float64)
                u3 = np.array([u2[0] / un, u2[1] / un, 0.0], dtype=np.float64)
        except Exception:
            continue
        if not (np.all(np.isfinite(p3)) and np.all(np.isfinite(u3))):
            continue
        gp_chunks.append(p3.reshape(1, 3))
        gp_owners.append(owner)
        ga = (p3 - u3 * GUIDE_SNAP_REACH).reshape(1, 3)
        gb = (p3 + u3 * GUIDE_SNAP_REACH).reshape(1, 3)
        guide_ea_list.append(ga)
        guide_eb_list.append(gb)
        ea_chunks.append(ga)
        eb_chunks.append(gb)
        edge_owners.append(owner)

    for idx, q in enumerate(getattr(project, "guide_points", ()) or ()):
        try:
            pt = _as_vec3(q)
        except Exception:
            continue
        if np.all(np.isfinite(pt)):
            gp_chunks.append(pt.reshape(1, 3))
            gp_owners.append(("gp", int(idx)))

    endpoints, ep_own = _dedup_points(ep_chunks, ep_owners)
    midpoints, mp_own = _dedup_points(mp_chunks, mp_owners)
    centers, cen_own = _dedup_points(cen_chunks, cen_owners)
    guide_pts, gp_own = _dedup_points(gp_chunks, gp_owners)

    set_detailed = set(detailed)
    if guide_ea_list:
        all_ea, all_eb, all_edge_owners = _dedup_edges(ea_chunks, eb_chunks, edge_owners)
        g_ea = np.vstack(guide_ea_list)
        g_eb = np.vstack(guide_eb_list)
        real = np.fromiter((o not in set_detailed for o in scene_edge_owners), bool, len(scene_edge_owners))
        intersections = _guide_intersections_3d(g_ea, g_eb, scene_ea[real], scene_eb[real])  # (a box has no edges)
    else:
        all_ea, all_eb, all_edge_owners = scene_ea, scene_eb, scene_edge_owners
        intersections = _empty_pts()

    return SceneSnap3D(
        endpoints=endpoints,
        midpoints=midpoints,
        edges_a=all_ea,
        edges_b=all_eb,
        centers=centers,
        guide_pts=guide_pts,
        intersections=intersections,
        endpoint_owners=ep_own,
        midpoint_owners=mp_own,
        edge_owners=all_edge_owners,
        center_owners=cen_own,
        guide_owners=gp_own,
        detailed=tuple(detailed),
        detailed_boxes=np.array(boxes, float).reshape(-1, 8, 3),
    )


# --------------------------------------------------------------------------- projection & occlusion helpers
def _call_projector(world_to_screen: Callable, pts: np.ndarray, ray_o: np.ndarray, ray_d: np.ndarray):
    """Project (N, 3) points -> (xy (N, 2), valid_mask (N,), depth_along_ray (N,))."""
    n = len(pts)
    if n == 0:
        return np.zeros((0, 2), dtype=np.float64), np.zeros(0, dtype=bool), np.zeros(0, dtype=np.float64)
    res = world_to_screen(pts)
    if isinstance(res, tuple) and len(res) == 2:
        xy, front = res
        xy = np.asarray(xy, dtype=np.float64).reshape(n, 2)
        front = np.asarray(front, dtype=bool).reshape(n)
    else:
        xy = np.asarray(res, dtype=np.float64).reshape(n, 2)
        front = None
    depth = (pts - ray_o) @ ray_d
    valid = np.all(np.isfinite(xy), axis=1) & (depth > -1e-3)
    if front is not None:
        valid &= front
    return xy, valid, depth


def _not_occluded_mask(
    pts: np.ndarray,
    depth: np.ndarray,
    hit_point: np.ndarray | None,
    t_hit: float | None,
) -> np.ndarray:
    """Reject hidden points well behind an opaque surface hit while keeping front & inside-corner points."""
    if hit_point is None or t_hit is None or len(pts) == 0:
        return np.ones(len(pts), dtype=bool)
    depth_slack = max(0.55, 0.06 * max(abs(t_hit), 1.0))
    dist_slack = max(0.75, 0.08 * max(abs(t_hit), 1.0))
    behind = depth > (t_hit + depth_slack)
    if not np.any(behind):
        return np.ones(len(pts), dtype=bool)
    far_from_hit = np.linalg.norm(pts - hit_point, axis=1) > dist_slack
    return ~(behind & far_from_hit)


def _select_best_point_screen(
    pts: np.ndarray,
    owners: tuple,
    kind: str,
    tol_px: float,
    cursor: np.ndarray,
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    world_to_screen: Callable,
    hit_point: np.ndarray | None,
    t_hit: float | None,
) -> PinpointHit | None:
    if len(pts) == 0 or tol_px <= 0.0:
        return None
    xy, valid, depth = _call_projector(world_to_screen, pts, ray_o, ray_d)
    if not np.any(valid):
        return None
    d_px = np.full(len(pts), np.inf, dtype=np.float64)
    d_px[valid] = np.linalg.norm(xy[valid] - cursor, axis=1)
    cand = np.nonzero(d_px <= tol_px)[0]
    if len(cand) == 0:
        return None
    if hit_point is not None:
        vis = _not_occluded_mask(pts[cand], depth[cand], hit_point, t_hit)
        cand = cand[vis]
        if len(cand) == 0:
            return None
    cand_d = d_px[cand]
    cand_t = depth[cand]
    min_d = float(cand_d.min())
    # Among candidates within ~3 px of the closest screen hit, prefer the one closest to the camera
    near_best = np.nonzero(cand_d <= min_d + _SCREEN_DEPTH_TIE_PX)[0]
    best_local = near_best[int(np.argmin(cand_t[near_best]))]
    idx = int(cand[best_local])
    owner = owners[idx] if idx < len(owners) else None
    return PinpointHit(
        point=pts[idx].copy(),
        kind=kind,
        label=PINPOINT_LABELS[kind],
        color=PINPOINT_COLORS[kind],
        screen_dist_px=float(d_px[idx]),
        owner_key=owner,
    )


def _select_best_point_ray(
    pts: np.ndarray,
    owners: tuple,
    kind: str,
    tol_m: float,
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    hit_point: np.ndarray | None,
    t_hit: float | None,
) -> PinpointHit | None:
    if len(pts) == 0 or tol_m <= 0.0:
        return None
    rel = pts - ray_o
    depth = rel @ ray_d
    valid = depth > -1e-6
    if not np.any(valid):
        return None
    perp = rel - depth[:, None] * ray_d[None, :]
    d_ray = np.full(len(pts), np.inf, dtype=np.float64)
    d_ray[valid] = np.linalg.norm(perp[valid], axis=1)
    cand = np.nonzero(d_ray <= tol_m)[0]
    if len(cand) == 0:
        return None
    if hit_point is not None:
        vis = _not_occluded_mask(pts[cand], depth[cand], hit_point, t_hit)
        cand = cand[vis]
        if len(cand) == 0:
            return None
    cand_d = d_ray[cand]
    cand_t = depth[cand]
    min_d = float(cand_d.min())
    near_best = np.nonzero(cand_d <= min_d + min(0.05, tol_m * 0.25))[0]
    best_local = near_best[int(np.argmin(cand_t[near_best]))]
    idx = int(cand[best_local])
    owner = owners[idx] if idx < len(owners) else None
    return PinpointHit(
        point=pts[idx].copy(),
        kind=kind,
        label=PINPOINT_LABELS[kind],
        color=PINPOINT_COLORS[kind],
        screen_dist_px=float(d_ray[idx]),
        owner_key=owner,
    )


def _ray_segment_closest_3d(
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    A: np.ndarray,
    B: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized closest 3D points on segments (A, B) to ray (ray_o, ray_d).

    Returns ``(Q_on_seg (E, 3), u_param (E,), dist_to_ray (E,))``.
    """
    D = B - A
    w0 = ray_o[None, :] - A
    b = D @ ray_d
    c = np.einsum("ij,ij->i", D, D)
    d = w0 @ ray_d
    e = np.einsum("ij,ij->i", D, w0)
    det = c - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(det > 1e-12, (e - b * d) / np.where(det > 1e-12, det, 1.0), 0.0)
    u = np.clip(u, 0.0, 1.0)
    Q = A + u[:, None] * D
    s = np.maximum(0.0, (Q - ray_o[None, :]) @ ray_d)
    R = ray_o[None, :] + s[:, None] * ray_d[None, :]
    dist = np.linalg.norm(Q - R, axis=1)
    return Q, u, dist


def _clip_edges_in_front(
    A: np.ndarray,
    B: np.ndarray,
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    near_eps: float = 1e-3,
):
    """Clip 3D edges to the half-space ``(P - ray_o) . ray_d >= near_eps`` so long guides project cleanly."""
    da = (A - ray_o) @ ray_d
    db = (B - ray_o) @ ray_d
    keep = (da > near_eps) | (db > near_eps)
    if not np.any(keep):
        return np.zeros(0, dtype=np.int64), _empty_pts(), _empty_pts()
    idx = np.nonzero(keep)[0]
    Ac = A[idx].copy()
    Bc = B[idx].copy()
    dak = da[idx]
    dbk = db[idx]

    clip_a = dak <= near_eps
    if np.any(clip_a):
        t = (near_eps - dak[clip_a]) / np.maximum(dbk[clip_a] - dak[clip_a], 1e-12)
        Ac[clip_a] = Ac[clip_a] + t[:, None] * (Bc[clip_a] - Ac[clip_a])

    clip_b = dbk <= near_eps
    if np.any(clip_b):
        t = (near_eps - dbk[clip_b]) / np.maximum(dak[clip_b] - dbk[clip_b], 1e-12)
        Bc[clip_b] = Bc[clip_b] + t[:, None] * (Ac[clip_b] - Bc[clip_b])

    return idx, Ac, Bc


def _dynamic_edge_intersections(
    A: np.ndarray,
    B: np.ndarray,
    cand_indices: np.ndarray,
    max_edges: int = 14,
) -> np.ndarray:
    """Find interior 3D crossings among a small set of candidate edges near the cursor."""
    if len(cand_indices) < 2:
        return _empty_pts()
    sub = cand_indices[:max_edges]
    hits = []
    for ii in range(len(sub)):
        ia = int(sub[ii])
        a0, a1 = A[ia], B[ia]
        for jj in range(ii + 1, len(sub)):
            ib = int(sub[jj])
            b0, b1 = A[ib], B[ib]
            # Skip edges that already share an endpoint (endpoints have higher priority)
            if (
                np.linalg.norm(a0 - b0) < 1e-4
                or np.linalg.norm(a0 - b1) < 1e-4
                or np.linalg.norm(a1 - b0) < 1e-4
                or np.linalg.norm(a1 - b1) < 1e-4
            ):
                continue
            pt = _segment_segment_intersection_3d(a0, a1, b0, b1, tol=_INTERSECT_3D_TOL, interior_only=True)
            if pt is not None:
                hits.append(pt)
    if not hits:
        return _empty_pts()
    return np.asarray(hits, dtype=np.float64).reshape(-1, 3)


def _find_edge_and_dynamic_int_screen(
    scene_snap: SceneSnap3D,
    edge_tol_px: float,
    int_tol_px: float,
    cursor: np.ndarray,
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    world_to_screen: Callable,
    hit_point: np.ndarray | None,
    t_hit: float | None,
) -> tuple[PinpointHit | None, PinpointHit | None]:
    """Return ``(dynamic_intersection_hit, on_edge_hit)`` in screen-space mode."""
    A = scene_snap.edges_a
    B = scene_snap.edges_b
    if len(A) == 0:
        return None, None
    idx, Ac, Bc = _clip_edges_in_front(A, B, ray_o, ray_d)
    if len(idx) == 0:
        return None, None

    sa, va, _ = _call_projector(world_to_screen, Ac, ray_o, ray_d)
    sb, vb, _ = _call_projector(world_to_screen, Bc, ray_o, ray_d)
    ok = va & vb
    if not np.any(ok):
        return None, None
    idx = idx[ok]
    sa = sa[ok]
    sb = sb[ok]

    ab_s = sb - sa
    denom = np.einsum("ij,ij->i", ab_s, ab_s)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_s = np.where(denom > 1e-12, np.einsum("ij,ij->i", cursor[None, :] - sa, ab_s) / np.where(denom > 1e-12, denom, 1.0), 0.0)
    t_s = np.clip(t_s, 0.0, 1.0)
    proj_s = sa + t_s[:, None] * ab_s
    dist_s = np.linalg.norm(proj_s - cursor[None, :], axis=1)

    search_tol = max(edge_tol_px, int_tol_px)
    near_mask = dist_s <= search_tol
    if not np.any(near_mask):
        return None, None

    local_near = np.nonzero(near_mask)[0]
    order = local_near[np.argsort(dist_s[local_near])]
    cand_edge_ids = idx[order]

    # Check dynamic 3D edge x edge intersections among nearby edges
    dyn_int_hit = None
    if len(cand_edge_ids) >= 2 and int_tol_px > 0.0:
        dyn_pts = _dynamic_edge_intersections(A, B, cand_edge_ids)
        if len(dyn_pts):
            dyn_int_hit = _select_best_point_screen(
                dyn_pts, (), "intersection", int_tol_px, cursor, ray_o, ray_d, world_to_screen, hit_point, t_hit
            )

    # Resolve perspective-exact 3D closest point on each candidate edge within edge_tol_px
    edge_hit = None
    sub_ids = cand_edge_ids[dist_s[order] <= edge_tol_px * 1.15][:32]
    if len(sub_ids) and edge_tol_px > 0.0:
        Q, _u, _d3 = _ray_segment_closest_3d(ray_o, ray_d, A[sub_ids], B[sub_ids])
        q_xy, q_valid, q_depth = _call_projector(world_to_screen, Q, ray_o, ray_d)
        if np.any(q_valid):
            q_dpx = np.full(len(Q), np.inf, dtype=np.float64)
            q_dpx[q_valid] = np.linalg.norm(q_xy[q_valid] - cursor[None, :], axis=1)
            good = np.nonzero(q_dpx <= edge_tol_px)[0]
            if len(good) and hit_point is not None:
                vis = _not_occluded_mask(Q[good], q_depth[good], hit_point, t_hit)
                good = good[vis]
            if len(good):
                gd = q_dpx[good]
                gt = q_depth[good]
                min_d = float(gd.min())
                near_best = np.nonzero(gd <= min_d + _SCREEN_DEPTH_TIE_PX)[0]
                best_k = good[near_best[int(np.argmin(gt[near_best]))]]
                edge_idx = int(sub_ids[best_k])
                owner = scene_snap.edge_owners[edge_idx] if edge_idx < len(scene_snap.edge_owners) else None
                edge_hit = PinpointHit(
                    point=Q[best_k].copy(),
                    kind="on_edge",
                    label=PINPOINT_LABELS["on_edge"],
                    color=PINPOINT_COLORS["on_edge"],
                    screen_dist_px=float(q_dpx[best_k]),
                    owner_key=owner,
                    along=scene_snap.edges_b[edge_idx] - scene_snap.edges_a[edge_idx],
                )

    return dyn_int_hit, edge_hit


def _find_edge_and_dynamic_int_ray(
    scene_snap: SceneSnap3D,
    edge_tol_m: float,
    int_tol_m: float,
    ray_o: np.ndarray,
    ray_d: np.ndarray,
    hit_point: np.ndarray | None,
    t_hit: float | None,
) -> tuple[PinpointHit | None, PinpointHit | None]:
    """Return ``(dynamic_intersection_hit, on_edge_hit)`` in pure 3D ray/world mode."""
    A = scene_snap.edges_a
    B = scene_snap.edges_b
    if len(A) == 0:
        return None, None
    Q, _u, dist = _ray_segment_closest_3d(ray_o, ray_d, A, B)
    depth = (Q - ray_o[None, :]) @ ray_d
    search_tol = max(edge_tol_m, int_tol_m)
    valid = (depth > -1e-6) & (dist <= search_tol)
    if not np.any(valid):
        return None, None
    cand = np.nonzero(valid)[0]
    if hit_point is not None:
        vis = _not_occluded_mask(Q[cand], depth[cand], hit_point, t_hit)
        cand = cand[vis]
        if len(cand) == 0:
            return None, None
    order = cand[np.argsort(dist[cand])]

    dyn_int_hit = None
    if len(order) >= 2 and int_tol_m > 0.0:
        dyn_pts = _dynamic_edge_intersections(A, B, order)
        if len(dyn_pts):
            dyn_int_hit = _select_best_point_ray(
                dyn_pts, (), "intersection", int_tol_m, ray_o, ray_d, hit_point, t_hit
            )

    edge_hit = None
    good = order[dist[order] <= edge_tol_m]
    if len(good):
        gd = dist[good]
        gt = depth[good]
        min_d = float(gd.min())
        near_best = np.nonzero(gd <= min_d + min(0.05, edge_tol_m * 0.25))[0]
        best_idx = int(good[near_best[int(np.argmin(gt[near_best]))]])
        owner = scene_snap.edge_owners[best_idx] if best_idx < len(scene_snap.edge_owners) else None
        edge_hit = PinpointHit(
            point=Q[best_idx].copy(),
            kind="on_edge",
            label=PINPOINT_LABELS["on_edge"],
            color=PINPOINT_COLORS["on_edge"],
            screen_dist_px=float(dist[best_idx]),
            owner_key=owner,
            along=scene_snap.edges_b[best_idx] - scene_snap.edges_a[best_idx],
        )

    return dyn_int_hit, edge_hit


# --------------------------------------------------------------------------- public resolver
def find_pinpoint_3d(
    ray_origin,
    ray_dir,
    scene_snap: SceneSnap3D,
    *,
    world_to_screen: Callable | None = None,
    cursor_xy=None,
    hit_point=None,
    px_tol: float = 12.0,
    world_tol: float = 0.25,
    base_point=None,
    allow_face: bool = True,
) -> PinpointHit | None:
    """Resolve the highest-priority SketchUp 3D pinpoint snap along cursor ray / screen point.

    Priority order:
      1. ``endpoint``     (``px_tol`` / ``world_tol``)
      2. ``midpoint``     (``0.90 * tol``)
      3. ``guide``        (``0.90 * tol``)
      4. ``intersection`` (``0.85 * tol``)
      5. ``center``       (``0.85 * tol``)
      6. ``on_edge``      (``0.75 * tol``)
      7. ``on_face``      (when *allow_face* is True and *hit_point* is not None)
    """
    _ = base_point  # reserved for callers passing active measurement/draw origin
    ray_o = _as_vec3(ray_origin)
    ray_d = _unit3(ray_dir)
    hit_pt = None if hit_point is None else _as_vec3(hit_point)
    t_hit = None if hit_pt is None else float(np.dot(hit_pt - ray_o, ray_d))

    use_screen = world_to_screen is not None and cursor_xy is not None

    if use_screen:
        cursor = np.asarray(cursor_xy, dtype=np.float64).ravel()[:2]
        tol = max(0.0, float(px_tol))

        # 1. Endpoint
        res = _select_best_point_screen(
            scene_snap.endpoints, scene_snap.endpoint_owners, "endpoint",
            tol, cursor, ray_o, ray_d, world_to_screen, hit_pt, t_hit,
        )
        if res is not None:
            return res

        # 2. Midpoint
        res = _select_best_point_screen(
            scene_snap.midpoints, scene_snap.midpoint_owners, "midpoint",
            tol * 0.90, cursor, ray_o, ray_d, world_to_screen, hit_pt, t_hit,
        )
        if res is not None:
            return res

        # 3. Guide Point
        res = _select_best_point_screen(
            scene_snap.guide_pts, scene_snap.guide_owners, "guide",
            tol * 0.90, cursor, ray_o, ray_d, world_to_screen, hit_pt, t_hit,
        )
        if res is not None:
            return res

        # 4. Precomputed Intersection (guide x guide, guide x edge)
        int_tol = tol * 0.85
        res_int = _select_best_point_screen(
            scene_snap.intersections, (), "intersection",
            int_tol, cursor, ray_o, ray_d, world_to_screen, hit_pt, t_hit,
        )
        # Also test dynamic edge x edge intersections & compute on_edge in one pass
        dyn_int, edge_hit = _find_edge_and_dynamic_int_screen(
            scene_snap, tol * 0.75, int_tol, cursor, ray_o, ray_d, world_to_screen, hit_pt, t_hit
        )
        if res_int is not None and dyn_int is not None:
            return res_int if res_int.screen_dist_px <= dyn_int.screen_dist_px else dyn_int
        if res_int is not None:
            return res_int
        if dyn_int is not None:
            return dyn_int

        # 5. Center
        res = _select_best_point_screen(
            scene_snap.centers, scene_snap.center_owners, "center",
            tol * 0.85, cursor, ray_o, ray_d, world_to_screen, hit_pt, t_hit,
        )
        if res is not None:
            return res

        # 6. On Edge
        if edge_hit is not None:
            return edge_hit
    else:
        tol = max(0.0, float(world_tol))

        # 1. Endpoint
        res = _select_best_point_ray(
            scene_snap.endpoints, scene_snap.endpoint_owners, "endpoint",
            tol, ray_o, ray_d, hit_pt, t_hit,
        )
        if res is not None:
            return res

        # 2. Midpoint
        res = _select_best_point_ray(
            scene_snap.midpoints, scene_snap.midpoint_owners, "midpoint",
            tol * 0.90, ray_o, ray_d, hit_pt, t_hit,
        )
        if res is not None:
            return res

        # 3. Guide Point
        res = _select_best_point_ray(
            scene_snap.guide_pts, scene_snap.guide_owners, "guide",
            tol * 0.90, ray_o, ray_d, hit_pt, t_hit,
        )
        if res is not None:
            return res

        # 4. Intersection (precomputed + dynamic edge x edge)
        int_tol = tol * 0.85
        res_int = _select_best_point_ray(
            scene_snap.intersections, (), "intersection",
            int_tol, ray_o, ray_d, hit_pt, t_hit,
        )
        dyn_int, edge_hit = _find_edge_and_dynamic_int_ray(
            scene_snap, tol * 0.75, int_tol, ray_o, ray_d, hit_pt, t_hit
        )
        if res_int is not None and dyn_int is not None:
            return res_int if res_int.screen_dist_px <= dyn_int.screen_dist_px else dyn_int
        if res_int is not None:
            return res_int
        if dyn_int is not None:
            return dyn_int

        # 5. Center
        res = _select_best_point_ray(
            scene_snap.centers, scene_snap.center_owners, "center",
            tol * 0.85, ray_o, ray_d, hit_pt, t_hit,
        )
        if res is not None:
            return res

        # 6. On Edge
        if edge_hit is not None:
            return edge_hit

    # 7. On Face
    if allow_face and hit_pt is not None and np.all(np.isfinite(hit_pt)):
        return PinpointHit(
            point=hit_pt.copy(),
            kind="on_face",
            label=PINPOINT_LABELS["on_face"],
            color=PINPOINT_COLORS["on_face"],
            screen_dist_px=0.0,
            owner_key=None,
        )
    return None


def snap_3d_axis_inference(
    base_point,
    raw_point,
    angle_tol_deg: float = 4.0,
) -> tuple[np.ndarray, str | None]:
    """Snap *raw_point* onto the Red (X), Green (Y), or Blue (Z) axis from *base_point* if within *angle_tol_deg*.

    Returns ``(snapped_point_3d, axis_key)`` where *axis_key* is ``"x" | "y" | "z" | None``.
    """
    base = _as_vec3(base_point)
    raw = _as_vec3(raw_point)
    vec = raw - base
    length = float(np.linalg.norm(vec))
    if not math.isfinite(length) or length < 1e-6:
        return raw.copy(), None
    u = vec / length
    min_cos = math.cos(math.radians(float(angle_tol_deg)))
    axes = (
        ("x", np.array([1.0, 0.0, 0.0], dtype=np.float64)),
        ("y", np.array([0.0, 1.0, 0.0], dtype=np.float64)),
        ("z", np.array([0.0, 0.0, 1.0], dtype=np.float64)),
    )
    best_key = None
    best_axis = None
    best_cos = min_cos
    for key, axis in axes:
        c = abs(float(np.dot(u, axis)))
        if c >= best_cos:
            best_cos = c
            best_key = key
            best_axis = axis
    if best_axis is None:
        return raw.copy(), None
    return base + float(np.dot(vec, best_axis)) * best_axis, best_key
