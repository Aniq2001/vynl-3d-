"""Cut openings: a window or door component glued to a face cuts a hole in it, like SketchUp's "Cut opening".

This matches SketchUp: walls here are one surface thick, so the hole goes right through the wall. The hole is the
outline of the component seen square-on to the face (the convex hull of its points projected onto the face), and
only faces lying on the component's gluing plane are cut. Everything else in the mesh is left exactly as it was.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import shapely

from .outlines import BuildingMesh, triangulate_polygon
from .solid import face_axes

PARALLEL = 0.995  # |n_face · n| above this: the face lies along the gluing plane
MIN_HOLE_AREA = 1e-6  # smaller holes (a flat or empty outline) cut nothing (m²)
MIN_OVERLAP = 1e-9  # a face that shares less area than this with a hole is not touched (m²)
SAME_POINT = 1e-6  # a corner this close to an old vertex reuses that vertex (m)


@dataclass
class Opening:
    origin: np.ndarray  # a point on the gluing plane (world)
    normal: np.ndarray  # normal of the face to cut (world; sign does not matter)
    outline: np.ndarray  # (k, 3) world points of the component; the hole is the convex hull of their projection
    skip_ids: frozenset = frozenset()  # building ids never cut (the component's own buildings)
    tolerance: float = 0.05  # max distance (m) between a face and the plane for the face to be cut


def cut_openings(mesh: BuildingMesh, openings) -> BuildingMesh:
    """A copy of *mesh* with a hole cut by each opening in the faces lying on its plane.

    The input is never changed. When nothing is cut, the result shares the input's arrays (treat both as read-only).
    Faces that are cut are replaced by new triangles at the end of the face list, with the same kind, building id
    and facing; old vertices stay in the vertex array, so untouched faces keep their indices.
    """
    openings = list(openings or ())
    V = np.asarray(mesh.vertices, float)
    F = np.asarray(mesh.faces)
    parts = getattr(mesh, "parts", None)  # walls 0 / roof piece 1: a gable end and the wall under it stay apart
    face_keys = getattr(mesh, "face_keys", None)
    unchanged = BuildingMesh(mesh.vertices, mesh.faces, mesh.kinds, mesh.building_ids, parts, face_keys)
    if not openings or len(F) == 0:
        return unchanged

    groups = {}  # (opening, building id, kind, facing[, part][, face_key_id]) -> face indices
    fk_ids = None
    if face_keys is not None:
        _, fk_ids = np.unique(face_keys.astype(str), return_inverse=True)
    for j, op in enumerate(openings):
        hit = _faces_hit(mesh, V, F, op)
        if hit is None:
            continue
        faces, facing = hit
        cols = [mesh.building_ids[faces], mesh.kinds[faces], facing]
        if parts is not None:
            cols.append(parts[faces])
        if fk_ids is not None:
            cols.append(fk_ids[faces])
        keys = np.column_stack(cols)
        for key in np.unique(keys, axis=0):
            sel = faces[(keys == key).all(axis=1)]
            groups[(j, *(int(k) for k in key))] = sel
    if not groups:
        return unchanged

    new_v, new_f, new_k, new_b, new_p, new_fk, removed = [], [], [], [], [], [], []
    next_id = len(V)
    for faces, ops in _merged(groups):
        out = _recut(V, F, faces, [openings[j] for j in ops], next_id)
        if out is None:
            continue
        verts, tris = out
        next_id += len(verts)
        new_v.append(verts)
        new_f.append(tris)
        new_k.append(np.full(len(tris), mesh.kinds[faces[0]], mesh.kinds.dtype))
        new_b.append(np.full(len(tris), mesh.building_ids[faces[0]], mesh.building_ids.dtype))
        if parts is not None:
            new_p.append(np.full(len(tris), parts[faces[0]], parts.dtype))
        if face_keys is not None:
            new_fk.append(np.full(len(tris), face_keys[faces[0]], dtype=object))
        removed.append(faces)
    if not removed:
        return unchanged

    keep = np.ones(len(F), bool)
    keep[np.concatenate(removed)] = False
    return BuildingMesh(
        np.vstack([V, *new_v]),
        np.vstack([F[keep], *new_f]).astype(F.dtype, copy=False),
        np.concatenate([mesh.kinds[keep], *new_k]),
        np.concatenate([mesh.building_ids[keep], *new_b]),
        None if parts is None else np.concatenate([parts[keep], *new_p]),
        None if face_keys is None else np.concatenate([face_keys[keep], *new_fk]),
    )


# ---------------------------------------------------------------------------------------------- finding faces
def _unit(vec):
    vec = np.asarray(vec, float).reshape(3)
    length = float(np.linalg.norm(vec))
    return vec / length if length > 0 and np.isfinite(length) else None


def _hull(outline, origin, uv) -> shapely.Geometry | None:
    """The hole in plane coordinates, or None when the outline is flat seen square-on."""
    pts = np.asarray(outline, float).reshape(-1, 3)
    if len(pts) < 3:
        return None
    hull = shapely.convex_hull(shapely.multipoints((pts - origin) @ uv))
    if hull.geom_type != "Polygon" or hull.area < MIN_HOLE_AREA:
        return None
    return hull


def _faces_hit(mesh, V, F, op):
    """(face indices, facing sign) of the faces an opening cuts, or None. Every test runs on whole arrays."""
    n = _unit(op.normal)
    if n is None:
        return None
    o = np.asarray(op.origin, float).reshape(3)
    u, v = face_axes(n)
    uv = np.column_stack([u, v])
    hole = _hull(op.outline, o, uv)
    if hole is None:
        return None

    # on the plane: the centroid's distance, from one dot product per vertex
    dist = (V @ n - o @ n)[F].mean(axis=1)
    cand = np.flatnonzero(np.abs(dist) <= op.tolerance)
    if op.skip_ids and len(cand):
        cand = cand[~np.isin(mesh.building_ids[cand], list(op.skip_ids))]
    if len(cand) == 0:
        return None

    # parallel to the plane
    T = V[F[cand]]
    cross = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    length = np.linalg.norm(cross, axis=1)
    cos = (cross @ n) / np.where(length > 0, length, np.inf)  # degenerate faces get 0 and are never cut
    ok = np.abs(cos) > PARALLEL
    cand, T, cos = cand[ok], T[ok], cos[ok]
    if len(cand) == 0:
        return None

    # 2D box overlap, then a real overlap with the hole
    flat = (T - o) @ uv  # (k, 3, 2)
    x0, y0, x1, y1 = hole.bounds
    lo, hi = flat.min(axis=1), flat.max(axis=1)
    ok = (lo[:, 0] < x1) & (hi[:, 0] > x0) & (lo[:, 1] < y1) & (hi[:, 1] > y0)
    cand, flat, cos = cand[ok], flat[ok], cos[ok]
    if len(cand) == 0:
        return None
    ok = shapely.area(shapely.intersection(shapely.polygons(flat), hole)) > MIN_OVERLAP
    if not ok.any():
        return None
    return cand[ok], np.sign(cos[ok]).astype(int)


def _merged(groups) -> list:
    """Groups that share a face (two openings on one wall) become one: [(face indices, opening indices)]."""
    keys = list(groups)
    parent = list(range(len(keys)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    owner = {}
    for g, key in enumerate(keys):
        for f in groups[key].tolist():
            if f in owner:
                parent[find(g)] = find(owner[f])
            else:
                owner[f] = g
    out = {}
    for g, key in enumerate(keys):
        faces, ops = out.setdefault(find(g), (set(), set()))
        faces.update(groups[key].tolist())
        ops.add(key[0])
    return [(np.array(sorted(faces)), sorted(ops)) for faces, ops in out.values()]


# ---------------------------------------------------------------------------------------------- cutting
def _recut(V, F, faces, ops, first_id):
    """New (vertices, triangles) for *faces* minus the holes of *ops*, or None if nothing changes.

    The faces are flattened onto their own plane (area-weighted normal and offset), so the wall stays where it was.
    Triangle corners that land on an old vertex reuse it, so the patch joins its neighbours without cracks.
    """
    T = V[F[faces]]
    cross = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    n = _unit(cross.sum(axis=0))  # the faces all face the same way, so this is their area-weighted normal
    if n is None:
        return None
    area = np.linalg.norm(cross, axis=1)
    p0 = (T.mean(axis=1) * area[:, None]).sum(axis=0) / area.sum()  # on the faces' mean plane
    u, v = face_axes(n)  # (u, v, n) is right-handed, so counter-clockwise in 2D faces along n
    uv = np.column_stack([u, v])

    holes = [h for h in (_hull(op.outline, p0, uv) for op in ops) if h is not None]
    if not holes:
        return None
    patch = shapely.union_all(shapely.polygons((T - p0) @ uv))
    try:
        rest = shapely.difference(patch, shapely.union_all(holes))
    except shapely.errors.GEOSException:
        rest = shapely.difference(shapely.make_valid(patch), shapely.make_valid(shapely.union_all(holes)))
    if abs(rest.area - patch.area) <= MIN_OVERLAP:
        return None

    parts = [p for p in shapely.get_parts(rest) if p.geom_type == "Polygon" and p.area > MIN_OVERLAP]
    tris2d = [triangulate_polygon(p) for p in parts]
    tris2d = np.concatenate(tris2d) if tris2d else np.zeros((0, 3, 2))

    # corners: reuse old vertices where they match, add each new point once
    old_ids = np.unique(F[faces])
    old_xy = (V[old_ids] - p0) @ uv
    exact = {(x, y): int(i) for (x, y), i in zip(old_xy.tolist(), old_ids)}
    added, verts, ids = {}, [], []
    for x, y in tris2d.reshape(-1, 2).tolist():
        i = exact.get((x, y))
        if i is None:
            d = np.hypot(old_xy[:, 0] - x, old_xy[:, 1] - y)
            k = int(np.argmin(d))
            if d[k] < SAME_POINT:
                i = int(old_ids[k])
            else:
                i = added.get((x, y))
                if i is None:
                    i = added[(x, y)] = first_id + len(verts)
                    verts.append(p0 + x * u + y * v)
        ids.append(i)
    tris = np.asarray(ids, np.int64).reshape(-1, 3)
    verts = np.asarray(verts, float).reshape(-1, 3)

    # keep the old facing (counter-clockwise already gives it; this guards against reused vertices off the plane)
    if len(tris):
        old = tris < first_id
        P = np.empty(tris.shape + (3,))
        P[old] = V[tris[old]]
        P[~old] = verts[tris[~old] - first_id]
        flip = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]) @ n < 0
        tris[flip] = tris[flip][:, ::-1]
    return verts, tris
