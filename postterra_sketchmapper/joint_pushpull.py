"""Push Faces Together, Vector Push Pull, and Shell / Thicken geometry engine.

100% offline pure Python / NumPy / Shapely — zero Qt dependencies, zero AI.
Operates natively on PostTerra SketchMapper :class:`~postterra_sketchmapper.solid.Solid`
solids (and via project-level helpers on buildings with full single-step undo/redo).

Functions:
- :func:`joint_push_pull_solid` — Extrude multiple selected or curved/non-coplanar faces
  simultaneously along mitre-compensated averaged vertex normals with zero cracks.
- :func:`vector_push_pull_solid` — Extrude multiple faces together along a 3D vector
  ``(vx, vy, vz)``.
- :func:`thicken_solid_shell` — Give uniform wall/roof thickness to an outer shell,
  selected face subset, or curved surface.
"""
from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .solid import FaceError, Solid, _newell, _pairs, face_axes

__all__ = [
    "select_faces_by_scope",
    "joint_push_pull_solid",
    "vector_push_pull_solid",
    "thicken_solid_shell",
    "apply_joint_push_pull",
    "apply_vector_push_pull",
    "apply_thicken_shell",
]

_PLANAR_TOL = 1e-5
_PERP_TOL = 1e-3


# =========================================================================== internal geometry helpers


def _validate_face_indices(solid: Solid, face_indices: Iterable[int] | None, *, default_scope: str = "walls") -> list[int]:
    if not isinstance(solid, Solid) or not solid.faces:
        raise FaceError("Solid has no faces.")
    n_faces = len(solid.faces)
    if face_indices is None:
        sel = select_faces_by_scope(solid, default_scope)
        if not sel:
            sel = list(range(n_faces))
        return sel
    sel = sorted({int(i) for i in face_indices})
    if not sel:
        raise FaceError("Select at least one face.")
    for idx in sel:
        if not (0 <= idx < n_faces):
            raise FaceError(f"Face index {idx} is out of range (0..{n_faces - 1}).")
    return sel


def select_faces_by_scope(solid: Solid, scope: str = "walls") -> list[int]:
    """Select face indices on *solid* by semantic scope: ``'walls'``, ``'roof'``, ``'all'``, or ``'non_floor'``."""
    if not isinstance(solid, Solid) or not solid.faces:
        return []
    mode = str(scope or "walls").strip().lower()
    normals = solid.normals()
    if mode == "all":
        return list(range(len(solid.faces)))
    if mode == "roof":
        roof_mask = solid.roof_faces(normals)
        return [int(i) for i in np.flatnonzero(roof_mask)]
    if mode == "non_floor":
        return [i for i in range(len(solid.faces)) if float(normals[i][2]) >= -0.7]
    if mode in ("walls", "curved_walls"):
        return [i for i in range(len(solid.faces)) if abs(float(normals[i][2])) <= 0.3]
    raise FaceError(f"Unknown face scope {scope!r}. Use 'walls', 'roof', 'non_floor', or 'all'.")


def _averaged_vertex_normals(
    solid: Solid,
    sel: list[int],
    *,
    mitre: bool = True,
    max_mitre: float = 2.5,
) -> dict[int, np.ndarray]:
    """Compute averaged vertex normals across the selected faces *sel*.

    Adjacent faces sharing a vertex receive the exact same offset direction, preventing
    cracks between curved or non-coplanar facets. When *mitre* is True, scales the
    averaged normal by ``1 / max(min_cos, 1 / max_mitre)`` so faces meeting at corners
    or along curved arcs preserve uniform perpendicular offset distance.
    """
    normals = solid.normals()
    vert_normals: dict[int, list[np.ndarray]] = {}
    for k in sel:
        nk = normals[k]
        for loop in solid.faces[k]:
            for v in loop:
                vert_normals.setdefault(int(v), []).append(nk)

    out: dict[int, np.ndarray] = {}
    min_denom = 1.0 / max(1.0, float(max_mitre))
    for v, nlist in vert_normals.items():
        # Deduplicate nearly identical face normals so subdivided planar faces don't skew curved edges.
        unique: list[np.ndarray] = []
        for n in nlist:
            if not any(float(np.dot(n, u)) > 0.9999 for u in unique):
                unique.append(n)
        avg = np.sum(unique, axis=0)
        norm = float(np.linalg.norm(avg))
        if norm < 1e-8:
            # Opposite faces share this vertex: fall back to first face normal.
            avg = unique[0].copy()
            norm = float(np.linalg.norm(avg))
            if norm < 1e-12:
                raise FaceError("Selected faces have degenerate normals at a shared vertex.")
        unit = avg / norm
        if mitre and len(unique) > 1:
            cos_vals = [float(np.dot(unit, n)) for n in unique]
            min_cos = min(cos_vals)
            if min_cos > 1e-6:
                scale = 1.0 / max(min_cos, min_denom)
            else:
                scale = 1.0
            out[v] = unit * scale
        else:
            out[v] = unit
    return out


def _is_loop_planar(V: np.ndarray, loop: list[int], tol: float = _PLANAR_TOL) -> bool:
    if len(loop) <= 3:
        return True
    pts = V[loop]
    n = _newell(pts)
    length = float(np.linalg.norm(n))
    if length < 1e-12:
        return True
    n = n / length
    center = pts.mean(axis=0)
    return float(np.max(np.abs((pts - center) @ n))) <= tol


def _point_in_tri_2d(p: np.ndarray, a: np.ndarray, b: np.ndarray, c: np.ndarray) -> bool:
    v0 = c - a
    v1 = b - a
    v2 = p - a
    dot00 = float(np.dot(v0, v0))
    dot01 = float(np.dot(v0, v1))
    dot02 = float(np.dot(v0, v2))
    dot11 = float(np.dot(v1, v1))
    dot12 = float(np.dot(v1, v2))
    denom = dot00 * dot11 - dot01 * dot01
    if abs(denom) < 1e-15:
        return False
    inv = 1.0 / denom
    u = (dot11 * dot02 - dot01 * dot12) * inv
    v = (dot00 * dot12 - dot01 * dot02) * inv
    return u >= -1e-9 and v >= -1e-9 and (u + v) <= 1.0 + 1e-9


def _triangulate_loop(V: np.ndarray, loop: list[int]) -> list[list[list[int]]]:
    """Split a single vertex loop into planar triangles preserving every boundary edge."""
    m = len(loop)
    if m < 3:
        return []
    if m == 3:
        return [[list(loop)]]
    if m == 4:
        # Choose shorter diagonal to avoid sliver triangles on warped quads.
        d02 = float(np.linalg.norm(V[loop[0]] - V[loop[2]]))
        d13 = float(np.linalg.norm(V[loop[1]] - V[loop[3]]))
        if d02 <= d13:
            return [[[loop[0], loop[1], loop[2]]], [[loop[0], loop[2], loop[3]]]]
        return [[[loop[1], loop[2], loop[3]]], [[loop[1], loop[3], loop[0]]]]

    pts = V[loop]
    n = _newell(pts)
    ln = float(np.linalg.norm(n))
    if ln < 1e-12:
        return []
    n /= ln
    u, v = face_axes(n)
    o = pts[0]
    xy = np.column_stack([(pts - o) @ u, (pts - o) @ v])

    # Ensure CCW in projected 2D coordinates for ear clipping.
    area2 = float(np.sum(xy[:, 0] * np.roll(xy[:, 1], -1) - np.roll(xy[:, 0], -1) * xy[:, 1]))
    indices = list(range(m))
    flipped = area2 < 0.0
    if flipped:
        indices.reverse()

    tris: list[list[list[int]]] = []
    guard = m * m
    while len(indices) > 3 and guard > 0:
        guard -= 1
        ear_found = False
        k_len = len(indices)
        for i in range(k_len):
            ia = indices[(i - 1) % k_len]
            ib = indices[i]
            ic = indices[(i + 1) % k_len]
            a2, b2, c2 = xy[ia], xy[ib], xy[ic]
            cross = (b2[0] - a2[0]) * (c2[1] - a2[1]) - (b2[1] - a2[1]) * (c2[0] - a2[0])
            if cross <= 1e-12:
                continue
            if any(
                _point_in_tri_2d(xy[idx], a2, b2, c2)
                for idx in indices
                if idx not in (ia, ib, ic)
            ):
                continue
            tri = [loop[ia], loop[ib], loop[ic]]
            if flipped:
                tri.reverse()
            tris.append([tri])
            del indices[i]
            ear_found = True
            break
        if not ear_found:
            break

    if len(indices) == 3:
        tri = [loop[indices[0]], loop[indices[1]], loop[indices[2]]]
        if flipped:
            tri.reverse()
        tris.append([tri])
    elif len(indices) > 3:
        # Fallback fan on remaining polygon.
        for i in range(1, len(indices) - 1):
            tri = [loop[indices[0]], loop[indices[i]], loop[indices[i + 1]]]
            if flipped:
                tri.reverse()
            tris.append([tri])
    return tris


def _emit_face(V: np.ndarray, face: list[list[int]]) -> list[list[list[int]]]:
    """Emit *face* as-is if planar (or has holes), else split its outer loop into planar triangles."""
    if len(face) > 1 or _is_loop_planar(V, face[0]):
        return [face]
    return _triangulate_loop(V, face[0])


def _emit_quad_or_tris(V: np.ndarray, a: int, b: int, c: int, d: int) -> list[list[list[int]]]:
    loop = [a, b, c, d]
    if _is_loop_planar(V, loop):
        return [[loop]]
    return _triangulate_loop(V, loop)


def _on_segment_3d(q: np.ndarray, a: np.ndarray, b: np.ndarray, tol: float = 1e-7) -> bool:
    ab = b - a
    aq = q - a
    L = float(np.linalg.norm(ab))
    if L < tol:
        return False
    t = float(aq @ ab) / L
    return tol < t < L - tol and float(np.linalg.norm(aq - (t / L) * ab)) < tol


def _offset_selected_faces(
    solid: Solid,
    sel: list[int],
    offsets: dict[int, np.ndarray],
    *,
    new_sides: bool = False,
) -> Solid:
    """Core topological push-pull displacing vertices of *sel* by per-vertex *offsets*."""
    normals = solid.normals()
    n_faces = len(solid.faces)

    # Case 1: every face of the solid is selected -> offset entire closed shell.
    if len(sel) == n_faces:
        V_new = solid.vertices.copy()
        for v, disp in offsets.items():
            V_new[v] = V_new[v] + disp
        faces_out: list[list[list[int]]] = []
        for idx, face in enumerate(solid.faces):
            nw = _newell(V_new[face[0]])
            lnw = float(np.linalg.norm(nw))
            if lnw < 1e-9 or float(np.dot(nw / lnw, normals[idx])) < 0.3:
                raise FaceError("Offset distance collapses or inverts the solid.")
            faces_out.extend(_emit_face(V_new, [[int(i) for i in lp] for lp in face]))
        out = Solid._cleaned(V_new, faces_out, drop_degenerate=True)
        if not out.is_closed() or out.volume() <= 1e-9:
            raise FaceError("Offset distance collapses or inverts the solid.")
        return out

    # Case 2: proper subset of faces -> stretch coplanar-with-side neighbors and close boundary with side walls.
    chosen = set(sel)
    faces = [[list(loop) for loop in face] for face in solid.faces]
    owner: dict[tuple[int, int], int] = {}
    for g, face in enumerate(faces):
        for loop in face:
            for a, b in _pairs(loop):
                owner[(a, b)] = g

    stretch: dict[tuple[int, int], int] = {}
    side: list[tuple[int, int]] = []
    for k in sel:
        for loop in faces[k]:
            for a, b in _pairs(loop):
                g = owner.get((b, a))
                if g is not None and g != k and g in chosen:
                    continue
                if g is not None and g != k and not new_sides:
                    oa = offsets[a]
                    ob = offsets[b]
                    na = max(float(np.linalg.norm(oa)), 1e-12)
                    nb = max(float(np.linalg.norm(ob)), 1e-12)
                    if (
                        abs(float(np.dot(normals[g], oa))) <= _PERP_TOL * na
                        and abs(float(np.dot(normals[g], ob))) <= _PERP_TOL * nb
                    ):
                        stretch[(a, b)] = g
                        continue
                side.append((a, b))

    on_side = {v for e in side for v in e}
    fverts = sorted({v for k in sel for loop in faces[k] for v in loop})
    new = {v: len(solid.vertices) + idx for idx, v in enumerate(fverts)}
    shifted = np.array([solid.vertices[v] + offsets[v] for v in fverts], dtype=np.float64)
    V = np.vstack([solid.vertices, shifted])

    moved = {v for v in fverts if v not in on_side}
    for g, face in enumerate(faces):
        if g not in chosen:
            for loop in face:
                loop[:] = [new[v] if v in moved else v for v in loop]

    for (a, b), g in stretch.items():
        A = new[a] if a in moved else a
        B = new[b] if b in moved else b
        insert = ([new[b]] if b not in moved else []) + ([new[a]] if a not in moved else [])
        if not insert:
            continue
        for loop in faces[g]:
            idx = next((i for i in range(len(loop)) if loop[i] == B and loop[(i + 1) % len(loop)] == A), None)
            if idx is not None:
                loop[idx + 1 : idx + 1] = insert
                for p in (a, b):
                    if p not in moved and p in loop and len(loop) > 3:
                        i = loop.index(p)
                        before = loop[i - 1]
                        after = loop[(i + 1) % len(loop)]
                        far = after if before == new[p] else before if after == new[p] else None
                        if far is not None and _on_segment_3d(V[new[p]], V[p], V[far]):
                            del loop[i]
                break

    final_faces: list[list[list[int]]] = []
    # Check stretched unselected faces did not invert.
    stretched_ids = set(stretch.values())
    for g, face in enumerate(faces):
        if g in chosen:
            moved_face = [[new[v] for v in loop] for loop in face]
            final_faces.extend(_emit_face(V, moved_face))
        else:
            if g in stretched_ids:
                nw = _newell(V[face[0]])
                lnw = float(np.linalg.norm(nw))
                if lnw < 1e-9 or float(np.dot(nw / lnw, normals[g])) < 0.3:
                    raise FaceError("Can't push that far: adjacent faces would invert or self-intersect.")
            final_faces.append(face)

    for a, b in side:
        final_faces.extend(_emit_quad_or_tris(V, a, b, new[b], new[a]))

    out = Solid._cleaned(V, final_faces, drop_degenerate=True)
    if not out.is_closed():
        raise FaceError("Push-pull could not produce a closed solid at that distance.")
    if out.volume() <= 1e-9:
        raise FaceError("Push-pull collapsed the solid to zero or negative volume.")
    return out


# =========================================================================== public geometry API


def joint_push_pull_solid(
    solid: Solid,
    face_indices: Iterable[int] | None,
    distance: float,
    *,
    mitre: bool = True,
    new_sides: bool = False,
) -> Solid:
    """Extrude multiple selected or curved/non-coplanar faces simultaneously along averaged vertex normals.

    Shared vertices between adjacent selected faces move together along their averaged normal
    (optionally mitre-compensated so perpendicular offset distance stays uniform), preventing
    cracks between curved or angled facets and closing boundary side walls cleanly.

    Args:
        solid: Source closed :class:`Solid`.
        face_indices: Indices of faces to extrude together (``None`` selects wall faces).
        distance: Signed offset distance in metres (``> 0`` outward, ``< 0`` inward).
        mitre: When True (default), scale averaged normals to maintain uniform perpendicular offset.
        new_sides: When True, always create new side faces on every boundary edge instead of stretching neighbors.

    Returns:
        A new closed :class:`Solid`.
    """
    d = float(distance)
    if not math.isfinite(d):
        raise FaceError("Push-pull distance must be a finite number.")
    sel = _validate_face_indices(solid, face_indices, default_scope="walls")
    if abs(d) < 1e-9:
        return solid.copy()

    v_normals = _averaged_vertex_normals(solid, sel, mitre=mitre)
    offsets = {v: n * d for v, n in v_normals.items()}
    return _offset_selected_faces(solid, sel, offsets, new_sides=bool(new_sides))


def vector_push_pull_solid(
    solid: Solid,
    face_indices: Iterable[int] | None,
    vector: Iterable[float],
    distance: float | None = None,
    *,
    new_sides: bool = False,
) -> Solid:
    """Extrude multiple faces together along a fixed 3D vector ``(vx, vy, vz)``.

    Every selected face vertex translates by the exact same 3D displacement vector — ideal for
    pulling curved balconies, angled sunshades, or sloped overhangs straight out horizontally
    or vertically.

    Args:
        solid: Source closed :class:`Solid`.
        face_indices: Indices of faces to extrude together (``None`` selects wall faces).
        vector: 3D direction vector ``(vx, vy, vz)``. When *distance* is ``None``, its magnitude
            is the extrusion distance; otherwise *vector* is normalized and multiplied by *distance*.
        distance: Optional signed extrusion distance in metres along *vector*.
        new_sides: When True, always generate side faces along all boundary edges.

    Returns:
        A new closed :class:`Solid`.
    """
    vec = np.asarray(list(vector), dtype=np.float64).reshape(-1)
    if vec.size != 3 or not np.all(np.isfinite(vec)):
        raise FaceError("Vector must be a finite 3D tuple (vx, vy, vz).")
    v_norm = float(np.linalg.norm(vec))
    sel = _validate_face_indices(solid, face_indices, default_scope="walls")

    if distance is None:
        if v_norm < 1e-9:
            return solid.copy()
        delta = vec
        unit = vec / v_norm
    else:
        d = float(distance)
        if not math.isfinite(d):
            raise FaceError("Vector push-pull distance must be a finite number.")
        if abs(d) < 1e-9:
            return solid.copy()
        if v_norm < 1e-9:
            raise FaceError("Extrusion vector cannot be zero.")
        unit = vec / v_norm
        delta = unit * d

    normals = solid.normals()
    for k in sel:
        if abs(float(np.dot(normals[k], unit))) < 0.05:
            raise FaceError("Extrusion vector is nearly parallel to one or more selected faces.")

    fverts = {int(v) for k in sel for loop in solid.faces[k] for v in loop}
    offsets = {v: delta for v in fverts}
    return _offset_selected_faces(solid, sel, offsets, new_sides=bool(new_sides))


def thicken_solid_shell(
    solid: Solid,
    thickness: float,
    *,
    direction: str = "inward",
    face_indices: Iterable[int] | None = None,
    open_faces: Iterable[int] | None = None,
    open_bottom: bool = False,
    mitre: bool = True,
) -> Solid:
    """Give uniform wall/roof thickness to an outer shell, selected face subset, or curved surface.

    Builds an outer surface and offset inner surface (with reversed winding) connected along
    any open boundary edges by watertight rim faces.

    Args:
        solid: Source :class:`Solid`.
        thickness: Positive shell wall thickness in metres.
        direction: ``'inward'`` (default), ``'outward'``, or ``'both'`` (symmetric half-thickness).
        face_indices: Optional explicit subset of faces forming the surface/shell to thicken.
        open_faces: Optional face indices to omit from the thickened shell (leaving an opening
            capped with a clean wall-thickness rim).
        open_bottom: When True (and *face_indices*/*open_faces* not given), omit bottom floor
            faces so the thickened shell opens underneath with a wall-thickness base rim.
        mitre: Maintain uniform perpendicular thickness at corners/curves (default True).

    Returns:
        A new closed :class:`Solid` representing the thickened shell.
    """
    t = float(thickness)
    if not (math.isfinite(t) and t > 0.0):
        raise FaceError("Shell thickness must be a positive finite number.")
    mode = str(direction or "inward").strip().lower()
    if mode not in ("inward", "outward", "both"):
        raise FaceError("Direction must be 'inward', 'outward', or 'both'.")
    if not isinstance(solid, Solid) or not solid.faces:
        raise FaceError("Solid has no faces.")

    n_faces = len(solid.faces)
    if face_indices is not None:
        sel = _validate_face_indices(solid, face_indices)
    elif open_faces is not None:
        drop = {int(i) for i in open_faces}
        sel = [i for i in range(n_faces) if i not in drop]
    elif open_bottom:
        normals = solid.normals()
        zmin = float(solid.vertices[:, 2].min())
        sel = [
            i
            for i in range(n_faces)
            if not (float(normals[i][2]) < -0.7 and float(solid.vertices[solid.faces[i][0], 2].max()) <= zmin + 0.05)
        ]
    else:
        sel = list(range(n_faces))

    if not sel:
        raise FaceError("No faces remain to thicken.")

    if mode == "inward":
        d_out, d_in = 0.0, -t
    elif mode == "outward":
        d_out, d_in = t, 0.0
    else:
        d_out, d_in = 0.5 * t, -0.5 * t

    v_normals = _averaged_vertex_normals(solid, sel, mitre=mitre)
    used_verts = sorted(v_normals.keys())
    out_idx = {v: i for i, v in enumerate(used_verts)}
    n_u = len(used_verts)
    in_idx = {v: n_u + i for i, v in enumerate(used_verts)}

    V_out = np.array([solid.vertices[v] + d_out * v_normals[v] for v in used_verts], dtype=np.float64)
    V_in = np.array([solid.vertices[v] + d_in * v_normals[v] for v in used_verts], dtype=np.float64)
    V_all = np.vstack([V_out, V_in])

    normals = solid.normals()
    faces_all: list[list[list[int]]] = []
    directed_in_sel: set[tuple[int, int]] = set()
    for k in sel:
        for loop in solid.faces[k]:
            for a, b in _pairs(loop):
                directed_in_sel.add((a, b))
        outer_face = [[out_idx[v] for v in loop] for loop in solid.faces[k]]
        inner_face = [[in_idx[v] for v in reversed(loop)] for loop in solid.faces[k]]
        nw_out = _newell(V_all[outer_face[0]])
        ln_out = float(np.linalg.norm(nw_out))
        if ln_out < 1e-9 or float(np.dot(nw_out / ln_out, normals[k])) < 0.3:
            raise FaceError("Thickness is too large for this solid; try a smaller thickness.")
        nw_in = _newell(V_all[inner_face[0]])
        ln_in = float(np.linalg.norm(nw_in))
        if ln_in < 1e-9 or float(np.dot(nw_in / ln_in, -normals[k])) < 0.3:
            raise FaceError("Thickness is too large for this solid; try a smaller thickness.")
        faces_all.extend(_emit_face(V_all, outer_face))
        faces_all.extend(_emit_face(V_all, inner_face))

    # Close every boundary edge of the selected shell with a rim face.
    for a, b in sorted(directed_in_sel):
        if (b, a) not in directed_in_sel:
            faces_all.extend(_emit_quad_or_tris(V_all, out_idx[b], out_idx[a], in_idx[a], in_idx[b]))

    out = Solid._cleaned(V_all, faces_all, drop_degenerate=True)
    if not out.is_closed():
        raise FaceError("Thickening failed to produce a closed shell.")
    vol = out.volume()
    if vol <= 1e-9:
        raise FaceError("Thickness is too large for this solid; try a smaller thickness.")
    return out


# =========================================================================== project-level undoable helpers


def _apply_solid_transform_to_buildings(project, bids: Iterable[int], fn) -> list[int]:
    """Apply ``fn(solid) -> Solid`` to each unlocked building in *bids* in a single undo step."""
    from .project import _solid_of, _with_solid

    locked_b, _ = project.locked_items()
    targets: list[tuple[int, object]] = []
    seen: set[int] = set()
    for raw_bid in bids or ():
        bid = int(raw_bid)
        if bid in seen or bid in locked_b:
            continue
        seen.add(bid)
        b = project.building(bid)
        if b is None:
            continue
        s0 = _solid_of(b)
        s_new = fn(s0)
        if s0.marks and s_new.marks is None:
            s_new = s_new.with_marks(s_new.carried_marks(s0.marks))
        nb = _with_solid(b, s_new)
        targets.append((bid, nb))

    if not targets:
        return []

    project.checkpoint()
    updated = dict(targets)
    project.buildings = [updated.get(b.id, b) for b in project.buildings]
    project._rebuild()
    return [bid for bid, _ in targets]


def apply_joint_push_pull(
    project,
    bids: Iterable[int],
    distance: float,
    *,
    scope: str = "walls",
    face_indices: Iterable[int] | None = None,
    mitre: bool = True,
    new_sides: bool = False,
) -> list[int]:
    """Apply :func:`joint_push_pull_solid` to selected buildings in one undo step."""
    return _apply_solid_transform_to_buildings(
        project,
        bids,
        lambda s: joint_push_pull_solid(
            s,
            select_faces_by_scope(s, scope) if face_indices is None else face_indices,
            distance,
            mitre=mitre,
            new_sides=new_sides,
        ),
    )


def apply_vector_push_pull(
    project,
    bids: Iterable[int],
    vector: Iterable[float],
    distance: float | None = None,
    *,
    scope: str = "walls",
    face_indices: Iterable[int] | None = None,
    new_sides: bool = False,
) -> list[int]:
    """Apply :func:`vector_push_pull_solid` to selected buildings in one undo step."""
    return _apply_solid_transform_to_buildings(
        project,
        bids,
        lambda s: vector_push_pull_solid(
            s,
            select_faces_by_scope(s, scope) if face_indices is None else face_indices,
            vector,
            distance=distance,
            new_sides=new_sides,
        ),
    )


def apply_thicken_shell(
    project,
    bids: Iterable[int],
    thickness: float,
    *,
    direction: str = "inward",
    open_bottom: bool = False,
    scope: str = "all",
    face_indices: Iterable[int] | None = None,
) -> list[int]:
    """Apply :func:`thicken_solid_shell` to selected buildings in one undo step."""
    def _fn(s: Solid) -> Solid:
        if face_indices is not None:
            return thicken_solid_shell(s, thickness, direction=direction, face_indices=face_indices)
        if open_bottom:
            return thicken_solid_shell(s, thickness, direction=direction, open_bottom=True)
        if str(scope).strip().lower() != "all":
            return thicken_solid_shell(s, thickness, direction=direction, face_indices=select_faces_by_scope(s, scope))
        return thicken_solid_shell(s, thickness, direction=direction)

    return _apply_solid_transform_to_buildings(project, bids, _fn)
