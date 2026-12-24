"""Smooth modelling: a model made of soft, rounded surfaces (Catmull-Clark subdivision), or of fewer triangles, and
folds that only look round (no Qt; the window part is ui/more_drawing.py).

``smoothed`` first puts flat stretches of triangles back together as the faces they were (a box is six faces, not
twelve triangles), then cuts every face into four-sided ones and moves the corners to the smooth surface. Edges that
fold by more than an angle can stay sharp. Each face keeps its colour; pictures stay where they were on it.
"""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import lines3d as ln
from .loaders import MeshPart

LEVELS = 4
MAX_TRIANGLES = 400_000  # a smoothed model has at most this many
FEW = 40  # a part of fewer triangles than this has none to spare
FLAT_COS = math.cos(math.radians(0.5))


# ---------------------------------------------------------------------------------------------- triangles to faces
def _polygons_of(V, F, tag, uv) -> tuple:
    """Flat stretches of triangles as polygons: (corners of each, tag of each, picture position at each corner or
    None). V is welded; *uv* is (n, 3, 2), one for every triangle corner, or None."""
    n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    half: dict = {}
    for f, tri in enumerate(F):
        for c in range(3):
            half.setdefault((int(tri[c]), int(tri[(c + 1) % 3])), []).append((f, c))
    parent = list(range(len(F)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    def same_picture(f, c, g, d):
        return uv is None or (np.allclose(uv[f, c], uv[g, (d + 1) % 3], atol=1e-6)
                              and np.allclose(uv[f, (c + 1) % 3], uv[g, d], atol=1e-6))

    joined = []
    for (a, b), mine in half.items():
        other = half.get((b, a), ())
        if a > b or len(mine) != 1 or len(other) != 1:
            continue
        (f, c), (g, d) = mine[0], other[0]
        if tag[f] == tag[g] and float(n[f] @ n[g]) > FLAT_COS and same_picture(f, c, g, d):
            joined.append((float(np.linalg.norm(V[a] - V[b])), f, c, g, d))
            ra, rb = find(f), find(g)
            if ra != rb:
                parent[rb] = ra
    groups: dict = {}
    for f in range(len(F)):
        groups.setdefault(find(f), []).append(f)
    polys, tags, uvs, left = [], [], [], set()

    def put(loop, t, at):
        polys.append([int(i) for i in loop])
        tags.append(int(t))
        uvs.append(at)

    for fs in groups.values():
        if len(fs) == 1 or not _whole_polygon(V, F, fs, n, tag, uv, put):
            left.update(fs)
    done = set()  # what is no simple polygon: triangles in pairs over their longest edge
    for _size, f, c, g, d in sorted(joined, reverse=True):
        if f in left and g in left and f not in done and g not in done:
            loop = [F[f, (c + 1) % 3], F[f, (c + 2) % 3], F[f, c], F[g, (d + 2) % 3]]
            if _turns_one_way(V[loop], n[f]):
                at = None if uv is None else np.array([uv[f, (c + 1) % 3], uv[f, (c + 2) % 3], uv[f, c],
                                                       uv[g, (d + 2) % 3]])
                put(loop, tag[f], at)
                done |= {f, g}
    for f in sorted(left - done):
        put(F[f], tag[f], None if uv is None else uv[f])
    return polys, np.array(tags, np.int64), uvs


def _turns_one_way(P, n) -> bool:
    a = P - np.roll(P, 1, axis=0)
    b = np.roll(P, -1, axis=0) - P
    return bool((np.cross(a, b) @ n > 1e-12).all())


def _whole_polygon(V, F, fs, n, tag, uv, put) -> bool:
    """The flat stretch *fs* as one polygon, when its outline is one ring with no corner inside and is not bent in."""
    own = {}
    for f in fs:
        for c in range(3):
            own[(int(F[f, c]), int(F[f, (c + 1) % 3]))] = (f, c)
    nxt = {a: b for a, b in own if (b, a) not in own}
    count = sum((b, a) not in own for a, b in own)
    if count != len(nxt) or count < 3 or len({i for e in own for i in e}) != count:
        return False
    start = next(iter(nxt))
    loop, at = [start], nxt[start]
    while at != start and len(loop) <= count:
        loop.append(at)
        at = nxt.get(at)
        if at is None:
            return False
    if len(loop) != count:
        return False
    if not (np.cross(V[loop] - np.roll(V[loop], 1, axis=0), np.roll(V[loop], -1, axis=0) - V[loop])
            @ n[fs[0]] > -1e-12).all():
        return False
    where = None
    if uv is not None:
        seen = {}
        for f in fs:
            for c in range(3):
                seen.setdefault(int(F[f, c]), uv[f, c])
        where = np.array([seen[i] for i in loop])
    put(loop, tag[fs[0]], where)
    return True


# ---------------------------------------------------------------------------------------------- Catmull-Clark
def _sharp_turn(V, i, ends, cos_turn: float) -> bool:
    """Does the line through corner *i* to its two neighbours *ends* turn by more than the angle?"""
    a, b = V[i] - V[ends[0]], V[ends[1]] - V[i]
    size = np.linalg.norm(a) * np.linalg.norm(b)
    return bool(size > 0 and (a @ b) / size < cos_turn)


def _one_level(V, polys, tags, uvs, sharp: set, corners: set):
    """One Catmull-Clark step: every polygon of k corners becomes k four-sided ones."""
    size = np.array([len(p) for p in polys])
    flat = np.concatenate([np.asarray(p, np.int64) for p in polys])
    owner = np.repeat(np.arange(len(polys)), size)
    first = np.concatenate([[0], np.cumsum(size)[:-1]])
    nxt = np.arange(len(flat)) + 1
    nxt[first + size - 1] = first
    prev = np.empty_like(nxt)
    prev[nxt] = np.arange(len(flat))
    nv, nf = len(V), len(polys)
    middle = np.stack([np.bincount(owner, V[flat, k], nf) for k in range(3)], axis=1) / size[:, None]
    E = np.sort(np.column_stack([flat, flat[nxt]]), axis=1)
    U, inv, count = np.unique(E, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    half = V[U].mean(axis=1)
    hard = count != 2
    if sharp:
        keys = U[:, 0] * nv + U[:, 1]
        hard = hard | np.isin(keys, np.fromiter((a * nv + b for a, b in sharp), np.int64, len(sharp)))
    across = np.stack([np.bincount(inv, middle[owner, k], len(U)) for k in range(3)], axis=1)
    edge = np.where(hard[:, None], half, (V[U].sum(axis=1) + across) / 4.0)
    # the corners
    faces_at = np.bincount(flat, minlength=nv)
    Q = np.stack([np.bincount(flat, middle[owner, k], nv) for k in range(3)], axis=1)
    ends = U.reshape(-1)
    edges_at = np.bincount(ends, minlength=nv)
    both = np.repeat(half, 2, axis=0)
    R = np.stack([np.bincount(ends, both[:, k], nv) for k in range(3)], axis=1)
    k = np.maximum(edges_at, 1)[:, None].astype(float)
    W = (Q / np.maximum(faces_at, 1)[:, None] + 2 * R / k + (k - 3) * V) / k
    he = U[hard]
    hard_at = np.bincount(he.reshape(-1), minlength=nv)
    other = np.zeros((nv, 3))
    np.add.at(other, he[:, 0], V[he[:, 1]])
    np.add.at(other, he[:, 1], V[he[:, 0]])
    crease = hard_at == 2
    W[crease] = (other[crease] + 6 * V[crease]) / 8.0
    still = (hard_at > 2) | (faces_at == 0)
    if corners:
        still[np.fromiter(corners, np.int64, len(corners))] = True
    W[still] = V[still]
    out = np.vstack([W, edge, middle])
    quads = np.column_stack([flat, nv + inv, nv + len(U) + owner, nv + inv[prev]])
    new_uv = None
    if uvs is not None:
        at = np.concatenate(uvs)
        mid = np.stack([np.bincount(owner, at[:, k], nf) for k in range(2)], axis=1) / size[:, None]
        new_uv = np.stack([at, (at + at[nxt]) / 2, mid[owner], (at + at[prev]) / 2], axis=1)
    new_sharp = set()
    if sharp:
        row = {(int(a), int(b)): e for e, (a, b) in enumerate(U)}
        for a, b in sharp:
            e = row.get((a, b))
            if e is not None:
                new_sharp |= {(a, nv + e), (b, nv + e)}
    return out, quads, tags[owner], new_uv, new_sharp


def subdivide(V, F, tag, uv=None, levels: int = 2, keep_angle: float | None = None) -> tuple:
    """(V, quads, tag of each, (n, 4, 2) picture positions or None) after *levels* steps. *uv*: (n, 3, 2) for every
    triangle corner. *keep_angle*: edges folding by more degrees than this stay sharp (None: all become round)."""
    from .face_make import mesh_edges

    polys, tags, uvs = _polygons_of(V, F, tag, uv)
    count = sum(len(p) for p in polys) * 4 ** (int(levels) - 1) * 2
    if count > MAX_TRIANGLES:
        raise ValueError(f"That would make {count:,} triangles, more than {MAX_TRIANGLES:,}: use fewer levels, or "
                         "Simplify the model first.")
    sharp, corners = set(), set()
    if keep_angle is not None:
        W, pairs = mesh_edges(V, F, float(keep_angle))  # V is welded: the same numbers unless two corners coincide
        if len(W) == len(V):
            from scipy.spatial import cKDTree

            back = cKDTree(V).query(W)[1]
            sharp = {tuple(sorted((int(back[a]), int(back[b])))) for a, b in pairs}
        at: dict = {}
        for a, b in sharp:
            at.setdefault(a, []).append(b)
            at.setdefault(b, []).append(a)
        turn = math.cos(math.radians(float(keep_angle)))
        corners = {i for i, e in at.items() if len(e) != 2 or _sharp_turn(V, i, e, turn)}
    if uv is None:
        uvs = None
    for _ in range(int(levels)):
        V, quads, tags, quv, sharp = _one_level(V, polys, tags, uvs, sharp, corners)
        polys = quads
        uvs = None if quv is None else quv
    return V, quads, tags, quv


def building_model(prj, bid: int):
    """Building *bid* as a model (walls and roof, with its materials), not put into the project."""
    from .outlines import solid_mesh
    from .project import ModelObject
    from .roofs import whole

    b = prj.building(int(bid))
    if b is None:
        raise ValueError("That building is not in the design any more.")
    if b.id in prj.locked_items()[0]:
        raise ValueError(f"'{b.name or f'Building #{b.id}'}' is locked (its tag or its group): unlock it first.")
    got = prj.building_triangles(b.id)
    objs = prj.preview_objects(b.id, *(got if len(got[1]) else solid_mesh(whole(b))))
    parts = [MeshPart(vertices=np.asarray(o.vertices, float), faces=np.asarray(o.faces, np.int64),
                      uv=o.uv if o.image is not None else None, image=o.image if o.uv is not None else None,
                      color=tuple(o.color) if o.color is not None else None, name=o.name) for o in objs if len(o.faces)]
    return ModelObject(id=-1, name=b.name or f"Building {b.id}", parts=parts, matrix=np.eye(4), layer=b.layer)


def _instead_of_building(prj, bid: int, m, parts) -> int:
    """The building makes way for a model of these world-coordinate parts, in its group and with its stickers."""
    from .solid_ops import _rehome

    owner = prj.group(prj.owner_of("building", bid))
    new = prj._add_geo_model(m.name, parts, "solid")
    new.layer = m.layer
    _rehome(prj, {bid}, set(), ("m", new.id), new.world_mesh())
    if owner is not None:
        owner.models = list(owner.models) + [new.id]
    for k, b in list(prj.attached.items()):  # things made on it stay where they are
        if b == bid:
            del prj.attached[k]
    prj.remove_items([bid], [], doors=False)
    return new.id


def _checked(prj, ids) -> list:
    out = [m for m in ln._need_free(prj, ids) if not ln.is_lines(m)]
    if not out:
        raise ValueError("Select a model first: this is for models (imported ones, faces, rings, lofts), not for "
                         "buildings.")
    return out


def _welded_model(m) -> tuple:
    """(welded V, F, tag, uv per triangle corner) of a model in the world, without flat slivers."""
    from .solid_ops import _welded, mesh_of_model

    V, F, uv, tag = mesh_of_model(m)
    W, G = _welded(V, F)
    ok = (G[:, 0] != G[:, 1]) & (G[:, 1] != G[:, 2]) & (G[:, 0] != G[:, 2])
    if not ok.any():
        raise ValueError(f"'{m.name}' has no surface.")
    return W, G[ok], tag[ok], None if uv is None else uv[F[ok]]


def smoothed_parts(m, levels: int = 2, keep_angle: float | None = None) -> list:
    """The parts (world coordinates) of model *m* made smooth."""
    levels = int(levels)
    if not 1 <= levels <= LEVELS:
        raise ValueError(f"Use 1 to {LEVELS} levels.")
    if keep_angle is not None and not 0 <= float(keep_angle) <= 180:
        raise ValueError("The angle must be between 0 and 180 degrees.")
    V, F, tag, uv = _welded_model(m)
    V, Q, tags, quv = subdivide(V, F, tag, uv, levels, keep_angle)
    parts = []
    for t in np.unique(tags):
        old, mine = m.parts[int(t)], tags == t
        q = Q[mine]
        short = (np.linalg.norm(V[q[:, 0]] - V[q[:, 2]], axis=1) <= np.linalg.norm(V[q[:, 1]] - V[q[:, 3]], axis=1))
        pick = np.where(short[:, None], [[0, 1, 2, 0, 2, 3]], [[0, 1, 3, 1, 2, 3]])
        tri = np.take_along_axis(q, pick, axis=1).reshape(-1)
        if old.image is None or quv is None:
            used, inv = np.unique(tri, return_inverse=True)
            parts.append(MeshPart(vertices=V[used], faces=inv.reshape(-1, 3).astype(np.int64), color=old.color,
                                  name=old.name))
            continue
        at = np.take_along_axis(quv[mine], pick[:, :, None], axis=1).reshape(-1, 2)
        rows, first, inv = np.unique(np.column_stack([tri, np.round(at, 7)]), axis=0, return_index=True,
                                     return_inverse=True)
        parts.append(replace(old, vertices=V[tri[first]], faces=inv.reshape(-1, 3).astype(np.int64), uv=at[first]))
    return parts


def _replace_parts(prj, rows) -> list:
    """Each model gets its new world-coordinate parts; one undo step. Returns the ids."""
    from .solid_ops import _OneStep, _unique_for

    with _OneStep(prj):
        _unique_for(prj, mids=[m.id for m, _p in rows])
        for m, parts in rows:
            parts, place = ln._based(parts)
            new = replace(prj.model(m.id), parts=parts, matrix=place)
            prj.models = [new if x.id == m.id else x for x in prj.models]
    return [m.id for m, _p in rows]


def smooth(prj, ids, levels: int = 2, keep_angle: float | None = None, bids=()) -> dict:
    """The selected models made smooth; a building among them (*bids*) becomes a smooth model. One undo step.
    {"ids", "before", "after"} (triangles)."""
    from .solid_ops import _OneStep, _unique_for

    models = _checked(prj, ids) if ids or not bids else []
    blocks = [(int(b), building_model(prj, b)) for b in bids]
    rows = [(m, smoothed_parts(m, levels, keep_angle)) for m in models]
    new = [(b, m, smoothed_parts(m, levels, keep_angle)) for b, m in blocks]
    before = sum(m.triangles for m in models) + sum(m.triangles for _b, m in blocks)
    after = sum(len(p.faces) for row in rows + new for p in row[-1])
    with _OneStep(prj):
        out = _replace_parts(prj, rows)
        _unique_for(prj, bids=[b for b, _m, _p in new])
        out += [_instead_of_building(prj, b, m, parts) for b, m, parts in new]
    return {"ids": out, "before": before, "after": after}


# ---------------------------------------------------------------------------------------------- fewer triangles
def simplified_part(p, share: float):
    """The part with about *share* of its triangles. Where it ends (an open edge, another part, a seam of its
    picture) it stays exactly as it is, so nothing comes apart."""
    import pyvista as pv
    from vtkmodules.vtkFiltersCore import vtkDecimatePro, vtkQuadricDecimation

    from .compact import weld

    V, F, uv = weld(p.vertices, p.faces, p.uv if p.image is not None else None)
    if len(F) < FEW or share >= 1.0:
        return p
    mesh = pv.PolyData.from_regular_faces(V, F)
    E = np.sort(np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    _u, count = np.unique(E, axis=0, return_counts=True)
    if uv is None and not (count == 1).any():  # closed and plain: the filter with the best shape
        dec = vtkQuadricDecimation()
        dec.SetVolumePreservation(True)
    else:
        if uv is not None:
            mesh.active_texture_coordinates = uv
        dec = vtkDecimatePro()  # only takes corners away, and none of the open edge's
        dec.PreserveTopologyOn()
        dec.SplittingOff()
        dec.BoundaryVertexDeletionOff()
    dec.SetInputData(mesh)
    dec.SetTargetReduction(float(np.clip(1.0 - share, 0.0, 0.995)))
    dec.Update()
    out = pv.wrap(dec.GetOutput())
    if not out.n_cells or not out.is_all_triangles:
        return p
    G = np.asarray(out.faces).reshape(-1, 4)[:, 1:].astype(np.int64)
    W = np.asarray(out.points, float)
    t = None
    if uv is not None:
        t = out.active_texture_coordinates
        if t is None or len(t) != len(W):
            return p  # never lose the picture
    used, inv = np.unique(G, return_inverse=True)
    if len(G) >= len(p.faces):
        return p
    return replace(p, vertices=W[used], faces=inv.reshape(-1, 3).astype(np.int64),
                   uv=None if t is None else np.asarray(t, float)[used])


def simplify(prj, ids, share: float | None = None, target: int | None = None) -> dict:
    """The selected models with fewer triangles: about *share* (0..1) of them, or about *target* in all. One undo
    step. {"ids", "before", "after"}."""
    models = _checked(prj, ids)
    before = sum(m.triangles for m in models)
    if target is not None:
        if int(target) < 4:
            raise ValueError("Keep at least 4 triangles.")
        share = int(target) / max(before, 1)
        if share >= 1.0:
            raise ValueError(f"There are only {before:,} triangles: type a smaller number.")
    if share is None or not math.isfinite(share) or not 0.0 < share < 1.0:
        raise ValueError("Type how much to keep: a share like 50%, or a number of triangles.")
    rows = []
    for m in models:
        parts = [simplified_part(p, share) for p in m.parts]
        rows.append((m, [replace(p, vertices=m._to_world(p.vertices), faces=p.faces[:, ::-1] if m.mirrored else p.faces)
                         for p in parts]))
    after = sum(len(p.faces) for _m, ps in rows for p in ps)
    if after >= before:
        raise ValueError("No triangles could be taken away without breaking the shape: these models are as simple "
                         "as they can be.")
    return {"ids": _replace_parts(prj, rows), "before": before, "after": after}


# ---------------------------------------------------------------------------------------------- folds that look round
def soften(prj, ids, angle: float | None) -> int:
    """Folds of up to *angle* degrees of these models look round and show no line (0: none do; None: as the rest of
    the design). One undo step. Returns how many models changed."""
    models = _checked(prj, ids)
    if angle is not None and not (math.isfinite(float(angle)) and 0 <= float(angle) <= 180):
        raise ValueError("The angle must be between 0 and 180 degrees.")
    now = prj.soft_models
    new = {k: v for k, v in now.items() if prj.model(k) is not None and k not in {m.id for m in models}}
    if angle is not None:
        new.update({m.id: float(angle) for m in models})
    changed = sum(now.get(m.id) != new.get(m.id) for m in models)
    if changed:
        prj.checkpoint()
        prj.soft_models = new
    return changed


def soft_mesh(V, F, uv, angle: float) -> tuple:
    """(V, F, uv, normals) to draw the surface with folds of up to *angle* degrees looking round, also where triangles
    do not share their corners. Every triangle gets corners of its own."""
    import pyvista as pv
    from vtkmodules.vtkFiltersCore import vtkPolyDataNormals

    from .solid_ops import _welded

    V, F = np.asarray(V, float), np.asarray(F, np.int64)
    W, G = _welded(V, F)
    mesh = pv.PolyData.from_regular_faces(W, G)
    f = vtkPolyDataNormals()
    f.SetInputData(mesh)
    f.SetFeatureAngle(float(angle))
    f.SplittingOn()
    f.ConsistencyOff()
    f.AutoOrientNormalsOff()
    f.Update()
    out = pv.wrap(f.GetOutput())
    at = np.asarray(out.faces).reshape(-1, 4)[:, 1:] if out.n_cells == len(F) else None
    T = V[F]
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    normals = np.repeat(n / np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None], 3, axis=0)
    k = F.reshape(-1)
    if at is not None:  # the filter says which corners are one; each face counts by its angle there, so how a wall is
        a, b = np.roll(T, -1, axis=1) - T, np.roll(T, 1, axis=1) - T  # cut into triangles does not show
        size = np.linalg.norm(a, axis=2) * np.linalg.norm(b, axis=2)
        wide = np.arccos(np.clip((a * b).sum(axis=2) / np.maximum(size, 1e-300), -1, 1)).reshape(-1)
        one = at.reshape(-1)
        total = np.stack([np.bincount(one, normals[:, i] * wide) for i in range(3)], axis=1)[one]
        long = np.linalg.norm(total, axis=1)
        normals = np.where((long > 1e-9)[:, None], total / np.maximum(long, 1e-300)[:, None], normals)
    return V[k], np.arange(len(k)).reshape(-1, 3), None if uv is None else np.asarray(uv)[k], normals
