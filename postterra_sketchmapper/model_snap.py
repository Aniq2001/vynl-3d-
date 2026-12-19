"""The real corners and edges of detailed models, for snapping (no Qt here).

Before, a model of many points (most pieces of the design library) snapped to the corners of the box round it: points
where the model has nothing. Now:

* drawing on the ground: ``plan_edges`` gives the edges of its **foot** (what stands on its lowest 2 cm), or every edge
  of a flat face;
* in 3D: ``mesh_edges`` gives its **sharp edges** (a rim, or a bend of more than 20 degrees; a smooth round surface has
  none), worked out once for a shape and shared by its copies. ``near_scene`` puts them in the snapping scene for the
  models under the mouse only, so a big design does not pay for all its models on each mouse move.
"""
from __future__ import annotations

import math
import weakref
from dataclasses import replace

import numpy as np

SHARP = math.cos(math.radians(20.0))  # a smaller bend is a round surface, not an edge
FOOT = 0.02  # m: how far over its lowest point a model's foot reaches
FLAT = 0.01  # m: a model no thicker than this is a flat face
MAX_EDGES = 40_000  # of one model (the longest)
MAX_FOOT = 400
SEEN_PX = 8.0  # an edge shorter than about this on the screen gives no end points (closer by, it does)


def feature_edges(V, F, sharp: float = SHARP) -> tuple:
    """(points, edges as index pairs) of the mesh: rims and bends sharper than *sharp* (a cosine)."""
    none = np.zeros((0, 3)), np.zeros((0, 2), np.int64)
    V, F = np.asarray(V, float).reshape(-1, 3), np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F) or not np.all(np.isfinite(V)):
        return none
    lo = V.min(axis=0)
    step = max(1e-5, float(np.ptp(V, axis=0).max()) / 2_000_000)  # points this close are one
    k = np.round((V - lo) / step).astype(np.int64)
    _, first, one = np.unique((k[:, 0] << 42) | (k[:, 1] << 21) | k[:, 2], return_index=True, return_inverse=True)
    P, F = V[first], one.reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 2] != F[:, 0])]
    if not len(F):
        return none
    n = len(P)
    s = np.sort(F, axis=1)  # the same triangle twice (a face drawn on both sides) counts once
    order = np.lexsort((s[:, 2], s[:, 1], s[:, 0]))
    s = s[order]
    F = F[order[np.concatenate([[True], np.any(s[1:] != s[:-1], axis=1)])]]
    N = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
    size = np.linalg.norm(N, axis=1)
    F, N = F[size > 1e-14], N[size > 1e-14] / size[size > 1e-14, None]
    if not len(F):
        return none
    a, b = F[:, [0, 1, 2]].ravel(), F[:, [1, 2, 0]].ravel()
    face = np.repeat(np.arange(len(F)), 3)
    key = np.minimum(a, b) * n + np.maximum(a, b)
    order = np.argsort(key, kind="stable")
    key, face, up = key[order], face[order], (a < b)[order]
    start = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
    count = np.diff(np.append(start, len(key)))
    keep = count != 2
    two = start[~keep]
    bend = np.einsum("ij,ij->i", N[face[two]], N[face[two + 1]])
    bend = np.where(up[two] == up[two + 1], -bend, bend)  # two triangles wound opposite ways
    keep[~keep] = bend < sharp
    key = key[start[keep]]
    return P, np.column_stack([key // n, key % n])


def _joined(parts) -> tuple:
    V, F, base = [], [], 0
    for p in parts:
        V.append(np.asarray(p.vertices, float).reshape(-1, 3))
        F.append(np.asarray(p.faces, np.int64).reshape(-1, 3) + base)
        base += len(V[-1])
    return (np.vstack(V), np.vstack(F)) if V else (np.zeros((0, 3)), np.zeros((0, 3), np.int64))


def _longest(A, B, most) -> tuple:
    if len(A) <= most:
        return A, B
    k = np.sort(np.argpartition(-np.linalg.norm(B - A, axis=1), most)[:most])
    return A[k], B[k]


_KEPT: dict = {}  # the parts' arrays -> (weak references to them, starts, ends)


def mesh_edges(m) -> tuple:
    """(starts, ends) of model *m*'s sharp edges in its own coordinates; copies of one shape share the work."""
    arrays = [x for p in m.parts for x in (p.vertices, p.faces)]
    key = tuple(id(x) for x in arrays)
    old = _KEPT.get(key)
    if old is not None and all(r() is x for r, x in zip(old[0], arrays)):
        return old[1], old[2]
    P, E = feature_edges(*_joined(m.parts))
    A, B = _longest(P[E[:, 0]], P[E[:, 1]], MAX_EDGES)
    if len(_KEPT) >= 64:
        for k in [k for k, v in _KEPT.items() if any(r() is None for r in v[0])]:
            del _KEPT[k]
        if sum(len(v[1]) for v in _KEPT.values()) > 1_000_000:
            _KEPT.clear()
    try:
        _KEPT[key] = (tuple(weakref.ref(x) for x in arrays), A, B)
    except TypeError:  # (not an array: not kept)
        pass
    return A, B


def plan_edges(m) -> list:
    """[((x, y), (x, y))] of model *m* for drawing on the ground: a flat face's edges, else those of its foot."""
    lo, hi = m.bounds()
    V, F = _joined(m.parts)
    V = m._to_world(V)
    if hi[2] - lo[2] >= FLAT:
        low = V[:, 2] <= float(lo[2]) + FOOT
        F = F[low[F].sum(axis=1) >= 2]  # an edge of the foot has both its triangles among these
        used, F = np.unique(F, return_inverse=True)
        V, F, low = V[used], F.reshape(-1, 3), low[used]
    P, E = feature_edges(V, F)
    A, B = P[E[:, 0]], P[E[:, 1]]
    if hi[2] - lo[2] >= FLAT:
        on = np.maximum(A[:, 2], B[:, 2]) <= float(lo[2]) + FOOT
        A, B = A[on], B[on]
        A, B = _longest(A, B, MAX_FOOT)
    A, B = np.round(A[:, :2], 6), np.round(B[:, :2], 6)
    rows = {tuple(sorted((tuple(map(float, a)), tuple(map(float, b))))) for a, b in zip(A, B)}
    return [r for r in sorted(rows) if math.dist(*r) > 1e-4]


def plan_centre(m) -> tuple:
    """The middle of model *m* seen from above: a flat face's own, else the middle of its box."""
    lo, hi = m.bounds()
    if hi[2] - lo[2] < FLAT:
        V, F = _joined(m.parts)
        T = m._to_world(V)[F] if len(F) else np.zeros((0, 3, 3))
        area = np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1)
        if area.sum() > 1e-9:
            c = np.average(T.mean(axis=1), axis=0, weights=area)
            return float(c[0]), float(c[1])
    return float(lo[0] + hi[0]) / 2, float(lo[1] + hi[1]) / 2


# ---------------------------------------------------------------------------------------------- the 3D scene
def _without(scene, owners: set):
    """*scene* without the points and edges of *owners* (the boxes of detailed models)."""
    out = {}
    for who, rows in (("endpoint_owners", ("endpoints",)), ("midpoint_owners", ("midpoints",)),
                      ("edge_owners", ("edges_a", "edges_b")), ("center_owners", ("centers",))):
        own = getattr(scene, who)
        keep = np.fromiter((o not in owners for o in own), bool, len(own))
        out[who] = tuple(o for o, k in zip(own, keep) if k)
        for r in rows:
            out[r] = getattr(scene, r)[keep]
    return replace(scene, detailed=(), detailed_boxes=np.zeros((0, 8, 3)), **out)


def near_scene(scene, project, world_to_screen, cursor, tol: float, kept: dict):
    """*scene* with the real edges and corners of the detailed models under the mouse, instead of all their boxes.
    *kept*: a dict of the caller's, so that it is worked out again only when the mouse comes over other models."""
    if not scene.detailed or world_to_screen is None:
        return scene
    if kept.get("scene") is not scene:
        kept.clear()
        kept.update(scene=scene, lean=_without(scene, set(scene.detailed)))
    xy, front = world_to_screen(scene.detailed_boxes.reshape(-1, 3))
    xy, front = np.asarray(xy, float).reshape(-1, 8, 2), np.asarray(front, bool).reshape(-1, 8)
    c = np.asarray(cursor, float)[:2]
    lo, hi = xy.min(axis=1), xy.max(axis=1)
    over = front.any(axis=1) & (~front.all(axis=1) | np.all((lo - tol <= c) & (c <= hi + tol), axis=1))
    boxes, near = scene.detailed_boxes, []
    for i in np.flatnonzero(over):
        # how long SEEN_PX is at the model, to the nearest doubling: what is smaller than that is not aimed at
        px = float(np.linalg.norm(hi[i] - lo[i])) if front[i].all() else np.inf
        metres = float(np.linalg.norm(np.ptp(boxes[i], axis=0))) / max(px, 1e-9)
        near.append((int(i), math.floor(math.log2(metres * SEEN_PX)) if metres > 0 else None))
    if not near:
        return kept["lean"]
    if kept.get("near") == near:
        return kept["got"]
    lean, by_id = kept["lean"], {m.id: m for m in project.models}
    ends, mids, As, Bs, centres, who = [], [], [], [], [], ([], [], [], [])
    for i, level in near:
        owner = scene.detailed[i]
        m = by_id.get(owner[1])
        if m is None:
            continue
        A, B = mesh_edges(m)
        A, B = m._to_world(A), m._to_world(B)
        long = np.linalg.norm(B - A, axis=1)
        least = 0.0 if level is None else 2.0 ** level
        big, middle = long >= least, long >= 3 * least
        E = np.vstack([A[big], B[big]])
        if len(E):
            E = E[np.unique(np.round(E, 5), axis=0, return_index=True)[1]]
        rows = (E, (A[middle] + B[middle]) / 2.0, A, boxes[i].mean(axis=0)[None])
        for store, r in zip((ends, mids, As, centres), rows):
            store.append(r)
        Bs.append(B)
        for w, r in zip(who, rows):
            w.extend([owner] * len(r))
    if ends:
        lean = replace(
            lean, endpoints=np.vstack([lean.endpoints, *ends]), midpoints=np.vstack([lean.midpoints, *mids]),
            edges_a=np.vstack([lean.edges_a, *As]), edges_b=np.vstack([lean.edges_b, *Bs]),
            centers=np.vstack([lean.centers, *centres]), endpoint_owners=(*lean.endpoint_owners, *who[0]),
            midpoint_owners=(*lean.midpoint_owners, *who[1]), edge_owners=(*lean.edge_owners, *who[2]),
            center_owners=(*lean.center_owners, *who[3]))
    kept.update(near=near, got=lean)
    return lean
