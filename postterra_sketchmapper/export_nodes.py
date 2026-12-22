"""The design as a list of things to export, one for each building, placed model, room wall and sticker (no Qt).

``Project.scene_objects`` gives the surfaces as they are drawn: all the brick walls of every building in one surface.
Formats that keep things apart by name (IFC, FBX, the web page) want the opposite: one entry for each thing, with its
own surfaces, colours and pictures. :func:`scene_nodes` gives that. Hidden layers and storeys are left out, as in the
other exports. Everything is in the design's own metres, Z up.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOM_COLOUR = (233, 228, 218)  # the rooms' walls, as the window draws them (ui/roomtool.py)
WELD = 1e-5  # metres: corners this close are one corner


@dataclass(eq=False)
class Piece:
    """The triangles of one thing that share one look."""

    name: str
    vertices: np.ndarray  # (N, 3) float
    faces: np.ndarray  # (M, 3) int64
    uv: np.ndarray | None = None  # (N, 2), v up; only with an image
    image: np.ndarray | None = None  # (H, W, 3 | 4) uint8
    color: tuple = (200, 200, 200)  # RGB 0..255 (what the image is tinted with, when there is one)
    opacity: float = 1.0


@dataclass(eq=False)
class Node:
    """One thing of the design."""

    key: tuple  # ("building", id), ("model", id), ("room", n), ("sticker", n) or ("scan", n)
    name: str
    pieces: list = field(default_factory=list)
    item: object = None  # the Building, ModelObject, ...
    hint: str = ""  # what it is, when the design says so: "wall", "slab"

    def mesh(self) -> tuple:
        """(V, F): all its pieces in one mesh."""
        V, F, at = [], [], 0
        for p in self.pieces:
            V.append(p.vertices)
            F.append(p.faces + at)
            at += len(p.vertices)
        if not V:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
        return np.vstack(V), np.vstack(F)


def picture(img) -> np.ndarray | None:
    """An image as (H, W, 3 | 4) uint8, or None when it can't be used."""
    if img is None:
        return None
    a = np.asarray(img)
    if a.ndim == 2:
        a = a[..., None]
    if a.ndim != 3 or 0 in a.shape:
        return None
    if a.dtype != np.uint8:
        a = np.clip(np.nan_to_num(a.astype(float)), 0, 255).astype(np.uint8)
    if a.shape[2] == 1:
        a = np.repeat(a, 3, axis=2)
    elif a.shape[2] == 2:  # grey and alpha
        a = np.concatenate([np.repeat(a[..., :1], 3, axis=2), a[..., 1:]], axis=2)
    return a[..., :4]  # not a copy: a hundred trees may show one picture


def see_through(img) -> bool:
    return img is not None and img.shape[2] == 4 and int(img[..., 3].min()) < 255


def clean(V, F, uv=None) -> tuple:
    """(V, F, uv) with only good triangles (real numbers, some area) and the corners they use."""
    V = np.asarray(V, float).reshape(-1, 3)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if len(F):
        F = F[((F >= 0) & (F < len(V))).all(axis=1)]
    if len(F):
        F = F[np.isfinite(V[F]).all(axis=(1, 2))]
    if len(F):
        t = V[F]
        F = F[np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1) > 1e-12]
    used, inv = np.unique(F.ravel(), return_inverse=True)
    if uv is not None:
        uv = np.asarray(uv, float).reshape(-1, 2)
        uv = np.nan_to_num(uv[used], posinf=0.0, neginf=0.0) if len(uv) == len(V) else None
    return V[used], np.asarray(inv, np.int64).reshape(-1, 3), uv


def _piece(o, faces=None, pictures=None) -> Piece | None:
    """A scene object (export.SceneObject), or only its *faces*, as a Piece. *pictures*: those of the pieces made so
    far, so that pieces with the same picture get the same array (a writer then writes it once)."""
    img = None
    if o.uv is not None and o.image is not None:
        pictures = {} if pictures is None else pictures
        if id(o.image) not in pictures:
            pictures[id(o.image)] = (o.image, picture(o.image))  # (it is held: its id is not used again)
        img = pictures[id(o.image)][1]
    V, F, uv = clean(o.vertices, o.faces if faces is None else np.asarray(o.faces)[faces], o.uv if img is not None
                     else None)
    if not len(F):
        return None
    if uv is None:
        img = None
    colour = o.color if o.color is not None else ((255, 255, 255) if img is not None else (200, 200, 200))
    opacity = float(o.opacity) * float(getattr(o.pbr, "opacity", 1.0) if o.pbr is not None else 1.0)
    return Piece(str(o.name), V, F, uv, img, tuple(int(min(255, max(0, round(float(c))))) for c in colour[:3]),
                 min(1.0, max(0.0, opacity)))


def building_name(b) -> str:
    return (getattr(b, "name", "") or "").strip() or f"Building {b.id}"


def _surfaces(project) -> list:
    """project.model_objects, with the buildings made now when their 3D model isn't built."""
    if project.building_mesh is not None or not project.buildings or project.mesh_data is not None:
        return project.model_objects()
    mesh = project._building_mesh_now()
    if not len(mesh.faces):
        return project.model_objects()
    hidden, _models = project.hidden_items()
    return project._mesh_objects(mesh, hidden) + project.model_objects(scan=False)


def _room_nodes(project) -> list:
    """The rooms' walls and floors, each piece a node of its own."""
    if not getattr(project, "rooms", None):
        return []
    from . import room_ops
    from .sheets.section import bodies

    hidden = {lay.name for lay in project.layers if not lay.visible}
    off = [st for st in project.storeys if not st.visible]
    rooms = [r for r in project.rooms if r.layer not in hidden]
    if off:
        from .storeys import room_on_storey

        rooms = [r for r in rooms if not any(room_on_storey(r, st) for st in off)]
    out = []
    for level in room_ops._levels(rooms):
        solid = room_ops.rooms_solid(project, level)
        if solid is None or not solid.faces:
            continue
        v, f, _owner = solid.triangles()
        if not len(f):
            continue
        body = bodies(v[f])
        floor = min(r.base_z for r in level)
        for k in range(int(body.max()) + 1):
            V, F, _ = clean(v, f[body == k])
            if not len(F):
                continue
            slab = float(V[:, 2].max()) <= floor + 1e-3
            n = len(out) + 1
            what = "Floor" if slab else "Wall"
            out.append(Node(("room", n), f"{what} {n}", [Piece(what, V, F, color=ROOM_COLOUR)], level,
                            "slab" if slab else "wall"))
    return out


def scene_nodes(project, stickers: bool = True, rooms: bool = True) -> list:
    """Every visible thing of the design as a Node, the buildings first."""
    by_id = {b.id: b for b in project.buildings}
    models = {m.id: m for m in project.models}
    nodes: dict = {}
    pictures: dict = {}
    extra = []

    def put(key, name, item, piece):
        if piece is None:
            return
        node = nodes.get(key)
        if node is None:
            node = nodes[key] = Node(key, name, [], item)
        node.pieces.append(piece)

    for o in _surfaces(project):
        if o.model_id is not None:
            m = models.get(o.model_id)
            put(("model", int(o.model_id)), (m.name if m is not None else "") or f"Model {o.model_id}", m,
                _piece(o, None, pictures))
        elif o.building_ids is not None:
            ids = np.asarray(o.building_ids)
            order = np.argsort(ids, kind="stable")
            cut = np.flatnonzero(np.diff(ids[order])) + 1
            for part in np.split(order, cut):
                if not len(part):
                    continue
                bid = int(ids[part[0]])
                b = by_id.get(bid)
                put(("building", bid), building_name(b) if b is not None else f"Building {bid}", b,
                    _piece(o, part, pictures))
        else:
            p = _piece(o, None, pictures)
            if p is not None:
                extra.append(Node(("scan", len(extra) + 1), str(o.name) or "Scan", [p]))
    rank = {b.id: i for i, b in enumerate(project.buildings)}
    out = sorted((n for k, n in nodes.items() if k[0] == "building"), key=lambda n: rank.get(n.key[1], 0))
    out += [n for k, n in nodes.items() if k[0] == "model"] + extra
    if rooms:
        out += _room_nodes(project)
    if stickers:
        for i, o in enumerate(project.sticker_objects(), 1):
            p = _piece(o, None, pictures)
            if p is not None:
                out.append(Node(("sticker", i), str(o.name).removeprefix("sticker_") or f"Sticker {i}", [p]))
    return out


# =========================================================================== mesh helpers
def welded(V, F) -> tuple:
    """(V, F) with corners within WELD of each other joined and the triangles that fall flat left out."""
    V, F = np.asarray(V, float).reshape(-1, 3), np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return V[:0], F
    _q, first, inv = np.unique(np.round(V / WELD).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    F = np.asarray(inv).reshape(-1)[F]
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    used, inv = np.unique(F.ravel(), return_inverse=True)
    return V[first][used], np.asarray(inv, np.int64).reshape(-1, 3)


def is_closed(F) -> bool:
    """Whether welded triangles *F* leave no gap: each edge is used as often one way as the other."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return False
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    n = int(F.max()) + 1
    forth, back = np.sort(e[:, 0] * n + e[:, 1]), np.sort(e[:, 1] * n + e[:, 0])
    return bool(np.array_equal(forth, back))


def volume(V, F) -> float:
    if not len(F):
        return 0.0
    t = np.asarray(V, float)[F]
    t = t - t.reshape(-1, 3).mean(axis=0)
    return float(np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() / 6.0)


def area(V, F) -> float:
    if not len(F):
        return 0.0
    t = np.asarray(V, float)[F]
    return float(np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2.0)


def corner_normals(V, F, smooth_deg: float = 20.0) -> np.ndarray:
    """(M, 3, 3) the normal at each corner of each triangle: round surfaces smooth, edges sharper than *smooth_deg*
    crisp (a corner takes in only the faces round it that lie within that angle of its own face)."""
    V, F = np.asarray(V, float), np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return np.zeros((0, 3, 3))
    t = V[F]
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.linalg.norm(n, axis=1, keepdims=True)
    unit = n / np.where(size > 0, size, 1.0)
    # each face counts by its angle at the corner, so how a flat wall is cut in triangles makes no difference
    side = [t[:, (i + 1) % 3] - t[:, i] for i in range(3)]
    angle = np.stack([np.arctan2(size[:, 0], -np.einsum("ij,ij->i", side[i], side[i - 1])) for i in range(3)], axis=1)
    weight = angle.ravel()[:, None]
    _q, inv = np.unique(np.round(V / WELD).astype(np.int64), axis=0, return_inverse=True)
    at = np.asarray(inv).reshape(-1)[F].ravel()
    face = np.repeat(np.arange(len(F)), 3)
    order = np.argsort(at, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(at[order]) != 0])
    counts = np.diff(np.r_[starts, len(order)])
    out = np.repeat(unit, 3, axis=0)
    limit = np.cos(np.radians(smooth_deg))
    for k in np.unique(counts):
        if k < 2 or k > 600:  # hundreds of faces at one corner: the tip of a fan, left as it is
            continue
        rows = order[starts[counts == k][:, None] + np.arange(k)]  # (corners of the mesh, k)
        step = max(1, 2_000_000 // int(k * k))
        for i in range(0, len(rows), step):
            r = rows[i:i + step]
            u, w = unit[face[r]], unit[face[r]] * weight[r]
            near = np.einsum("aic,ajc->aij", u, u) >= limit
            s = np.einsum("aij,ajc->aic", near.astype(float), w)
            ln = np.linalg.norm(s, axis=2, keepdims=True)
            out[r] = np.where(ln > 1e-30, s / np.where(ln > 1e-30, ln, 1.0), u)
    return out.reshape(-1, 3, 3)


def write_whole(path, data: bytes) -> Path:
    """Write *data* to *path* all at once: a write that fails half way leaves the old file as it was."""
    path = Path(path)
    part = path.with_name(path.name + ".part")
    try:
        part.write_bytes(data)
        os.replace(part, path)
    finally:
        if part.exists():
            part.unlink()
    return path
