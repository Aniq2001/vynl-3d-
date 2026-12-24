"""Solid Tools on buildings and models: Union, Subtract, Intersect, Trim, Split and Outer Shell, plus Check solid and
Fix solid (the engine is csg.py; ui/extension_tools.py is the mouse and the menus).

An item is ("b", building id), ("m", model id) or ("g", group id): a group is one thing (its members joined first);
a component copy is made unique first, so the other copies stay as they were. Every operation is one undo step.
The result keeps the first one's id, name, tag and paint (for Subtract and Trim: the thing being cut, since the first
click there is the cutter). Building with building gives a building made of faces you can keep editing; anything
with a model gives a model, coloured as its pieces were (a building's walls, roof and floor colours).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from . import csg
from . import dimensions as dims
from .compact import weld
from .loaders import MeshPart
from .outlines import FLOOR, ROOF, WALL
from .solid import FaceError, Solid

NEAR = 0.05  # m: a sticker or dimension this close to the result's surface stays
SOLID_OPS = ("union", "subtract", "intersect", "trim", "split")
WORDS = {"union": "Union", "subtract": "Subtract", "intersect": "Intersect", "trim": "Trim", "split": "Split",
         "shell": "Outer Shell"}


# ---------------------------------------------------------------------------------------------- meshes of things
def mesh_of_building(b) -> tuple:
    """The building's faces as a closed mesh; tags 0 walls, 1 roof, 2 floor."""
    from .project import _solid_of

    s = _solid_of(b)
    V, F, faces = s.triangles()
    nz = s.normals()[faces][:, 2] if len(faces) else np.zeros(0)
    tag = np.where(nz > 0.3, 1, np.where(nz < -0.3, 2, 0)).astype(np.int64)
    return V, np.asarray(F, np.int64), None, tag


def mesh_of_model(m) -> tuple:
    """All the model's parts in world coordinates; the tag is the part's number."""
    Vs, Fs, UVs, tags, k, any_uv = [], [], [], [], 0, False
    for i, (_name, v, f, uv, _image, _colour) in enumerate(m.world_parts()):
        v = np.asarray(v, float).reshape(-1, 3)
        Vs.append(v)
        Fs.append(np.asarray(f, np.int64).reshape(-1, 3) + k)
        if uv is not None and len(uv) == len(v):
            UVs.append(np.asarray(uv, float).reshape(-1, 2))
            any_uv = True
        else:
            UVs.append(np.zeros((len(v), 2)))
        tags.append(np.full(len(f), i, np.int64))
        k += len(v)
    if not Vs:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64), None, np.zeros(0, np.int64)
    return np.vstack(Vs), np.vstack(Fs), (np.vstack(UVs) if any_uv else None), np.concatenate(tags)


def _welded(V, F, tol: float = 1e-6) -> tuple:
    V = np.asarray(V, float).reshape(-1, 3)
    if not len(V):
        return V, np.asarray(F, np.int64).reshape(-1, 3)
    _u, first, inv = np.unique(np.round(V / tol).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return V[first], inv.reshape(-1)[np.asarray(F, np.int64).reshape(-1, 3)]


def _closed(V, F) -> bool:
    _V, F = _welded(V, F)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]  # a sliver with two corners on one
    return len(F) > 0 and csg.open_edges(F) == 0  # point is no gap (the engine leaves some on dense curved models)


def _piece_labels(F) -> np.ndarray:
    """For each triangle, the number of the piece it is in (triangles joined through shared corners)."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return np.zeros(0, np.int64)
    parent = np.arange(int(F.max()) + 1)

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b, c in F:
        ra, rb, rc = find(a), find(b), find(c)
        parent[rb] = ra
        parent[rc] = ra
    roots = np.array([find(int(a)) for a in F[:, 0]])
    return np.unique(roots, return_inverse=True)[1].reshape(-1)


def _pieces(F) -> int:
    lab = _piece_labels(F)
    return int(lab.max()) + 1 if len(lab) else 0


def _split_mesh(mesh) -> list:
    """The separate pieces of a (V, F, UV, tag) mesh, the biggest first."""
    V, F, UV, tag = mesh
    _wv, wf = _welded(V, F)
    lab = _piece_labels(wf)
    if len(lab) == 0 or lab.max() == 0:
        return [mesh]
    out = []
    for k in range(int(lab.max()) + 1):
        sel = lab == k
        used, inv = np.unique(F[sel], return_inverse=True)
        out.append((V[used], inv.reshape(-1, 3).astype(np.int64), UV[used] if UV is not None else None,
                    np.asarray(tag)[sel]))
    return sorted(out, key=lambda m: -abs(_volume(m)))


def _flat_faces(V, F, angle_deg: float = 0.5, dist: float = 1e-3) -> list:
    """Triangles that join edge to edge on one plane become one face [outer loop, holes...]: each face's loops are
    its edges with no partner inside it (no polygon union, so slivers can't upset it). A group whose edges don't
    make simple loops stays as its triangles."""
    F = np.asarray(F, np.int64).reshape(-1, 3)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    n = np.cross(b - a, c - a)
    n /= np.maximum(np.linalg.norm(n, axis=1), 1e-300)[:, None]
    off = np.einsum("ij,ij->i", n, a)
    parent = np.arange(len(F))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cos = np.cos(np.radians(angle_deg))
    for uses in _edge_faces(F).values():
        if len(uses) == 2:
            f, g = uses[0][0], uses[1][0]
            if n[f] @ n[g] >= cos and abs(off[f] - off[g]) < dist:
                parent[find(g)] = find(f)
    groups = {}
    for f in range(len(F)):
        groups.setdefault(find(f), []).append(f)
    faces = []
    for members in groups.values():
        if len(members) == 1:
            faces.append([[int(i) for i in F[members[0]]]])
            continue
        own = {(int(F[f, k]), int(F[f, (k + 1) % 3])) for f in members for k in range(3)}
        nxt = {}
        simple = True
        for u, v in own:
            if (v, u) not in own:
                if u in nxt:
                    simple = False
                    break
                nxt[u] = v
        loops, seen = [], set()
        for start in (list(nxt) if simple else []):
            if start in seen:
                continue
            loop, u = [], start
            while u not in seen:
                seen.add(u)
                loop.append(u)
                u = nxt.get(u)
                if u is None:
                    simple = False
                    break
            if not simple or u != start:
                simple = False
                break
            loops.append(loop)
        normal = n[members].sum(axis=0)
        normal /= max(np.linalg.norm(normal), 1e-300)
        signed = [float(np.cross(V[lp], np.roll(V[lp], -1, axis=0)).sum(axis=0) @ normal) for lp in loops]
        outer = [k for k, s in enumerate(signed) if s > 0]
        if not simple or len(outer) != 1:
            faces.extend([[int(i) for i in F[f]]] for f in members)
            continue
        faces.append([loops[outer[0]]] + [lp for k, lp in enumerate(loops) if k != outer[0]])
    return faces


def solid_from_mesh(V, F) -> Solid:
    """A Solid of planar faces from a closed triangle mesh (triangles on one plane become one face)."""
    V, F = _welded(np.asarray(V, float), F, 1e-7)
    F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    s = Solid._cleaned(V, _flat_faces(V, F))
    if not s.is_closed():
        raise FaceError("The result isn't closed.")
    return s


# ---------------------------------------------------------------------------------------------- what is picked
@dataclass
class _Item:
    kind: str  # "b", "m" or "g"
    id: int
    label: str
    bids: set = field(default_factory=set)
    mids: set = field(default_factory=set)
    mesh: tuple = None
    palette: list = field(default_factory=list)  # per tag: (colour, image, name)
    layer: str = "0"
    name: str = ""


def _building_palette(prj) -> list:
    return [(tuple(prj.colors[WALL]), None, "Walls"), (tuple(prj.colors[ROOF]), None, "Roof"),
            (tuple(prj.colors[FLOOR]), None, "Floor")]


def _model_palette(m) -> list:
    out = []
    for i, p in enumerate(m.parts):
        colour = m.color if m.color is not None else (p.color if p.color is not None else (200, 200, 200))
        out.append((tuple(colour), None if m.color is not None else p.image, p.name or f"part{i}"))
    return out


def _joined(a: tuple, pa: list, b: tuple, pb: list, op: str = "union") -> tuple:
    """csg of two meshes with their palettes: b's tags move past a's."""
    Vb, Fb, UVb, tb = b
    mesh = csg.csg(op, a, (Vb, Fb, UVb, np.asarray(tb, np.int64) + len(pa)))
    return mesh, pa + pb


def _resolve(prj, item) -> _Item:
    kind, iid = str(item[0])[:1], int(item[1])
    if kind == "b":
        b = prj.building(iid)
        if b is None:
            raise ValueError("There is no such building.")
        label = f"'{b.name}'" if b.name else f"Building #{b.id}"
        return _Item("b", iid, label, {iid}, set(), mesh_of_building(b), _building_palette(prj), b.layer, b.name)
    if kind == "m":
        m = prj.model(iid)
        if m is None:
            raise ValueError("There is no such model.")
        mesh = mesh_of_model(m)
        if not _closed(mesh[0], mesh[1]):
            raise ValueError(f"'{m.name}' isn't a closed solid: use Check solid, then Fix solid, first.")
        return _Item("m", iid, f"'{m.name}'", set(), {iid}, mesh, _model_palette(m), m.layer, m.name)
    if kind == "g":
        g = prj.group(iid)
        if g is None:
            raise ValueError("There is no such group.")
        bids, mids = prj.group_items(iid)
        if not bids and not mids:
            raise ValueError("That group is empty.")
        mesh, palette, layer = None, [], "0"
        for sub in [("b", i) for i in sorted(bids)] + [("m", i) for i in sorted(mids)]:
            it = _resolve(prj, sub)
            layer = layer if mesh is not None else it.layer
            if mesh is None:
                mesh, palette = it.mesh, it.palette
            else:
                mesh, palette = _joined(mesh, palette, it.mesh, it.palette)
        name = getattr(g, "name", "") or (g.definition if getattr(g, "definition", None) else "Group")
        return _Item("g", iid, f"'{name}'", set(bids), set(mids), mesh, palette, layer, name)
    raise ValueError("Pick buildings, models or groups.")


def _check_free(prj, items):
    lb, lm = prj.locked_items()
    for it in items:
        if it.bids & lb or it.mids & lm or (it.kind == "g" and getattr(prj.group(it.id), "locked", False)):
            raise ValueError(f"{it.label} is locked (its tag or its group): unlock it first.")
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if (a.bids & b.bids) or (a.mids & b.mids):
                raise ValueError("Pick two different things.")


def _volume(mesh) -> float:
    return csg.mesh_volume(mesh[0], mesh[1])


def _empty(mesh) -> bool:
    return len(mesh[1]) == 0 or abs(_volume(mesh)) < 1e-9


# ---------------------------------------------------------------------------------------------- putting results back
def _model_parts(mesh, palette) -> list:
    V, F, UV, tag = mesh
    parts = []
    for t in sorted(set(np.asarray(tag).tolist())):
        f = F[tag == t]
        used, inv = np.unique(f, return_inverse=True)
        colour, image, name = palette[t] if t < len(palette) else ((200, 200, 200), None, f"part{t}")
        uv = UV[used] if (UV is not None and image is not None) else None
        parts.append(MeshPart(vertices=V[used].copy(), faces=inv.reshape(-1, 3).astype(np.int64), uv=uv,
                              image=image if uv is not None else None, color=tuple(colour), name=name))
    return parts


def _set_model_parts(prj, m, parts):
    """Model *m* made of these world-coordinate parts (id, name, tag and paint kept)."""
    from .project import _translation

    allv = np.vstack([p.vertices for p in parts])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    m.parts = [replace(p, vertices=p.vertices - base) for p in parts]
    m.matrix = _translation(*base)


def _keep_near(prj, kind: str, iid: int, mesh):
    """Stickers and owned dimensions of the thing stay only where they still sit on its surface."""
    V, F = np.asarray(mesh[0], float), np.asarray(mesh[1], np.int64)
    attr = "building_id" if kind == "b" else "model_id"
    prj.stickers = [st for st in prj.stickers if getattr(st, attr) != iid
                    or dims._near(np.asarray(st.center, float), V, F, NEAR)]
    prj.dimensions = [d for d in prj.dimensions if d.get("owner") != [kind, iid]
                      or (dims._near(np.asarray(d["a"], float), V, F, NEAR)
                          and dims._near(np.asarray(d["b"], float), V, F, NEAR))]


def _new_building(prj, nb, keeper_id, old_building=None, old_face_textures=None) -> int:
    nid = max(b.id for b in prj.buildings) + 1
    created = replace(nb, id=nid)
    prj.buildings.append(created)
    if keeper_id in prj.building_textures:
        prj.building_textures[nid] = dict(prj.building_textures[keeper_id])
    src_ft = old_face_textures if old_face_textures is not None else prj.building_face_textures.get(keeper_id)
    if src_ft:
        if old_building is not None and hasattr(prj, "_migrate_face_textures"):
            prj._migrate_face_textures(old_building, created, source_textures=src_ft, target_id=nid)
        else:
            prj.building_face_textures[nid] = dict(src_ft)
    return nid


def _place(prj, mesh, palette, keeper: _Item, as_building: bool, new: bool = False, extra=None) -> tuple:
    """Put a result into the project: ("b", id) or ("m", id). *keeper* gives its id (unless *new*), name, tag and
    paint; a building result that can't stand as a building (no floor, not closed) becomes a model. A building
    result in separate pieces (a cut right through) is one building per piece: the biggest keeps the id, the others
    are new and go into *extra*."""
    from .project import _with_solid

    if as_building and keeper.kind == "b":
        old = prj.building(keeper.id)
        old_ft = dict(getattr(prj, "building_face_textures", {}).get(keeper.id, {}))
        pieces = _split_mesh(mesh)
        try:
            nbs = [_with_solid(old, solid_from_mesh(p[0], p[1])) for p in pieces]
        except FaceError:
            nbs = None
        if nbs:
            if new:
                return "b", _new_building(prj, nbs[0], keeper.id, old_building=old, old_face_textures=old_ft)
            i = next(k for k, b in enumerate(prj.buildings) if b.id == keeper.id)
            prj.buildings[i] = nbs[0]
            if old_ft and old is not None and hasattr(prj, "_migrate_face_textures"):
                prj._migrate_face_textures(old, nbs[0], source_textures=old_ft, target_id=keeper.id)
            _keep_near(prj, "b", keeper.id, mesh)
            for nb, p in zip(nbs[1:], pieces[1:]):
                nid = _new_building(prj, nb, keeper.id, old_building=old, old_face_textures=old_ft)
                _rehome(prj, {keeper.id}, set(), ("b", nid), p)
                if extra is not None:
                    extra.append(("b", nid))
            return "b", keeper.id
    parts = _model_parts(mesh, palette)
    if keeper.kind == "m" and not new:
        m = prj.model(keeper.id)
        _set_model_parts(prj, m, parts)
        _keep_near(prj, "m", keeper.id, mesh)
        return "m", m.id
    m = prj._add_geo_model(keeper.name or "Solid", parts, "solid")
    m.layer = keeper.layer
    if keeper.kind == "m":
        m.color = prj.model(keeper.id).color
    return "m", m.id


def _rehome(prj, gone_b: set, gone_m: set, res, mesh):
    """Stickers and owned dimensions of the things in *gone_b* / *gone_m* that sit on *mesh* (the result *res*) go
    to it; the others are left as they are."""
    kind, rid = res
    V, F = np.asarray(mesh[0], float), np.asarray(mesh[1], np.int64)

    def on(p):
        return dims._near(np.asarray(p, float), V, F, NEAR)

    def theirs(k, i):
        return (k == "b" and i in gone_b) or (k == "m" and i in gone_m)

    prj.stickers = [replace(st, building_id=rid if kind == "b" else None, model_id=rid if kind == "m" else None)
                    if (theirs("b", st.building_id) or theirs("m", st.model_id)) and on(st.center) else st
                    for st in prj.stickers]
    prj.dimensions = [dict(d, owner=[kind, rid]) if d.get("owner") and theirs(*d["owner"]) and on(d["a"])
                      and on(d["b"]) else d for d in prj.dimensions]


def _remove(prj, items, kept: set, into_building: int | None, result=None):
    """Take away the inputs' things not kept, with the models made on them; those go to *into_building* instead
    when it is given (a Union). Stickers and dimensions of theirs that sit on *result* ((res, mesh)) go to it."""
    bids = set().union(*(it.bids for it in items)) - {i for k, i in kept if k == "b"}
    mids = set().union(*(it.mids for it in items)) - {i for k, i in kept if k == "m"}
    if result is not None:
        _rehome(prj, bids, mids, *result)
    if into_building is not None:
        for m, b in list(prj.attached.items()):
            if b in bids and m not in mids:
                prj.attached[m] = into_building
    if bids or mids:
        prj.remove_items(bids, mids, doors=False)


class _OneStep:
    """Everything inside is one undo step: inner calls that would add a step of their own don't."""

    def __init__(self, prj):
        self.prj = prj

    def __enter__(self):
        self.inner = "checkpoint" in vars(self.prj)  # inside another one step: that one keeps the step
        self.prj.checkpoint()
        if not self.inner:
            self.prj.checkpoint = lambda: None
        return self

    def __exit__(self, *exc):
        if self.inner:
            return False
        del self.prj.checkpoint
        if self.prj.building_mesh is not None:
            self.prj._rebuild()
        else:
            self.prj._refresh_stickers()
        return False


def _unique_for(prj, bids=(), mids=()):
    """The component copies holding these buildings / models are made unique first, so editing them never changes
    the other copies (outermost first). No undo step of its own: call it right after the step's checkpoint."""
    inner = "checkpoint" in vars(prj)
    if not inner:
        prj.checkpoint = lambda: None
    try:
        for kind, ids in (("building", bids), ("model", mids)):
            for iid in ids:
                for gid in reversed(prj.item_chain(kind, int(iid))):
                    g = prj.group(gid)
                    if g is not None and g.is_component and len(prj.instances(g.definition)) > 1:
                        prj.make_unique(gid)
    finally:
        if not inner:
            del prj.checkpoint


def _make_unique(prj, items):
    for it in items:
        if it.kind == "g":
            g = prj.group(it.id)
            if g is not None and g.is_component and len(prj.instances(g.definition)) > 1:
                prj.make_unique(it.id)


# ---------------------------------------------------------------------------------------------- the operations
def prepare(prj, op: str, first=None, second=None, items=None) -> dict:
    """Work out an operation without changing anything (safe on a helper thread); apply() puts it in. For Subtract
    and Trim *first* is the cutter and *second* what it cuts; Outer Shell ("shell") takes *items*."""
    if op == "shell":
        its = [_resolve(prj, x) for x in (items or [])]
        if len(its) < 2:
            raise ValueError("Pick two or more things for Outer Shell.")
        _check_free(prj, its)
        try:
            mesh, palette = its[0].mesh, its[0].palette
            for it in its[1:]:
                mesh, palette = _joined(mesh, palette, it.mesh, it.palette, "union")
        except csg.TooBig as e:
            raise ValueError(str(e)) from None
        if _pieces(_welded(mesh[0], mesh[1])[1]) > 1:
            raise ValueError("They don't all touch: Outer Shell needs one joined shape.")
        _need_closed(mesh)
        return {"op": op, "items": its, "result": mesh, "palette": palette}
    if op not in SOLID_OPS:
        raise ValueError(f"Unknown solid operation {op!r}.")
    if op in ("union", "intersect") and items is not None:  # any number at once, in the order given
        its = [_resolve(prj, x) for x in items]
        if len(its) < 2:
            raise ValueError(f"Pick two or more things for {WORDS[op]}.")
        _check_free(prj, its)
        try:
            mesh, palette = its[0].mesh, its[0].palette
            for it in its[1:]:
                mesh, palette = _joined(mesh, palette, it.mesh, it.palette, op)
                if op == "intersect" and _empty(mesh):
                    raise ValueError("They don't overlap: nothing to do.")
        except csg.TooBig as e:
            raise ValueError(str(e)) from None
        if op == "union" and _pieces(_welded(mesh[0], mesh[1])[1]) > 1:
            raise ValueError("They don't touch: Union needs them to overlap or touch.")
        _need_closed(mesh)
        return {"op": op, "items": its, "result": mesh, "palette": palette, "many": True}
    a, b = _resolve(prj, first), _resolve(prj, second)
    _check_free(prj, [a, b])
    cutter, target = (a, b) if op in ("subtract", "trim") else (b, a)
    plan = {"op": op, "items": [a, b], "a": a, "b": b, "cutter": cutter, "target": target}
    try:
        inter, _p = _joined(target.mesh, target.palette, cutter.mesh, cutter.palette, "intersect")
        if op == "union":
            result, palette = _joined(a.mesh, a.palette, b.mesh, b.palette, "union")
            if _pieces(_welded(result[0], result[1])[1]) > 1:
                raise ValueError("They don't touch: Union needs them to overlap or touch.")
        elif _empty(inter):
            raise ValueError("They don't overlap: nothing to do.")
        if op in ("subtract", "trim"):
            result, palette = _joined(target.mesh, target.palette, cutter.mesh, cutter.palette, "subtract")
        elif op == "intersect":
            result, palette = inter, a.palette + b.palette
        elif op == "split":
            only_a, pal_a = _joined(a.mesh, a.palette, b.mesh, b.palette, "subtract")
            only_b, pal_b = _joined(b.mesh, b.palette, a.mesh, a.palette, "subtract")
            plan["pieces"] = [(only_a, pal_a, a, False), (inter, a.palette + b.palette, a, True),
                              (only_b, pal_b, b, False)]
            for piece in (only_a, inter, only_b):
                _need_closed(piece)
            return plan
    except csg.TooBig as e:
        raise ValueError(str(e)) from None
    if _empty(result):
        raise ValueError("Nothing would be left of it.")
    _need_closed(result)
    plan["result"], plan["palette"] = result, palette
    return plan


def _need_closed(mesh):
    """A result with a gap is refused (an engine slip on a dense curved model): nothing changes."""
    if len(mesh[1]) and not _closed(mesh[0], mesh[1]):
        raise ValueError("That didn't come out as a closed shape, so nothing was changed. Check solid and Fix solid "
                         "on each of them may help.")


def _still_there(prj, items):
    for it in items:
        if (any(prj.building(i) is None for i in it.bids) or any(prj.model(i) is None for i in it.mids)
                or (it.kind == "g" and prj.group(it.id) is None)):
            raise ValueError("The model changed while that was worked out: try again.")


def apply(prj, plan: dict) -> dict:
    """Put a prepared operation into the project (one undo step). {"buildings", "models", "message"}."""
    op, its = plan["op"], plan["items"]
    _still_there(prj, its)
    out_b, out_m = [], []

    def note(res):
        (out_b if res[0] == "b" else out_m).append(res[1])

    if op == "shell" or plan.get("many"):
        first = its[0]
        with _OneStep(prj):
            _make_unique(prj, its)
            res = _place(prj, plan["result"], plan["palette"], first, all(it.kind == "b" for it in its),
                         new=first.kind == "g")
            note(res)
            _remove(prj, its, {res} if res[0] == first.kind else set(), res[1] if res[0] == "b" else None,
                    result=(res, plan["result"]))
        word = "Outer Shell" if op == "shell" else WORDS[op]
        return {"buildings": out_b, "models": out_m, "message": f"{word} done (Ctrl+Z to undo)"}
    a, b = plan["a"], plan["b"]
    all_b = a.kind == "b" and b.kind == "b"
    if op == "split":
        with _OneStep(prj):
            _make_unique(prj, its)
            kept = set()
            for mesh, pal, keeper, both in plan["pieces"]:
                if _empty(mesh):
                    continue
                res = _place(prj, mesh, pal, keeper, all_b if both else keeper.kind == "b",
                             new=both or keeper.kind == "g")
                if not both and res[0] == keeper.kind:
                    kept.add(res)
                note(res)
            _remove(prj, its, kept, None)
        return {"buildings": out_b, "models": out_m, "message": f"Split into {len(out_b) + len(out_m)} pieces "
                                                               "(Ctrl+Z to undo)"}
    target, cutter = plan["target"], plan["cutter"]
    as_building = target.kind == "b" and (op in ("subtract", "trim") or all_b)
    with _OneStep(prj):
        _make_unique(prj, its)
        extra = []
        res = _place(prj, plan["result"], plan["palette"], target, as_building, new=target.kind == "g", extra=extra)
        note(res)
        for r in extra:
            note(r)
        kept = {res} if res[0] == target.kind else set()
        if op == "trim":
            kept |= {("b", i) for i in cutter.bids} | {("m", i) for i in cutter.mids}
        # a Union's other building is part of the result: what was made on it goes to it; a cutter's goes with it
        _remove(prj, its, kept, res[1] if res[0] == "b" and op == "union" else None, result=(res, plan["result"]))
    return {"buildings": out_b, "models": out_m, "message": f"{WORDS[op]} done (Ctrl+Z to undo)"}


def solid_op(prj, op: str, first, second) -> dict:
    """Union / Subtract / Intersect / Trim / Split two things (one undo step). For Subtract and Trim *first* is the
    cutter and *second* what it cuts (Trim keeps the cutter). Returns {"buildings": ids, "models": ids, "message"}."""
    return apply(prj, prepare(prj, op, first, second))


def outer_shell(prj, items) -> dict:
    """Join all the things into one, the faces inside them gone (one undo step)."""
    return apply(prj, prepare(prj, "shell", items=items))


def triangles_in(prj, items) -> int:
    """How many triangles the things hold (a big job goes to a helper thread)."""
    n = 0
    for kind, iid in items:
        kind = str(kind)[:1]
        if kind == "g":
            bids, mids = prj.group_items(int(iid))
            n += triangles_in(prj, [("b", i) for i in bids] + [("m", i) for i in mids])
        elif kind == "m" and prj.model(int(iid)) is not None:
            n += prj.model(int(iid)).triangles
        elif kind == "b" and prj.building(int(iid)) is not None:
            b = prj.building(int(iid))
            n += 2 * len(b.polygon.exterior.coords) * 2 if b.solid is None else len(b.solid.faces) * 4
    return n


# ---------------------------------------------------------------------------------------------- Check solid, Fix solid
TINY = 1e-10  # m²: a triangle smaller than this is a speck


def _areas(V, F) -> np.ndarray:
    if not len(F):
        return np.zeros(0)
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2.0


def _edge_faces(F) -> dict:
    """Undirected edge -> [(face, (u, v) as the face runs)]."""
    out = {}
    for f, tri in enumerate(F):
        for k in range(3):
            u, v = int(tri[k]), int(tri[(k + 1) % 3])
            out.setdefault((min(u, v), max(u, v)), []).append((f, (u, v)))
    return out


def _winding(F, ef) -> tuple:
    """(piece of each face, turn of each face so all faces of a piece agree with its first face)."""
    n = len(F)
    piece, turn = np.full(n, -1, np.int64), np.zeros(n, bool)
    nbrs = [[] for _ in range(n)]
    for uses in ef.values():
        if len(uses) == 2:
            (f, d1), (g, d2) = uses
            nbrs[f].append((g, d1 == d2))  # the same way round across a shared edge: one of them is turned
            nbrs[g].append((f, d1 == d2))
    p = 0
    for s in range(n):
        if piece[s] >= 0:
            continue
        piece[s] = p
        todo = [s]
        while todo:
            f = todo.pop()
            for g, same in nbrs[f]:
                if piece[g] < 0:
                    piece[g] = p
                    turn[g] = turn[f] ^ same
                    todo.append(g)
        p += 1
    return piece, turn


def _minority(piece, turn) -> np.ndarray:
    """The faces to turn: in each piece, the fewer of the two ways round."""
    out = np.zeros(len(piece), bool)
    for p in np.unique(piece):
        sel = piece == p
        k = int(turn[sel].sum())
        flip_these = turn if k <= int(sel.sum()) - k else ~turn
        out |= sel & flip_these
    return out


def check_mesh(V, F) -> dict:
    """What keeps a mesh from being a closed solid (corners within 1e-6 m count as one): its open edges, edges used
    by more than two faces, faces turned the wrong way round, and specks."""
    Vw, Fw = _welded(V, F)
    tiny = int((_areas(Vw, Fw) < TINY).sum())
    ef = _edge_faces(Fw)
    open_e = np.array([e for e, uses in ef.items() if len(uses) == 1], np.int64).reshape(-1, 2)
    many_e = np.array([e for e, uses in ef.items() if len(uses) > 2], np.int64).reshape(-1, 2)
    piece, turn = _winding(Fw, ef)
    flipped = int(_minority(piece, turn).sum()) if len(Fw) else 0
    closed = len(Fw) > 0 and not len(open_e) and not len(many_e) and not flipped and not tiny
    return {"open_edges": open_e, "many_edges": many_e, "flipped": flipped, "tiny": tiny, "closed": bool(closed),
            "vertices": Vw}


def _fix_faces(V, F) -> tuple:
    """(welded V, fixed F, where each face came from (-1: a new face filling a hole), the face each new face borders,
    what was done)."""
    Vw, Fw = _welded(V, F)
    origin = np.arange(len(Fw))
    keep = _areas(Vw, Fw) >= TINY
    keep &= (Fw[:, 0] != Fw[:, 1]) & (Fw[:, 1] != Fw[:, 2]) & (Fw[:, 0] != Fw[:, 2])
    if len(Fw):
        _u, first = np.unique(np.sort(Fw, axis=1), axis=0, return_index=True)
        once = np.zeros(len(Fw), bool)
        once[first] = True
        keep &= once
    dropped = int((~keep).sum())
    Fw, origin = Fw[keep], origin[keep]
    ef = _edge_faces(Fw)
    piece, turn = _winding(Fw, ef)
    flip = _minority(piece, turn) if len(Fw) else np.zeros(0, bool)
    Fw = np.where(flip[:, None], Fw[:, ::-1], Fw)
    turned = int(flip.sum())
    nxt, border = {}, {}
    for uses in _edge_faces(Fw).values():
        if len(uses) == 1:
            f, (u, v) = uses[0]
            nxt.setdefault(u, v)
            border[(u, v)] = f
    new_v, new_f, from_face, filled, seen = [], [], [], 0, set()
    for start in list(nxt):
        if start in seen:
            continue
        loop, u = [], start
        while u not in seen and u in nxt:
            seen.add(u)
            loop.append(u)
            u = nxt[u]
        if u != start or len(loop) < 3:
            continue
        c = len(Vw) + len(new_v)
        new_v.append(Vw[loop].mean(axis=0))
        for k in range(len(loop)):
            a, b = loop[k], loop[(k + 1) % len(loop)]
            new_f.append((b, a, c))
            from_face.append(border[(a, b)])
        filled += 1
    if new_v:
        Vw = np.vstack([Vw, np.array(new_v)])
        Fw = np.vstack([Fw, np.array(new_f, np.int64)])
        origin = np.concatenate([origin, np.full(len(new_f), -1)])
        piece = np.concatenate([piece, piece[np.array(from_face)]])
    borders = np.concatenate([np.arange(len(Fw) - len(new_f)), np.array(from_face, np.int64)]).astype(np.int64)
    outward = 0
    for p in np.unique(piece) if len(Fw) else []:  # each closed piece faces out
        sel = piece == p
        if csg.mesh_volume(Vw, Fw[sel]) < 0:
            Fw[sel] = Fw[sel][:, ::-1]
            outward += 1
    info = {"dropped": dropped, "turned": turned, "filled": filled, "turned_out": outward}
    return Vw, Fw, origin, borders, info


def fix_mesh(V, F) -> tuple:
    """(V, F, what was done): corners welded, specks and doubled faces dropped, faces turned to agree, holes filled,
    each piece turned to face out. info["left"] is check_mesh of the result."""
    Vw, Fw, _origin, _borders, info = _fix_faces(V, F)
    info["left"] = check_mesh(Vw, Fw)
    return Vw, Fw, info


def check_item(prj, kind: str, iid: int) -> dict:
    """check_mesh for a model (world coordinates) with a sentence; a building is always closed."""
    kind = str(kind)[:1]
    if kind == "b":
        if prj.building(int(iid)) is None:
            raise ValueError("There is no such building.")
        return {"open_edges": np.zeros((0, 2), np.int64), "many_edges": np.zeros((0, 2), np.int64), "flipped": 0,
                "tiny": 0, "closed": True, "vertices": np.zeros((0, 3)), "message": "This building is a closed solid"}
    m = prj.model(int(iid))
    if m is None:
        raise ValueError("There is no such model.")
    V, F = m.world_mesh()
    return _with_message(m.name, check_mesh(V, F))


def _with_message(name, r) -> dict:
    """check_mesh's result *r* with a sentence about the model called *name*."""
    if r["closed"]:
        r["message"] = f"'{name}' is a closed solid"
    else:
        bits = [f"{len(r['open_edges'])} open edges" if len(r["open_edges"]) else "",
                f"{len(r['many_edges'])} edges shared by more than two faces" if len(r["many_edges"]) else "",
                f"{r['flipped']} faces turned round" if r["flipped"] else "",
                f"{r['tiny']} specks" if r["tiny"] else ""]
        r["message"] = f"'{name}' isn't a closed solid: " + ", ".join(b for b in bits if b) + \
                       " · Fix solid can mend it"
    return r


def fix_model(prj, mid: int) -> dict:
    """Mend model *mid* (one undo step): its parts keep their colours and textures; filled holes take the colour
    of the face beside them."""
    parts, info = mend_model(prj, mid)
    return put_mended(prj, mid, parts, info)


def put_mended(prj, mid: int, parts, info) -> dict:
    """mend_model's parts into model *mid* (one undo step; a component copy is made unique first)."""
    m = prj.model(int(mid))
    if m is None:
        raise ValueError("The model changed while that was worked out: try again.")
    with _OneStep(prj):
        _unique_for(prj, (), [m.id])
        _set_model_parts(prj, m, parts)
    return info


def mend_model(prj, mid: int) -> tuple:
    """Fix solid worked out without changing anything (safe on a helper thread): (world parts, info), with
    info["left"] the check of the mended model."""
    m = prj.model(int(mid))
    if m is None:
        raise ValueError("There is no such model.")
    if m.id in prj.locked_items()[1]:
        raise ValueError(f"'{m.name}' is locked (its tag or its group): unlock it first.")
    V, F, UV, tag = mesh_of_model(m)
    Vw, Fw, origin, borders, info = _fix_faces(V, F)
    corner_uv = None
    if UV is not None:  # each face's corners keep the texture position they had
        _vw, fw0 = _welded(V, F)
        corner_uv = {}
        for o in range(len(F)):
            for k in range(3):
                corner_uv[(o, int(fw0[o, k]))] = UV[F[o, k]]
    ftag = tag[origin[borders]]  # a face filling a hole takes the tag of the face beside it
    palette = _model_palette(m)
    parts = []
    for t in sorted(set(ftag.tolist())):
        sel = np.nonzero(ftag == t)[0]
        Vp = Vw[Fw[sel]].reshape(-1, 3)
        Fp = np.arange(len(Vp), dtype=np.int64).reshape(-1, 3)
        uv = None
        colour, image, name = palette[t]
        if corner_uv is not None and image is not None:
            uv = np.array([corner_uv.get((int(origin[f]), int(v)), (0.0, 0.0)) for f in sel for v in Fw[f]], float)
        Vp, Fp, uv = weld(Vp, Fp, uv)
        parts.append(MeshPart(vertices=Vp, faces=Fp, uv=uv, image=image if uv is not None else None,
                              color=m.parts[t].color, name=name))
    offs = np.cumsum([0] + [len(p.vertices) for p in parts])[:-1]
    left = check_mesh(np.vstack([p.vertices for p in parts]), np.vstack([p.faces + o for p, o in zip(parts, offs)]))
    info["left"] = _with_message(m.name, left)
    return parts, info


# ---------------------------------------------------------------------------------------------- Round Corner
ARC_STEPS = 8  # straight pieces per quarter turn of a rounded corner or edge
ROUND_STYLES = ("round", "bevel")
ROUND_WHICH = ("corners", "roof", "both")


def rounded_footprint(poly, r: float, style: str = "round"):
    """*poly* with every corner rounded (or cut off, "bevel") by *r*: outside corners lose a piece, inside corners
    gain one."""
    from shapely.geometry.polygon import orient

    join = "round" if style == "round" else "bevel"
    out = poly.buffer(-r, join_style="mitre").buffer(r, join_style=join, quad_segs=ARC_STEPS)
    out = out.buffer(r, join_style="mitre").buffer(-r, join_style=join, quad_segs=ARC_STEPS)
    if out.geom_type != "Polygon" or out.is_empty:
        raise ValueError("The radius is too big for this footprint.")
    return orient(out, 1.0)


def _arc(c, r, a0, a1, steps):
    t = np.linspace(a0, a1, steps + 1)
    return np.column_stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)])


def _fillet_piece(p, w1, w2, r, style) -> np.ndarray:
    """The 2D piece between corner *p* (walls going off along unit *w1* and *w2*) and its rounding, reaching a
    little past the walls on the far side of the corner (so it never leaves a sliver)."""
    phi = math.acos(float(np.clip(w1 @ w2, -1.0, 1.0)))
    t = r / math.tan(phi / 2)
    t1, t2 = p + w1 * t, p + w2 * t
    e = min(0.01, r / 4)
    n1 = -w2 + (w2 @ w1) * w1  # off wall 1, away from wall 2
    n2 = -w1 + (w1 @ w2) * w2
    n1, n2 = n1 / np.linalg.norm(n1), n2 / np.linalg.norm(n2)
    if style == "round":
        bis = (w1 + w2) / np.linalg.norm(w1 + w2)
        c = p + bis * (r / math.sin(phi / 2))
        a2, a1 = math.atan2(*(t2 - c)[::-1]), math.atan2(*(t1 - c)[::-1])
        if a1 - a2 > math.pi:
            a1 -= 2 * math.pi
        elif a2 - a1 > math.pi:
            a1 += 2 * math.pi
        steps = max(2, int(round(ARC_STEPS * (math.pi - phi) / (math.pi / 2))))
        arc = _arc(c, r, a2, a1, steps)[1:-1]  # from beside t2 round to beside t1
    else:
        arc = np.zeros((0, 2))
    return np.vstack([[t1, t1 + n1 * e, p + (n1 + n2) * e, t2 + n2 * e, t2], arc])


def _corner_pieces(s, r, style) -> tuple:
    """(cutters, fillers) as one mesh each: a prism per vertical corner of the solid *s* whose walls turn by more
    than 30°: outside corners are cut, inside corners filled."""
    from shapely.geometry import Polygon

    from .solid import _pairs

    V, N = s.vertices, s.normals()
    used = {}
    for f, face in enumerate(s.faces):
        for loop in face:
            for a, b in _pairs(loop):
                used.setdefault((min(a, b), max(a, b)), []).append((f, a, b))
    found = {}
    for (lo, hi), uses in used.items():
        if len(uses) != 2:
            continue
        d = V[hi] - V[lo]
        if np.linalg.norm(d[:2]) > 1e-6 or abs(d[2]) < 1e-6:
            continue
        (f1, a1, b1), (f2, a2, b2) = uses
        n1, n2 = N[f1], N[f2]
        if abs(n1[2]) > 0.01 or abs(n2[2]) > 0.01 or float(n1 @ n2) > math.cos(math.radians(30)):
            continue
        w = []
        for f, a, b in ((f1, a1, b1), (f2, a2, b2)):
            into = np.cross(N[f], V[b] - V[a])[:2]
            w.append(into / np.linalg.norm(into))
        convex = float(w[0] @ n2[:2]) < 0
        key = (round(float(V[lo][0]), 6), round(float(V[lo][1]), 6), convex)
        z0, z1 = sorted((float(V[lo][2]), float(V[hi][2])))
        found.setdefault(key, (w, []))[1].append((z0, z1))
    cut, fill = [], []
    for (x, y, convex), (w, spans) in found.items():
        spans.sort()
        merged = [list(spans[0])]
        for z0, z1 in spans[1:]:
            if z0 <= merged[-1][1] + 1e-6:
                merged[-1][1] = max(merged[-1][1], z1)
            else:
                merged.append([z0, z1])
        piece = Polygon(_fillet_piece(np.array([x, y]), w[0], w[1], r, style))
        for z0, z1 in merged:
            v, f, _k = Solid.from_prism(piece, z0, z1).triangles()
            (cut if convex else fill).append((v, f))
    return _stack(cut), _stack(fill)


def _stack(meshes) -> tuple:
    if not meshes:
        return None
    V, F, k = [], [], 0
    for v, f in meshes:
        V.append(np.asarray(v, float))
        F.append(np.asarray(f, np.int64) + k)
        k += len(v)
    V, F = np.vstack(V), np.vstack(F)
    return V, F, None, np.zeros(len(F), np.int64)


def _roof_profile(r, style) -> np.ndarray:
    """The piece a roof edge loses, across the edge: s out from the wall, t up from the roof."""
    e = min(0.01, r / 4)
    edge = _arc((-r, -r), r, math.pi / 2, 0.0, 2 * ARC_STEPS)[1:-1] if style == "round" else np.zeros((0, 2))
    return np.vstack([[(0.0, -r), (e, -r), (e, e), (-r, e), (-r, 0.0)], edge])


def _roof_cutter(s, r, style) -> tuple:
    """The sweep round every flat roof whose edges all stand on a wall going down at least *r* (a roof meeting a
    higher wall is left as it is). (mesh or None, how many roofs were skipped)."""
    from .sketchup_shapes import _clean_ring, mitre_offsets, sweep_ring
    from .solid import _pairs

    V, N = s.vertices, s.normals()
    owner = {}
    for f, face in enumerate(s.faces):
        for loop in face:
            for a, b in _pairs(loop):
                owner.setdefault((a, b), f)
    prof = _roof_profile(r, style)
    out, skipped = [], 0
    for f, face in enumerate(s.faces):
        if N[f][2] < 0.999:
            continue
        z = float(V[face[0][0]][2])
        ok = True
        for loop in face:
            for a, b in _pairs(loop):
                g = owner.get((b, a))
                d = (V[b] - V[a])[:2]
                out2 = np.array([d[1], -d[0]]) / max(np.linalg.norm(d), 1e-12)
                if g is None or abs(N[g][2]) > 0.01 or float(N[g][:2] @ out2) < 0.99:
                    ok = False
                    break
                low = min(float(V[i][2]) for loop_g in s.faces[g] for i in loop_g)
                if low > z - r - 1e-9:
                    ok = False
                    break
            if not ok:
                break
        if not ok:
            skipped += 1
            continue
        for loop in face:
            ring = _clean_ring(V[loop][:, :2])
            if len(ring) >= 3:
                off = mitre_offsets(ring)
                step = np.roll(ring, -1, axis=0) - ring
                inner = ring + off * prof[:, 0].min()
                if (np.einsum("ij,ij->i", np.roll(inner, -1, axis=0) - inner, step) <= 0).any():
                    raise ValueError("A roof edge there curves more tightly than that radius: use a smaller radius.")
            v, fs = sweep_ring(V[loop][:, :2], z, prof)
            if len(fs):
                out.append((v, fs))
    return _stack(out), skipped


def _shortest_wall(poly) -> float:
    """The shortest run of wall between two corners that turn by more than 30° (the pieces of a rounded corner
    are one run with the walls beside them)."""
    from .sketchup_shapes import _clean_ring

    best = math.inf
    for ring in [poly.exterior, *poly.interiors]:
        r = _clean_ring(np.asarray(ring.coords))
        if len(r) < 3:
            continue
        d = np.roll(r, -1, axis=0) - r
        side = np.linalg.norm(d, axis=1)
        u = d / side[:, None]
        turn = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", np.roll(u, 1, axis=0), u), -1.0, 1.0)))
        sharp = np.nonzero(turn > 30.0)[0]  # corner i: between side i-1 and side i
        if not len(sharp):
            continue
        along = np.concatenate([[0.0], np.cumsum(side)])
        total = along[-1]
        for k, i in enumerate(sharp):
            j = sharp[(k + 1) % len(sharp)]
            run = along[j] - along[i] if j > i else total - along[i] + along[j]
            best = min(best, float(run))
    return best


def round_building(prj, bid: int, r: float, style: str = "round", which: str = "corners"):
    """Round (or cut off) a building's corners, its roof edges or both, by radius *r* (one undo step). A block
    rounded at its corners stays a block (its footprint rounds); anything else becomes faces. Returns the building."""
    from .project import _solid_of, _with_solid

    b = prj.building(int(bid))
    if b is None:
        raise ValueError("There is no such building.")
    label = f"'{b.name}'" if b.name else f"Building #{b.id}"
    if b.id in prj.locked_items()[0]:
        raise ValueError(f"{label} is locked (its tag or its group): unlock it first.")
    if style not in ROUND_STYLES or which not in ROUND_WHICH:
        raise ValueError("Round Corner: style is round or bevel; which is corners, roof or both.")
    r = float(r)
    if not r > 0:
        raise ValueError("Type a radius bigger than 0.")
    if b.roof is not None:
        raise ValueError(f"{label} has a roof of its own: Round Corner works on buildings without one.")
    shortest = _shortest_wall(b.polygon)
    if r >= shortest / 2:
        raise ValueError(f"The radius is too big: the shortest wall of {label} is {shortest:.2f} m, so the "
                         f"radius must be under {shortest / 2:.2f} m.")
    walls = float(b.roof_z - b.base_z)
    if which in ("roof", "both") and r >= walls:
        raise ValueError(f"The radius is too big: the walls of {label} are {walls:.2f} m high, so the radius must "
                         f"be under that.")
    roof_cut = None
    if which in ("roof", "both"):  # along the roof's own sharp edges: round corners would pinch the sweep to a point
        roof_cut, _skipped = _roof_cutter(_solid_of(b), r, style)
        if roof_cut is None:
            raise ValueError(f"{label} has no flat roof edge to round.")
    nb = b
    if which in ("corners", "both"):
        if nb.solid is None:
            nb = replace(nb, polygon=rounded_footprint(nb.polygon, r, style))
        else:
            cut, fill = _corner_pieces(nb.solid, r, style)
            mesh = mesh_of_building(nb)
            if cut is not None:
                mesh = csg.csg("subtract", mesh, cut)
            if fill is not None:
                mesh = csg.csg("union", mesh, fill)
            nb = _with_solid(nb, solid_from_mesh(mesh[0], mesh[1]))
    try:
        if roof_cut is not None:
            mesh = csg.csg("subtract", mesh_of_building(nb), roof_cut)
            nb = _with_solid(nb, solid_from_mesh(mesh[0], mesh[1]))
    except FaceError:
        raise ValueError("Round Corner couldn't make a closed shape there: use a smaller radius.") from None
    with _OneStep(prj):
        _unique_for(prj, [b.id])  # a component copy: the other copies stay as they are
        i = next(k for k, x in enumerate(prj.buildings) if x.id == b.id)
        prj.buildings[i] = nb
    return nb
