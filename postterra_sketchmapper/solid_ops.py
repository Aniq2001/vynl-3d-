"""Solid Tools on buildings and models: Union, Subtract, Intersect, Trim, Split and Outer Shell, plus Check solid and
Fix solid (the engine is csg.py; ui/extension_tools.py is the mouse and the menus).

An item is ("b", building id), ("m", model id) or ("g", group id): a group is one thing (its members joined first);
a component copy is made unique first, so the other copies stay as they were. Every operation is one undo step.
The result keeps the first one's id, name, tag and paint (for Subtract and Trim: the thing being cut, since the first
click there is the cutter). Building with building gives a building made of faces you can keep editing; anything
with a model gives a model, coloured as its pieces were (a building's walls, roof and floor colours).
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from . import csg
from . import dimensions as dims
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
    return len(F) > 0 and csg.open_edges(F) == 0


def _pieces(F) -> int:
    F = np.asarray(F, np.int64).reshape(-1, 3)
    if not len(F):
        return 0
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
    return len({find(int(i)) for i in np.unique(F)})


def solid_from_mesh(V, F) -> Solid:
    """A Solid of planar faces from a closed triangle mesh (triangles on one plane become one face)."""
    s = Solid._cleaned(np.asarray(V, float), [[list(map(int, t))] for t in np.asarray(F, np.int64)],
                       drop_degenerate=True).merged_coplanar()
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


def _place(prj, mesh, palette, keeper: _Item, as_building: bool, new: bool = False) -> tuple:
    """Put a result into the project: ("b", id) or ("m", id). *keeper* gives its id (unless *new*), name, tag and
    paint; a building result that can't stand as a building (no floor, not closed) becomes a model."""
    from .project import _with_solid

    if as_building and keeper.kind == "b":
        old = prj.building(keeper.id)
        try:
            nb = _with_solid(old, solid_from_mesh(mesh[0], mesh[1]))
        except FaceError:
            nb = None
        if nb is not None:
            if new:
                nid = max(b.id for b in prj.buildings) + 1
                prj.buildings.append(replace(nb, id=nid))
                if keeper.id in prj.building_textures:
                    prj.building_textures[nid] = dict(prj.building_textures[keeper.id])
                return "b", nid
            i = next(k for k, b in enumerate(prj.buildings) if b.id == keeper.id)
            prj.buildings[i] = nb
            _keep_near(prj, "b", keeper.id, mesh)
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


def _remove(prj, items, kept: set, into_building: int | None):
    """Take away the inputs' things not kept; what was made on a building taken away goes to *into_building*."""
    bids = set().union(*(it.bids for it in items)) - {i for k, i in kept if k == "b"}
    mids = set().union(*(it.mids for it in items)) - {i for k, i in kept if k == "m"}
    for m, b in list(prj.attached.items()):
        if b in bids and m not in mids:
            if into_building is not None:
                prj.attached[m] = into_building
            else:
                del prj.attached[m]
    if bids or mids:
        prj.remove_items(bids, mids)


class _OneStep:
    """Everything inside is one undo step: inner calls that would add a step of their own don't."""

    def __init__(self, prj):
        self.prj = prj

    def __enter__(self):
        self.prj.checkpoint()
        self.prj.checkpoint = lambda: None
        return self

    def __exit__(self, *exc):
        del self.prj.checkpoint
        if self.prj.building_mesh is not None:
            self.prj._rebuild()
        else:
            self.prj._refresh_stickers()
        return False


def _make_unique(prj, items):
    for it in items:
        if it.kind == "g":
            g = prj.group(it.id)
            if g is not None and g.is_component and len(prj.instances(g.definition)) > 1:
                prj.make_unique(it.id)


# ---------------------------------------------------------------------------------------------- the operations
def solid_op(prj, op: str, first, second) -> dict:
    """Union / Subtract / Intersect / Trim / Split two things. For Subtract and Trim *first* is the cutter and
    *second* what it cuts (Trim keeps the cutter). Returns {"buildings": ids, "models": ids, "message": text}."""
    if op not in SOLID_OPS:
        raise ValueError(f"Unknown solid operation {op!r}.")
    a, b = _resolve(prj, first), _resolve(prj, second)
    _check_free(prj, [a, b])
    if op in ("subtract", "trim"):
        cutter, target = a, b
    else:
        cutter, target = b, a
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
    except csg.TooBig as e:
        raise ValueError(str(e)) from None
    all_b = a.kind == "b" and b.kind == "b"
    out_b, out_m = [], []

    def note(res):
        (out_b if res[0] == "b" else out_m).append(res[1])

    if op == "split":
        with _OneStep(prj):
            _make_unique(prj, [a, b])
            kept = set()
            for mesh, pal, keeper, both in ((only_a, pal_a, a, False), (inter, a.palette + b.palette, a, True),
                                            (only_b, pal_b, b, False)):
                if _empty(mesh):
                    continue
                res = _place(prj, mesh, pal, keeper, all_b if both else keeper.kind == "b",
                             new=both or (keeper.kind != "b" and keeper.kind != "m"))
                if not both and res[0] == keeper.kind:
                    kept.add(res)
                note(res)
            _remove(prj, [a, b], kept, None)
        return {"buildings": out_b, "models": out_m, "message": f"Split into {len(out_b) + len(out_m)} pieces"}
    if _empty(result):
        raise ValueError("Nothing would be left of it.")
    as_building = target.kind == "b" and (op in ("subtract", "trim") or all_b)
    with _OneStep(prj):
        _make_unique(prj, [a, b])
        res = _place(prj, result, palette, target, as_building, new=target.kind == "g")
        note(res)
        kept = {res} if res[0] == target.kind else set()
        if op == "trim":
            kept |= {("b", i) for i in cutter.bids} | {("m", i) for i in cutter.mids}
        _remove(prj, [a, b], kept, res[1] if res[0] == "b" else None)
    return {"buildings": out_b, "models": out_m, "message": f"{WORDS[op]} done (Ctrl+Z to undo)"}


def outer_shell(prj, items) -> dict:
    """Join all the things into one, the faces inside them gone (one undo step)."""
    its = [_resolve(prj, x) for x in items]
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
    first = its[0]
    with _OneStep(prj):
        _make_unique(prj, its)
        res = _place(prj, mesh, palette, first, all(it.kind == "b" for it in its), new=first.kind == "g")
        _remove(prj, its, {res} if res[0] == first.kind else set(), res[1] if res[0] == "b" else None)
    return {"buildings": [res[1]] if res[0] == "b" else [], "models": [res[1]] if res[0] == "m" else [],
            "message": "Outer Shell done (Ctrl+Z to undo)"}
