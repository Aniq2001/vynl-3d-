"""Bring a file's own structure into a design: things, groups, and components with their copies (no Qt).

A reader (dxf_all.py, skp_groups_in.py) describes the file as *levels*. A :class:`Level` holds plain things
(:class:`Item`), groups and copies of shared components. :func:`put` makes models, groups and component copies of
them in a project. All copies of a component use the same mesh parts, so a file with a thousand equal chairs keeps
one chair. Everything is in metres, Z up; a level's numbers are in its own axes."""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import numpy as np

from .groups import ComponentDef, Group, content_signature


_ONE = {"copies": "copy", "hatches": "hatch", "meshes": "mesh"}


def counted(what: dict) -> str:
    """"12 hatches, 1 text and 3 points" from {"hatches": 12, ...}: what a message says was left out."""
    def row(n, text):
        if n == 1:
            text = re.sub(r"\b(texts|dimensions|groups|components|copies|faces|things|scenes|hatches|points|lines|solids|"
                          r"pictures|blocks|meshes|objects|tables|shapes|tolerances|underlays|wipeouts)\b",
                          lambda m: _ONE.get(m[0], m[0][:-1]), text).replace(" and ", " or ")
        return f"{n:,} {text}"

    rows = [row(n, text) for text, n in sorted(what.items()) if text and n]
    return rows[0] if len(rows) == 1 else (", ".join(rows[:-1]) + " and " + rows[-1] if rows else "")


@dataclass(eq=False)
class Item:
    """One thing that becomes a model."""

    name: str
    parts: list  # loaders.MeshPart, the middle of their base at the origin
    matrix: np.ndarray
    layer: str = "0"
    source: str = ""


@dataclass(eq=False)
class Level:
    """What is directly in the design, in a group or in a component."""

    items: list = field(default_factory=list)  # Item
    copies: list = field(default_factory=list)  # (key of the Shared, the copy's own name, 4x4 matrix)
    folders: list = field(default_factory=list)  # (the group's name, 4x4 matrix, Level)

    def __bool__(self):
        return bool(self.items or self.copies or self.folders)


@dataclass(eq=False)
class Shared:
    """A component: what its copies share."""

    name: str
    level: Level
    description: str = ""
    face_camera: bool = False
    shadows_face_sun: bool = True


def make_item(name: str, parts: list, layer: str = "0", source: str = "") -> Item:
    """An Item of mesh parts in the level's axes."""
    allv = np.vstack([np.asarray(p.vertices, float) for p in parts])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    m = np.eye(4)
    m[:3, 3] = base
    return Item(name, [replace(p, vertices=np.asarray(p.vertices, float) - base,
                               faces=np.asarray(p.faces, np.int64)) for p in parts], m, layer, source)


def holds_something(level: Level, shared: dict, seen=frozenset()) -> bool:
    """Is there any thing in the level, however deep?"""
    if level.items:
        return True
    if any(holds_something(lv, shared, seen) for _n, _m, lv in level.folders):
        return True
    return any(k in shared and k not in seen and holds_something(shared[k].level, shared, seen | {k})
               for k, _n, _m in level.copies)


def count_copies(level: Level, shared: dict, known: dict | None = None) -> int:
    """How many groups and copies putting *level* makes, all the way down."""
    known = {} if known is None else known
    n = 0
    for _name, _m, lv in level.folders:
        n += 1 + count_copies(lv, shared, known)
    for key, _name, _m in level.copies:
        if key not in shared:
            continue
        if key not in known:
            known[key] = 0  # a component inside itself counts once
            known[key] = 1 + count_copies(shared[key].level, shared, known)
        n += known[key]
    return n


def bounds(level: Level, shared: dict, matrix=None, known: dict | None = None):
    """(lo, hi) of everything in the level as *matrix* places it, or None. Copies count by their box's corners."""
    matrix = np.eye(4) if matrix is None else np.asarray(matrix, float)
    known = {} if known is None else known
    pts = []
    for it in level.items:
        a = matrix @ it.matrix
        for p in it.parts:
            v = np.asarray(p.vertices, float)
            if len(v):
                v = v @ a[:3, :3].T + a[:3, 3]
                pts += [v.min(axis=0), v.max(axis=0)]

    def boxed(b, a):
        lo, hi = b
        c = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
        c = c @ a[:3, :3].T + a[:3, 3]
        return [c.min(axis=0), c.max(axis=0)]

    for _n, m, lv in level.folders:
        b = bounds(lv, shared, None, known)
        if b is not None:
            pts += boxed(b, matrix @ m)
    for key, _n, m in level.copies:
        if key not in shared:
            continue
        if key not in known:
            known[key] = None
            known[key] = bounds(shared[key].level, shared, None, known)
        if known[key] is not None:
            pts += boxed(known[key], matrix @ m)
    return (np.min(pts, axis=0), np.max(pts, axis=0)) if pts else None


def _content(level: Level, names: dict) -> dict:
    """The level as a component's content (GroupOps._pack)."""
    from .project import ModelObject

    models, groups, ids = [], [], {"m": 0, "g": 0}

    def take(lv, a) -> list:
        out = []
        for it in lv.items:
            ids["m"] += 1
            models.append(ModelObject(id=ids["m"], name=it.name, parts=it.parts, matrix=a @ it.matrix,
                                      layer=it.layer, source=it.source))
            out.append(ids["m"])
        return out

    def inside(lv, a, parent):
        for name, m, sub in lv.folders:
            ids["g"] += 1
            gid, at = ids["g"], a @ m
            record = {"id": gid, "name": name, "definition": "", "parent": parent, "buildings": [], "models": [],
                      "matrix": at, "locked": False, "glue_axis": [0.0, 0.0, 1.0], "ref": False}
            groups.append(record)
            record["models"] = take(sub, at)
            inside(sub, at, gid)
        for key, name, m in lv.copies:
            if key not in names:
                continue
            ids["g"] += 1
            groups.append({"id": ids["g"], "name": name, "definition": names[key], "parent": parent, "buildings": [],
                           "models": [], "matrix": a @ m, "locked": False, "glue_axis": [0.0, 0.0, 1.0], "ref": True})

    top = take(level, np.eye(4))
    inside(level, np.eye(4), None)
    return {"top_buildings": [], "top_models": top, "buildings": [], "models": models, "stickers": [],
            "groups": groups, "textures": {}, "face_textures": {}}


def put(prj, level: Level, shared: dict, matrix=None) -> tuple:
    """Everything of *level* into the project, placed by *matrix*: (model ids, group ids) directly in the design.
    No undo step of its own, and the tags must be there. Components nothing uses are left out."""
    from .project import ModelObject

    a = np.eye(4) if matrix is None else np.asarray(matrix, float)
    used, todo = [], [k for k, _n, _m in _all_copies(level)]
    while todo:
        key = todo.pop()
        if key in shared and key not in used and holds_something(shared[key].level, shared):
            used.append(key)
            todo += [k for k, _n, _m in _all_copies(shared[key].level)]
    names, made = {}, []
    for key in shared:  # in the file's order
        if key in used:
            s = shared[key]
            d = ComponentDef(name=prj.unique_definition_name(s.name), description=s.description,
                             face_camera=s.face_camera, shadows_face_sun=s.shadows_face_sun)
            prj.definitions.append(d)
            names[key] = d.name
            made.append((d, s))
    for d, s in made:
        d.content = _content(s.level, names)
        d.signature = content_signature(d.content)

    taken = {m.name for m in prj.models}

    def free_name(base):
        base = str(base).strip() or "Model"
        name, k = base, 2
        while name in taken:
            name, k = f"{base} {k}", k + 1
        taken.add(name)
        return name

    def fill(lv, at, gid) -> tuple:
        mids, gids = [], []
        for it in lv.items:
            m = ModelObject(id=prj._next_model_id(), name=free_name(it.name), parts=list(it.parts),
                            matrix=at @ it.matrix, layer=it.layer, source=it.source)
            prj.models.append(m)
            mids.append(m.id)
        for name, m, sub in lv.folders:
            if not holds_something(sub, shared):
                continue
            g = Group(id=prj._next_group_id(), name=str(name).strip() or prj.next_group_name(), parent=gid,
                      matrix=at @ m)
            prj.groups.append(g)
            g.models = fill(sub, g.matrix, g.id)[0]
            gids.append(g.id)
        for key, name, m in lv.copies:
            if key not in names:
                continue
            g = Group(id=prj._next_group_id(), name=str(name).strip(), definition=names[key], parent=gid,
                      matrix=at @ m)
            prj.groups.append(g)
            before = len(prj.models)
            prj._unpack_into(g, prj.definition(names[key]).content)
            taken.update(x.name for x in prj.models[before:])
            gids.append(g.id)
        return mids, gids

    out = fill(level, a, None)
    prj._tidy_groups()
    return out


def _all_copies(level: Level):
    yield from level.copies
    for _n, _m, lv in level.folders:
        yield from _all_copies(lv)


def put_layers(prj, rows) -> None:
    """Tags for the names in *rows* [(name, colour, visible)]: one that is there already (in any spelling of its
    capitals) stays as it is. No undo step of its own."""
    from .project import Layer

    have = {lay.name.lower() for lay in prj.layers}
    for name, colour, visible in rows:
        if name.lower() not in have:
            have.add(name.lower())
            prj.layers.append(Layer(name, tuple(int(c) for c in colour[:3]), visible=bool(visible)))


def layer_names(prj, names) -> dict:
    """{the file's tag name: the design's} once put_layers has run."""
    have = {lay.name.lower(): lay.name for lay in prj.layers}
    return {n: have.get(n.lower(), "0") for n in names}
