"""A component as a project file of its own, and back (no Qt).

:func:`save_component` writes one component as a normal project, standing at its own origin, to open and change by
itself. :func:`reload_component` takes any project file and puts what is in it into every copy of a component."""
from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import structured_in as tree
from . import group_tags
from .groups import Group, _upright, content_signature


def _inner_names(prj, name) -> set:
    """The components inside component *name*, however deep."""
    out, todo = set(), [name]
    while todo:
        d = prj.definition(todo.pop())
        for r in d.content.get("groups", []) if d is not None else ():
            n = r.get("definition")
            if n and n not in out:
                out.add(n)
                todo.append(n)
    return out


def _free(content) -> dict:
    """The content without storeys: they belong to the project it is in."""
    return dict(content, buildings=[replace(b, storey_id=None) for b in content.get("buildings", [])])


def save_component(prj, name, path) -> None:
    """Component *name* as a project file: its things at their own places round its origin, the components inside it
    as components."""
    from .project import Project

    d = prj._need_definition(name)
    q = Project()
    inner = _inner_names(prj, name)
    q.definitions = [replace(x, content=_free(x.content)) for x in prj.definitions if x.name in inner]
    contents = [d.content, *(x.content for x in q.definitions)]
    used = {t for c in contents for t in group_tags.names_in(c)}
    tree.put_layers(q, [(lay.name, lay.color, True) for lay in prj.layers if lay.name in used])
    q.title, q.description = d.name, d.description
    g = Group(id=1, name="", matrix=np.eye(4))
    q.groups.append(g)
    q._unpack_into(g, _free(d.content))
    q.groups.remove(g)
    for x in q.groups:
        if x.parent == g.id:
            x.parent = None
    if not q.buildings and not q.models:
        raise ValueError(f"There is nothing in the component {name}.")
    if q.buildings:
        q._rebuild()
    q.save(path)


def _look(content) -> str:
    """A hash of what a definition looks like, the same after it was saved and opened (content_signature isn't: it
    goes by which meshes are the very same)."""
    h = hashlib.sha1()

    def num(a):
        h.update((np.round(np.asarray(a, float), 4) + 0.0).tobytes())

    for b in content.get("buildings", []):
        num([b.base_z, b.roof_z])
        num(b.polygon.exterior.coords)
        for s in (b.solid, getattr(b.roof, "solid", None)):
            if s is not None:
                num(s.vertices)
                h.update(repr(s.faces).encode())
        h.update(b.layer.encode())
    for m in content.get("models", []):
        num(m.matrix)
        h.update(m.layer.encode())
        for p in m.parts:
            num(p.vertices)
            h.update(np.asarray(p.faces, np.int64).tobytes())
            h.update(repr((p.color and tuple(int(c) for c in p.color[:3]), p.image is None)).encode())
            if p.image is not None:
                h.update(np.ascontiguousarray(p.image).tobytes())
    num([c for s in content.get("stickers", []) for c in (*s.center, s.width, s.height)])
    for k in ("textures", "face_textures"):
        h.update(repr(sorted((n, sorted((str(f), t.name) for f, t in d.items()))
                             for n, (_bid, d) in enumerate(sorted(content.get(k, {}).items())))).encode())
    for r in content.get("groups", []):
        h.update(str(r.get("tag") or "").encode())
        h.update(repr((r.get("definition"), len(r.get("models", [])), len(r.get("buildings", [])))).encode())
        num(r["matrix"])
    return h.hexdigest()


def _tags_of(content, names) -> dict:
    """The content with its tags named as the design names them."""
    return dict(content, buildings=[replace(b, layer=names.get(b.layer, b.layer), storey_id=None)
                                    for b in content.get("buildings", [])],
                models=[replace(m, layer=names.get(m.layer, m.layer)) for m in content.get("models", [])],
                groups=[group_tags.groups_record(r, names) for r in content.get("groups", [])])


def _names_of(content, names) -> dict:
    """The content with the components in it called by their *names* here."""
    return dict(content, groups=[dict(r, definition=names.get(r.get("definition"), r.get("definition", "")))
                                 for r in content.get("groups", [])])


def reload_component(prj, name, path) -> int:
    """Everything in project file *path* becomes what component *name* is, in all its copies (one undo step); returns
    how many copies there are. The copies keep their places; the file's origin is the component's."""
    from .project import Project

    d = prj._need_definition(name)
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"There is no file {path}.")
    try:
        q = Project.open(path)
    except Exception as e:  # noqa: BLE001 - another kind of file, or a damaged one
        raise ValueError(f"{path.name} is not a project file that can be read ({type(e).__name__}).") from e
    if not q.buildings and not q.models:
        raise ValueError(f"There are no buildings or models in {path.name}.")
    ob, om = q._owner_maps()
    content = q._pack_items(np.eye(4), [b.id for b in q.buildings if b.id not in ob],
                            [m.id for m in q.models if m.id not in om], q.children(None), top=None)
    if q.buildings and any(not _upright(g.matrix) for g in prj.instances(name)):
        raise ValueError(f"{path.name} has buildings, and a copy of {name} is tilted: buildings have to stand upright. "
                         "Turn that copy back first, or make the buildings a model.")

    inner = [x for x in q.definitions if x.name in q.used_definitions()]
    used = {t for c in (content, *(x.content for x in inner)) for t in group_tags.names_in(c)}
    prj.checkpoint()
    tree.put_layers(prj, [(lay.name, lay.color, lay.visible) for lay in q.layers if lay.name in used])
    tags = tree.layer_names(prj, [lay.name for lay in q.layers])
    names: dict = {}  # the file's component -> the design's
    todo = {x.name: x for x in inner}

    def bring(n) -> None:  # the ones inside first
        x = todo.pop(n, None)
        if x is None:
            return
        for r in x.content.get("groups", []):
            bring(r.get("definition"))
        c = _names_of(_tags_of(x.content, tags), names)
        here = prj.definition(n)
        if here is not None and n != name and name not in _inner_names(prj, n) and _look(here.content) == _look(c):
            names[n] = n  # the same thing: one component stays one
            return
        new = replace(x, name=prj.unique_definition_name(n), content=c, signature=content_signature(c))
        prj.definitions.append(new)
        names[n] = new.name

    for n in list(todo):
        bring(n)
    d.content = _names_of(_tags_of(content, tags), names)
    d.signature = content_signature(d.content)
    copies = prj.instances(name)
    for g in copies:
        prj._clear_group(g)
        prj._unpack_into(g, d.content)
    prj._after_group_change()
    return len(copies)
