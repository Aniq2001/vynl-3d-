"""Change the axes of a component after it was made (no Qt): where its origin is and which way red, green and blue run.
Every copy stays where it stands; only the point and the directions it is placed, turned and glued by are others."""
from __future__ import annotations

from dataclasses import replace

import numpy as np

from .groups import _upright, content_signature


def frame(origin=(0.0, 0.0, 0.0), turn: float = 0.0, tilt: float = 0.0, roll: float = 0.0) -> np.ndarray:
    """New axes seen in the old ones (4x4): turned *turn* degrees round blue, then *tilt* round red and *roll* round
    green."""
    def about(i, deg):
        c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
        j, k = (i + 1) % 3, (i + 2) % 3
        r = np.eye(3)
        r[j, j] = r[k, k] = c
        r[j, k], r[k, j] = -s, s
        return r

    a = np.eye(4)
    a[:3, :3] = about(2, turn) @ about(0, tilt) @ about(1, roll)
    a[:3, 3] = np.asarray(origin, float)
    return a


def refusal(prj, name) -> str:
    """Why the component keeps its axes; "" when they can be changed."""
    attrs = prj._need_definition(name).attributes or {}
    if attrs.get("design") or attrs.get("options") or attrs.get("options_of"):
        return f"'{name}' is drawn again from its sizes or options, so its axes stay as they are."
    return ""


def in_own_axes(g, world: np.ndarray) -> np.ndarray:
    """World axes as seen from copy *g*, its scale left out of the directions."""
    a = np.linalg.inv(np.asarray(g.matrix, float)) @ np.asarray(world, float)
    u, _s, vt = np.linalg.svd(a[:3, :3])
    if np.linalg.det(u @ vt) < 0:  # a mirrored copy: green the other way keeps it a proper turn
        u[:, 2] *= -1
    out = np.eye(4)
    out[:3, :3] = u @ vt
    if abs(a[2, 0]) < 1e-6 and abs(a[2, 1]) < 1e-6:  # red was given: keep it exactly, blue stays up
        x = a[:2, 0] / (np.linalg.norm(a[:2, 0]) or 1.0)
        out[:3, :3] = [[x[0], -x[1], 0.0], [x[1], x[0], 0.0], [0.0, 0.0, 1.0]]
    out[:3, 3] = a[:3, 3]
    return out


def box_of(prj, name) -> tuple:
    """(low corner, high corner) of the component in its own axes."""
    q = _bench(prj, name)
    return q.group_bounds(q.groups[0].id)


def _bench(prj, name):
    """A design with nothing in it but one copy of the component at the origin."""
    from .project import Project

    q = Project()
    q.definitions = list(prj.definitions)
    q.place_component(name, np.eye(4))
    return q


def change(prj, name, axes) -> int:
    """Give component *name* the *axes* (4x4: the new ones seen in the old ones) in one undo step; how many copies there
    are."""
    d = prj._need_definition(name)
    why = refusal(prj, name)
    if why:
        raise ValueError(why)
    a = np.asarray(axes, float)
    if a.shape != (4, 4) or not np.isfinite(a).all():
        raise ValueError("The origin and the angles have to be numbers.")
    r = a[:3, :3]
    if not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or np.linalg.det(r) < 0:
        raise ValueError("The axes have to stand square to each other.")
    if np.allclose(a, np.eye(4), atol=1e-9):
        return 0
    if d.content.get("buildings") and not _upright(a):
        raise ValueError(f"'{name}' has buildings in it, so its blue axis has to stay upright.")
    prj.checkpoint()
    copies = prj.instances(name)
    for g in copies:
        g.matrix = np.asarray(g.matrix, float) @ a
        g.glue_axis = tuple(float(c) for c in np.asarray(g.glue_axis, float) @ r)
    if copies:
        content = prj._pack(copies[0].id)
    else:
        q = _bench(prj, name)
        g = next(x for x in q.groups if x.parent is None)
        g.matrix = a
        content = q._pack(g.id)
    out = []
    for x in prj.definitions:
        if x.name == name:
            x = replace(x, content=content, signature=content_signature(content))
        elif any(rec.get("definition") == name for rec in x.content.get("groups", [])):  # copies inside others
            c = dict(x.content, groups=[
                dict(rec, matrix=np.asarray(rec["matrix"], float) @ a,
                     glue_axis=list(np.asarray(rec.get("glue_axis", (0.0, 0.0, 1.0)), float) @ r))
                if rec.get("definition") == name else rec for rec in x.content["groups"]])
            x = replace(x, content=c, signature=content_signature(c))
        out.append(x)
    prj.definitions = out
    return len(copies)
