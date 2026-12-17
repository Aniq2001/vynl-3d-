"""Arranging a sheet and the set of sheets (no Qt): copies and order of sheets; several views, notes and drawn things
moved, lined up, spread evenly, locked and grouped; guides and a grid to put them on.

What can be picked on a sheet is named by a tuple: ("view", number), ("shape", number), ("dim", view, number) or
("guide", number). Places come from the sheet as it was composed (layout.SheetDrawing). Locked and grouped are kept with
the thing itself ("locked", "group"), the guides in Sheet.extra["guides"] ([["x" | "y", mm], ...]) and the grid in
Sheet.extra["paper_grid"] ({"step": mm, "snap": bool}). Guides and grid are help lines: they are never printed.
"""
from __future__ import annotations

import copy
import re

from . import details, handdims, shapes
from .model import Sheet, sheet_from_dict, sheet_to_dict
from .settings import finite

GUIDES, GRID = "guides", "paper_grid"
ALIGN = {"left": "Left edges", "right": "Right edges", "top": "Top edges", "bottom": "Bottom edges",
         "centre": "Middles, one above the other", "middle": "Middles, side by side"}
MAX_GUIDES = 200


# ---- the set of sheets ----------------------------------------------------------------------------------------------

def free_name(sheets, name: str) -> str:
    """*name*, or with "copy", "copy 2", ... behind it when a sheet has it already."""
    used = {s.name.lower() for s in sheets}
    base = re.sub(r" copy( \d+)?$", "", str(name).strip()) or "Sheet"
    if base.lower() not in used:
        return base
    n, out = 1, f"{base} copy"
    while out.lower() in used:
        n += 1
        out = f"{base} copy {n}"
    return out


def duplicate(sheets, index: int) -> Sheet:
    """A copy of sheets[index] (not yet in the list). Details on it belong to the copied views when their own view is on
    the same sheet; else they stay details of that view, without a second mark on it."""
    new = sheet_from_dict(sheet_to_dict(sheets[index]))
    new.name = free_name(sheets, new.name)
    new.number = str(len(sheets) + 1)
    ids: dict = {}
    pool = [*sheets, new]
    for v in new.views:
        old = details.view_id(v)
        if old:
            v.extra.pop("id")
            ids[old] = v.extra["id"] = details.new_id(pool)
    for v in new.views:
        if v.kind == "detail":
            of = v.options.get("of")
            if of in ids:
                v.options["of"] = ids[of]
            else:
                v.options["mark"] = False
    return new


def renumber(sheets) -> None:
    for i, s in enumerate(sheets):
        s.number = str(i + 1)


# ---- what is picked -------------------------------------------------------------------------------------------------

def thing(sheet: Sheet, ref):
    """The view or the dict a name stands for, None when it is not there (any more)."""
    try:
        if ref[0] == "view":
            return sheet.views[ref[1]]
        if ref[0] == "shape":
            return shapes.of(sheet)[ref[1]]
        if ref[0] == "dim":
            return handdims.of(sheet.views[ref[1]])[ref[2]]
        if ref[0] == "guide":
            return guides(sheet)[ref[1]]
    except IndexError:
        return None
    return None


def _keep(sheet, ref) -> dict | None:
    """The dict with the "locked" and "group" of a view or a drawn thing."""
    t = thing(sheet, ref)
    if t is None or ref[0] not in ("view", "shape"):
        return None
    return t.extra if ref[0] == "view" else t


def box_of(sd, ref):
    """(x0, y0, x1, y1) on the paper, None for nothing."""
    if ref[0] == "view":
        return sd.boxes[ref[1]] if ref[1] < len(sd.boxes) else None
    got = [d.bbox() for what, d in sd.drawn if what[:len(ref)] == ref]
    got = [b for b in got if b is not None]
    return union(got)


def union(boxes):
    boxes = [b for b in boxes if b is not None]
    if not boxes:
        return None
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def locked(sheet, ref) -> bool:
    k = _keep(sheet, ref)
    return bool(k and k.get("locked"))


def set_locked(sheet, refs, on: bool) -> None:
    for r in refs:
        k = _keep(sheet, r)
        if k is not None:
            k.pop("locked", None)
            if on:
                k["locked"] = True


def _all(sheet) -> list:
    return [("view", i) for i in range(len(sheet.views))] + [("shape", i) for i in range(len(shapes.of(sheet)))]


def with_groups(sheet, refs) -> list:
    """The picked things and everything grouped with them, each once."""
    ids = {k.get("group") for k in (_keep(sheet, r) for r in refs) if k and k.get("group")}
    out = list(dict.fromkeys(refs))
    if ids:
        out += [r for r in _all(sheet) if r not in out and _keep(sheet, r).get("group") in ids]
    return out


def grouped(sheet, ref) -> bool:
    k = _keep(sheet, ref)
    return bool(k and k.get("group"))


def group(sheet, refs) -> bool:
    keeps = [k for k in (_keep(sheet, r) for r in with_groups(sheet, refs)) if k is not None]
    if len(keeps) < 2:
        return False
    used = {_keep(sheet, r).get("group") for r in _all(sheet)}
    n = next(i for i in range(1, len(used) + 2) if f"g{i}" not in used)
    for k in keeps:
        k["group"] = f"g{n}"
    return True


def ungroup(sheet, refs) -> bool:
    hit = False
    for r in with_groups(sheet, refs):
        k = _keep(sheet, r)
        hit = (k is not None and k.pop("group", None) is not None) or hit
    return hit


# ---- moving ---------------------------------------------------------------------------------------------------------

def pin(sheet, sd) -> None:
    """Every view keeps the place it has now, so moving one does not shift those placed by themselves."""
    for v, (dx, dy) in zip(sheet.views, sd.places):
        if v.x is None or v.y is None:
            v.x, v.y = round(dx, 3), round(dy, 3)


def move(sheet, sd, refs, dx: float, dy: float) -> int:
    """Move what is not locked; how many were moved. The arrow of a note or a text moved alone keeps its point."""
    refs = [r for r in refs if r[0] in ("view", "shape") and not locked(sheet, r)]
    if not refs or (not dx and not dy):
        return 0
    if any(r[0] == "view" for r in refs):
        pin(sheet, sd)
    for r in refs:
        t = thing(sheet, r)
        if r[0] == "view":
            t.x, t.y = round(t.x + dx, 3), round(t.y + dy, 3)
            to = t.options.get("to")
            if t.kind == "note" and len(refs) > 1 and isinstance(to, list) and len(to) == 2 and all(map(finite, to)):
                t.options["to"] = [round(to[0] + dx, 3), round(to[1] + dy, 3)]
        else:
            shapes.of(sheet)  # the list itself is in extra
            sheet.extra[shapes.KEY][_index(sheet, r[1])] = shapes.moved(t, dx, dy, with_tip=len(refs) > 1)
    return len(refs)


def _index(sheet, n: int) -> int:
    """Where the n-th good entry of the drawn list is in the list as it is kept."""
    return [i for i, x in enumerate(sheet.extra[shapes.KEY]) if isinstance(x, dict)][n]


def align(sheet, sd, refs, how: str) -> int:
    """Line the things up with each other: on a locked one when there is one, else on the outermost. How many moved."""
    got = [(r, box_of(sd, r)) for r in refs if r[0] in ("view", "shape")]
    got = [(r, b) for r, b in got if b is not None]
    if len(got) < 2:
        return 0
    fixed = [b for r, b in got if locked(sheet, r)]
    u = fixed[0] if fixed else union([b for _r, b in got])
    want = {"left": lambda b: (u[0] - b[0], 0), "right": lambda b: (u[2] - b[2], 0),
            "top": lambda b: (0, u[3] - b[3]), "bottom": lambda b: (0, u[1] - b[1]),
            "centre": lambda b: ((u[0] + u[2] - b[0] - b[2]) / 2, 0),
            "middle": lambda b: (0, (u[1] + u[3] - b[1] - b[3]) / 2)}[how]
    return _each(sheet, sd, [(r, *want(b)) for r, b in got])


def _each(sheet, sd, moves) -> int:
    if any(r[0] == "view" for r, _x, _y in moves):
        pin(sheet, sd)
    n = 0
    for r, dx, dy in moves:
        if abs(dx) > 1e-6 or abs(dy) > 1e-6:
            n += move(sheet, sd, [r], dx, dy)
    return n


def distribute(sheet, sd, refs, axis: str) -> int:
    """The same gap between three or more things, across ("x") or up ("y"); the two outermost stay. How many moved."""
    a = 0 if axis == "x" else 1
    got = [(r, box_of(sd, r)) for r in refs if r[0] in ("view", "shape")]
    got = sorted(((r, b) for r, b in got if b is not None), key=lambda g: g[1][a] + g[1][a + 2])
    if len(got) < 3:
        return 0
    room = got[-1][1][a] - got[0][1][a + 2] - sum(b[a + 2] - b[a] for _r, b in got[1:-1])
    gap = room / (len(got) - 1)
    at, moves = got[0][1][a + 2] + gap, []
    for r, b in got[1:-1]:
        d = at - b[a]
        moves.append((r, d, 0.0) if a == 0 else (r, 0.0, d))
        at += b[a + 2] - b[a] + gap
    return _each(sheet, sd, moves)


def delete(sheet, refs) -> int:
    """Take the things off the sheet (locked ones stay); how many went."""
    refs = {r for r in refs if thing(sheet, r) is not None and not locked(sheet, r)}
    for r in sorted((r for r in refs if r[0] == "dim"), reverse=True):
        ds = handdims.of(sheet.views[r[1]])
        del ds[r[2]]
        _put(sheet.views[r[1]].extra, handdims.KEY, ds)
    gone = {r[1] for r in refs if r[0] == "shape"}
    if gone:
        _put(sheet.extra, shapes.KEY, [s for i, s in enumerate(shapes.of(sheet)) if i not in gone])
    lines = {r[1] for r in refs if r[0] == "guide"}
    if lines:
        _put(sheet.extra, GUIDES, [g for i, g in enumerate(guides(sheet)) if i not in lines])
    views = {r[1] for r in refs if r[0] == "view"}
    sheet.views[:] = [v for i, v in enumerate(sheet.views) if i not in views]
    return len(refs)


def _put(extra: dict, key: str, value) -> None:
    if value:
        extra[key] = value
    else:
        extra.pop(key, None)


def add_shape(sheet, s: dict) -> tuple:
    sheet.extra[shapes.KEY] = [*shapes.of(sheet), copy.deepcopy(s)]
    return ("shape", len(sheet.extra[shapes.KEY]) - 1)


def add_dim(sheet, view: int, dim: dict) -> tuple:
    e = sheet.views[view].extra
    e[handdims.KEY] = [*handdims.of(sheet.views[view]), copy.deepcopy(dim)]
    return ("dim", view, len(e[handdims.KEY]) - 1)


# ---- guides and grid ------------------------------------------------------------------------------------------------

def guides(sheet) -> list:
    g = sheet.extra.get(GUIDES)
    return [[x[0], float(x[1])] for x in (g if isinstance(g, list) else [])[:MAX_GUIDES]
            if isinstance(x, (list, tuple)) and len(x) == 2 and x[0] in ("x", "y") and finite(x[1])]


def set_guides(sheet, lines) -> None:
    _put(sheet.extra, GUIDES, [[a, round(float(v), 3)] for a, v in lines])


def grid_of(sheet) -> tuple:
    """(step in mm, whether things snap to it); (0, False) without a grid."""
    g = sheet.extra.get(GRID)
    if not isinstance(g, dict) or not finite(g.get("step")) or not 0.5 <= g["step"] <= 1000:
        return 0.0, False
    return float(g["step"]), g.get("snap") is not False


def set_grid(sheet, step: float, snap: bool = True) -> None:
    _put(sheet.extra, GRID, {"step": float(step), "snap": bool(snap)} if step else None)


def snap_value(sheet, axis: str, v: float, tol: float):
    """The guide or grid line nearest to a place along x or y within *tol* mm, else None. A guide wins."""
    near = [(abs(g[1] - v), g[1]) for g in guides(sheet) if g[0] == axis]
    if near and min(near)[0] <= tol:
        return min(near)[1]
    step, on = grid_of(sheet)
    if on and step:
        g = round(v / step) * step
        if abs(g - v) <= tol:
            return g
    return None


def snap_point(sheet, x: float, y: float, tol: float) -> tuple:
    a, b = snap_value(sheet, "x", x, tol), snap_value(sheet, "y", y, tol)
    return (x if a is None else a), (y if b is None else b)


def snap_move(sheet, box, dx: float, dy: float, tol: float) -> tuple:
    """(dx, dy) changed a little so an edge or the middle of *box* comes on a guide or a grid line."""
    out = []
    for axis, a, b, d in (("x", box[0], box[2], dx), ("y", box[1], box[3], dy)):
        best = None
        for v in (a, (a + b) / 2, b):
            s = snap_value(sheet, axis, v + d, tol)
            if s is not None and (best is None or abs(s - v - d) < abs(best)):
                best = s - v - d
        out.append(d + (best or 0.0))
    return out[0], out[1]


def at_point(sheet, sd, x: float, y: float, tol: float = 1.5):
    """What is at a place on the paper: a drawn thing, a guide, then a view (the smallest one there); None for none."""
    import numpy as np
    import shapely

    from .drawing import Fill, Line, Text

    p = shapely.Point(x, y)
    best = (tol, None)
    for what, d in sd.drawn:
        for prim in d.prims:
            if isinstance(prim, Line):
                g = shapely.LineString(np.vstack([prim.pts, prim.pts[:1]]) if prim.closed else prim.pts)
            elif isinstance(prim, Text):
                g = shapely.Polygon(prim.corners())
            elif isinstance(prim, Fill) and len(prim.rings[0]) >= 3:
                g = shapely.Polygon(prim.rings[0])
            else:
                continue
            n = float(g.distance(p))
            if n < best[0] or (n == best[0] and n < tol):  # the last drawn is on top
                best = (n, what)
    if best[1] is not None:
        return best[1][:3] if best[1][0] == "dim" else best[1]
    for i, (axis, v) in enumerate(guides(sheet)):
        if abs((x if axis == "x" else y) - v) <= tol:
            return ("guide", i)
    inside = [((b[2] - b[0]) * (b[3] - b[1]), i) for i, b in enumerate(sd.boxes)
              if b is not None and b[0] - tol <= x <= b[2] + tol and b[1] - tol <= y <= b[3] + tol]
    return ("view", min(inside)[1]) if inside else None


def in_box(sheet, sd, box) -> list:
    """Everything (but guides) that lies wholly in a box on the paper."""
    x0, x1 = sorted((box[0], box[2]))
    y0, y1 = sorted((box[1], box[3]))
    refs = _all(sheet) + sorted({w[:3] for w, _d in sd.drawn if w[0] == "dim"})
    out = []
    for r in refs:
        b = box_of(sd, r)
        if b is not None and b[0] >= x0 and b[1] >= y0 and b[2] <= x1 and b[3] <= y1:
            out.append(r)
    return out
