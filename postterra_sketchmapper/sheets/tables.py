"""Tables on drawing sheets, as real lines and text: areas, doors and windows, survey points (no Qt).

A table is a view of kind "table": options {"what": "areas" / "openings" / "points", "by": "building" / "storey" /
"room" (areas), "size": text height in mm, "rows": rows under each other before the table goes on beside itself,
"first": the first row shown, "count": at most this many rows (a long list goes on on the next sheet)}. ViewSpec.title
is the heading. The total is always that of the whole list.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import shapely

from .. import ifc_export, storeys
from . import kinds, settings
from .drawing import CHAR_W
from .pictures import paper_setup

WHAT = {"areas": "Areas", "openings": "Doors and windows", "points": "Survey points"}
BY = {"building": "Buildings", "storey": "Storeys", "room": "Rooms"}
SIZE, MIN_SIZE, MAX_SIZE = 2.5, 1.2, 10.0
ROWS = 40
MAX_ROWS = 2000  # drawn at once
MIN_LEVEL = 1.5  # m: a building reaching less than this over a storey's floor has no floor there
BLOCK_GAP = 3.0


@dataclass
class Table:
    heads: list
    rows: list = field(default_factory=list)  # lists of text
    left: tuple = (1,)  # the numbers of the columns written from the left; the others from the right
    total: list | None = None
    empty: str = ""  # what to say without rows


def _wanted(spec, name: str, x) -> bool:
    return spec.items is None or x.id in (spec.items.get(name) or ())


def _floor(b) -> tuple:
    return float(b.base_z), max(float(b.roof_z), float(b.top_z or 0.0) if b.top_z is not None else -math.inf)


def _outer(room):
    """The room with its walls as a polygon in the world."""
    from .. import rectpoly as rp

    return shapely.Polygon(room.to_world(rp.offset(list(room.outline), room.thickness / 2.0)))


def storey_shape(st, buildings, rooms):
    """The outline of everything standing on a storey's floor or going up through it (None: nothing)."""
    parts = []
    for b in buildings:
        lo, hi = _floor(b)
        through = lo <= st.elevation + storeys.LEVEL_TOL and hi >= st.elevation + MIN_LEVEL
        if through or storeys.building_on_storey(b, st):
            parts.append(b.polygon)
    for r in rooms:
        if storeys.room_on_storey(r, st):
            try:
                parts.append(_outer(r))
            except Exception:  # noqa: BLE001 - one odd room must not lose the table
                continue
    got = shapely.union_all([p if p.is_valid else p.buffer(0) for p in parts]) if parts else None
    return None if got is None or got.is_empty else got


def areas(prj, spec) -> Table:
    style = settings.dims()
    hidden = prj.hidden_items()[0]
    blds = [b for b in prj.buildings if b.id not in hidden and _wanted(spec, "buildings", b)]
    rooms = [r for r in getattr(prj, "rooms", ()) if _wanted(spec, "rooms", r)]
    levels = storeys.sorted_storeys(list(getattr(prj, "storeys", ()) or ()))
    by = spec.options.get("by", "building")
    if by == "room":
        t = Table(["No.", "Room", "Storey", "Area"], left=(1, 2), empty="There are no rooms in this design yet.")
        for i, r in enumerate(rooms):
            on = next((s.name for s in levels if storeys.room_on_storey(r, s)), "-")
            t.rows.append([str(i + 1), r.name or f"Room {r.id}", on, style.area(r.area())])
        t.total = ["", "Total", "", style.area(sum(r.area() for r in rooms))]
        if not levels:  # no column for what nothing has
            for row in (t.heads, t.total, *t.rows):
                del row[2]
            t.left = (1,)
        return t
    if by == "storey":
        t = Table(["No.", "Storey", "Floor level", "Area"],
                  empty="This design has no storeys yet. Add them first, or list the buildings instead.")
        total = 0.0
        for i, s in enumerate(levels):
            shape = storey_shape(s, blds, rooms)
            a = 0.0 if shape is None else float(shape.area)
            total += a
            t.rows.append([str(i + 1), s.name, style.text(s.elevation, sign=True), style.area(a)])
        t.total = ["", "Total", "", style.area(total)]
        return t
    t = Table(["No.", "Building", "Height", "Footprint"], empty="There are no buildings in this design yet.")
    total = floors = 0.0
    for i, b in enumerate(blds):
        lo, hi = _floor(b)
        a = float(b.polygon.area)
        row = [str(i + 1), b.name or f"Building {b.id}", style.text(hi - lo), style.area(a)]
        if levels:
            n = max(1, sum(lo - storeys.LEVEL_TOL <= s.elevation <= hi - MIN_LEVEL for s in levels))
            row += [str(n), style.area(n * a)]
            floors += n * a
        total += a
        t.rows.append(row)
    t.total = ["", "Total", "", style.area(total)]
    if levels:
        t.heads += ["Storeys", "Floor area"]
        t.total += ["", style.area(floors)]
    return t


def opening_size(prj, m) -> tuple:
    """(width, height) in metres of a door or window: the size it was chosen with, else that of its shape."""
    from ..framing_bom import _model_design_values

    M = np.asarray(m.matrix, float)[:3, :3]
    vals = _model_design_values(prj, m)
    if vals.get("width", 0) > 0 and vals.get("height", 0) > 0:
        return (float(vals["width"] * np.linalg.norm(M[:, 0])), float(vals["height"] * np.linalg.norm(M[:, 2])))
    V = m.world_mesh()[0]
    if not len(V):
        return 0.0, 0.0
    return ifc_export._plan_size(V[:, :2])[1], float(np.ptp(V[:, 2]))


def openings(prj, spec) -> Table:
    style = settings.dims()
    hidden = prj.hidden_items()[1]
    kinds_of = {"IfcDoor": ("D", "Door"), "IfcWindow": ("W", "Window")}
    groups: dict = {}
    for m in prj.models:
        if m.id in hidden or not _wanted(spec, "models", m):
            continue
        kind = kinds_of.get(ifc_export.type_of(prj, ("model", m.id), m, m.name))
        if kind is None:
            continue
        w, h = opening_size(prj, m)
        key = (kind, _plain(m.name) or kind[1], round(w, 2), round(h, 2))
        groups[key] = groups.get(key, 0) + 1
    t = Table(["Mark", "Type", "Width", "Height", "Number"],
              empty="No doors or windows found. Put them in from the library, or set their element type first.")
    marks = {"D": 0, "W": 0}
    for (kind, name, w, h), n in sorted(groups.items()):
        marks[kind[0]] += 1
        t.rows.append([f"{kind[0]}{marks[kind[0]]}", name, style.text(w), style.text(h), str(n)])
    t.total = ["", "Total", "", "", str(sum(groups.values()))]
    return t


def _plain(name: str) -> str:
    """A model's name without the number a copy gets: "Panel door 3" and "Panel door (2)" are one type."""
    words = str(name or "").split()
    while len(words) > 1 and words[-1].strip("#()").isdigit():
        words.pop()
    return " ".join(words)


def points(prj, spec) -> Table:
    from ..survey import model as sm

    t = Table(["Point", "East (m)", "North (m)", "Level (m)", "Code"], left=(0, 4),
              empty="There are no survey points in this design.")
    off = np.asarray(getattr(prj, "offset", (0.0, 0.0, 0.0)), float).reshape(-1)
    hidden = {lay.name for lay in getattr(prj, "layers", ()) if not lay.visible}
    for s in sm.survey_points_from_dicts(getattr(prj, "survey_points", []) or []):
        if s.layer in hidden or not len(s.xyz):
            continue
        for i, (p, code) in enumerate(zip(np.asarray(s.xyz, float) + off[:3], s.codes)):
            t.rows.append([str(s.ids[i]), *(f"{v:.3f}" for v in p), str(code or "")])
    if t.rows and not any(r[4] for r in t.rows):
        for row in (t.heads, *t.rows):
            del row[4]
        t.left = (0,)
    return t


def table_of(prj, spec) -> Table:
    return {"openings": openings, "points": points}.get(spec.options.get("what"), areas)(prj, spec)


def title_of(spec) -> str:
    if spec.title:
        return spec.title
    what = spec.options.get("what")
    if what == "openings":
        return "DOORS AND WINDOWS"
    if what == "points":
        return "SURVEY POINTS"
    return {"storey": "AREAS OF THE STOREYS", "room": "AREAS OF THE ROOMS"}.get(spec.options.get("by"),
                                                                                "AREAS OF THE BUILDINGS")


def _whole(v, default: int, low: int = 1) -> int:
    return max(low, int(v)) if settings.finite(v) else default


def shown(t: Table, options) -> tuple:
    """(the rows drawn, number of rows before them, number after them)."""
    first = _whole(options.get("first"), 1) - 1
    n = min(_whole(options.get("count"), MAX_ROWS), MAX_ROWS)
    rows = t.rows[first:first + n]
    return rows, min(first, len(t.rows)), max(0, len(t.rows) - first - len(rows))


def _build(ctx) -> None:
    o, d = ctx.spec.options, ctx.drawing
    t = table_of(ctx.project, ctx.spec)
    size = min(max(float(o["size"]), MIN_SIZE), MAX_SIZE) if settings.finite(o.get("size")) else SIZE
    pitch, pad = size * 2.0, size * 0.7
    head = title_of(ctx.spec)
    d.text("text", (0.0, pad), head, size * 1.4, align="left", valign="bottom", bold=True)
    if not t.rows:
        d.text("text", (0.0, -pad), t.empty, size, align="left", valign="top")
        return
    rows, before, after = shown(t, o)
    per = _whole(o.get("rows"), ROWS)
    every = [t.heads, *rows, *([t.total] if t.total and not after else [])]
    widths = [max(len(r[c]) * (1.12 if r is t.heads or r is t.total else 1.0) for r in every) * CHAR_W * size + 2 * pad
              for c in range(len(t.heads))]
    width = sum(widths)
    x0, low = 0.0, 0.0
    blocks = [rows[i:i + per] for i in range(0, len(rows), per)] or [[]]
    for k, block in enumerate(blocks):
        lines = [t.heads, *block]
        if k == len(blocks) - 1 and t.total and not after:
            lines.append(t.total)
        bottom = -pitch * len(lines)
        for i, row in enumerate(lines):
            y, x = -pitch * i, x0
            strong = i == 0 or row is t.total
            d.line("outline" if i <= 1 or row is t.total else "detail", [(x0, y), (x0 + width, y)])
            for c, text in enumerate(row):
                if text:
                    left = c in t.left
                    d.text("text", (x + pad if left else x + widths[c] - pad, y - pitch / 2), text, size,
                           align="left" if left else "right", bold=strong)
                x += widths[c]
        d.line("outline", [(x0, bottom), (x0 + width, bottom)])
        x = x0
        for c in range(len(widths) + 1):
            edge = c in (0, len(widths))
            d.line("outline" if edge else "detail", [(x, 0.0), (x, bottom)])
            x += widths[c] if c < len(widths) else 0.0
        low = min(low, bottom)
        x0 += width + BLOCK_GAP
    if before or after:
        d.text("text", (0.0, low - pad), f"Rows {before + 1} to {before + len(rows)} of {len(t.rows)}", size * 0.9,
               align="left", valign="top")


TABLE = kinds.ViewKind("table", "Table", paper_setup, _build, lambda ctx: title_of(ctx.spec), listed=False, bare=True)
_UNREGISTER = kinds.register_view_kind(TABLE)
