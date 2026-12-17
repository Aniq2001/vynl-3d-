"""A ready-made set of sheets for a design, and saved sheet set-ups to use again in another project (no Qt).

``ready_set(prj, ...)`` makes the sheets (site plan, floor plans, elevations, sections, tables), each view at the
largest usual scale that fits. A set-up is a JSON file in the app's data folder: the sheets without what belongs to
one project (the things a view shows, saved views, section planes, client, date).
"""
from __future__ import annotations

import copy
import json
import re

import numpy as np

from .. import storeys
from . import block, kinds, layout, scene, tables
from .model import ALL_SCALES, SCALES, Sheet, ViewSpec, sheet_from_dict, sheet_to_dict, suggest_any_scale

PARTS = {"site": "Site plan", "plans": "Floor plans", "elevations": "Four elevations", "sections": "Two sections",
         "tables": "Tables of areas, doors and windows", "view3d": "3D view", "points": "List of survey points"}
USUAL = ("site", "plans", "elevations", "sections", "tables")
SIDE_WORDS = {"N": "NORTH", "E": "EAST", "S": "SOUTH", "W": "WEST"}
FOLDER = "sheet_setups"
MAX_FLOORS = 30
LADDER = (*SCALES, *(s for s in ALL_SCALES if s > SCALES[-1]))


# ---- scales ---------------------------------------------------------------------------------------------------------

def view_size(prj, spec):
    """(width, height) in metres of what a view shows, None when there is nothing to measure."""
    size = kinds.view_extent(prj, spec)
    if size is not None:
        return size
    try:
        sc = scene.gather(prj, spec.items)
        b = sc.bounds()
        if b is not None and spec.kind in ("elevation", "section"):  # as wide as it is seen from that side
            proj, _clip = kinds.VIEW_KINDS[spec.kind].setup(prj, spec, sc)
            pts = np.vstack([np.asarray(i.tris, float).reshape(-1, 3) for i in sc.items if len(i.tris)])
            size = np.ptp(np.asarray(proj.to_view(pts), float), axis=0) * spec.scale / 1000.0
            return float(size[0]), float(size[1])
    except Exception:
        return None
    if b is None:
        return None
    dx, dy, dz = (float(b[1][i] - b[0][i]) for i in range(3))
    return (dx, dy) if spec.kind in ("plan", "site") else (max(dx, dy), dz)


def fit_scale(prj, sheet: Sheet, spec: ViewSpec, share=(1.0, 1.0)):
    """The suggested scale of a view on the sheet's paper (on that share of it), None for nothing to measure."""
    size = view_size(prj, spec)
    if size is None:
        return None
    x0, y0, x1, y1 = layout.view_area(sheet)
    margin = 50.0 if spec.kind in ("plan", "site") else 45.0  # room for dimension chains / level marks
    return suggest_any_scale(*size, (x1 - x0) * share[0], (y1 - y0) * share[1], margin)


def settle(prj, sheet: Sheet, share=(1.0, 1.0)) -> None:
    """Every scaled view of the sheet at the largest scale with which the sheet says nothing about not fitting; the
    views of one kind keep one scale."""
    groups: dict = {}
    for v in sheet.views:
        k = kinds.VIEW_KINDS.get(v.kind)
        if k is not None and not k.bare:
            groups.setdefault(v.kind, []).append(v)
    for vs in groups.values():
        got = [s for s in (fit_scale(prj, sheet, v, share) for v in vs) if s]
        if got:
            for v in vs:
                v.scale = max(got)
    for _ in range(4):
        if not any("does not fit" in w for w in layout.compose(prj, sheet).warnings):
            return
        moved = False
        for vs in groups.values():
            s = next((a for a in LADDER if a > vs[0].scale), None)
            for v in vs:
                moved = moved or s is not None
                v.scale = s or v.scale
        if not moved:
            return


# ---- the set --------------------------------------------------------------------------------------------------------

def floor_plans(prj, items=None) -> list:
    """A plan for every storey something stands on (one plan without storeys)."""
    levels = [s for s in storeys.sorted_storeys(list(getattr(prj, "storeys", ()) or ())) if s.visible]
    hidden = prj.hidden_items()[0]
    blds = [b for b in prj.buildings if b.id not in hidden and (items is None or b.id in (items.get("buildings") or ()))]
    rooms = [r for r in getattr(prj, "rooms", ()) if items is None or r.id in (items.get("rooms") or ())]
    levels = [s for s in levels if tables.storey_shape(s, blds, rooms) is not None][:MAX_FLOORS]
    if len(levels) < 2:
        return [ViewSpec("plan", 100, items=copy.deepcopy(items))]
    base = scene.gather(prj, items).lowest_base
    out = []
    for s in levels:
        up = min(1.2, max(0.3, s.height * 0.6))
        out.append(ViewSpec("plan", 100, title=f"{s.name.upper()} PLAN", items=copy.deepcopy(items),
                            options={"cut_above": round(max(0.1, s.elevation - base + up), 3)}))
    return out


def ready_set(prj, parts=USUAL, like: Sheet | None = None, items=None, start: int = 1, together: bool = False) -> list:
    """New sheets for the asked parts, one view on each (*together*: the elevations on one sheet, and the sections).
    *like*: the sheet whose paper, title block and units they take; *start*: the first number."""
    base = sheet_to_dict(like) if like is not None else sheet_to_dict(Sheet())
    base.update(views=[], title="", note="")

    def view(kind, **kw):
        return ViewSpec(kind, 100, items=copy.deepcopy(items), **kw)

    pages: list = []  # (name, views, share of the paper each gets)
    if "site" in parts:
        pages.append(("Site plan", [view("site")], (1, 1)))
    if "plans" in parts:
        plans = floor_plans(prj, items)
        for v in plans:
            pages.append((v.title.capitalize() if v.title else "Floor plan", [v], (1, 1)))
    if "elevations" in parts:
        vs = [view("elevation", options={"side": s}) for s in ("S", "N", "E", "W")]
        pages += [("Elevations", vs, (0.5, 0.5))] if together else \
            [(f"{SIDE_WORDS[v.options['side']].capitalize()} elevation", [v], (1, 1)) for v in vs]
    if "sections" in parts:
        vs = [view("section", options={"side": s, "offset": 0.0}) for s in ("N", "E")]
        pages += [("Sections", vs, (1, 0.5))] if together else \
            [(f"Section {n}", [v], (1, 1)) for n, v in zip(("A", "B"), vs)]
    if "view3d" in parts:
        pages.append(("3D view", [view("view3d", options={"draw": "both"})], (1, 1)))
    if "tables" in parts:
        vs = [view("table", options={"what": "areas", "by": "building"})]
        if getattr(prj, "storeys", None):
            vs.append(view("table", options={"what": "areas", "by": "storey"}))
        if getattr(prj, "rooms", None):
            vs.append(view("table", options={"what": "areas", "by": "room"}))
        vs.append(view("table", options={"what": "openings"}))
        vs = [v for v in vs if tables.table_of(prj, v).rows] or vs[:1]
        pages.append(("Schedule", vs, (1, 1)))
    if "points" in parts:
        n = len(tables.table_of(prj, view("table", options={"what": "points"})).rows)
        x0, y0, x1, y1 = layout.view_area(Sheet(**{k: base[k] for k in ("paper", "landscape")},
                                                extra={k: base[k] for k in ("paper_mm",) if k in base}))
        rows = max(5, int((y1 - y0 - 24.0) / (2.0 * tables.SIZE)) - 1)
        per = rows * max(1, int((x1 - x0 - 6.0) / 125.0))
        for k in range(max(1, min(MAX_FLOORS, -(-n // per)))):
            pages.append(("Survey points" + (f" {k + 1}" if n > per else ""),
                          [view("table", options={"what": "points", "rows": rows, "first": k * per + 1,
                                                  "count": per})], (1, 1)))
    out, done = [], {}
    for i, (name, views, share) in enumerate(pages):
        sh = sheet_from_dict(base)
        sh.name, sh.number, sh.views = f"{start + i} {name}", str(start + i), views
        sh.extra.pop("centre", None)
        if views[0].kind != "table":  # drawings stand in the middle, tables start at the top left
            sh.extra["centre"] = True
        settle(prj, sh, share)
        out.append(sh)
        for v in views:
            done.setdefault(v.kind, []).append(v)
    for kind in ("plan", "elevation", "section"):  # the same scale on all the sheets of one kind
        vs = done.get(kind, [])
        for v in vs:
            v.scale = max(x.scale for x in vs)
    return out


# ---- saved set-ups --------------------------------------------------------------------------------------------------

class SetupError(ValueError):
    pass


def _folder():
    from ..ui import store as ui_store

    d = ui_store.app_data_dir() / FOLDER
    d.mkdir(parents=True, exist_ok=True)
    return d


def _path(name: str):
    plain = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", str(name)).strip(" .")[:80]
    if not plain:
        raise SetupError("Give the set-up a name.")
    return _folder() / f"{plain}.json"


def setup_names() -> list:
    return sorted((p.stem for p in _folder().glob("*.json")), key=str.lower)


def for_any_project(sheet: Sheet) -> dict:
    """The sheet as a dict without what belongs to one project."""
    d = sheet_to_dict(sheet)
    d["date"] = ""
    b = {k: v for k, v in block.clean(d.get(block.KEY)).items() if k != "client"}
    if b:
        d[block.KEY] = b
    else:
        d.pop(block.KEY, None)
    d["views"] = [v for v in d["views"] if v.get("kind") != "detail"]  # it is round a place in this design
    d.pop("hatches", None)  # by this design's materials and groups
    for v in d["views"]:
        v["items"] = None
        v.pop("dims", None)  # drawn on this design
        v.pop("id", None)
        o = v.get("options") or {}
        for k in ("scene", "camera", "origin", "normal"):
            o.pop(k, None)
    return d


def save_setup(name: str, sheets) -> None:
    sheets = list(sheets)
    if not sheets:
        raise SetupError("There are no sheets to save.")
    path = _path(name)
    part = path.with_suffix(".part")
    part.write_text(json.dumps({"version": 1, "sheets": [for_any_project(s) for s in sheets]}), "utf-8")
    part.replace(path)


def load_setup(name: str) -> list:
    try:
        d = json.loads(_path(name).read_text("utf-8"))
        got = [sheet_from_dict(s) for s in d["sheets"] if isinstance(s, dict)]
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SetupError(f"The set-up “{name}” could not be read. Save it again from a project that has the "
                         "sheets.") from e
    if not got:
        raise SetupError(f"The set-up “{name}” has no sheets.")
    return got


def delete_setup(name: str) -> None:
    _path(name).unlink(missing_ok=True)


def use_setup(prj, name: str, existing=(), fit: bool = True) -> list:
    """The set-up's sheets for this project: names not used yet, numbers going on, scales fitted when wanted."""
    used = {s.name.lower() for s in existing}
    out = load_setup(name)
    for i, s in enumerate(out):
        plain, k = s.name, 2
        while s.name.lower() in used:
            s.name = f"{plain} ({k})"
            k += 1
        used.add(s.name.lower())
        if existing:
            s.number = str(len(existing) + i + 1)
        for v in s.views:
            k = kinds.VIEW_KINDS.get(v.kind)
            if k is not None and k.new_options is not None:
                v.options = {**kinds.new_options(prj, v.kind, None), **v.options}
        if fit:
            settle(prj, s, (1.0, 1.0) if len(s.views) < 3 else (0.5, 0.5))
    return out
