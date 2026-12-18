"""What the panels keep with a design: ``project.panel_data``, a dict of plain values saved in project.json. It is
replaced by a new dict, never changed in place (undo keeps the old one). No Qt here.

    "soft": {"b3" | "m7": {"angle": degrees, "smooth": bool, "coplanar": bool}}   Soften / Smooth of single things
    "dims": {...}                                how dimensions look (dimension_style.py); a dimension can have its own
    "ifc_new": "IfcWall"                         the element type that new buildings get
    "rows": [{...}]                              copies along a path, arrays, stairs and railings that can be changed
                                                 later (copy_rows.py)
    "section_box": {"lo", "hi", "on"}            the box that cuts the view (batch5.py)
    "texts": {"m7": {...}}                       what 3D Text was made from, to change it later (batch5.py)
    "north": degrees                             where +Y points, clockwise from true north, while the design has no
                                                 place on Earth (the North tool)
    "live": {"b3" | "m7": {...}}                 live booleans: a target's own shape and its pieces (live_bool.py)

A key that is missing means: the usual way.
"""
from __future__ import annotations

import copy
import math


def number(value, default: float, lo: float, hi: float) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError, OverflowError):
        return float(default)
    return float(min(hi, max(lo, v))) if math.isfinite(v) else float(default)


def soft_entry(raw) -> dict | None:
    """One thing's own softening: {"angle", "smooth", "coplanar"}, or None when *raw* is no such thing."""
    if not isinstance(raw, dict) or not isinstance(raw.get("angle"), (int, float)):
        return None
    return {"angle": number(raw["angle"], 20.0, 0.0, 180.0), "smooth": raw.get("smooth", True) is not False,
            "coplanar": raw.get("coplanar") is True}


def _is_key(k) -> bool:
    return isinstance(k, str) and k[:1] in ("b", "m") and k[1:].isdigit()


def clean(raw) -> dict:
    """A panel_data dict from a file: only what is understood, so a damaged file cannot stop the app."""
    from . import batch5, copy_rows, dimension_style

    raw = raw if isinstance(raw, dict) else {}
    out = {}
    soft = raw.get("soft")
    soft = {k: e for k, v in soft.items() if _is_key(k) and (e := soft_entry(v)) is not None} \
        if isinstance(soft, dict) else {}
    if soft:
        out["soft"] = soft
    style = dimension_style.clean(raw.get("dims"))
    if style:
        out["dims"] = style
    if isinstance(raw.get("ifc_new"), str) and raw["ifc_new"].strip():
        out["ifc_new"] = raw["ifc_new"].strip()
    rows = [r for r in map(copy_rows.clean_row, raw.get("rows") if isinstance(raw.get("rows"), list) else ())
            if r is not None]
    if rows:
        out["rows"] = rows
    box = batch5.clean_box(raw.get("section_box"))
    if box:
        out["section_box"] = box
    texts = batch5.clean_texts(raw.get("texts"))
    if texts:
        out["texts"] = texts
    north = number(raw.get("north"), 0.0, 0.0, 360.0)
    if north:
        out["north"] = north
    from . import terrain_platform  # (the editable platforms on terrains)

    pads = terrain_platform.clean_store(raw.get(terrain_platform.KEY))
    if pads:
        out[terrain_platform.KEY] = pads
    from . import live_bool

    live = live_bool.clean_store(raw.get(live_bool.KEY))
    if live:
        out[live_bool.KEY] = live
    return out


def get(prj, name: str, default=None):
    return (getattr(prj, "panel_data", None) or {}).get(name, default)


def put(prj, checkpoint: bool = True, **parts) -> bool:
    """Change some keys (None or an empty value takes one away) as one undo step; False: nothing changed."""
    old = getattr(prj, "panel_data", None) or {}
    new = {k: v for k, v in {**old, **parts}.items() if v not in (None, {}, [], "")}
    if new == old:
        return False
    if checkpoint:
        prj.checkpoint()
    prj.panel_data = new
    return True


def to_doc(prj) -> dict:
    return copy.deepcopy(getattr(prj, "panel_data", None) or {})


# ---------------------------------------------------------------------------------------------- things come and go
def copied(prj, bmap: dict, mmap: dict) -> None:
    """Copies of buildings and models ({old id: new id}) look as soft as what they were copied from."""
    texts = get(prj, "texts") or {}
    more = {f"m{new}": texts[f"m{old}"] for old, new in mmap.items() if f"m{old}" in texts}
    if more:  # copied 3D Text can be changed too
        put(prj, checkpoint=False, texts={**texts, **more})
    soft = get(prj, "soft")
    if not soft:
        return
    new = {p + str(m[int(k[1:])]): v for k, v in soft.items()
           for p, m in (("b", bmap), ("m", mmap)) if k[0] == p and int(k[1:]) in m}
    if new:
        put(prj, checkpoint=False, soft={**soft, **new})


def removed(prj, bids, mids) -> None:
    """These buildings and models are gone: a new thing can get the number of a deleted one."""
    from . import copy_rows

    copy_rows.tidy(prj)  # before their numbers are used again
    from . import live_bool

    live_bool.removed(prj, bids, mids)  # a live boolean's target gone: its pieces come back
    texts = get(prj, "texts")
    if texts:
        put(prj, checkpoint=False, texts={k: v for k, v in texts.items() if int(k[1:]) not in set(map(int, mids))})
    soft = get(prj, "soft")
    if soft:
        gone = {f"b{i}" for i in bids} | {f"m{i}" for i in mids}
        if gone & set(soft):
            put(prj, checkpoint=False, soft={k: v for k, v in soft.items() if k not in gone})


def type_new(prj, bid: int) -> None:
    """A new building gets the element type (IFC) that was chosen for new ones (part of the caller's undo step)."""
    kind = get(prj, "ifc_new")
    if kind:
        prj.ifc_types = {**(getattr(prj, "ifc_types", None) or {}), ("building", int(bid)): kind}
