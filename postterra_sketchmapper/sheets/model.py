"""Plain data model for drawing sheets (no Qt).

A Sheet is a paper size plus title-block text and a list of ViewSpecs. The
dict forms are what the project file stores under its top-level "sheets" key.
Reading is tolerant; unknown keys and unknown view kinds are kept and written
back unchanged.
"""
from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field

PAPERS: dict[str, tuple[float, float]] = {
    "A4": (210.0, 297.0),
    "A3": (297.0, 420.0),
    "A2": (420.0, 594.0),
    "A1": (594.0, 841.0),
    "A0": (841.0, 1189.0),
}
SCALES = (20, 50, 100, 200, 250, 500, 1000)
SIDES = ("N", "E", "S", "W")

_DEFAULT_PAPER = "A3"
_DEFAULT_SCALE = 100


@dataclass
class ViewSpec:
    kind: str
    scale: int = 100
    title: str = ""
    items: dict | None = None
    options: dict = field(default_factory=dict)
    x: float | None = None
    y: float | None = None
    extra: dict = field(default_factory=dict)


@dataclass
class Sheet:
    name: str = "Sheet 1"
    paper: str = "A3"
    landscape: bool = True
    title: str = ""
    number: str = "1"
    revision: str = "A"
    drawn_by: str = ""
    date: str = ""
    note: str = ""
    views: list = field(default_factory=list)
    extra: dict = field(default_factory=dict)


def paper_size(paper: str, landscape: bool) -> tuple[float, float]:
    w, h = PAPERS.get(paper, PAPERS[_DEFAULT_PAPER])
    return (h, w) if landscape else (w, h)


def nearest_scale(s: float) -> int:
    """The SCALES entry with the smallest |log(entry / s)|; ties go to the larger."""
    try:
        s = float(s)
    except (TypeError, ValueError):
        return _DEFAULT_SCALE
    if not math.isfinite(s) or s <= 0:
        return _DEFAULT_SCALE
    best = None
    for e in SCALES:
        d = abs(math.log(e / s))
        if best is None or d < best[0] - 1e-12 or (abs(d - best[0]) <= 1e-12 and e > best[1]):
            best = (d, e)
    return best[1]


def suggest_scale(width_m: float, height_m: float, area_w_mm: float, area_h_mm: float,
                  margin_mm: float = 30.0) -> int:
    for s in SCALES:
        if width_m * 1000.0 / s + margin_mm <= area_w_mm and height_m * 1000.0 / s + margin_mm <= area_h_mm:
            return s
    return 1000


def next_sheet_name(sheets: list) -> str:
    used = {s.name for s in sheets}
    n = 1
    while f"Sheet {n}" in used:
        n += 1
    return f"Sheet {n}"


# ---- tolerant readers -------------------------------------------------------

def _str(v, default: str) -> str:
    return v if isinstance(v, str) else default


def _num(v):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _dict(v) -> dict:
    return copy.deepcopy(v) if isinstance(v, dict) else {}


def _items(v):
    if isinstance(v, dict) and all(isinstance(x, list) for x in v.values()):
        return copy.deepcopy(v)
    return None


_VIEW_KEYS = ("kind", "scale", "title", "items", "options", "x", "y")
_SHEET_KEYS = ("name", "paper", "landscape", "title", "number", "revision",
               "drawn_by", "date", "note", "views")


def view_from_dict(d):
    if not isinstance(d, dict):
        return None
    n = _num(d.get("scale"))
    scale = _DEFAULT_SCALE if n is None else nearest_scale(n)
    return ViewSpec(
        kind=_str(d.get("kind"), ""),
        scale=scale,
        title=_str(d.get("title"), ""),
        items=_items(d.get("items")),
        options=_dict(d.get("options")),
        x=_num(d.get("x")),
        y=_num(d.get("y")),
        extra={k: copy.deepcopy(v) for k, v in d.items() if k not in _VIEW_KEYS},
    )


def view_to_dict(v: ViewSpec) -> dict:
    out = copy.deepcopy(v.extra)
    out.update({
        "kind": v.kind,
        "scale": int(v.scale),
        "title": v.title,
        "items": copy.deepcopy(v.items),
        "options": copy.deepcopy(v.options),
        "x": v.x,
        "y": v.y,
    })
    return out


def sheet_from_dict(d) -> Sheet:
    if not isinstance(d, dict):
        d = {}
    paper = d.get("paper")
    land = d.get("landscape")
    views = []
    raw = d.get("views")
    for item in raw if isinstance(raw, list) else []:
        v = view_from_dict(item)
        if v is not None:
            views.append(v)
    return Sheet(
        name=_str(d.get("name"), "Sheet 1"),
        paper=paper if isinstance(paper, str) and paper in PAPERS else _DEFAULT_PAPER,
        landscape=land if isinstance(land, bool) else True,
        title=_str(d.get("title"), ""),
        number=_str(d.get("number"), "1"),
        revision=_str(d.get("revision"), "A"),
        drawn_by=_str(d.get("drawn_by"), ""),
        date=_str(d.get("date"), ""),
        note=_str(d.get("note"), ""),
        views=views,
        extra={k: copy.deepcopy(v) for k, v in d.items() if k not in _SHEET_KEYS},
    )


def sheet_to_dict(s: Sheet) -> dict:
    out = copy.deepcopy(s.extra)
    out.update({
        "name": s.name,
        "paper": s.paper,
        "landscape": bool(s.landscape),
        "title": s.title,
        "number": s.number,
        "revision": s.revision,
        "drawn_by": s.drawn_by,
        "date": s.date,
        "note": s.note,
        "views": [view_to_dict(v) for v in s.views],
    })
    return out
