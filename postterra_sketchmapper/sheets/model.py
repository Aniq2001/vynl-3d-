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
ALL_SCALES = (1, 2, 5, 10, 20, 25, 50, 75, 100, 125, 200, 250, 500, 750, 1000, 1250, 2000, 2500, 5000)  # to pick from
MAX_SCALE = 1_000_000
CUSTOM = "Custom"  # the paper of a sheet with a size of its own (Sheet.extra["paper_mm"]: width, height)
MIN_PAPER = (200.0, 150.0)  # room for the title block and a drawing above it
MAX_PAPER = 5000.0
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


def custom_size(v):
    """(width, height) in mm as typed, when it is a size a sheet can have, else None."""
    try:
        a, b = (float(x) for x in v)
    except (TypeError, ValueError):
        return None
    ok = max(a, b) <= MAX_PAPER and min(a, b) >= min(MIN_PAPER) and max(a, b) >= max(MIN_PAPER)
    return (a, b) if ok else None


def sheet_size(sheet: Sheet) -> tuple[float, float]:
    """(width, height) of the sheet's paper in mm: its own size, else its standard paper's."""
    own = custom_size(sheet.extra.get("paper_mm"))
    if own is None:
        return paper_size(sheet.paper, sheet.landscape)
    short, long = min(own), max(own)
    if sheet.landscape:
        return long, short
    return (short, long) if short >= MIN_PAPER[0] else (long, short)  # too narrow upright for the title block


def set_custom_size(sheet: Sheet, w: float, h: float) -> bool:
    if custom_size((w, h)) is None:
        return False
    sheet.extra["paper_mm"] = [float(w), float(h)]
    sheet.landscape = w >= h
    return True


def paper_label(sheet: Sheet) -> str:
    own = custom_size(sheet.extra.get("paper_mm"))
    return sheet.paper if own is None else f"{own[0]:g} x {own[1]:g} mm paper"


def whole_scale(v):
    """The n of a scale 1:n typed as "75", "1:75" or 1 / 75, else None."""
    if isinstance(v, str):
        text = v.strip().lower().replace(" ", "").replace(",", "").removeprefix("scale")
        head, colon, tail = text.partition(":")
        if colon and head != "1":
            return None
        v = tail if colon else head
        try:
            v = float(v)
        except ValueError:
            return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        return None
    n = round(v)
    return n if abs(v - n) < 1e-9 and 1 <= n <= MAX_SCALE else None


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


def suggest_any_scale(width_m: float, height_m: float, area_w_mm: float, area_h_mm: float,
                      margin_mm: float = 30.0) -> int:
    """suggest_scale, going on to the smaller scales for a big site and to the larger ones for a small thing."""
    def fits(s, room=1.0):
        return (width_m * 1000.0 / s + margin_mm <= area_w_mm * room
                and height_m * 1000.0 / s + margin_mm <= area_h_mm * room)

    s = suggest_scale(width_m, height_m, area_w_mm, area_h_mm, margin_mm)
    if s == SCALES[-1] and not fits(s):
        return next((b for b in ALL_SCALES if b > s and fits(b)), s)
    if s == SCALES[0] and max(width_m, height_m) > 0 and max(width_m * 1000.0 / s / area_w_mm,
                                                            height_m * 1000.0 / s / area_h_mm) < 0.25:
        return next((b for b in (1, 2, 5, 10) if fits(b)), s)
    return s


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


_TRUE_SCALE = "true_scale"  # the scale of a view when it is none of SCALES: older copies read "scale" instead
_VIEW_KEYS = ("kind", "scale", "title", "items", "options", "x", "y")
_SHEET_KEYS = ("name", "paper", "landscape", "title", "number", "revision",
               "drawn_by", "date", "note", "views")


def view_from_dict(d):
    if not isinstance(d, dict):
        return None
    n = _num(d.get("scale"))
    scale = _DEFAULT_SCALE if n is None else nearest_scale(n)
    true = whole_scale(d.get(_TRUE_SCALE))
    if true is not None and nearest_scale(true) == scale:  # else an older copy changed the scale since
        scale = true
    return ViewSpec(
        kind=_str(d.get("kind"), ""),
        scale=scale,
        title=_str(d.get("title"), ""),
        items=_items(d.get("items")),
        options=_dict(d.get("options")),
        x=_num(d.get("x")),
        y=_num(d.get("y")),
        extra={k: copy.deepcopy(v) for k, v in d.items() if k not in (*_VIEW_KEYS, _TRUE_SCALE)},
    )


def view_to_dict(v: ViewSpec) -> dict:
    out = copy.deepcopy(v.extra)
    scale = int(v.scale)
    if scale not in SCALES:
        out[_TRUE_SCALE] = scale
    out.update({
        "kind": v.kind,
        "scale": nearest_scale(scale),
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
