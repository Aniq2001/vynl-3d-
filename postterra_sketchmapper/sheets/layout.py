"""Lays a whole drawing sheet out in paper millimetres (no Qt).

compose() builds every view of a Sheet with kinds.build_view, places them on the paper with their titles under
them, and adds the frame, the PostTerra title block, the scale bar (captioned with its scale), the north arrow and
the notes. The result is a SheetDrawing: width and height (paper mm, y up, (0, 0) the bottom-left corner), the
Drawing and any warnings. Sections without a title of their own are lettered A-A, B-B, ... in sheet order
(first_section: how many section views the sheets before this one have); compose_all composes a set of sheets
so, and collects their warnings, each starting with its sheet's name.
"""
from __future__ import annotations

import datetime
from dataclasses import dataclass, field

from .. import geo, plan
from . import scene as _scene
from .drawing import CHAR_W, Drawing, Logo, Text
from .kinds import ViewResult, build_view
from .model import PAPERS, SCALES, Sheet, ViewSpec, paper_size

MARGIN = 10.0
BAND_H = 42.0
TITLE_W = 180.0
VIEW_TITLE_BAND = 14.0
GAP = 12.0
SCALE_BAR_MAX = 60.0

ARROW_ZONE = 26.0  # the north arrow's square at the top right of the view area
NOTE_FAILED = "This view could not be drawn."
LOGO_CELL_W = 40.0
NOTE_H = 2.5
NOTE_PITCH = 3.8
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_NORTH_KINDS = ("plan", "site")
_WIDE_ZONE_MIN = 70.0  # the notes and scale bar sit left of the title block when at least this wide, else above it


@dataclass
class SheetDrawing:
    width: float
    height: float
    drawing: Drawing  # paper mm
    warnings: list = field(default_factory=list)
    boxes: list = field(default_factory=list)  # (x0, y0, x1, y1) of every view with its title band, in view order


def _zone(sheet: Sheet) -> tuple[tuple, bool]:
    """((x0, y0, x1, y1), wide): where the notes and the scale bar go."""
    w, _h = paper_size(sheet.paper, sheet.landscape)
    right = w - MARGIN - TITLE_W - GAP
    if right - MARGIN >= _WIDE_ZONE_MIN:
        return (MARGIN, MARGIN, right, MARGIN + BAND_H), True
    return (MARGIN, MARGIN + BAND_H, w - MARGIN, MARGIN + 2 * BAND_H), False


def view_area(sheet: Sheet) -> tuple:
    """(x0, y0, x1, y1) inside the frame, above the bottom band."""
    w, h = paper_size(sheet.paper, sheet.landscape)
    (_zx0, _zy0, _zx1, zy1), wide = _zone(sheet)
    return (MARGIN, MARGIN + BAND_H if wide else zy1, w - MARGIN, h - MARGIN)


def _fit(text: str, height: float, width: float) -> str:
    """text shortened with "..." so its estimated width is at most width."""
    text = " ".join(str(text).split("\n"))
    n = max(1, int(width / (CHAR_W * height)))
    if len(text) <= n:
        return text
    return text[:max(0, n - 3)] + "..." if n > 3 else text[:n]


def _date_text(d: datetime.date) -> str:
    return f"{d.day} {_MONTHS[d.month - 1]} {d.year}"


def _rect(x0, y0, x1, y1):
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def _bigger(scale: int) -> int:
    for s in SCALES:
        if s > scale:
            return s
    return None


# ---- views --------------------------------------------------------------------------------------------------------

def _build(prj, spec: ViewSpec, warnings: list) -> ViewResult:
    try:
        res = build_view(prj, spec)
    except Exception as e:  # a bad view must never stop a sheet from exporting
        name = spec.title or spec.kind
        warnings.append(f"{name} could not be drawn: {e}")
        res = ViewResult(Drawing(), spec.title or spec.kind.upper(), spec.kind, spec.scale, NOTE_FAILED)
    if res.note and not res.drawing.prims:  # the note goes in place of the drawing
        d = Drawing()
        d.text("text", (0.0, 0.0), res.note, 3.5)
        res = ViewResult(d, res.title, res.label, res.scale, res.note)
    return res


def _view_title(drawing: Drawing, cx: float, y_top: float, title: str, scale: int, width: float):
    title = _fit(title, 5.0, width)
    tw = len(title) * CHAR_W * 5.0
    drawing.text("text", (cx, y_top - 2.0), title, 5.0, align="center", valign="top", bold=True)
    drawing.line("detail", [(cx - tw / 2, y_top - 8.5), (cx + tw / 2, y_top - 8.5)])
    drawing.text("text", (cx, y_top - 10.0), f"Scale 1:{scale}", 3.0, align="center", valign="top")


def _place(drawing: Drawing, sheet: Sheet, specs, results, warnings) -> list:
    """Place every view (and its title) in drawing; returns the box of each, in view order."""
    vx0, vy0, vx1, vy1 = view_area(sheet)
    ax0, ay0, ax1, ay1 = vx0 + 3, vy0 + 3, vx1 - 3, vy1 - 3
    aw, ah = ax1 - ax0, ay1 - ay0
    arrow = any(s.kind in _NORTH_KINDS for s in specs)
    abot = vy1 - ARROW_ZONE  # views starting above this keep clear of the north arrow
    def limit(top):
        return min(ax1, vx1 - ARROW_ZONE) if arrow and top > abot else ax1
    info = []
    for spec, res in zip(specs, results):
        bb = res.drawing.bbox() or (0.0, 0.0, 0.0, 0.0)
        title = _fit(res.title, 5.0, aw)
        sc = f"Scale 1:{res.scale}"
        w = max(bb[2] - bb[0], len(title) * CHAR_W * 5.0, len(sc) * CHAR_W * 3.0)
        h = (bb[3] - bb[1]) + VIEW_TITLE_BAND
        info.append((bb, w, h))
    boxes = [None] * len(specs)
    auto = []
    for i, spec in enumerate(specs):
        if spec.x is not None and spec.y is not None:
            bb, w, h = info[i]
            dx, dy = float(spec.x), float(spec.y)
            cx = (bb[0] + bb[2]) / 2 + dx
            by0, by1 = bb[1] + dy, bb[3] + dy
            drawing.extend(results[i].drawing.moved(dx, dy))
            _view_title(drawing, cx, by0, results[i].title, results[i].scale, aw)
            boxes[i] = (cx - w / 2, by0 - VIEW_TITLE_BAND, cx + w / 2, by1)
            if w > vx1 - vx0 or h > vy1 - vy0:
                _warn_fit(warnings, results[i], sheet)
        else:
            auto.append(i)
    auto.sort(key=lambda i: -(info[i][1] * info[i][2]))  # largest first (stable)
    x, ytop, row_h = ax0, ay1, 0.0
    for i in auto:
        bb, w, h = info[i]
        if x > ax0 and x + w > limit(ytop):
            x, ytop, row_h = ax0, ytop - row_h - GAP, 0.0
        if x == ax0 and x + w > limit(ytop):
            ytop = min(ytop, abot)  # too wide to sit beside the north arrow: start below it
        dx = x + w / 2 - (bb[0] + bb[2]) / 2
        dy = ytop - bb[3]
        drawing.extend(results[i].drawing.moved(dx, dy))
        cx = x + w / 2
        _view_title(drawing, cx, ytop - (bb[3] - bb[1]), results[i].title, results[i].scale, aw)
        boxes[i] = (x, ytop - h, x + w, ytop)
        b = boxes[i]
        if b[2] - b[0] > vx1 - vx0 or b[3] - b[1] > vy1 - vy0 or b[1] < vy0 - 1e-6 or b[2] > vx1 + 1e-6:
            _warn_fit(warnings, results[i], sheet)
        x += w + GAP
        row_h = max(row_h, h)
    return boxes


def _warn_fit(warnings: list, res: ViewResult, sheet: Sheet):
    bigger = _bigger(res.scale)
    tip = f"try 1:{bigger} or a bigger paper." if bigger else "try a bigger paper."
    warnings.append(f"{res.title} does not fit on {sheet.paper} at 1:{res.scale}: {tip}")


# ---- furniture ----------------------------------------------------------------------------------------------------

def _frame(drawing: Drawing, w: float, h: float):
    drawing.line("sheet", _rect(MARGIN, MARGIN, w - MARGIN, h - MARGIN), closed=True)


def _cell(drawing: Drawing, x0, y0, x1, y1, label, value):
    drawing.line("sheet", _rect(x0, y0, x1, y1), closed=True)
    drawing.text("text", (x0 + 1.5, y1 - 1.2), label, 2.0, align="left", valign="top")
    value = _fit(value, 3.5, x1 - x0 - 3.0)
    if value:
        drawing.text("text", (x0 + 1.5, y0 + 2.0), value, 3.5, align="left", valign="bottom")


def _title_block(drawing: Drawing, w: float, prj, sheet: Sheet, results, project_name, today):
    tx, ty = w - MARGIN - TITLE_W, MARGIN
    drawing.line("sheet", _rect(tx, ty, tx + TITLE_W, ty + BAND_H), closed=True)
    drawing.line("sheet", _rect(tx, ty, tx + LOGO_CELL_W, ty + BAND_H), closed=True)
    drawing.add(Logo((tx + 12, ty + 17, tx + 28, ty + 33)))
    drawing.text("text", (tx + LOGO_CELL_W / 2, ty + 8), "PostTerra", 4.0, bold=True)
    rx = tx + LOGO_CELL_W
    rw = TITLE_W - LOGO_CELL_W
    project = project_name or (getattr(prj, "title", "") or "").strip() or "Untitled design"
    name = sheet.title or (results[0].title if results else "")
    scales = {r.scale for r in results}
    scale = "" if not scales else (f"1:{next(iter(scales))}" if len(scales) == 1 else "As shown")
    date = sheet.date or _date_text(today or datetime.date.today())
    row = BAND_H / 3
    _cell(drawing, rx, ty + 2 * row, rx + rw, ty + BAND_H, "Project", project)
    _cell(drawing, rx, ty + row, rx + rw, ty + 2 * row, "Drawing", name)
    widths = (26.0, 36.0, 38.0, 20.0, 20.0)
    labels = ("Scale", "Date", "Drawn by", "Sheet", "Revision")
    values = (scale, date, sheet.drawn_by, sheet.number, sheet.revision)
    x = rx
    for wd, lb, val in zip(widths, labels, values):
        _cell(drawing, x, ty, x + wd, ty + row, lb, val)
        x += wd


def section_letter(i: int) -> str:
    """A, B, ... Z, AA, AB, ... for the i-th section (from 0)."""
    i, out = max(0, int(i)) + 1, ""
    while i > 0:
        i, r = divmod(i - 1, 26)
        out = chr(65 + r) + out
    return out


def sections_before(sheets, index: int) -> int:
    """How many section views the sheets before sheets[index] have (where that sheet's lettering starts)."""
    return sum(1 for s in list(sheets)[:max(0, index)] for v in s.views if v.kind == "section")


def _letter_sections(specs, results, first: int) -> None:
    n = first
    for spec, res in zip(specs, results):
        if spec.kind != "section":
            continue
        if not spec.title:
            letter = section_letter(n)
            res.title = f"SECTION {letter}-{letter}"
        n += 1


def _scale_bar(drawing: Drawing, zone, scale: int):
    zx0, zy0, zx1, _zy1 = zone
    cap = min(SCALE_BAR_MAX, zx1 - zx0 - 15.0)
    length = None
    for s in plan.SCALE_STEPS:
        if s * 1000.0 / scale <= cap + 1e-9:
            length = s
    if length is None:
        length = plan.SCALE_STEPS[0]
    mm = length * 1000.0 / scale
    x0, y0, y1 = zx0 + 6.0, zy0 + 4.0, zy0 + 6.0
    for a, b, filled in plan.scale_bar_blocks(mm, 4):
        ring = _rect(x0 + a, y0, x0 + b, y1)
        if filled:
            drawing.fill("sheet", [ring])
        drawing.line("sheet", ring, closed=True)
    for at, text in ((0.0, "0"), (mm / 2, f"{length / 2:g} m"), (mm, f"{length:g} m")):
        drawing.text("text", (x0 + at, y1 + 1.0), text, NOTE_H, align="center", valign="bottom")
    # its scale beside it: on a sheet of mixed scales the bar is true to one of them only
    drawing.text("text", (x0 + mm + 3.0, (y0 + y1) / 2), f"1:{scale}", NOTE_H, align="left", valign="middle")


def _north_arrow(drawing: Drawing, area, north: float):
    size = 16.0
    cx, cy = area[2] - 14.0, area[3] - 14.0
    filled, outline = plan.north_arrow(0.0, 0.0, size)

    def turn(p):
        return [(cx + a, cy + b) for a, b in (geo.unturn_xy(x, y, north) for x, y in p)]

    drawing.fill("sheet", [turn(filled)])
    drawing.line("sheet", turn(filled), closed=True)
    drawing.line("sheet", turn(outline), closed=True)
    ex, ey = geo.unturn_xy(0.0, size / 2 + 3.0, north)
    drawing.text("text", (cx + ex, cy + ey), "N", 3.5, bold=True)


def _note_lines(prj, specs, sheet: Sheet) -> tuple:
    lines = ["Dimensions in metres."]
    names = []
    try:
        if any(s.items is None for s in specs) or not specs:
            sc = _scene.gather(prj, None)
        else:  # every key: "rooms" (and any other) are for geometry sources, and their floors count
            union = {"buildings": [], "models": []}
            for s in specs:
                for k, ids in s.items.items():
                    if isinstance(ids, list):
                        got = union.setdefault(k, [])
                        got += [i for i in ids if i not in got]
            sc = _scene.gather(prj, union)
        base = sc.lowest_base if abs(sc.lowest_base) >= 0.005 else 0.0  # never "-0.00" (a base of -3e-15 m)
        lines.append(f"Ground floor level ±0.00 = {base:+.2f} m.")
        by_id = {b.id: b for b in getattr(prj, "buildings", [])}
        for it in sc.items:
            b = by_id.get(it.key[1]) if it.key[0] == "b" else None
            if b is not None:
                names.append(f"{it.name}: {b.height:.2f} m to the eaves")
    except Exception:
        pass
    return lines, names[:4], [ln for ln in sheet.note.splitlines() if ln.strip()]


def _notes(drawing: Drawing, zone, parts: tuple):
    zx0, zy0, zx1, zy1 = zone
    base = zy0 + 12.0
    room = int((zy1 - 1.0 - base - NOTE_H) / NOTE_PITCH) + 1
    fixed, buildings, owner = (list(p) for p in parts)
    while len(fixed) + len(buildings) + len(owner) > room and buildings:
        buildings.pop()  # the building lines go first, the owner's own note last
    lines = (fixed + buildings + owner)[:room]
    width = zx1 - zx0 - 4.0
    for i, text in enumerate(lines):
        y = base + (len(lines) - 1 - i) * NOTE_PITCH
        drawing.text("text", (zx0 + 2.0, y), _fit(text, NOTE_H, width), NOTE_H, align="left", valign="bottom")


# ---- the sheet ----------------------------------------------------------------------------------------------------

def compose(prj, sheet: Sheet, project_name: str = "", today: datetime.date | None = None,
            first_section: int = 0) -> SheetDrawing:
    w, h = paper_size(sheet.paper if sheet.paper in PAPERS else "A3", sheet.landscape)
    warnings: list = []
    specs = list(sheet.views)
    results = [_build(prj, s, warnings) for s in specs]
    _letter_sections(specs, results, first_section)
    d = Drawing()
    boxes = _place(d, sheet, specs, results, warnings)
    _frame(d, w, h)
    _title_block(d, w, prj, sheet, results, project_name, today)
    zone, _wide = _zone(sheet)
    _scale_bar(d, zone, results[0].scale if results else 100)
    _notes(d, zone, _note_lines(prj, specs, sheet))
    if any(s.kind in _NORTH_KINDS for s in specs):
        north = float(getattr(getattr(prj, "location", None), "north", 0.0) or 0.0)
        _north_arrow(d, view_area(sheet), north)
    return SheetDrawing(w, h, d, warnings, boxes)


def compose_all(prj, sheets, project_name: str = "", warnings: list | None = None,
                today: datetime.date | None = None) -> list:
    """Every sheet composed, its sections lettered on from the sheets before it; each sheet's warnings are added to
    *warnings* (when given) as "<sheet name>: <warning>"."""
    out, n = [], 0
    for sheet in list(sheets):
        sd = compose(prj, sheet, project_name, today, first_section=n)
        n += sum(1 for v in sheet.views if v.kind == "section")
        if warnings is not None:
            warnings.extend(f"{sheet.name}: {w}" for w in sd.warnings)
        out.append(sd)
    return out
