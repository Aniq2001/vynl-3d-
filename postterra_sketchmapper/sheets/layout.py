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
from ..units import FOOT_M
from . import block as _block
from . import details, handdims, hatchrules, marks
from . import scene as _scene
from . import settings, shapes
from .drawing import CHAR_W, Drawing, Text, turn_matrix
from .kinds import ViewResult, build_view
from .model import SCALES, Sheet, ViewSpec, paper_label, sheet_size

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
    dims: settings.DimStyle | None = None  # how its sizes are written
    places: list = field(default_factory=list)  # (dx, dy) of every view: its view mm + (dx, dy) is paper mm
    results: list = field(default_factory=list)  # the ViewResult of every view, without marks and drawn dimensions
    drawn: list = field(default_factory=list)  # (what, Drawing in paper mm) of everything drawn by hand: what is
    # ("dim", view, number, number of the size) or ("shape", number)
    built: list = field(default_factory=list)  # the warnings of drawing the views themselves (they are in warnings too)


def _zone(sheet: Sheet) -> tuple[tuple, bool]:
    """((x0, y0, x1, y1), wide): where the notes and the scale bar go."""
    w, _h = sheet_size(sheet)
    right = w - MARGIN - TITLE_W - GAP
    if right - MARGIN >= _WIDE_ZONE_MIN:
        return (MARGIN, MARGIN, right, MARGIN + BAND_H), True
    return (MARGIN, MARGIN + BAND_H, w - MARGIN, MARGIN + 2 * BAND_H), False


def view_area(sheet: Sheet) -> tuple:
    """(x0, y0, x1, y1) inside the frame, above the bottom band."""
    w, h = sheet_size(sheet)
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


def _scale_text(res: ViewResult) -> str:
    return f"Scale 1:{res.scale}" if res.scale_text is None else res.scale_text


def _band(res: ViewResult) -> float:
    """The height of the title under a view (0 for a picture, a table or a note)."""
    return 0.0 if res.bare else VIEW_TITLE_BAND


def _view_title(drawing: Drawing, cx: float, y_top: float, res: ViewResult, width: float):
    if res.bare:
        return
    title, scale = res.title, _scale_text(res)
    title = _fit(title, 5.0, width)
    tw = len(title) * CHAR_W * 5.0
    drawing.text("text", (cx, y_top - 2.0), title, 5.0, align="center", valign="top", bold=True)
    drawing.line("detail", [(cx - tw / 2, y_top - 8.5), (cx + tw / 2, y_top - 8.5)])
    if scale:
        drawing.text("text", (cx, y_top - 10.0), scale, 3.0, align="center", valign="top")


def _below(res: ViewResult, hand) -> float:
    """How far dimensions drawn by hand reach below a view: its title goes under them."""
    bb = res.drawing.bbox()
    got = [b for b in (d.bbox() for _ref, d in hand) if b is not None]
    return min(max(0.0, bb[1] - min(b[1] for b in got)), 100.0) if bb and got and not res.bare else 0.0


def _place(drawing: Drawing, sheet: Sheet, specs, results, warnings, hand=None, places=None) -> list:
    """Place every view (and its title) in drawing; returns the box of each, in view order. *hand*: the dimensions
    drawn on each view (handdims.drawings); *places*: a list that gets how far each view was moved."""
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
        title = "" if res.bare else _fit(res.title, 5.0, aw)
        sc = "" if res.bare else _scale_text(res)
        w = max(bb[2] - bb[0], len(title) * CHAR_W * 5.0, len(sc) * CHAR_W * 3.0)
        low = _below(res, hand[len(info)]) if hand else 0.0
        h = (bb[3] - bb[1]) + low + _band(res)
        info.append((bb, w, h, low))
    boxes = [None] * len(specs)
    moves = [(0.0, 0.0)] * len(specs)
    auto = []
    for i, spec in enumerate(specs):
        if spec.x is not None and spec.y is not None:
            bb, w, h, low = info[i]
            dx, dy = moves[i] = float(spec.x), float(spec.y)
            cx = (bb[0] + bb[2]) / 2 + dx
            by0, by1 = bb[1] + dy, bb[3] + dy
            drawing.extend(results[i].drawing.moved(dx, dy))
            _view_title(drawing, cx, by0 - low, results[i], aw)
            boxes[i] = (cx - w / 2, by0 - low - _band(results[i]), cx + w / 2, by1)
            if w > vx1 - vx0 or h > vy1 - vy0:
                _warn_fit(warnings, results[i], sheet)
        else:
            auto.append(i)
    auto.sort(key=lambda i: -(info[i][1] * info[i][2]))  # largest first (stable)
    x, ytop, row_h = ax0, ay1, 0.0
    put = {}  # view -> its box
    for i in auto:
        bb, w, h, _low = info[i]
        if x > ax0 and x + w > limit(ytop):
            x, ytop, row_h = ax0, ytop - row_h - GAP, 0.0
        if x == ax0 and x + w > limit(ytop):
            ytop = min(ytop, abot)  # too wide to sit beside the north arrow: start below it
        put[i] = (x, ytop - h, x + w, ytop)
        x += w + GAP
        row_h = max(row_h, h)
    ox, oy = _middle(list(put.values()), (ax0, ay0, ax1, ay1), vx1 - ARROW_ZONE if arrow else None, abot) \
        if sheet.extra.get("centre") else (0.0, 0.0)
    for i, (x0, y0, x1, y1) in put.items():
        bb, low = info[i][0], info[i][3]
        b = boxes[i] = (x0 + ox, y0 + oy, x1 + ox, y1 + oy)
        cx = (b[0] + b[2]) / 2
        moves[i] = (cx - (bb[0] + bb[2]) / 2, b[3] - bb[3])
        drawing.extend(results[i].drawing.moved(*moves[i]))
        _view_title(drawing, cx, b[3] - (bb[3] - bb[1]) - low, results[i], aw)
        if b[2] - b[0] > vx1 - vx0 or b[3] - b[1] > vy1 - vy0 or b[1] < vy0 - 1e-6 or b[2] > vx1 + 1e-6:
            _warn_fit(warnings, results[i], sheet)
    if places is not None:
        places.extend(moves)
    return boxes


def _middle(boxes, area, arrow_x, arrow_y) -> tuple:
    """How far the views placed from the top left move to stand in the middle of the sheet, clear of the north arrow
    (right of arrow_x and above arrow_y); no move when they do not fit."""
    if not boxes:
        return 0.0, 0.0
    x0, y0, x1, y1 = (f(b[k] for b in boxes) for k, f in enumerate((min, min, max, max)))
    if x1 > area[2] or y0 < area[1]:
        return 0.0, 0.0
    ox, oy = (area[2] - x1) / 2, (area[1] - y0) / 2
    if arrow_x is not None and y1 + oy > arrow_y:
        ox = max(0.0, min(ox, arrow_x - x1))
    return ox, oy


def _warn_fit(warnings: list, res: ViewResult, sheet: Sheet):
    if res.scale_text is not None:  # it has no scale to change
        warnings.append(f"{res.title or res.label} does not fit on {paper_label(sheet)}: make it smaller or use a bigger "
                        "paper.")
        return
    bigger = _bigger(res.scale)
    tip = f"try 1:{bigger} or a bigger paper." if bigger else "try a bigger paper."
    warnings.append(f"{res.title} does not fit on {paper_label(sheet)} at 1:{res.scale}: {tip}")


# ---- furniture ----------------------------------------------------------------------------------------------------

def _frame(drawing: Drawing, w: float, h: float):
    drawing.line("sheet", _rect(MARGIN, MARGIN, w - MARGIN, h - MARGIN), closed=True)


def _cell(drawing: Drawing, x0, y0, x1, y1, label, value, sizes=(3.5,)):
    """One field: its label and its value, in the first of *sizes* it fits in (the last one, shortened, if none)."""
    drawing.line("sheet", _rect(x0, y0, x1, y1), closed=True)
    drawing.text("text", (x0 + 1.5, y1 - 1.2), label, 2.0, align="left", valign="top")
    size = next((s for s in sizes if _fit(value, s, x1 - x0 - 3.0) == value), sizes[-1])
    value = _fit(value, size, x1 - x0 - 3.0)
    if value:
        drawing.text("text", (x0 + 1.5, y0 + 2.0), value, size, align="left", valign="bottom")


def _title_block(drawing: Drawing, w: float, prj, sheet: Sheet, results, project_name, today):
    tx, ty = w - MARGIN - TITLE_W, MARGIN
    drawing.line("sheet", _rect(tx, ty, tx + TITLE_W, ty + BAND_H), closed=True)
    drawing.line("sheet", _rect(tx, ty, tx + LOGO_CELL_W, ty + BAND_H), closed=True)
    block = _block.of(sheet)
    if block:
        _block.draw_company(drawing, (tx, ty, tx + LOGO_CELL_W, ty + BAND_H), block)
    else:
        _block.draw_product(drawing, tx, ty, LOGO_CELL_W)
    rx = tx + LOGO_CELL_W
    rw = TITLE_W - LOGO_CELL_W
    project = project_name or (getattr(prj, "title", "") or "").strip() or "Untitled design"
    named = next((r.title for r in (*(r for r in results if not r.bare), *results) if r.title), "")
    name = sheet.title or named
    scales = {r.scale for r in results if r.scale_text is None}
    texts = {"NTS" if r.scale_text == "Not to scale" else r.scale_text for r in results if r.scale_text}
    scale = next(iter(texts), "") if not scales else \
        (f"1:{next(iter(scales))}" if len(scales) == 1 and not texts else "As shown")
    date = sheet.date or _date_text(today or datetime.date.today())
    people = [(lb, block[k]) for lb, k in (("Client", "client"), ("Checked by", "checked_by")) if block.get(k)]
    row = BAND_H / (4 if people else 3)
    _cell(drawing, rx, ty + BAND_H - row, rx + rw, ty + BAND_H, "Project", project)
    _cell(drawing, rx, ty + BAND_H - 2 * row, rx + rw, ty + BAND_H - row, "Drawing", name)
    for i, (lb, val) in enumerate(people):
        half = rw / len(people)
        _cell(drawing, rx + i * half, ty + row, rx + (i + 1) * half, ty + 2 * row, lb, val, (3.5, 2.8, 2.3))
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


def _number_details(specs, results, sheets) -> None:
    for spec, res in zip(specs, results):
        if spec.kind == "detail" and not spec.title:
            res.title = marks.detail_title(spec, sheets)


def _letter_sections(specs, results, first: int) -> None:
    n = first
    for spec, res in zip(specs, results):
        if spec.kind != "section":
            continue
        if not spec.title:
            letter = section_letter(n)
            res.title = f"SECTION {letter}-{letter}"
        n += 1


_SMALL_STEPS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.2)  # m, for details at 1:1 to 1:10
_BIG_STEPS = (2000, 5000, 10000, 20000, 50000)


def _bar_text(m: float, length: float) -> str:
    if settings.dims().unit in ("ft", "ft_in"):
        ft = m / FOOT_M
        return f"{ft:.3g} ft" if ft < 100 else f"{ft:.0f} ft"
    if length < 0.5:
        return f"{m * 1000:g} mm"
    return f"{m / 1000:g} km" if length >= 2000 else f"{m:g} m"


def _scale_bar(drawing: Drawing, zone, scale: int):
    zx0, zy0, zx1, _zy1 = zone
    cap = min(SCALE_BAR_MAX, zx1 - zx0 - 15.0)
    length = None
    for s in (*_SMALL_STEPS, *plan.SCALE_STEPS, *_BIG_STEPS):
        if s * 1000.0 / scale <= cap + 1e-9:
            length = s
    if length is None:
        length = _SMALL_STEPS[0]
    mm = length * 1000.0 / scale
    x0, y0, y1 = zx0 + 6.0, zy0 + 4.0, zy0 + 6.0
    for a, b, filled in plan.scale_bar_blocks(mm, 4):
        ring = _rect(x0 + a, y0, x0 + b, y1)
        if filled:
            drawing.fill("sheet", [ring])
        drawing.line("sheet", ring, closed=True)
    for at, text in ((0.0, "0"), (mm / 2, _bar_text(length / 2, length)), (mm, _bar_text(length, length))):
        drawing.text("text", (x0 + at, y1 + 1.0), text, NOTE_H, align="center", valign="bottom")
    # its scale beside it: on a sheet of mixed scales the bar is true to one of them only
    drawing.text("text", (x0 + mm + 3.0, (y0 + y1) / 2), f"1:{scale}", NOTE_H, align="left", valign="middle")


def _north_arrow(drawing: Drawing, area, north: float, turn: float = 0.0):
    size = 16.0
    cx, cy = area[2] - 14.0, area[3] - 14.0
    filled, outline = plan.north_arrow(0.0, 0.0, size)

    R = turn_matrix(turn)

    def turned(p):
        return [(cx + a, cy + b) for a, b in (R @ geo.unturn_xy(x, y, north) for x, y in p)]

    drawing.fill("sheet", [turned(filled)])
    drawing.line("sheet", turned(filled), closed=True)
    drawing.line("sheet", turned(outline), closed=True)
    drawing.text("text", turned([(0.0, size / 2 + 3.0)])[0], "N", 3.5, bold=True)


def _note_lines(prj, specs, sheet: Sheet) -> tuple:
    style = settings.dims()
    lines = [style.note]

    def metres(v, sign=False):
        return f"{style.text(v, sign)}{' m' if style.unit == 'm' and not style.suffix else ''}"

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
        base = sc.lowest_base if abs(sc.lowest_base) * style.per_m >= 0.5 else 0.0  # never "-0.00" (a base of -3e-15 m)
        lines.append(f"Ground floor level ±{style.text(0.0)} = {metres(base, True)}.")
        by_id = {b.id: b for b in getattr(prj, "buildings", [])}
        for it in sc.items:
            b = by_id.get(it.key[1]) if it.key[0] == "b" else None
            if b is not None:
                names.append(f"{it.name}: {metres(b.height)} to the eaves")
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
            first_section: int = 0, sheets=None, reuse=None) -> SheetDrawing:
    """*sheets*: all the sheets, for section marks and details (None: the project's own). *reuse*: the "results" of this
    sheet composed before, when only what is drawn on the paper or on its views has changed since."""
    sheets = details.sheets_now(prj) if sheets is None else list(sheets)
    with settings.use(dims=settings.DimStyle.from_dict(sheet.extra.get("dims")), sheets=tuple(sheets),
                      hatches=hatchrules.HatchSet.of(sheet)):
        return _compose(prj, sheet, project_name, today, first_section, sheets, reuse)


def _compose(prj, sheet: Sheet, project_name: str, today, first_section: int, sheets, reuse) -> SheetDrawing:
    w, h = sheet_size(sheet)
    warnings: list = []
    specs = list(sheet.views)
    raw = list(reuse) if reuse is not None and len(reuse) == len(specs) else [_build(prj, s, warnings) for s in specs]
    built = list(warnings)
    _letter_sections(specs, raw, first_section)
    _number_details(specs, raw, sheets)
    hand = [handdims.drawings(prj, s, r.ctx, warnings) for s, r in zip(specs, raw)]
    results = [marks.on_view(prj, s, r, sheets) for s, r in zip(specs, raw)]
    d = Drawing()
    places: list = []
    boxes = _place(d, sheet, specs, results, warnings, hand, places)
    drawn = [(("dim", i, *ref), g.moved(*places[i])) for i, got in enumerate(hand) for ref, g in got]
    drawn += [(("shape", i), g) for i, g in shapes.drawings(sheet)]
    for _what, g in drawn:
        d.extend(g)
    _frame(d, w, h)
    _title_block(d, w, prj, sheet, results, project_name, today)
    zone, _wide = _zone(sheet)
    scaled = [r.scale for r in results if r.scale_text is None]
    if scaled or not results:  # a sheet of tables and pictures only has no scale
        _scale_bar(d, zone, scaled[0] if scaled else 100)
    _notes(d, zone, _note_lines(prj, specs, sheet))
    if any(s.kind in _NORTH_KINDS for s in specs):
        north = float(getattr(getattr(prj, "location", None), "north", 0.0) or 0.0)
        turns = [details.turn(s) for s in specs if s.kind in _NORTH_KINDS]
        _north_arrow(d, view_area(sheet), north, turns[0])
        if any(abs(t - turns[0]) > 1e-6 for t in turns):
            warnings.append("The plans on this sheet are turned differently: the north arrow is for the first one.")
    return SheetDrawing(w, h, d, warnings, boxes, settings.dims(), places, raw, drawn, built)


def compose_all(prj, sheets, project_name: str = "", warnings: list | None = None,
                today: datetime.date | None = None) -> list:
    """Every sheet composed, its sections lettered on from the sheets before it; each sheet's warnings are added to
    *warnings* (when given) as "<sheet name>: <warning>"."""
    out, n, sheets = [], 0, list(sheets)
    for sheet in sheets:
        sd = compose(prj, sheet, project_name, today, first_section=n, sheets=sheets)
        n += sum(1 for v in sheet.views if v.kind == "section")
        if warnings is not None:
            warnings.extend(f"{sheet.name}: {w}" for w in sd.warnings)
        out.append(sd)
    return out
