"""What the views of a set of sheets say about each other (no Qt): section marks, detail marks, coordinate grid.

``on_view(prj, spec, res, sheets)`` gives a view's result with them drawn in. They are worked out from the other views
each time, so a letter, a number or a sheet that changes is right everywhere.

Options of a plan or site plan: "sections" (True: where the sections on the sheets are cut, with their letters and
sheet numbers) and "grid" ({"step": metres or 0 for automatic, "look": "lines" | "crosses"}: a coordinate grid, in
real-world coordinates when the project's place on Earth is set).
"""
from __future__ import annotations

import math
import re
from dataclasses import replace

import numpy as np

from . import annotate, details, kinds, scene, settings, views
from .drawing import Drawing

PLANS = ("plan", "site")
BUBBLE = 4.5  # mm, radius of the circle with the letter and the sheet
MARK_GAP = 4.0  # mm between the drawing and the mark
MARK_DASH = (8.0, 1.5, 1.0, 1.5)
DETAIL_DASH = (3.0, 1.5)
GRID_RGB = (130, 130, 130)
GRID_MIN = 40.0  # mm between two lines, at least (automatic)
GRID_TEXT = 2.0
GRID_PAST = 3.0  # mm a line runs past the drawing
MAX_LINES = 200
_LETTER = re.compile(r"\b([A-Z0-9]{1,3})\s*[-–—]\s*\1\b", re.I)


# ---- who is on which sheet ------------------------------------------------------------------------------------------

def sections(sheets) -> list:
    """[(view, letter, sheet number)] of every section on the sheets, lettered as layout.py does."""
    from .layout import section_letter

    out, n = [], 0
    for s in sheets:
        for v in s.views:
            if v.kind != "section":
                continue
            letter = section_letter(n)
            if v.title:
                got = _LETTER.search(v.title)
                letter = got.group(1).upper() if got else " ".join(v.title.split())[:12]
            out.append((v, letter, str(s.number)))
            n += 1
    return out


def detail_views(sheets) -> list:
    """[(view, number, sheet number)] of every detail on the sheets, in their order."""
    all_ = [(v, s) for s in sheets for v in s.views if v.kind == "detail"]
    return [(v, str(i + 1), str(s.number)) for i, (v, s) in enumerate(all_)]


def detail_title(spec, sheets) -> str:
    vid = details.view_id(spec)
    n = next((n for v, n, _s in detail_views(sheets) if v is spec or v == spec or (vid and details.view_id(v) == vid)), None)
    return f"DETAIL {n}" if n else "DETAIL"


# ---- pieces ---------------------------------------------------------------------------------------------------------

def bubble(d: Drawing, c, top: str, below: str, r: float = BUBBLE) -> None:
    """A circle with the letter over the number of the sheet it is on."""
    t = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    ring = np.asarray(c, float) + r * np.column_stack([np.cos(t), np.sin(t)])
    d.fill("sheet", [ring], rgb=(255, 255, 255))
    d.line("outline", ring, closed=True)
    if below:
        d.line("detail", [(c[0] - r, c[1]), (c[0] + r, c[1])])
    for text, y, size in ((top, 0.65 if below else 0.0, 2.6), (below, -0.9, 2.0)):
        if text:
            size = min(size, 1.6 * r / (annotate.CHAR_W * len(text)))
            d.text("text", (c[0], c[1] + y), text, size, valign="middle" if not below else "bottom" if y > 0 else "top",
                   bold=text is top)


def _span(box, p, u) -> tuple:
    """(t0, t1) of the part of the line p + u t in front of or behind the box: its four corners projected on it."""
    c = np.array([[box[i], box[j]] for i in (0, 2) for j in (1, 3)])
    t = (c - p) @ u
    return float(t.min()), float(t.max())


def section_marks(prj, ctx, box, sheets) -> Drawing:
    d = Drawing()
    for spec, letter, number in sections(sheets):
        try:
            origin, normal = views._section_plane(prj, spec, scene.gather(prj, spec.items))
        except Exception as e:  # noqa: BLE001 - a damaged section must not stop the plan
            scene.note("a section mark left out", e)
            continue
        line = np.array([-normal[1], normal[0], 0.0])
        p, q, s = np.asarray(ctx.to_view(np.array([origin, origin + line, origin + normal])), float)
        u, look = annotate._unit(q - p), annotate._unit(s - p)
        if u is None or look is None:
            continue
        t0, t1 = _span(box, p, u)
        t0, t1 = t0 - MARK_GAP, t1 + MARK_GAP
        d.line("dim", [p + u * t0, p + u * t1], weight=0.13, dash=MARK_DASH)
        for t, way in ((t0, -1.0), (t1, 1.0)):
            a, b = p + u * t, p + u * (t + way * 7.0)
            d.line("cut", [a, b])
            c = b + u * way * BUBBLE
            tip = c + look * (BUBBLE + 3.5)
            d.fill("cut", [[tip, c + look * BUBBLE * 0.55 + u * BUBBLE * 0.83, c + look * BUBBLE * 0.55
                            - u * BUBBLE * 0.83]])
            bubble(d, c, letter, number)
    return d


def detail_marks(prj, spec, ctx, sheets) -> Drawing:
    """The circles and boxes of the details taken from this view."""
    d, vid = Drawing(), details.view_id(spec)
    if not vid:
        return d
    for v, n, number in detail_views(sheets):
        if v.options.get("of") != vid or v.options.get("mark") is False:
            continue
        shape = details.shape_on(prj, v.options, ctx)
        if shape is None:
            continue
        ring = np.asarray(shape.exterior.coords, float)[:-1]
        d.line("outline", ring, closed=True, dash=DETAIL_DASH, weight=0.35)
        x0, y0, x1, y1 = shape.bounds
        mid = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
        far = np.array([x1, y1]) - mid
        a = mid + far * (math.sqrt(0.5) if v.options.get("shape") == "circle" else 1.0)
        b = a + 4.0 * np.array([math.sqrt(0.5), math.sqrt(0.5)])
        d.line("dim", [a, b])
        bubble(d, b + BUBBLE * np.array([math.sqrt(0.5), math.sqrt(0.5)]), n, number)
    return d


# ---- the coordinate grid --------------------------------------------------------------------------------------------

def world_frame(prj) -> tuple:
    """(M (2, 2), t (2,), (name of x, name of y)): real = M @ local xy + t. Real-world metres when the project's place is
    set (or it came with real coordinates), else the design's own x and y."""
    from .. import geo

    off = np.asarray(getattr(prj, "offset", (0.0, 0.0, 0.0)), float).reshape(-1)
    loc = getattr(prj, "location", None)
    if loc is not None and loc.is_set:
        try:
            f = geo.GeoFrame(loc, off)
            p = f.projected([[0.0, 0.0, 0.0], [100.0, 0.0, 0.0], [0.0, 100.0, 0.0]])[:, :2]
            if np.isfinite(p).all():
                return np.column_stack([(p[1] - p[0]) / 100.0, (p[2] - p[0]) / 100.0]), p[0], ("E", "N")
        except Exception as e:  # noqa: BLE001 - an unknown system: the design's own coordinates
            scene.note("real-world coordinates for the grid", e)
    real = np.abs(off[:2]).max() > 0
    return np.eye(2), off[:2].copy(), ("E", "N") if real else ("X", "Y")


def grid_step(k: float) -> float:
    """A round number of metres at least GRID_MIN mm apart on the paper."""
    want = GRID_MIN / k
    p = 10.0 ** math.floor(math.log10(want))
    return next(m * p for m in (1, 2, 5, 10) if m * p >= want * (1 - 1e-9))


def _cross(a, b, box):
    """The part of the endless line a + t b inside a box (the two ends), None for none."""
    lo, hi = -math.inf, math.inf
    for i in (0, 1):
        if abs(b[i]) < 1e-12:
            if not box[i] <= a[i] <= box[i + 2]:
                return None
            continue
        s, e = sorted(((box[i] - a[i]) / b[i], (box[i + 2] - a[i]) / b[i]))
        lo, hi = max(lo, s), min(hi, e)
    return (a + b * lo, a + b * hi) if hi - lo > 1e-6 else None


def grid(prj, ctx, box, options: dict) -> Drawing:
    d, k = Drawing(), float(ctx.proj.k)
    step = options.get("step")
    step = float(step) if settings.finite(step) and step > 0 else grid_step(k)
    M, t, names = world_frame(prj)
    back = np.linalg.inv(M)
    z = float(ctx.proj.anchor[2])
    frame = (box[0] - GRID_PAST, box[1] - GRID_PAST, box[2] + GRID_PAST, box[3] + GRID_PAST)

    def paper(real):
        xy = (np.asarray(real, float) - t) @ back.T
        return np.asarray(ctx.to_view(np.column_stack([xy, np.full(len(xy), z)])), float)

    o, ex = paper([t, t + (1.0, 0.0)]), paper([t, t + (0.0, 1.0)])
    P = np.column_stack([o[1] - o[0], ex[1] - o[0]])  # paper mm per real metre
    corners = np.array([[frame[i], frame[j]] for i in (0, 2) for j in (1, 3)])
    real = (corners - o[0]) @ np.linalg.inv(P).T + t
    lines = []  # (axis, value, end, end)
    for axis in (0, 1):
        first, last = math.ceil(real[:, axis].min() / step), math.floor(real[:, axis].max() / step)
        every = 1
        while (last - first) / every > MAX_LINES:
            every *= 10
        for i in range(math.ceil(first / every) * every, last + 1, every):
            at = t.copy()
            at[axis] = i * step
            way = np.zeros(2)
            way[1 - axis] = 1.0
            p, q = paper([at, at + way])
            got = _cross(p, annotate._unit(q - p), frame)
            if got is not None:
                lines.append((axis, i * step, *got))
    crosses = options.get("look") == "crosses"
    digits = max(0, min(3, -math.floor(math.log10(step) + 1e-9)))
    for axis, value, a, b in lines:
        u = annotate._unit(b - a)
        if not crosses:
            d.line("detail", [a, b], rgb=GRID_RGB, weight=0.09)
        else:
            d.line("detail", [a, a + u * 4.0], rgb=GRID_RGB, weight=0.13)
            d.line("detail", [b - u * 4.0, b], rgb=GRID_RGB, weight=0.13)
        low, way = (a, -u) if (a[0] + a[1]) <= (b[0] + b[1]) else (b, u)  # the end at the left or the bottom
        ang, along, _up = annotate._text_frame(u)
        d.text("text", low + way * 1.0, f"{names[axis]} {value:.{digits}f}", GRID_TEXT, ang,
               "right" if float(way @ along) < 0 else "left", "middle", rgb=GRID_RGB)
    if crosses:
        V = [ln for ln in lines if ln[0] == 0]
        H = [ln for ln in lines if ln[0] == 1]
        for _n, _v, a, b in V:
            for _m, _w, p, q in H:
                A = np.column_stack([b - a, p - q])
                if abs(np.linalg.det(A)) < 1e-9:
                    continue
                s, r = np.linalg.solve(A, p - a)
                if 0 <= s <= 1 and 0 <= r <= 1:
                    c, u, w = a + (b - a) * s, annotate._unit(b - a) * 2.0, annotate._unit(q - p) * 2.0
                    d.line("detail", [c - u, c + u], rgb=GRID_RGB, weight=0.13)
                    d.line("detail", [c - w, c + w], rgb=GRID_RGB, weight=0.13)
    return d


# ---- a view with its marks ------------------------------------------------------------------------------------------

def on_view(prj, spec, res: kinds.ViewResult, sheets) -> kinds.ViewResult:
    """*res* (kinds.run_view) with the grid under it and the marks on it; *res* itself when there is nothing to add."""
    ctx = res.ctx
    if ctx is None or not res.drawing.prims:
        return res
    before, after = Drawing(), Drawing()
    box = res.drawing.bbox()
    with settings.use(k=float(getattr(ctx.proj, "k", 0.0)) or None):
        if spec.kind in PLANS and isinstance(spec.options.get("grid"), dict):
            try:
                before = grid(prj, ctx, box, spec.options["grid"])
                box = Drawing(before.prims + res.drawing.prims).bbox()
            except Exception as e:  # noqa: BLE001
                scene.note("the coordinate grid left out", e)
        if spec.kind in PLANS and spec.options.get("sections"):
            after.extend(section_marks(prj, ctx, box, sheets))
        if spec.kind in (*PLANS, "section", "elevation"):
            after.extend(detail_marks(prj, spec, ctx, sheets))
    if not before.prims and not after.prims:
        return res
    return replace(res, drawing=Drawing([*before.prims, *res.drawing.prims, *after.prims]))
