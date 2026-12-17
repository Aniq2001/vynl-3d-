"""Dimensions drawn by hand on a view of a sheet (no Qt): single, chained, baseline and angle.

They are kept with the view, in ViewSpec.extra["dims"], a list of plain dicts::

    {"kind": "line" | "chain" | "base" | "angle",
     "ends": [anchor, ...],      # anchors.make: points that stay on their place in the model (an angle: its corner,
                                 # then a point on each side)
     "off": 12.0,                # mm on the paper from the first end to the dimension line; the radius of an angle
     "dir": None | 0.0 | 90.0,   # None: from end to end (a chain: from its first end to its second); else along this direction of the view (degrees,
                                 # counted before the view is turned)
     "texts": {"0": "<> clear"}, # words in place of a number; <> is the number itself
     "big": True}                # an angle: the one past 180 degrees

Sizes come from the model each time a sheet is drawn, so they follow it and the view's scale. They are drawn after the
views are in their places, so a dimension never moves the view it is on.
"""
from __future__ import annotations

import math

import numpy as np

from . import anchors, annotate, settings
from .drawing import Drawing

KEY = "dims"
KINDS = {"line": "Dimension", "chain": "Chain of dimensions", "base": "Dimensions from one line", "angle": "Angle"}
VIEWS = ("plan", "site", "section", "elevation", "detail")  # the views that measure true
STEP = 7.0  # mm between the lines of a baseline dimension
MIN_SPAN = 0.05  # mm
MAX_ENDS = 200
GONE = "A dimension measures something that was deleted: it stays where it was. Delete it or put it on again."


def of(spec) -> list:
    d = spec.extra.get(KEY)
    return [x for x in d if isinstance(x, dict)] if isinstance(d, list) else []


def turn_of(spec) -> float:
    v = spec.options.get("turn")
    return float(v) if settings.finite(v) else 0.0


def make(kind: str, ends, off: float, direction=None, **more) -> dict:
    return {"kind": kind, "ends": list(ends), "off": round(float(off), 3),
            "dir": None if direction is None else round(float(direction), 4), **more}


def points(prj, dim: dict, ctx) -> tuple:
    """((N, 2) view mm of its ends, whether everything it measures is still there)."""
    got = [anchors.where(prj, a) for a in (dim.get("ends") or [])[:MAX_ENDS]]
    P = [p for p, _ok in got if p is not None]
    v = np.asarray(ctx.to_view(np.array(P)), float) if P else np.zeros((0, 2))
    return v[np.isfinite(v).all(1)], all(ok for _p, ok in got)


def along(dim: dict, P, turn: float):
    """The unit vector (2,) it measures along on the paper."""
    if settings.finite(dim.get("dir")):
        t = math.radians(float(dim["dir"]) + turn)
        return np.array([math.cos(t), math.sin(t)])
    if dim.get("kind") in ("chain", "base") and len(P) > 2:  # along its first two points, not to the last one added
        u = annotate._unit(P[1] - P[0])
        if u is not None:
            return u
    far = P[int(np.argmax(np.hypot(*(P - P[0]).T)))]
    return annotate._unit(far - P[0])


def offset_at(P, u, at) -> float:
    """The "off" that puts the dimension line through the point *at*."""
    n = np.array([-u[1], u[0]])
    return float((np.asarray(at, float) - P[0]) @ n)


def _words(dim: dict, i: int, number: str) -> tuple:
    texts = dim.get("texts")
    own = texts.get(str(i)) if isinstance(texts, dict) else None
    return (str(own).replace("<>", number), True) if isinstance(own, str) and own.strip() else (number, False)


def _stretch(d: Drawing, a, b, p, q, out, text, own) -> None:
    """One dimension with its extension lines: a, b on the dimension line, p, q the points measured."""
    one = annotate.arrow_dimension(a, b, out, text, feet=(p, q), own_text=own)
    info = one.prims[0].dim if one.prims else None
    for foot, tip in ((p, a), (q, b)):
        v = tip - foot
        n = float(np.hypot(*v))
        if n > annotate.EXT_GAP:
            ln = one.line("dim", [foot + v / n * annotate.EXT_GAP, tip + v / n * annotate.EXT_OVER])
            if ln is not None:
                ln.dim = info
    d.extend(one)


def spans(dim: dict, P, u) -> list:
    """[(index of one end, index of the other, offset)] of the dimensions it is made of."""
    s = (P - P[0]) @ u
    off = float(dim.get("off") or 0.0)
    if dim.get("kind") == "base":
        order = sorted(range(1, len(P)), key=lambda i: (abs(s[i]), i))
        order = [i for i in order if abs(s[i]) > MIN_SPAN]
        side = 1.0 if off >= 0 else -1.0
        return [(0, i, off + side * STEP * j) for j, i in enumerate(order)]
    order = [int(i) for i in np.argsort(s, kind="stable")]
    keep = order[:1]
    for i in order[1:]:
        if s[i] - s[keep[-1]] > MIN_SPAN:
            keep.append(i)
    return [(a, b, off) for a, b in zip(keep[:-1], keep[1:])]


def _angle(d: Drawing, dim: dict, P) -> list:
    c, a, b = P[:3]
    ua, ub = annotate._unit(a - c), annotate._unit(b - c)
    if ua is None or ub is None:
        return []
    t0, t1 = math.atan2(ua[1], ua[0]), math.atan2(ub[1], ub[0])
    sweep = (t1 - t0) % (2 * math.pi)
    if sweep > math.pi:
        t0, t1, sweep = t1, t0, 2 * math.pi - sweep
    if dim.get("big"):
        t0, t1, sweep = t1, t0, 2 * math.pi - sweep
    deg = math.degrees(sweep)
    if deg < 0.05 or not settings.finite(dim.get("off")):
        return []
    r = max(abs(float(dim["off"])), 2.0)
    t = np.linspace(t0, t0 + sweep, max(8, int(deg / 4) + 2))
    ring = c + r * np.column_stack([np.cos(t), np.sin(t)])
    d.line("dim", ring)
    L, h = annotate.ARROW_LEN, annotate.ARROW_HALF
    inside = r * sweep > 2 * L + 1.0
    for tip, ang, way in ((ring[0], t0, 1.0), (ring[-1], t0 + sweep, -1.0)):
        back = way * (1.0 if inside else -1.0) * L / r / 2
        u = way * (1.0 if inside else -1.0) * np.array([-math.sin(ang + back), math.cos(ang + back)])
        n = np.array([-u[1], u[0]])
        d.fill("dim", [[tip, tip + u * L + n * h, tip + u * L - n * h]])
    for leg, u in ((a, ua), (b, ub)):  # a side shorter than the radius is drawn on to the arc
        n = float(np.hypot(*(leg - c)))
        if n + annotate.EXT_GAP < r:
            d.line("dim", [leg + u * annotate.EXT_GAP, c + u * (r + annotate.EXT_OVER)])
    text, _own = _words(dim, 0, f"{deg:.1f}".removesuffix(".0") + "°")
    m = t0 + sweep / 2
    out = np.array([math.cos(m), math.sin(m)])
    ang, _along, up = annotate._text_frame(np.array([-out[1], out[0]]))
    over = float(out @ up) >= 0
    d.text("dim", c + out * (r + annotate.TEXT_OFF), text, annotate.DIM_TEXT, ang, "center", "bottom" if over else "top")
    return [0]


def draw(prj, spec, dim: dict, ctx) -> tuple:
    """([(number of the size, its Drawing in view mm)], whether what it measures is still there)."""
    P, ok = points(prj, dim, ctx)
    if len(P) < (3 if dim.get("kind") == "angle" else 2) or not settings.finite(dim.get("off")):
        return [], ok
    if dim.get("kind") == "angle":
        d = Drawing()
        return ([(0, d)] if _angle(d, dim, P) else []), ok
    u = along(dim, P, turn_of(spec))
    if u is None:
        return [], ok
    n, k, style = np.array([-u[1], u[0]]), float(ctx.proj.k), settings.dims()
    out = []
    with settings.use(k=k):
        for j, (i0, i1, off) in enumerate(spans(dim, P, u)):
            a, b = (P[0] + u * float((P[i] - P[0]) @ u) + n * off for i in (i0, i1))
            text, own = _words(dim, j, style.text(abs(float((b - a) @ u)) / k))
            d = Drawing()
            _stretch(d, a, b, P[i0], P[i1], n if off >= 0 else -n, text, own)
            if d.prims:
                out.append((j, d))
    return out, ok


def drawings(prj, spec, ctx, warnings: list | None = None) -> list:
    """[((number of the dimension, number of the size), Drawing in view mm)] of all that were drawn on the view."""
    out = []
    if ctx is None:
        return out
    for i, dim in enumerate(of(spec)):
        try:
            got, ok = draw(prj, spec, dim, ctx)
        except Exception as e:  # noqa: BLE001 - one damaged entry must not stop a sheet
            from .scene import note

            note("a dimension drawn by hand left out", e)
            continue
        if not ok and warnings is not None and GONE not in warnings:
            warnings.append(GONE)
        out += [((i, j), d) for j, d in got]
    return out
