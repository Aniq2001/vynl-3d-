"""Things drawn straight on the paper of a sheet (no Qt): lines, rectangles, circles, arrows, text boxes.

They are kept in Sheet.extra["drawn"], a list of plain dicts in paper mm (from the bottom left corner)::

    {"t": "line", "pts": [[x, y], ...], "closed": False, "arrow": "" | "end" | "both"}
    {"t": "rect", "pts": [[x0, y0], [x1, y1]]}
    {"t": "circle", "c": [x, y], "r": 12.0}
    {"t": "text", "at": [x, y], "text": "...", "size": 3.0, "box": True, "to": [x, y] | None}   # at: its top left

with, for all of them, "weight" (mm), "rgb", "dash" (a name of DASHES) and "fill" (rgb, None for none). Pictures on the
paper are views of kind "picture" (pictures.py).
"""
from __future__ import annotations

import copy
import math

import numpy as np

from .drawing import Drawing, Text
from .settings import finite

KEY = "drawn"
DASHES = {"solid": ("Solid", None), "dashed": ("Dashed", (4.0, 2.0)), "short": ("Short dashes", (1.6, 1.0)),
          "dotted": ("Dotted", (0.4, 1.2)), "chain": ("Dash and dot", (8.0, 1.5, 1.0, 1.5))}
WEIGHTS = (0.09, 0.13, 0.18, 0.25, 0.35, 0.5, 0.7, 1.0)
STYLE = {"weight": 0.25, "rgb": [0, 0, 0], "dash": "solid", "fill": None}
TEXT = 3.0
MAX_POINTS = 5000
_FAR = 1e5


def of(sheet) -> list:
    d = sheet.extra.get(KEY)
    return [x for x in d if isinstance(x, dict)] if isinstance(d, list) else []


def _pt(v):
    try:
        x, y = (float(c) for c in v)
    except (TypeError, ValueError):
        return None
    return np.array([x, y]) if math.isfinite(x) and math.isfinite(y) and max(abs(x), abs(y)) < _FAR else None


def colour(v, default=(0, 0, 0)):
    try:
        r, g, b = (int(c) for c in v)
    except (TypeError, ValueError):
        return default
    return tuple(min(max(c, 0), 255) for c in (r, g, b))


def pen(s: dict) -> dict:
    """{"rgb", "weight", "dash"} for Drawing.line."""
    w = s.get("weight")
    return {"rgb": colour(s.get("rgb")), "weight": min(max(float(w), 0.05), 5.0) if finite(w) else STYLE["weight"],
            "dash": DASHES.get(s.get("dash"), DASHES["solid"])[1]}


def outline(s: dict) -> tuple:
    """((N, 2) points, closed) of a line, rectangle or circle; None for a damaged one."""
    if s.get("t") == "circle":
        c, r = _pt(s.get("c")), s.get("r")
        if c is None or not finite(r) or not 0 < r < _FAR:
            return None
        n = int(min(max(24, r * 4), 180))
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        return c + r * np.column_stack([np.cos(t), np.sin(t)]), True
    pts = [p for p in (_pt(v) for v in (s.get("pts") or [])[:MAX_POINTS]) if p is not None]
    if len(pts) < 2:
        return None
    if s.get("t") == "rect":
        (x0, y0), (x1, y1) = pts[:2]
        return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]), True
    return np.array(pts), bool(s.get("closed"))


def _head(d: Drawing, tip, back, p: dict) -> None:
    v = np.asarray(back, float) - tip
    n = float(np.hypot(*v))
    if n < 1e-6:
        return
    u, size = v / n, min(2.0 + 4.0 * p["weight"], max(n, 1.0))
    w = np.array([-u[1], u[0]]) * size * 0.27
    d.fill("outline", [[tip, tip + u * size + w, tip + u * size - w]], rgb=p["rgb"])


def _text(d: Drawing, s: dict, p: dict) -> None:
    at, text = _pt(s.get("at")), str(s.get("text") or "").strip("\n")
    if at is None or not text.strip():
        return
    size = min(max(float(s["size"]), 1.0), 50.0) if finite(s.get("size")) else TEXT
    c = Text("text", at, text, size, align="left", valign="top").corners()
    pad = 0.5 * size
    x0, y0, x1, y1 = at[0] - pad, float(c[:, 1].min()) - pad, float(c[:, 0].max()) + pad * 0.3, at[1] + pad
    box = [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]
    if s.get("fill"):
        d.fill("outline", [box], rgb=colour(s["fill"], (255, 255, 255)))
    if s.get("box", True):
        d.line("outline", box, closed=True, **p)
    d.text("text", at, text, size, align="left", valign="top", rgb=p["rgb"])
    to = _pt(s.get("to"))
    if to is None or (x0 <= to[0] <= x1 and y0 <= to[1] <= y1):
        return
    if s.get("box", True):
        a = np.array([min(max(to[0], x0), x1), min(max(to[1], y0), y1)])
    else:  # a line under the words for the arrow to start from
        d.line("outline", [(at[0], y0), (x1, y0)], **p)
        a = np.array([x1 if to[0] > (at[0] + x1) / 2 else at[0], y0])
    d.line("outline", [a, to], **p)
    _head(d, to, a, p)


def draw(s: dict) -> Drawing:
    """One of them in paper mm; an empty Drawing for a damaged one."""
    d, p = Drawing(), pen(s)
    if s.get("t") == "text":
        _text(d, s, p)
        return d
    got = outline(s)
    if got is None:
        return d
    pts, closed = got
    if s.get("fill") and closed and len(pts) >= 3:
        d.fill("outline", [pts], rgb=colour(s["fill"], (255, 255, 255)))
    d.line("outline", pts, closed=closed, **p)
    if not closed:
        if s.get("arrow") in ("end", "both"):
            _head(d, pts[-1], pts[-2], p)
        if s.get("arrow") == "both":
            _head(d, pts[0], pts[1], p)
    return d


def drawings(sheet) -> list:
    """[(number, Drawing)] of everything drawn on the sheet."""
    return [(i, d) for i, d in ((i, draw(s)) for i, s in enumerate(of(sheet))) if d.prims]


def moved(s: dict, dx: float, dy: float, with_tip: bool = True) -> dict:
    """A copy *dx*, *dy* further; *with_tip* False: the arrow of a text keeps pointing at the same place."""
    out = copy.deepcopy(s)

    def at(v):
        p = _pt(v)
        return v if p is None else [round(float(p[0]) + dx, 3), round(float(p[1]) + dy, 3)]

    for k in ("c", "at") + (("to",) if with_tip else ()):
        if out.get(k) is not None:
            out[k] = at(out[k])
    if isinstance(out.get("pts"), list):
        out["pts"] = [at(p) for p in out["pts"]]
    return out
