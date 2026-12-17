"""Notes written on a drawing sheet, and the model's own text labels on its views (no Qt).

A note is a view of kind "note": options {"text", "size", "to", "box"}, ViewSpec.x and y the top left corner of the text
on the paper; "to" [x, y] is the point on the paper its leader goes to (none: free text).
"""
from __future__ import annotations

import math

import numpy as np

from . import annotate, kinds
from .drawing import Text
from .pictures import paper_setup
from .settings import finite

SIZE = 3.0
MIN_SIZE, MAX_SIZE = 1.0, 50.0
LABEL = 2.5
LABEL_OFF = 6.0  # mm: a label right over its point (seen from above) is set this far aside
_ARROW = 2.2


def size_of(options) -> float:
    v = options.get("size")
    return min(max(float(v), MIN_SIZE), MAX_SIZE) if finite(v) else SIZE


def point_of(v):
    try:
        x, y = (float(c) for c in v)
    except (TypeError, ValueError):
        return None
    return np.array([x, y]) if math.isfinite(x) and math.isfinite(y) else None


def leader(d, start, tip, tag=None) -> None:
    """A thin line with an arrowhead at tip."""
    start, tip = np.asarray(start, float), np.asarray(tip, float)
    length = float(np.linalg.norm(tip - start))
    if not length > 1e-6:
        return
    u = (tip - start) / length
    n = np.array([-u[1], u[0]])
    head = min(_ARROW, length / 2)
    d.line("dim", [start, tip])
    d.fill("dim", [[tip, tip - u * head + n * head * 0.25, tip - u * head - n * head * 0.25]])


def _build(ctx) -> None:
    o = ctx.spec.options
    text = str(o.get("text") or "").strip("\n")
    if not text.strip():
        return
    d, size = ctx.drawing, size_of(o)
    d.text("text", (0.0, 0.0), text, size, align="left", valign="top")
    c = Text("text", (0.0, 0.0), text, size, align="left", valign="top").corners()
    pad = 0.5 * size
    x0, y0, x1, y1 = -pad, float(c[:, 1].min()) - pad, float(c[:, 0].max()) + pad * 0.3, pad
    if o.get("box"):
        d.line("outline", [(x0, y0), (x1, y0), (x1, y1), (x0, y1)], closed=True)
    to = point_of(o.get("to"))
    if to is None or ctx.spec.x is None or ctx.spec.y is None:
        return
    tip = to - (float(ctx.spec.x), float(ctx.spec.y))
    if x0 <= tip[0] <= x1 and y0 <= tip[1] <= y1:
        return  # it points at itself
    if not o.get("box"):  # a line under the text for the leader to start from
        d.line("dim", [(0.0, y0), (x1, y0)])
        leader(d, (x1 if tip[0] > x1 / 2 else 0.0, y0), tip)
        return
    leader(d, (min(max(tip[0], x0), x1), min(max(tip[1], y0), y1)), tip)


NOTE = kinds.ViewKind("note", "Note", paper_setup, _build, lambda ctx: "", listed=False, bare=True)


# ---- the model's own text labels ------------------------------------------------------------------------------------

def _v3(v):
    try:
        a = np.asarray(v, float).reshape(3)
    except (TypeError, ValueError):
        return None
    return a if np.isfinite(a).all() else None


def _shown(ctx, at) -> bool:
    """Whether a label on the world point *at* belongs on the view: on a plan those of the floor it cuts, on a
    section those on the side it keeps."""
    if ctx.clip is None:
        return True
    origin, normal = np.asarray(ctx.clip[0], float), np.asarray(ctx.clip[1], float)
    if float((at - origin) @ normal) < -1e-6:
        return False
    return not annotate._looks_down(ctx) or origin[2] - at[2] <= annotate.DOOR_REACH


def model_labels(ctx) -> None:
    """Contributor: the text labels of the 3D model, for a view with options["labels"]."""
    if not ctx.spec.options.get("labels") or ctx.spec.kind not in ("plan", "site", "section", "elevation", "view3d"):
        return
    keys = {i.key for i in ctx.scene.items}
    for a in list(getattr(ctx.project, "annotations", None) or []):
        at, end = _v3(a.get("anchor")), _v3(a.get("point"))
        text = str(a.get("text") or "").strip()
        if not text or (at is None and end is None):
            continue
        pointed = at is not None
        at = end if at is None else at
        end = at if end is None else end
        owner = annotate._owner_key(a.get("owner"))
        if ctx.spec.items is not None and owner not in keys:
            continue
        if not _shown(ctx, at):
            continue
        p, q = np.asarray(ctx.to_view(np.array([at, end])), float)
        if not np.isfinite([p, q]).all():
            continue  # behind the camera
        if pointed and np.linalg.norm(q - p) < LABEL_OFF * 0.7:
            q = p + LABEL_OFF * np.array([0.8, 0.8])
        if not pointed:
            ctx.drawing.text("text", p, text, LABEL, align="left", valign="bottom")
            continue
        right = q[0] >= p[0]
        leader(ctx.drawing, q, p)
        ctx.drawing.text("text", q + ((0.8, 0.0) if right else (-0.8, 0.0)), text, LABEL,
                         align="left" if right else "right")


_UNREGISTER = [kinds.register_view_kind(NOTE), kinds.register_contributor("*", model_labels)]
