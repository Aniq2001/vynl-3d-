"""Detail views of drawing sheets: a part of another view drawn bigger (no Qt); and views turned on the paper.

A detail is a view of kind "detail": options {"of": the id of the view it is taken from (ViewSpec.extra["id"]),
"shape": "circle" | "box", "centre": an anchor (anchors.make), "r": metres, or "w" and "h": metres}. It is the same
view as its source, with all its options, cut to that shape at its own scale: a change of the source shows in it too.
marks.py draws the circle or box on the source, with the detail's number and sheet.

options["turn"] of any view turns it counter-clockwise by that many degrees (``turn``).
"""
from __future__ import annotations

import copy
import math
from dataclasses import replace

import numpy as np
import shapely
from shapely.geometry import Point, Polygon

from . import anchors, kinds, linework, settings
from .drawing import Drawing, Fill, Line, Text
from .model import ViewSpec

GONE = "The view this detail was taken from is not there any more."
MIN_M, MAX_M = 0.02, 2000.0


def sheets_now(prj) -> list:
    """The sheets being drawn (settings.use(sheets=...)), else the project's own."""
    got = settings.current().sheets
    if got is not None:
        return list(got)
    from . import store

    return store.sheets_of(prj)


def view_id(spec):
    v = spec.extra.get("id")
    return v if isinstance(v, str) and v else None


def new_id(sheets) -> str:
    used = {view_id(v) for s in sheets for v in s.views}
    n = 1
    while f"v{n}" in used:
        n += 1
    return f"v{n}"


def find(sheets, vid):
    """(sheet, view) with that id, (None, None) for none."""
    return next(((s, v) for s in sheets for v in s.views if vid and view_id(v) == vid), (None, None))


def size_of(o: dict) -> tuple:
    """(width, height) of the part it shows, in metres."""
    def m(key, default):
        v = o.get(key)
        return min(max(float(v), MIN_M), MAX_M) if settings.finite(v) else default

    if o.get("shape") == "circle":
        return (2 * m("r", 1.0),) * 2
    return m("w", 2.0), m("h", 2.0)


def make(prj, scene, source: ViewSpec, shape: str, centre, size, scale: int) -> ViewSpec:
    """A detail of *source* (which has an id) round the world point *centre*; size: r, or (w, h), in metres."""
    o = {"of": view_id(source), "shape": shape, "centre": anchors.make(prj, scene, centre)}
    if shape == "circle":
        o["r"] = round(float(size), 4)
    else:
        o["w"], o["h"] = (round(float(v), 4) for v in size)
    return ViewSpec("detail", int(scale), options=o)


def effective(prj, spec: ViewSpec):
    """The view a detail really draws: its source at the detail's scale. None when the source is gone."""
    _sheet, src = find(sheets_now(prj), spec.options.get("of"))
    if src is None or src.kind not in ("plan", "site", "section", "elevation"):
        return None
    own = {k: v for k, v in spec.options.items() if k not in ("of", "shape", "centre", "r", "w", "h")}
    for k in ("grid", "sections"):
        own.setdefault(k, None)
    return ViewSpec(src.kind, spec.scale, spec.title, copy.deepcopy(src.items), {**copy.deepcopy(src.options), **own},
                    spec.x, spec.y, dict(spec.extra))


def shape_on(prj, o: dict, ctx):
    """The circle or box (a shapely polygon, view mm) of a detail's options on the view *ctx* draws; None for none."""
    at, _ok = anchors.where(prj, o.get("centre"))
    if at is None:
        return None
    c = np.asarray(ctx.to_view(at.reshape(1, 3)), float)[0]
    if not np.isfinite(c).all():
        return None
    w, h = (v * float(ctx.proj.k) / 2 for v in size_of(o))
    if o.get("shape") == "circle":
        t = np.linspace(0, 2 * math.pi, 96, endpoint=False)
        return Polygon(c + w * np.column_stack([np.cos(t), np.sin(t)]))
    return Polygon([(c[0] - w, c[1] - h), (c[0] + w, c[1] - h), (c[0] + w, c[1] + h), (c[0] - w, c[1] + h)])


def crop_drawing(d: Drawing, shape) -> Drawing:
    """The part of a drawing inside *shape*. Words go when their middle is outside, a dimension when any of it is."""
    out = []
    shapely.prepare(shape)
    inside: dict = {}

    def whole(i):
        if id(i) not in inside:
            inside[id(i)] = all(shape.covers(Point(p)) for p in (i.a, i.b, *(() if i.at is None else (i.at,))))
        return inside[id(i)]

    for p in d.prims:
        info = getattr(p, "dim", None)
        if info is not None:
            if whole(info):
                out.append(p)
        elif isinstance(p, Line):
            pts = np.vstack([p.pts, p.pts[:1]]) if p.closed else p.pts
            g = shapely.LineString(pts)
            if shape.covers(g):
                out.append(p)
            elif shape.intersects(g):
                for part in shapely.get_parts(shapely.line_merge(shape.intersection(g))):
                    if part.geom_type == "LineString" and part.length > 0.02:
                        out.append(replace(p, pts=np.asarray(part.coords, float), closed=False))
        elif isinstance(p, Fill):
            g = Polygon()
            for ring in p.rings:  # even-odd, as it is filled
                if len(ring) >= 3:
                    g = g.symmetric_difference(Polygon(ring).buffer(0))
            for part in shapely.get_parts(g.intersection(shape)):
                if part.geom_type == "Polygon" and part.area > 1e-6:
                    out.append(replace(p, rings=[np.asarray(r.coords, float)
                                                 for r in (part.exterior, *part.interiors)]))
        elif isinstance(p, Text):
            if shape.covers(Point(p.corners().mean(0))):
                out.append(p)
    return Drawing(out)


# ---- turning --------------------------------------------------------------------------------------------------------

def turn(spec) -> float:
    v = spec.options.get("turn")
    return float(v) % 360.0 if settings.finite(v) else 0.0


def turned(proj, deg: float):
    """The projection with what it draws turned counter-clockwise by *deg*."""
    from .drawing import turn_matrix

    if not deg or not isinstance(proj, linework.Projection):
        return proj
    R = turn_matrix(deg)
    r, u = R[0, 0] * proj.right + R[0, 1] * proj.up, R[1, 0] * proj.right + R[1, 1] * proj.up
    return replace(proj, right=r / np.linalg.norm(r), up=u / np.linalg.norm(u))


def north_up(prj) -> float:
    """The turn that puts north at the top of a plan."""
    from .. import geo

    v = getattr(getattr(prj, "location", None), "north", 0.0)
    x, y = geo.unturn_xy(0.0, 1.0, float(v) if settings.finite(v) else 0.0)
    return round(90.0 - math.degrees(math.atan2(y, x)), 6) % 360.0


def _setup(prj, spec, sc):
    return linework.Projection.plan((0.0, 0.0, 0.0), spec.scale), None


DETAIL = kinds.ViewKind("detail", "Detail", _setup, lambda ctx: None, lambda ctx: "DETAIL",
                        extent=lambda prj, spec: size_of(spec.options), listed=False)
_UNREGISTER = kinds.register_view_kind(DETAIL)
