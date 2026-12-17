"""How dimensions look (no Qt): their ends, the size of the text, decimals, unit, where the text sits, the colour.

The design has one style for all its dimensions (``panel_data["dims"]``) and a dimension can have its own in its
``"style"`` key, which wins. Both are dicts with only what is not the usual way:

    "ends": "tick" | "arrow" | "dot" | "none"
    "size": the text in points of the 3D view, 13 is the usual; arrows and ticks grow with it
    "decimals": 0..6  (feet and inches: 0 whole inches, 1 halves ... 6 sixty-fourths)
    "unit": "model" (the design's display unit) | "m" | "cm" | "mm" | "ft_in" | "ft"
    "suffix": False: the unit is not written behind the number
    "place": "usual" (beside the middle; a sheet: above) | "centre" (on the line) | "above"
    "colour": "#rrggbb" | "usual" (as the theme)

A key that is missing leaves each drawing as it was before there were styles: the 3D view has ticks, a sheet arrows.
"""
from __future__ import annotations

import math

import numpy as np

from . import dimensions as dims
from . import round_dims, units

ENDS = {"tick": "Tick", "arrow": "Arrow", "dot": "Dot", "none": "Nothing"}
PLACES = {"usual": "Beside the middle", "centre": "On the line", "above": "Above the line"}
UNITS = {"m": "Metres", "cm": "Centimetres", "mm": "Millimetres", "ft_in": "Feet and inches", "ft": "Feet",
         "model": "As the design shows sizes"}
USUAL = {"ends": "tick", "size": 13, "decimals": 2, "unit": "m", "suffix": True, "place": "usual", "colour": None}
DECIMALS = {"m": 2, "cm": 1, "mm": 0, "ft_in": 4, "ft": 2}  # when the decimals are not chosen
SIZES = (6, 72)
_PER_M = {"m": 1.0, "cm": 100.0, "mm": 1000.0, "ft": 1.0 / units.FOOT_M}


def clean(raw) -> dict:
    """Only the parts of *raw* that are understood."""
    from .materials import rgb_of, hex_of

    raw = raw if isinstance(raw, dict) else {}
    out = {}
    for key, choices in (("ends", ENDS), ("place", PLACES), ("unit", UNITS)):
        if isinstance(raw.get(key), str) and raw[key] in choices:
            out[key] = raw[key]
    for key, (lo, hi) in (("size", SIZES), ("decimals", (0, 6))):
        v = raw.get(key)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):
            out[key] = int(min(hi, max(lo, round(v))))
    if isinstance(raw.get("suffix"), bool):
        out["suffix"] = raw["suffix"]
    rgb = rgb_of(raw["colour"]) if isinstance(raw.get("colour"), str) else None
    if rgb is not None:
        out["colour"] = hex_of(rgb)
    elif raw.get("colour") == "usual":  # one dimension that keeps the theme's colour while the design has another
        out["colour"] = "usual"
    return out


def of(prj, d: dict | None = None) -> dict:
    """The style of dimension *d* (None: of the design), only what was chosen."""
    whole = (getattr(prj, "panel_data", None) or {}).get("dims") or {}
    out = {**whole, **((d or {}).get("style") or {})}
    if out.get("colour") == "usual":
        del out["colour"]
    return out


def full(prj, d: dict | None = None) -> dict:
    """The same with the usual values of the 3D view for the rest."""
    s = of(prj, d)
    out = {**USUAL, **s}
    if "decimals" not in s:
        out["decimals"] = DECIMALS[units.normalize_unit(prj.display_unit) if out["unit"] == "model" else out["unit"]]
    return out


def length_text(metres: float, s: dict, prj) -> str:
    """A length as style *s* (full) writes it."""
    unit = units.normalize_unit(prj.display_unit) if s["unit"] == "model" else s["unit"]
    if unit == "ft_in":  # its marks belong to the number
        return units.format_length(metres, "ft_in", precision_in=2 ** int(s["decimals"]))
    d = {"a": (0.0, 0.0, 0.0), "b": (float(metres), 0.0, 0.0)}
    return dims.dimension_text(d, 1.0 / _PER_M[unit], unit if s["suffix"] else "", int(s["decimals"]))


def text(prj, d: dict) -> str:
    """The label of dimension *d* in its style; <> in its own words stands for the length."""
    chosen = of(prj, d)
    if not {"unit", "decimals", "suffix"} & set(chosen):
        return dims.dimension_text(d)
    if d.get("kind") == "angle":
        return round_dims.angle_text(d, min(chosen["decimals"], 4)) if "decimals" in chosen else dims.dimension_text(d)
    shown = length_text(dims.length(d), full(prj, d), prj)
    words = d.get("text") or ""
    return words.replace("<>", shown) if words else shown


# ---------------------------------------------------------------------------------------------- changing it
def put(prj, style: dict, to="all") -> int:
    """Give dimensions the *style* in one undo step. *to*: "all" (these and the ones drawn later), "new" (only the ones
    drawn later: the others keep how they look now) or the indices of the ones to change. Returns how many of the
    dimensions there look different now."""
    from . import panel_data

    style = clean(style)
    style = {k: v for k, v in style.items() if k not in ("suffix",) or v is False}
    before = [of(prj, d) for d in prj.dimensions]
    if to == "all":
        new = [{k: v for k, v in d.items() if k != "style"} for d in prj.dimensions]
        whole = style
    elif to == "new":
        whole = style
        new = [_with(d, {**{k: USUAL[k] or "usual" for k in style}, **s})
               if s != style else d for d, s in zip(prj.dimensions, before)]
    else:
        wanted = {int(i) for i in to}
        if not wanted or not wanted <= set(range(len(prj.dimensions))):
            raise ValueError("Select a dimension first: click its label with the Select tool.")
        whole = of(prj)
        new = [_with(d, {**{k: USUAL[k] or "usual" for k in whole}, **style}) if i in wanted else d
               for i, d in enumerate(prj.dimensions)]
    changed = [a for a, b in zip(prj.dimensions, new) if a.get("style") != b.get("style")]
    if whole == of(prj) and not changed:
        return 0
    prj.checkpoint()
    panel_data.put(prj, checkpoint=False, dims=whole)
    prj.dimensions = new
    return sum(a != of(prj, d) for a, d in zip(before, prj.dimensions))


def _with(d: dict, style: dict) -> dict:
    out = {k: v for k, v in d.items() if k != "style"}
    if style:
        out["style"] = dict(style)
    return out


# ---------------------------------------------------------------------------------------------- drawing it
def ends_of(d: dict) -> list:
    """[(where the end is, unit vector into the dimension line, unit vector square to it)]: two, or only the rim of a
    radius."""
    if d.get("kind") == "angle":
        pts, segs = dims.dimension_geometry(d)
        n = len(segs) - 4  # two sides, the arc, two ticks
        c, arc = pts[0], pts[3:4 + n]
        rows = [(arc[0], arc[1] - arc[0], arc[0] - c), (arc[-1], arc[-2] - arc[-1], arc[-1] - c)]
    else:
        a, b, o = (np.asarray(d[k], float) for k in ("a", "b", "offset"))
        u = b - a
        rows = [(a + o, u, o), (b + o, -u, o)]
        if d.get("kind") == "radius":
            rows = rows[1:]
    out = []
    for p, u, o in rows:
        n = float(np.linalg.norm(u))
        u = u / n if n > 1e-12 else np.array([1.0, 0.0, 0.0])
        o = o - float(o @ u) * u
        out.append((p, u, dims._side(u, o)))
    return out


def drawn(d: dict, ends: str = "tick", size: float = 13) -> tuple:
    """(line pieces (n, 2, 3), filled triangles (m, 3, 3)) of the dimension in the 3D view."""
    pts, segs = dims.dimension_geometry(d)
    L = pts[segs]
    grow = float(size) / USUAL["size"]
    if ends == "tick":
        if grow != 1.0:
            mid = L[-2:].mean(axis=1, keepdims=True)
            L = np.concatenate([L[:-2], mid + (L[-2:] - mid) * grow])
        return L, np.zeros((0, 3, 3))
    tick = float(np.linalg.norm(L[-1, 1] - L[-1, 0])) * grow
    L = L[:-2]
    if ends == "none":
        return L, np.zeros((0, 3, 3))
    tris, more = [], []
    span = dims.length(d) if d.get("kind") != "angle" else float("inf")
    for p, u, w in ends_of(d):
        if ends == "dot":
            t = np.linspace(0.0, 2 * np.pi, 13)
            rim = p + 0.3 * tick * (np.cos(t)[:, None] * u + np.sin(t)[:, None] * w)
            tris += [[p, rim[k], rim[k + 1]] for k in range(12)]
            continue
        long, half = 1.6 * tick, 0.3 * tick
        if span < 2.6 * long:  # no room between the two: from outside, with a piece of line under it
            u = -u
            more.append([p, p + 2 * long * u])
        tris.append([p, p + long * u + half * w, p + long * u - half * w])
    return (np.concatenate([L, np.array(more, float)]) if more else L), np.array(tris, float).reshape(-1, 3, 3)
