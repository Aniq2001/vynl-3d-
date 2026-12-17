"""Real dimensions and model space at true size for the sheets' DXF files (dxfout writes the rest; no Qt)."""
from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import handdims, hatchrules, kinds, layout, marks, settings
from .annotate import ARROW_LEN, DIM_TEXT, EXT_GAP, EXT_OVER
from .drawing import INK, Drawing, Fill, Line, Text

UNITS = {"m": ("metres", 1.0, 6), "mm": ("millimetres", 1000.0, 4)}  # name, per metre, $INSUNITS
TRUE_KINDS = ("plan", "site", "section", "elevation")  # the views that have a true size on one flat drawing
GAP = 5.0  # m between two views beside each other


BLOCKS = {"arrow": "", "tick": "ARCHTICK", "dot": "DOT", "none": "NONE"}  # a style's ends as a DXF names them


def _nearest_aci(rgb) -> int:
    """The number of the standard DXF colour nearest to *rgb* (a dimension's parts have no true colours)."""
    from ezdxf.colors import DXF_DEFAULT_COLORS, int2rgb

    rows = np.array([tuple(int2rgb(c))[:3] for c in DXF_DEFAULT_COLORS[1:256]], float)
    return int(np.argmin(((rows - np.asarray(rgb[:3], float)) ** 2).sum(axis=1))) + 1


def dimension(lay, info, attribs: dict, per_mm: float = 1.0) -> bool:
    """A DIMENSION for *info* (DimInfo, in the layout's units; per_mm: those units in a mm on paper). Its own measured
    text where that says what the sheet says, else the sheet's text written into it."""
    d = np.asarray(info.b, float) - info.a
    length = float(np.hypot(*d))
    if not length > 1e-9 or not info.k:
        return False
    style = settings.dims()
    units = style.per_m / 10 ** style.decimals if style.unit != "ft_in" else 1.0
    factor = units / info.k
    text = info.text
    measured = float(np.dot(np.asarray(info.q, float) - info.p, d / length)) * factor
    suffix = f" {style.unit}" if style.suffix else ""
    if style.unit != "ft_in" and not info.own_text and f"{abs(measured):.{style.decimals}f}{suffix}" == info.text:
        text = "<>"
    angle = math.degrees(math.atan2(d[1], d[0]))
    over = {"dimtxt": DIM_TEXT * per_mm, "dimasz": ARROW_LEN * per_mm, "dimexo": EXT_GAP * per_mm,
            "dimexe": EXT_OVER * per_mm, "dimgap": 0.8 * per_mm, "dimlfac": factor, "dimdec": style.decimals,
            "dimzin": 0, "dimdsep": ord("."), "dimtad": 1, "dimscale": 1.0, "dimtxsty": "Standard", "dimrnd": 0.0,
            "dimpost": f"<>{suffix}" if suffix else "", "dimblk": "", "dimblk1": "", "dimblk2": "", "dimsah": 0,
            "dimclrt": 256, "dimclrd": 256, "dimclre": 256}
    if tuple(info.rgb) != tuple(INK):
        colour = 1 if not info.look else _nearest_aci(info.rgb)
        over.update(dimclrt=colour, dimclrd=colour, dimclre=colour)
    if info.look:
        grow = float(info.look.get("size", 13)) / 13.0
        block = BLOCKS[info.look.get("ends", "arrow")]
        over.update(dimtxt=DIM_TEXT * per_mm * grow, dimasz=ARROW_LEN * per_mm * grow, dimblk=block,
                    dimtad=0 if info.look.get("place") == "centre" else 1)
    dim = lay.add_linear_dim(base=tuple(info.a), p1=tuple(info.p), p2=tuple(info.q), angle=angle, text=text,
                             dimstyle="Standard", override=over, dxfattribs=attribs)
    if info.at is not None:
        dim.set_location(tuple(info.at))
    dim.render()
    return True


# ---- model space ----------------------------------------------------------------------------------------------------

def _grown(prim, f: float, d):
    """A primitive f times as big, then moved by d."""
    def at(p):
        return np.asarray(p, float) * f + d

    info = getattr(prim, "dim", None)
    if info is not None:
        info = info.grown(f, d)
    if isinstance(prim, Line):
        return replace(prim, pts=at(prim.pts), dim=info)
    if isinstance(prim, Fill):
        return replace(prim, rings=[at(r) for r in prim.rings], dim=info)
    if isinstance(prim, Text):
        return replace(prim, pos=at(prim.pos), height=prim.height * f, dim=info)
    return None


def _whole_view(prj, spec, sheets):
    """(result, context) of a view as it stands in the model (not turned), with its marks and its drawn dimensions."""
    plain = replace(spec, options={k: v for k, v in spec.options.items() if k != "turn"})
    res, ctx = kinds.run_view(prj, plain)
    if ctx is None:
        return res, ctx
    res = marks.on_view(prj, plain, res, sheets)
    own = [p for _ref, d in handdims.drawings(prj, plain, ctx) for p in d.prims]
    return (replace(res, drawing=Drawing([*res.drawing.prims, *own])) if own else res), ctx


def true_size(prj, sheets, unit: str = "m") -> list:
    """[(prims, units of the drawing in a mm on paper, DimStyle)] of every plan, site plan, section and elevation, drawn at its
    true size in *unit*: the first plan (or site plan) where it is in the design's coordinates, the others in a row
    to its right, each with its title under it."""
    per_m = UNITS[unit][1]
    sheets = list(sheets)
    out, seen, right, n = [], set(), None, 0
    for sheet in sheets:
        with settings.use(dims=settings.DimStyle.from_dict(sheet.extra.get("dims")), lines_only=True,
                          sheets=tuple(sheets), hatches=hatchrules.HatchSet.of(sheet)):
            for spec in sheet.views:
                first = n
                n += spec.kind == "section"
                if spec.kind not in TRUE_KINDS:
                    continue
                key = repr((spec.kind, spec.scale, spec.title, spec.items, sorted(spec.options.items(), key=str),
                            handdims.of(spec)))
                if key in seen:
                    continue  # the same view on another sheet
                seen.add(key)
                try:
                    res, ctx = _whole_view(prj, spec, sheets)
                except Exception:  # noqa: BLE001 - its sheet says what is wrong
                    continue
                box = res.drawing.bbox()
                if ctx is None or box is None:
                    continue
                layout._letter_sections([spec], [res], first)
                f = per_m / ctx.proj.k
                title = Drawing()
                cx = (box[0] + box[2]) / 2
                title.text("text", (cx, box[1] - 4.0), f"{res.title}\n1:{spec.scale} on the sheet", 5.0, valign="top")
                if right is None and spec.kind in ("plan", "site"):
                    o = np.asarray(ctx.to_view(np.zeros((1, 3))), float)[0]
                    d = -o * f
                else:
                    d = np.array([(0.0 if right is None else right) - box[0] * f, -box[1] * f])
                infos: dict = {}
                prims = []
                for p in (*res.drawing.prims, *title.prims):
                    g = _grown(p, f, d)
                    if g is None:
                        continue
                    if getattr(p, "dim", None) is not None:
                        g.dim = infos.setdefault(id(p.dim), g.dim)
                    prims.append(g)
                right = max(right if right is not None else -math.inf, box[2] * f + d[0]) + GAP * per_m
                out.append((prims, f, settings.dims()))
    return out
