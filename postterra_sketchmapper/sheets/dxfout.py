"""Writes composed sheets to DXF: one paper-space layout per sheet at real size, one layer per line class (no Qt).

A composed sheet ("sd") has width and height (paper mm), drawing (a sheets.drawing.Drawing in paper mm, y up) and
warnings. DXF paper space is millimetres from the paper's bottom-left corner, as the drawing already is. Hidden lines
use the PT-HIDDEN line type, dashed as the PDF draws them (drawing.DASH, paper mm, $LTSCALE 1).
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import ezdxf
from ezdxf.enums import TextEntityAlignment

from .drawing import CLASSES, DASH, INK, LAYERS, LINE_PITCH, Fill, Line, Logo, Text

LINEWEIGHTS = {"cut": 50, "outline": 25, "detail": 13, "hidden": 13, "dim": 13, "text": 18, "hatch": 9, "sheet": 35}
_ALIGN = {"left": TextEntityAlignment.LEFT, "center": TextEntityAlignment.CENTER,
          "right": TextEntityAlignment.RIGHT}  # baseline alignments: the vertical offset is applied by the caller
_BAD_NAME = re.compile(r'[<>/\\":;?*|=`\x00-\x1f]')
HIDDEN_LTYPE = "PT-HIDDEN"


def _true_color(rgb):
    r, g, b = (int(v) for v in rgb)
    return (r << 16) | (g << 8) | b


def _attribs(cls, rgb) -> dict:
    a = {"layer": LAYERS[cls]}
    if tuple(rgb) != tuple(INK):  # black is the layer's own colour; anything else keeps its true colour
        a["true_color"] = _true_color(rgb)
    return a


def _layout_names(names, n) -> list[str]:
    out, seen = [], set()
    for i in range(n):
        base = _BAD_NAME.sub("_", str(names[i] if i < len(names) else "")).strip()[:200] or f"Sheet {i + 1}"
        if base.lower() == "model":
            base += " sheet"
        name, k = base, 2
        while name.lower() in seen:
            name = f"{base} ({k})"
            k += 1
        seen.add(name.lower())
        out.append(name)
    return out


def _new_doc():
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.MM
    doc.header["$LTSCALE"] = 1.0
    doc.header["$PSLTSCALE"] = 1  # paper space: dashes in paper mm
    on, off = DASH
    doc.linetypes.add(HIDDEN_LTYPE, pattern=[on + off, on, -off], description="Hidden __ __ __")
    for cls in CLASSES:
        lay = doc.layers.get(LAYERS[cls]) if LAYERS[cls] in doc.layers else doc.layers.add(LAYERS[cls])
        lay.dxf.color = 7
        lay.dxf.lineweight = LINEWEIGHTS[cls]
        if cls == "hidden":
            lay.dxf.linetype = HIDDEN_LTYPE
    doc.styles.get("Standard").dxf.font = "arial.ttf"
    return doc


def _text(lay, t: Text, text, pos, height):
    e = lay.add_text(text, height=height, rotation=t.angle, dxfattribs=_attribs(t.cls, t.rgb))
    e.set_placement((float(pos[0]), float(pos[1])), align=_ALIGN[t.align])
    return e


def _add_text(lay, t: Text):
    rows = t.text.split("\n")
    total = t.height * (1 + LINE_PITCH * (len(rows) - 1))
    y0 = {"bottom": 0.0, "middle": -total / 2, "top": -total}[t.valign]
    a = math.radians(t.angle)
    c, s = math.cos(a), math.sin(a)
    for i, row in enumerate(rows):
        dy = y0 + total - t.height - i * LINE_PITCH * t.height  # this line's baseline, in the text's own frame
        _text(lay, t, row, (t.pos[0] - s * dy, t.pos[1] + c * dy), t.height)


def _fill(lay, f: Fill):
    h = lay.add_hatch(dxfattribs=_attribs(f.cls, f.rgb))
    h.dxf.hatch_style = 0  # even-odd: a ring inside another is a hole
    for ring in f.rings:
        h.paths.add_polyline_path([(float(x), float(y)) for x, y in ring], is_closed=True)


def _add(lay, prim):
    if isinstance(prim, Line):
        lay.add_lwpolyline([(float(x), float(y)) for x, y in prim.pts], close=prim.closed,
                           dxfattribs=_attribs(prim.cls, prim.rgb))
    elif isinstance(prim, Fill):
        _fill(lay, prim)
    elif isinstance(prim, Text):
        _add_text(lay, prim)
    elif isinstance(prim, Logo):
        x0, y0, x1, y1 = prim.rect
        lay.add_lwpolyline([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], close=True, dxfattribs=_attribs("sheet", INK))
        h = abs(y1 - y0)
        e = lay.add_text("PostTerra", height=max(h * 0.3, 0.1), dxfattribs=_attribs("sheet", INK))
        e.set_placement(((x0 + x1) / 2, (y0 + y1) / 2), align=TextEntityAlignment.MIDDLE_CENTER)


def write_dxf(sds, names, path) -> Path:
    """One paper-space layout per composed sheet, named from names (made unique); the file is written to path."""
    path = Path(path)
    doc = _new_doc()
    sds = list(sds)
    layout_names = _layout_names(list(names), len(sds))
    for i, (sd, name) in enumerate(zip(sds, layout_names)):
        if i == 0:
            doc.layouts.rename("Layout1", name)
            lay = doc.layout(name)
        else:
            lay = doc.layouts.new(name)
        lay.page_setup(size=(float(sd.width), float(sd.height)), margins=(0, 0, 0, 0), units="mm")
        for prim in sd.drawing.prims:
            _add(lay, prim)
    if not sds:
        doc.layouts.rename("Layout1", "Sheet 1")
    doc.saveas(str(path))
    return path


def export_dxf(prj, sheets, path, project_name="", warnings: list | None = None) -> Path:
    """One layout per sheet (sections lettered across them); every sheet's warnings, each starting with its sheet's
    name, are added to *warnings* when it is given."""
    import postterra_sketchmapper.sheets  # noqa: F401  (registers the built-in views)
    from . import layout

    sheets = list(sheets)
    sds = layout.compose_all(prj, sheets, project_name, warnings)
    return write_dxf(sds, [s.name for s in sheets], path)


def write_dwg(sds, names, path, *, version: str | None = None, converter=None) -> Path:
    """Write composed sheets to a binary AutoCAD DWG at *path* via the local DWG converter."""
    import tempfile

    from .. import dwg

    out = Path(path)
    with tempfile.TemporaryDirectory(prefix="pt_sheet_dwg_") as tmp:
        tmp_dxf = Path(tmp) / "sheets.dxf"
        write_dxf(sds, names, tmp_dxf)
        return dwg.dxf_to_dwg(tmp_dxf, out, version=version or dwg.DEFAULT_VERSION, converter=converter)


def export_dwg(
    prj,
    sheets,
    path,
    project_name="",
    warnings: list | None = None,
    *,
    version: str | None = None,
    converter=None,
) -> Path:
    """Export drawing sheets to binary AutoCAD DWG (one layout per sheet)."""
    import postterra_sketchmapper.sheets  # noqa: F401  (registers the built-in views)
    from . import layout

    sheets = list(sheets)
    sds = layout.compose_all(prj, sheets, project_name, warnings)
    return write_dwg(sds, [s.name for s in sheets], path, version=version, converter=converter)
