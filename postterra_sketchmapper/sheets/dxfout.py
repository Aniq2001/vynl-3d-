"""Writes composed sheets to DXF: one paper-space layout per sheet at real size, one layer per line class (no Qt).

A composed sheet ("sd") has width and height (paper mm), drawing (a sheets.drawing.Drawing in paper mm, y up) and
warnings. DXF paper space is millimetres from the paper's bottom-left corner, as the drawing already is. Hidden lines
use the PT-HIDDEN line type, dashed as the PDF draws them (drawing.DASH, paper mm, $LTSCALE 1).

Asked for: dimensions as real DIMENSION entities, the plans, sections and elevations at their true size in model
space with the project's tags as layers (dxfmodel), and pictures as files in a folder beside the DXF (without it they
are left out). A 3D view set to a picture is drawn with its lines.
"""
from __future__ import annotations

import math
import re
from pathlib import Path

import ezdxf
import numpy as np
from ezdxf.enums import TextEntityAlignment
from ezdxf.lldxf.const import VALID_DXF_LINEWEIGHTS

from . import settings
from .drawing import CLASSES, DASH, INK, LAYERS, LINE_PITCH, Fill, Line, Logo, Picture, Text

LINEWEIGHTS = {"cut": 50, "outline": 25, "detail": 13, "hidden": 13, "dim": 13, "text": 18, "hatch": 9, "sheet": 35}
_ALIGN = {"left": TextEntityAlignment.LEFT, "center": TextEntityAlignment.CENTER,
          "right": TextEntityAlignment.RIGHT}  # baseline alignments: the vertical offset is applied by the caller
_BAD_NAME = re.compile(r'[<>/\\":;?*|=`\x00-\x1f]')
HIDDEN_LTYPE = "PT-HIDDEN"


def _true_color(rgb):
    r, g, b = (int(v) for v in rgb)
    return (r << 16) | (g << 8) | b


def _attribs(cls, rgb, layer=None) -> dict:
    a = {"layer": layer or LAYERS[cls]}
    if tuple(rgb) != tuple(INK):  # black is the layer's own colour; anything else keeps its true colour
        a["true_color"] = _true_color(rgb)
    return a


def _own_pen(lay, prim, a: dict, per_mm: float = 1.0) -> dict:
    """*a* with the line weight and the dashes a line has of its own."""
    if prim.weight is not None:
        a["lineweight"] = min(VALID_DXF_LINEWEIGHTS, key=lambda v: abs(v - prim.weight * 100.0))
    if prim.dash:
        name = "PT-DASH-" + "-".join(f"{v:g}" for v in prim.dash).replace(".", "_")
        doc = lay.doc
        if name not in doc.linetypes:
            signed = [v if i % 2 == 0 else -v for i, v in enumerate(prim.dash)]
            doc.linetypes.add(name, pattern=[sum(prim.dash), *signed], description=name)
        a["linetype"] = name
        if per_mm != 1.0:
            a["ltscale"] = per_mm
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


def _text(lay, t: Text, text, pos, height, layer=None):
    e = lay.add_text(text, height=height, rotation=t.angle, dxfattribs=_attribs(t.cls, t.rgb, layer))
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


def _fill(lay, f: Fill, layer=None):
    h = lay.add_hatch(dxfattribs=_attribs(f.cls, f.rgb, layer))
    h.dxf.hatch_style = 0  # even-odd: a ring inside another is a hole
    for ring in f.rings:
        h.paths.add_polyline_path([(float(x), float(y)) for x, y in ring], is_closed=True)


def _add(lay, prim):
    if isinstance(prim, Line):
        lay.add_lwpolyline([(float(x), float(y)) for x, y in prim.pts], close=prim.closed,
                           dxfattribs=_own_pen(lay, prim, _attribs(prim.cls, prim.rgb)))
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


def _add_all(lay, prims, real_dims: bool, per_mm: float = 1.0, layer_of=None) -> None:
    """The primitives, with one DIMENSION for all that draw one dimension when real_dims."""
    from .dxfmodel import dimension

    done: dict = {}  # id of a DimInfo -> whether it became a DIMENSION
    for prim in prims:
        info = getattr(prim, "dim", None)
        if real_dims and info is not None:
            if id(info) not in done:
                done[id(info)] = dimension(lay, info, {"layer": LAYERS["dim"]}, per_mm)
            if done[id(info)]:
                continue
        if layer_of is None:
            _add(lay, prim)
        else:
            _add_true(lay, prim, per_mm, layer_of)


def _add_true(lay, prim, per_mm: float, layer_of) -> None:
    """A primitive in model space: on its tag's layer, looking as its line class does."""
    layer = layer_of(prim.tag) if prim.tag is not None else None
    if isinstance(prim, Line):
        a = _attribs(prim.cls, prim.rgb, layer)
        if layer is not None:
            a["lineweight"] = LINEWEIGHTS[prim.cls]
        if prim.cls == "hidden":
            a.update(linetype=HIDDEN_LTYPE, ltscale=per_mm)
        _own_pen(lay, prim, a, per_mm)
        lay.add_lwpolyline([(float(x), float(y)) for x, y in prim.pts], close=prim.closed, dxfattribs=a)
    elif isinstance(prim, Fill):
        _fill(lay, prim, layer)
    else:
        _add(lay, prim)


def _tag_layers(doc, prj):
    """layer_of(tag): the DXF layer of one of the project's tags, made on first use in the tag's colour."""
    colours = {lay.name: getattr(lay, "color", None) for lay in getattr(prj, "layers", ()) or ()}
    made: dict = {}

    def layer_of(tag):
        tag = str(tag)
        if tag not in made:
            name = _BAD_NAME.sub("_", tag).strip()[:200] or "Untagged"
            if name not in doc.layers:
                lay = doc.layers.add(name)
                c = colours.get(tag)
                if c is not None and len(tuple(c)) >= 3:
                    lay.rgb = tuple(int(v) for v in tuple(c)[:3])
            made[tag] = name
        return made[tag]

    return layer_of


def _put_pictures(doc, lay, prims, path: Path, made: dict) -> None:
    """The sheet's pictures as IMAGE entities; each is saved once, as a PNG in the folder "<file> pictures"."""
    from PIL import Image

    for p in prims:
        if not isinstance(p, Picture):
            continue
        a = np.asarray(p.image, np.uint8)
        if id(p.image) not in made:
            folder = path.with_name(f"{path.stem} pictures")
            folder.mkdir(parents=True, exist_ok=True)
            f = folder / f"picture {len(made) + 1}.png"
            Image.fromarray(a).save(f, "PNG")
            name = f"{folder.name}/{f.name}"
            made[id(p.image)] = (doc.add_image_def(name, (a.shape[1], a.shape[0])), p.image)
        x0, y0, x1, y1 = p.rect
        lay.add_image(made[id(p.image)][0], insert=tuple(p.corners()[0]), size_in_units=(x1 - x0, y1 - y0),
                      rotation=p.angle, dxfattribs={"layer": LAYERS["sheet"]})


def write_dxf(sds, names, path, real_dims: bool = False, model=None, pictures: bool = False) -> Path:
    """One paper-space layout per composed sheet, named from names (made unique); the file is written to path.
    *model*: (project, sheets, "m" or "mm") draws the sheets' views at true size in model space as well. *pictures*:
    the pictures too, as files in a folder beside it."""
    path = Path(path)
    doc = _new_doc()
    made: dict = {}
    sds = list(sds)
    layout_names = _layout_names(list(names), len(sds))
    for i, (sd, name) in enumerate(zip(sds, layout_names)):
        if i == 0:
            doc.layouts.rename("Layout1", name)
            lay = doc.layout(name)
        else:
            lay = doc.layouts.new(name)
        lay.page_setup(size=(float(sd.width), float(sd.height)), margins=(0, 0, 0, 0), units="mm")
        with settings.use(dims=getattr(sd, "dims", None) or settings.DimStyle()):
            if pictures:
                _put_pictures(doc, lay, sd.drawing.prims, path, made)
            _add_all(lay, sd.drawing.prims, real_dims)
    if not sds:
        doc.layouts.rename("Layout1", "Sheet 1")
    if model is not None:
        from . import dxfmodel

        prj, sheets, unit = model
        doc.header["$INSUNITS"] = dxfmodel.UNITS[unit][2]
        layer_of, msp = _tag_layers(doc, prj), doc.modelspace()
        for prims, per_mm, style in dxfmodel.true_size(prj, sheets, unit):
            with settings.use(dims=style):
                _add_all(msp, prims, real_dims, per_mm, layer_of)
    doc.saveas(str(path))
    return path


def _composed(prj, sheets, project_name, warnings, pictures=False, path=None):
    from . import layout

    with settings.use(lines_only=True):
        sds = layout.compose_all(prj, sheets, project_name, warnings)
    if warnings is not None and any(isinstance(p, Picture) for sd in sds for p in sd.drawing.prims):
        warnings.append(f"The pictures are in the folder “{Path(path).stem} pictures” beside the DXF: keep them "
                        "together." if pictures else
                        "Pictures and logos are not part of a DXF or DWG file: use PDF to keep them.")
    return sds


def export_dxf(prj, sheets, path, project_name="", warnings: list | None = None, real_dims: bool = False,
               model_unit: str | None = None, pictures: bool = False) -> Path:
    """One layout per sheet (sections lettered across them); every sheet's warnings, each starting with its sheet's
    name, are added to *warnings* when it is given. *real_dims*: dimensions as DIMENSION entities. *model_unit*
    ("m" or "mm"): the plans, sections and elevations at true size in model space too. *pictures*: the pictures as
    files in a folder beside it."""
    import postterra_sketchmapper.sheets  # noqa: F401  (registers the built-in views)

    sheets = list(sheets)
    sds = _composed(prj, sheets, project_name, warnings, pictures, path)
    return write_dxf(sds, [s.name for s in sheets], path, real_dims,
                     None if model_unit is None else (prj, sheets, model_unit), pictures)


def write_dwg(sds, names, path, *, version: str | None = None, converter=None, real_dims=False, model=None) -> Path:
    """Write composed sheets to a binary AutoCAD DWG at *path* via the local DWG converter."""
    import tempfile

    from .. import dwg

    out = Path(path)
    with tempfile.TemporaryDirectory(prefix="pt_sheet_dwg_") as tmp:
        tmp_dxf = Path(tmp) / "sheets.dxf"
        write_dxf(sds, names, tmp_dxf, real_dims, model)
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
    real_dims: bool = False,
    model_unit: str | None = None,
) -> Path:
    """Export drawing sheets to binary AutoCAD DWG (one layout per sheet)."""
    import postterra_sketchmapper.sheets  # noqa: F401  (registers the built-in views)

    sheets = list(sheets)
    sds = _composed(prj, sheets, project_name, warnings)
    return write_dwg(sds, [s.name for s in sheets], path, version=version, converter=converter, real_dims=real_dims,
                     model=None if model_unit is None else (prj, sheets, model_unit))
