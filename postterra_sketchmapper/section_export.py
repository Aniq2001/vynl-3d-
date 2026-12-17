"""The section cut as a drawing at true size: SVG or DXF (no Qt).

Everything the section plane cuts through gives its cut face, holes and all (``sheets/section.py`` finds them, as for
the drawing sheets); open surfaces, such as the ground, give a line. A standing section is drawn as seen looking at
the side that is kept, with heights up the paper (a height of 3 m in the design is y = 3 m in the drawing). A level
one is drawn as a plan, X to the right and Y up.

SVG: one path for each cut face, sizes in millimetres (the page is as wide as the cut really is).
DXF: closed polylines on the layer CUT, solid fills on CUT-FILL, open lines on CUT-LINES.
"""
from __future__ import annotations

import io
from dataclasses import dataclass, field
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import LineString
from shapely.geometry.polygon import orient

from . import export_nodes as en

UNITS = {"mm": 1000.0, "m": 1.0}  # drawing units in a metre
NO_SECTION = ("There is no section plane yet. Add one with View › Section plane › Add Section Plane…, "
              "then save the cut.")
MISSES = "The section plane doesn't cut through anything. Move it into the design, then save the cut."
_PAPER = 10.0  # sheets/section.py measures on paper: ten millimetres a metre, a drawing at 1:100


@dataclass
class SectionDrawing:
    """The cut in metres: x to the right, y up."""

    name: str
    faces: list = field(default_factory=list)  # (what was cut, shapely Polygon)
    lines: list = field(default_factory=list)  # (what was cut, (N, 2) points): cuts of open surfaces
    fill: str = "#262b33"

    def bounds(self) -> tuple:
        pts = [np.asarray(p.exterior.coords)[:, :2] for _n, p in self.faces] + [q for _n, q in self.lines]
        a = np.vstack(pts)
        return (*a.min(axis=0), *a.max(axis=0))


class _Paper:
    """Where a point of the plane goes on the paper (what sheets/section.py asks of a projection). k = 0: it leaves
    each cut face in one piece instead of parting thick walls from thin ones."""

    k = 0.0

    def __init__(self, right, up):
        self.right, self.up = right, up

    def to_view(self, p) -> np.ndarray:
        p = np.asarray(p, float).reshape(-1, 3)
        return np.column_stack([p @ self.right, p @ self.up]) * _PAPER


def plane_axes(normal) -> tuple:
    """(right, up) on the paper for a section plane whose kept side is the way *normal* points."""
    n = np.asarray(normal, float)
    n = n / np.linalg.norm(n)
    if abs(n[2]) > 0.999:  # level: a plan
        return np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    up = np.array([0.0, 0.0, 1.0]) - n[2] * n
    up = up / np.linalg.norm(up)
    right = np.cross(n, up)  # the viewer looks along n
    return right / np.linalg.norm(right), up


def cut_drawing(project, plane: dict | None = None) -> SectionDrawing:
    """The cut of *plane* (a row of project.section_planes; by default the one in use) through the visible design."""
    from .sheets import scene, section

    if plane is None:
        planes = list(project.section_planes)
        plane = project.section_plane or (planes[0] if planes else None)
    if plane is None:
        raise ValueError(NO_SECTION)
    origin, normal = np.asarray(plane["origin"], float), np.asarray(plane["normal"], float)
    paper = _Paper(*plane_axes(normal))
    out = SectionDrawing(str(plane.get("name") or "Section"), fill=str(project.section_fill_color))
    got = scene.gather(project)
    for it, solid in [(i, True) for i in got.items] + [(g, False) for g in got.ground]:
        res = section.cut([it], origin, normal, paper)
        edges = []
        for r in (res.regions if solid else []):
            p = affinity.scale(r.polygon, 1 / _PAPER, 1 / _PAPER, origin=(0, 0)).simplify(2e-5)
            for part in shapely.get_parts(p):
                if part.geom_type == "Polygon" and part.area > 1e-7:
                    out.faces.append((it.name, orient(part, 1.0)))
                    edges.append(part.boundary)
        near = shapely.union_all(edges).buffer(0.003) if edges else None
        for line in res.lines:
            if len(line) < 2 or (solid and np.allclose(line[0], line[-1])):
                continue  # a closed one is a cut face's outline already
            g = LineString(line / _PAPER).simplify(2e-5)
            for part in shapely.get_parts(g if near is None else g.difference(near)):
                if part.geom_type == "LineString" and part.length > 1e-4:
                    out.lines.append((it.name, np.asarray(part.coords)[:, :2]))
    if not out.faces and not out.lines:
        raise ValueError(MISSES)
    return out


def _num(v: float, places: int) -> str:
    s = f"{v:.{places}f}".rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _scale(unit: str) -> float:
    if unit not in UNITS:
        raise ValueError("The unit of the drawing is mm or m.")
    return UNITS[unit]


def write_svg(drawing: SectionDrawing, path, unit: str = "mm") -> Path:
    """The drawing as SVG. Numbers are in *unit*; the page is the cut's real size either way."""
    k = _scale(unit)
    x0, y0, x1, y1 = drawing.bounds()
    rim = max(x1 - x0, y1 - y0, 0.01) * 0.02
    x0, y0, x1, y1 = x0 - rim, y0 - rim, x1 + rim, y1 + rim
    places = 2 if unit == "mm" else 5
    stroke = _num(max(x1 - x0, y1 - y0) * k / 1000, places + 1)

    def d(pts, close: bool) -> str:
        # SVG's y goes down the page: the drawing is turned over, so it looks right and keeps its size
        rows = [f"{_num((x - x0) * k, places)} {_num((y1 - y) * k, places)}" for x, y in np.asarray(pts)[:, :2]]
        return "M" + "L".join(rows[:-1] if close else rows) + ("Z" if close else "")

    out = ['<?xml version="1.0" encoding="UTF-8"?>',
           f'<svg xmlns="http://www.w3.org/2000/svg" width="{_num((x1 - x0) * 1000, 2)}mm" '
           f'height="{_num((y1 - y0) * 1000, 2)}mm" viewBox="0 0 {_num((x1 - x0) * k, places)} '
           f'{_num((y1 - y0) * k, places)}">',
           f"<title>{_xml(drawing.name)}</title>",
           f'<g id="cut" fill={quoteattr(drawing.fill)} fill-rule="evenodd" stroke="#000000" stroke-width="{stroke}" '
           'stroke-linejoin="round">']
    for name, p in drawing.faces:
        rings = "".join(d(r.coords, True) for r in [p.exterior, *p.interiors])
        out.append(f'<path d="{rings}"><title>{_xml(name)}</title></path>')
    out.append("</g>")
    if drawing.lines:
        out.append(f'<g id="lines" fill="none" stroke="#000000" stroke-width="{stroke}" stroke-linejoin="round">')
        out += [f'<path d="{d(q, False)}"><title>{_xml(name)}</title></path>' for name, q in drawing.lines]
        out.append("</g>")
    out.append("</svg>")
    return en.write_whole(path, ("\n".join(out) + "\n").encode("utf-8", "replace"))


def _xml(s) -> str:
    """Text for XML: the control characters it can't hold are left out."""
    return escape("".join(ch for ch in str(s) if ch in "\t\n" or (ord(ch) >= 32 and ord(ch) not in (0xFFFE, 0xFFFF))))


def write_dxf(drawing: SectionDrawing, path, unit: str = "mm") -> Path:
    k = _scale(unit)
    try:
        import ezdxf
        from ezdxf import colors, units
    except ImportError as e:
        raise ValueError("Saving DXF needs the ezdxf package. Install it with:  python -m pip install ezdxf") from e
    doc = ezdxf.new("R2010", setup=True)
    doc.units = units.MM if unit == "mm" else units.M
    doc.header["$MEASUREMENT"] = 1
    rgb = tuple(int(drawing.fill.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    for name in ("CUT", "CUT-FILL", "CUT-LINES"):
        doc.layers.add(name, color=7)
    doc.layers.get("CUT-FILL").rgb = rgb
    msp = doc.modelspace()
    for _name, p in drawing.faces:
        rings = [[(float(x) * k, float(y) * k) for x, y in np.asarray(r.coords)[:-1, :2]]
                 for r in [p.exterior, *p.interiors]]
        hatch = msp.add_hatch(dxfattribs={"layer": "CUT-FILL", "true_color": colors.rgb2int(rgb)})
        hatch.paths.add_polyline_path(rings[0], is_closed=True, flags=1)  # 1: the outline; 16: a ring inside it
        for ring in rings[1:]:
            hatch.paths.add_polyline_path(ring, is_closed=True, flags=16)
        for ring in rings:
            msp.add_lwpolyline(ring, close=True, dxfattribs={"layer": "CUT"})
    for _name, q in drawing.lines:
        msp.add_lwpolyline([(float(x) * k, float(y) * k) for x, y in q], dxfattribs={"layer": "CUT-LINES"})
    buf = io.StringIO()
    doc.write(buf)
    return en.write_whole(path, buf.getvalue().encode(doc.output_encoding, "dxfreplace"))


def export_section(project, path, unit: str = "mm", plane: dict | None = None) -> SectionDrawing:
    """Save the section cut as *path* (.svg or .dxf), in *unit* ("mm" or "m"). Returns the drawing."""
    ext = Path(path).suffix.lower()
    if ext not in (".svg", ".dxf"):
        raise ValueError("The section cut can be saved as .svg or .dxf.")
    _scale(unit)
    drawing = cut_drawing(project, plane)
    (write_svg if ext == ".svg" else write_dxf)(drawing, path, unit)
    return drawing
