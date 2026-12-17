"""Read AutoCAD DXF drawings: closed outlines (polylines, circles, shapes closed by separate lines) become building
footprints.

:func:`read_dxf` reads a drawing once (in drawing units, every layer); :func:`footprints` then turns the chosen
layers into footprints in metres:

* an outline inside another on the same layer is a courtyard (a hole), and one inside a courtyard a building again;
* the same outline drawn at two heights (the roof and base rings of a 3D outline file) is one building from the lower
  to the upper; an outline with a thickness (AutoCAD's extrusion) is a building that tall;
* outlines drawn at elevation 0 stand on the ground; others keep their elevation.

Needs the ezdxf package (``pip install ezdxf``); :func:`available` says whether it is there.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import shapely
from shapely.geometry import LineString, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import polygonize, unary_union

DEFAULT_COLOR = (120, 120, 120)  # layers the drawing uses but doesn't list
MAX_BLOCK_DEPTH = 8  # blocks inside blocks inside blocks…


def available() -> bool:
    try:
        import ezdxf  # noqa: F401
    except ImportError:
        return False
    return True


@dataclass
class DxfLayer:
    name: str
    color: tuple = DEFAULT_COLOR  # rgb
    visible: bool = True  # on and not frozen in the drawing
    shapes: int = 0  # closed outlines on it
    lines: int = 0  # open lines and arcs on it (they may close outlines together)
    others: int = 0  # faces, meshes, texts ... on it: only "everything as drawn" (dxf_all.py) takes them


@dataclass
class DxfShape:
    layer: str
    ring: np.ndarray  # (N, 2) in drawing units, without repeating the first point
    z: float = 0.0  # elevation, drawing units
    thickness: float = 0.0  # AutoCAD's extrusion height, drawing units


@dataclass
class DxfDrawing:
    path: str
    layers: dict = field(default_factory=dict)  # name -> DxfLayer
    shapes: list = field(default_factory=list)  # DxfShape
    segments: dict = field(default_factory=dict)  # layer -> [((x0, y0), (x1, y1), z)], from open lines and arcs
    unit_scale: float | None = None  # metres per drawing unit, None when the file doesn't say
    unit_name: str | None = None  # the drawing's unit ("millimetres"), None when the file doesn't say
    doc: object = field(default=None, repr=False, compare=False)  # the open ezdxf drawing, for dxf_all.py

    def outline_count(self, layers) -> int:
        """Closed outlines on *layers* (a quick count for choosing layers; lines that close shapes not included)."""
        return sum(self.layers[n].shapes for n in layers if n in self.layers)


@dataclass
class Footprint:
    polygon: Polygon  # metres, in the drawing's own (real-world) coordinates
    layer: str
    base_z: float | None = None  # metres; None stands on the ground
    height: float | None = None  # metres, when the drawing says (thickness, or roof and base outlines)


# ---------------------------------------------------------------------- reading
def read_dxf(path, *, converter=None) -> DxfDrawing:
    """Every closed outline and open line of the DXF or DWG drawing at *path* (blocks placed where they are inserted)."""
    import tempfile
    import ezdxf
    from ezdxf import recover, units

    path = Path(path)
    tmp_dir = None
    src = path
    try:
        if path.suffix.lower() == ".dwg":
            from . import dwg

            tmp_dir = tempfile.TemporaryDirectory(prefix="pt_dwg_in_")
            src = Path(tmp_dir.name) / "drawing.dxf"
            try:
                dwg.dwg_to_dxf(path, src, converter=converter)
            except dwg.DwgUnavailable:
                raise
            except (OSError, RuntimeError) as e:
                raise ValueError(f"Could not convert {path.name}: {e}") from e
        try:
            doc, _auditor = recover.readfile(str(src))
        except IOError as e:
            raise ValueError(f"Could not open {path.name}: {e}") from e
        except (ezdxf.DXFError, UnicodeDecodeError) as e:
            raise ValueError(f"{path.name} is not a DXF/DWG drawing AutoCAD could read ({e}).") from e
    finally:
        if tmp_dir is not None:
            tmp_dir.cleanup()
    drawing = DxfDrawing(path=str(path), doc=doc)
    code = int(doc.units or 0)
    if code:
        try:
            drawing.unit_scale = float(units.conversion_factor(code, units.M))
            drawing.unit_name = units.unit_name(code).lower().replace("meter", "metre")
        except Exception:  # a unit code ezdxf doesn't know
            drawing.unit_scale = drawing.unit_name = None
    table = {}
    for lay in doc.layers:
        table[lay.dxf.name.lower()] = lay
    for entity, layer in _walk(doc.modelspace(), None, 0):
        info = drawing.layers.get(layer)
        if info is None:
            info = drawing.layers[layer] = _layer_info(layer, table.get(layer.lower()))
        _add_entity(drawing, entity, info)
    return drawing


def _layer_info(name: str, lay) -> DxfLayer:
    if lay is None:
        return DxfLayer(name)
    from ezdxf import colors

    rgb = lay.rgb
    if rgb is None:
        aci = abs(int(lay.dxf.get("color", 7) or 7))
        rgb = colors.aci2rgb(aci) if 1 <= aci <= 255 and aci != 7 else DEFAULT_COLOR
    return DxfLayer(name, tuple(int(c) for c in rgb), visible=not (lay.is_off() or lay.is_frozen()))


def _walk(entities, insert_layer, depth):
    """(entity, layer) for every drawable entity, with blocks taken apart; entities on layer 0 inside a block take
    the layer of the block's insert, as in AutoCAD."""
    for e in entities:
        layer = e.dxf.get("layer", "0") or "0"
        if insert_layer is not None and layer == "0":
            layer = insert_layer
        if e.dxftype() == "INSERT":
            if depth < MAX_BLOCK_DEPTH:
                try:
                    parts = list(e.virtual_entities())
                except Exception:  # a block that can't be placed (e.g. a skewed scale): leave it out
                    continue
                yield from _walk(parts, layer, depth + 1)
            continue
        yield e, layer


# outlines and lines; 3D faces (and meshes) are surfaces of a 3D model, whose triangles are no building outlines
_PATH_TYPES = {"LINE", "ARC", "CIRCLE", "ELLIPSE", "SPLINE", "LWPOLYLINE", "POLYLINE", "SOLID", "TRACE"}


def _add_entity(drawing: DxfDrawing, e, info: DxfLayer) -> None:
    if e.dxftype() not in _PATH_TYPES:
        info.others += 1
        return
    from ezdxf import path as dxfpath

    try:
        p = dxfpath.make_path(e)
    except (TypeError, ValueError):  # polyface meshes and other shapes without an outline
        info.others += 1
        return
    if len(p) == 0:
        return
    pts = _flatten(p)
    if len(pts) < 2:
        return
    thickness = float(e.dxf.get("thickness", 0.0) or 0.0) if e.dxf.is_supported("thickness") else 0.0
    if p.is_closed:
        ring = _clean_ring(pts[:, :2])
        if ring is not None:
            drawing.shapes.append(DxfShape(info.name, ring, float(pts[:, 2].min()), thickness))
            info.shapes += 1
        return
    info.lines += 1
    segs = drawing.segments.setdefault(info.name, [])
    z = float(pts[:, 2].min())
    for a, b in zip(pts[:-1], pts[1:]):
        if abs(a[0] - b[0]) + abs(a[1] - b[1]) > 1e-9:  # vertical edges have no footprint
            segs.append(((float(a[0]), float(a[1])), (float(b[0]), float(b[1])), z))


def _flatten(p) -> np.ndarray:
    """The path as points, curves split finely enough that a circle's area is right to about 0.1 %."""
    cv = np.array([(v.x, v.y, v.z) for v in p.control_vertices()], float)
    size = float(np.ptp(cv[:, :2], axis=0).max()) if len(cv) else 0.0
    dist = max(size * 0.002, 1e-9)
    return np.array([(v.x, v.y, v.z) for v in p.flattening(dist, segments=16)], float)


def _clean_ring(xy: np.ndarray) -> np.ndarray | None:
    keep = [xy[0]]
    for q in xy[1:]:
        if np.abs(q - keep[-1]).sum() > 1e-9:
            keep.append(q)
    if len(keep) > 1 and np.abs(keep[0] - keep[-1]).sum() <= 1e-9:
        keep.pop()
    return np.array(keep, float) if len(keep) >= 3 else None


# ---------------------------------------------------------------------- outlines -> footprints
@dataclass
class _Ring:
    layer: str
    poly: Polygon  # no holes, metres
    low: float  # metres
    high: float  # metres (== low when the drawing gives no height)


def footprints(drawing: DxfDrawing, layers=None, unit_scale: float | None = 1.0,
               min_area: float = 1.0) -> list[Footprint]:
    """Building footprints from the outlines on *layers* (default: the layers that are on), in metres
    (*unit_scale* metres per drawing unit). Footprints under *min_area* m² (symbols, text boxes) are left out."""
    chosen = {n for n, lay in drawing.layers.items() if lay.visible} if layers is None else set(layers)
    s = float(unit_scale or 1.0)
    rings: list[_Ring] = []
    for sh in drawing.shapes:
        if sh.layer in chosen:
            z0, z1 = sorted((sh.z * s, (sh.z + sh.thickness) * s))
            for part in _valid_parts(Polygon(sh.ring * s)):
                rings.append(_Ring(sh.layer, Polygon(part.exterior), z0, z1))
    for layer, segs in drawing.segments.items():
        if layer in chosen and segs:
            lines = unary_union([LineString([(a[0] * s, a[1] * s), (b[0] * s, b[1] * s)]) for a, b, _z in segs])
            z = min(z for _a, _b, z in segs) * s
            for face in polygonize(lines):
                rings.append(_Ring(layer, Polygon(face.exterior), z, z))
    rings = _merge_same_outlines(rings)
    return _nest(rings, min_area)


def _valid_parts(poly: Polygon) -> list:
    if poly.is_valid:
        return [poly] if poly.area > 0 else []
    fixed = shapely.make_valid(poly)
    return [g for g in getattr(fixed, "geoms", [fixed]) if isinstance(g, Polygon) and g.area > 0]


def _ring_key(poly: Polygon) -> tuple:
    """The outline's corners to the millimetre, the same whichever corner it starts at or which way it runs."""
    xy = np.round(np.asarray(orient(poly, 1.0).exterior.coords)[:-1, :2], 3)
    start = min(range(len(xy)), key=lambda i: (xy[i][0], xy[i][1]))
    return tuple(map(tuple, np.roll(xy, -start, axis=0)))


def _merge_same_outlines(rings: list[_Ring]) -> list[_Ring]:
    """One ring per outline: copies at the same height drop out, and copies at different heights (roof and base)
    become one ring from the lowest to the highest."""
    groups: dict = {}
    for r in rings:
        groups.setdefault(_ring_key(r.poly), []).append(r)
    out = []
    for rs in groups.values():
        low = min(rs, key=lambda r: r.low)
        out.append(_Ring(low.layer, low.poly, low.low, max(r.high for r in rs)))
    return out


def _nest(rings: list[_Ring], min_area: float) -> list[Footprint]:
    """Even-odd nesting per layer: inside one outline is a courtyard, inside a courtyard a building again."""
    rings = sorted(rings, key=lambda r: -r.poly.area)
    n = len(rings)
    parent, depth = [None] * n, [0] * n
    if n:
        tree = shapely.STRtree([r.poly for r in rings])
        for i, r in enumerate(rings):
            best = None
            for j in tree.query(r.poly, predicate="within"):
                j = int(j)
                if j < i and rings[j].layer == r.layer and rings[j].poly.area > r.poly.area:
                    if best is None or rings[j].poly.area < rings[best].poly.area:
                        best = j
            parent[i] = best
            depth[i] = 0 if best is None else depth[best] + 1
    holes = {i: [] for i in range(n)}
    for i in range(n):
        if depth[i] % 2 == 1 and parent[i] is not None:
            holes[parent[i]].append(rings[i].poly.exterior.coords)
    out = []
    for i, r in enumerate(rings):
        if depth[i] % 2:
            continue
        height = r.high - r.low if r.high - r.low > 1e-6 else None
        base = None if abs(r.low) < 1e-9 else r.low
        for part in _valid_parts(Polygon(r.poly.exterior.coords, holes[i])):
            if part.area >= min_area:
                out.append(Footprint(orient(part, 1.0), r.layer, base, height))
    out.sort(key=lambda fp: (fp.layer, round(fp.polygon.bounds[1], 3), round(fp.polygon.bounds[0], 3)))
    return out
