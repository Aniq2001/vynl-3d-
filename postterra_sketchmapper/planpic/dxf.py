"""Write a :class:`~postterra_sketchmapper.planpic.model.Plan` to a layered AutoCAD R2010 DXF in metres.

Every coordinate passes through :meth:`Plan.to_metres` (x right, y up, lower-left at the origin). Layers follow CAD
conventions:

* ``WALLS`` (ACI 7, 0.50 mm): closed wall-mass polylines (outer rings and holes) plus an even-odd SOLID hatch.
* ``WALL-AXES`` (ACI 8, CENTER linetype): one centre line per wall.
* ``DOORS`` (ACI 3): open leaf line at 90° and swing arc (two each when wider than 1.2 m), swinging into the room
  (away from outside, or into the larger adjacent room for inner doors).
* ``WINDOWS`` (ACI 5): three parallel lines (both wall faces and glass centre) plus two jamb lines.
* ``ROOMS`` (ACI 4): one closed outline polyline per room.
* ``TEXT`` (ACI 7, Standard style with ``arial.ttf``): room name (0.25 m) above and ``"12.34 m²"`` (0.18 m) below at
  each room's label point, ``MIDDLE_CENTER``.

No Qt here.
"""
from __future__ import annotations

import math
from pathlib import Path

import ezdxf
from ezdxf.enums import TextEntityAlignment
from shapely.geometry import Point, Polygon

from .model import Opening, Plan, Room, _polys

LAYERS: dict[str, int] = {
    "WALLS": 7,
    "WALL-AXES": 8,
    "DOORS": 3,
    "WINDOWS": 5,
    "ROOMS": 4,
    "TEXT": 7,
}

WALL_LINEWEIGHT = 50  # 0.50 mm in hundredths of a millimetre
DOUBLE_DOOR_M = 1.2   # doors strictly wider than this get two leaves and two 90-degree swing arcs
NAME_HEIGHT_M = 0.25
AREA_HEIGHT_M = 0.18
NAME_OFFSET_M = 0.16
AREA_OFFSET_M = 0.15


class _Extents:
    """Running 2D bounding box in metres, used to zoom the initial modelspace viewport."""

    __slots__ = ("min_x", "min_y", "max_x", "max_y", "empty")

    def __init__(self) -> None:
        self.min_x = math.inf
        self.min_y = math.inf
        self.max_x = -math.inf
        self.max_y = -math.inf
        self.empty = True

    def add(self, pt: tuple[float, float]) -> None:
        x, y = pt
        if x < self.min_x:
            self.min_x = x
        if x > self.max_x:
            self.max_x = x
        if y < self.min_y:
            self.min_y = y
        if y > self.max_y:
            self.max_y = y
        self.empty = False

    def add_many(self, pts: list[tuple[float, float]]) -> None:
        for pt in pts:
            self.add(pt)


def _ring_metres(plan: Plan, coords) -> list[tuple[float, float]]:
    """Transform a shapely ring into a clean list of distinct metre vertices (without repeating the first point)."""
    pts: list[tuple[float, float]] = []
    for c in coords:
        p = plan.to_metres(float(c[0]), float(c[1]))
        if not pts or abs(p[0] - pts[-1][0]) + abs(p[1] - pts[-1][1]) > 1e-9:
            pts.append(p)
    if len(pts) > 1 and abs(pts[0][0] - pts[-1][0]) + abs(pts[0][1] - pts[-1][1]) <= 1e-9:
        pts.pop()
    return pts


def _add_walls(msp, plan: Plan, extents: _Extents) -> None:
    mass = plan.wall_mass()
    hatch_rings: list[list[tuple[float, float]]] = []
    for poly in _polys(mass):
        ext = _ring_metres(plan, poly.exterior.coords)
        if len(ext) < 3:
            continue
        msp.add_lwpolyline(ext, close=True, dxfattribs={"layer": "WALLS"})
        hatch_rings.append(ext)
        extents.add_many(ext)
        for hole in poly.interiors:
            hpts = _ring_metres(plan, hole.coords)
            if len(hpts) >= 3:
                msp.add_lwpolyline(hpts, close=True, dxfattribs={"layer": "WALLS"})
                hatch_rings.append(hpts)
                extents.add_many(hpts)

    if hatch_rings:
        hatch = msp.add_hatch(color=ezdxf.const.BYLAYER, dxfattribs={"layer": "WALLS"})
        hatch.dxf.hatch_style = 0  # even-odd: inner rings punch holes in outer rings
        for ring in hatch_rings:
            hatch.paths.add_polyline_path(ring, is_closed=True)


def _add_wall_axes(msp, plan: Plan, extents: _Extents) -> None:
    for w in plan.walls:
        p0 = plan.to_metres(w.x0, w.y0)
        p1 = plan.to_metres(w.x1, w.y1)
        msp.add_line(p0, p1, dxfattribs={"layer": "WALL-AXES"})
        extents.add(p0)
        extents.add(p1)


def _room_on_side(plan: Plan, op: Opening, sign_px: int) -> Room | None:
    """The room immediately on side ``sign_px`` (-1 or +1) of ``op`` in straightened-picture pixels, or None."""
    mx = 0.5 * (op.x0 + op.x1)
    my = 0.5 * (op.y0 + op.y1)
    half_t = 0.5 * op.thickness
    probes = (
        half_t + max(1.0, 0.25 * op.thickness),
        half_t + max(2.0, op.thickness),
    )
    for d in probes:
        pt = Point(mx, my + sign_px * d) if op.horizontal else Point(mx + sign_px * d, my)
        hits = [r for r in plan.rooms if r.polygon.covers(pt)]
        if hits:
            return max(hits, key=lambda r: r.polygon.area)
    return None


def _side_is_outside(plan: Plan, op: Opening, sign_px: int) -> bool:
    """True when probing outward from ``op`` in direction ``sign_px`` lands in ``plan.outside`` (or off-image)."""
    if plan.outside is None:
        return False
    h, w = plan.outside.shape
    mx = 0.5 * (op.x0 + op.x1)
    my = 0.5 * (op.y0 + op.y1)
    d = 0.5 * op.thickness + max(2.0, 1.5 * max(plan.thickness, op.thickness, 1.0))
    px = int(round(mx)) if op.horizontal else int(round(mx + sign_px * d))
    py = int(round(my + sign_px * d)) if op.horizontal else int(round(my))
    if px < 0 or px >= w or py < 0 or py >= h:
        return True
    return bool(plan.outside[py, px])


def _door_swing_sign_px(plan: Plan, op: Opening) -> int:
    """Choose which side of ``op`` (-1 or +1 in picture pixels) the door swings into.

    Swings into the room (away from outside); for inner doors between two rooms, swings into the larger room.
    """
    r_neg = _room_on_side(plan, op, -1)
    r_pos = _room_on_side(plan, op, +1)

    if r_neg is not None and r_pos is None:
        return -1
    if r_pos is not None and r_neg is None:
        return +1
    if r_neg is not None and r_pos is not None:
        if op.exterior:
            out_neg = _side_is_outside(plan, op, -1)
            out_pos = _side_is_outside(plan, op, +1)
            if out_neg != out_pos:
                return +1 if out_neg else -1
        return +1 if plan.room_area_m2(r_pos) > plan.room_area_m2(r_neg) else -1

    # Fallback when no rooms are adjacent (e.g. partial plans without rooms): stay away from outside.
    out_neg = _side_is_outside(plan, op, -1)
    out_pos = _side_is_outside(plan, op, +1)
    if out_neg != out_pos:
        return +1 if out_neg else -1
    return -1 if op.horizontal else +1


def _add_door_leaf(
    msp,
    hinge: tuple[float, float],
    closed_dir: tuple[float, float],
    open_dir: tuple[float, float],
    radius: float,
    extents: _Extents,
) -> None:
    """Draw one door leaf (open at 90 degrees along ``open_dir``) and its 90-degree CCW swing arc."""
    tip = (hinge[0] + radius * open_dir[0], hinge[1] + radius * open_dir[1])
    closed_end = (hinge[0] + radius * closed_dir[0], hinge[1] + radius * closed_dir[1])
    msp.add_line(hinge, tip, dxfattribs={"layer": "DOORS"})

    ang_closed = math.degrees(math.atan2(closed_dir[1], closed_dir[0])) % 360.0
    ang_open = math.degrees(math.atan2(open_dir[1], open_dir[0])) % 360.0
    cross = closed_dir[0] * open_dir[1] - closed_dir[1] * open_dir[0]
    if cross > 0.0:
        start_angle = ang_closed
        end_angle = (ang_closed + 90.0) % 360.0
    else:
        start_angle = ang_open
        end_angle = (ang_open + 90.0) % 360.0

    msp.add_arc(
        center=hinge,
        radius=radius,
        start_angle=start_angle,
        end_angle=end_angle,
        dxfattribs={"layer": "DOORS"},
    )
    extents.add(hinge)
    extents.add(tip)
    extents.add(closed_end)


def _add_door(msp, plan: Plan, op: Opening, extents: _Extents) -> None:
    sign_px = _door_swing_sign_px(plan, op)
    half_t = 0.5 * op.thickness
    if op.horizontal:
        y_face = op.y0 + sign_px * half_t
        p0 = plan.to_metres(min(op.x0, op.x1), y_face)
        p1 = plan.to_metres(max(op.x0, op.x1), y_face)
        width_m = abs(p1[0] - p0[0])
        u = (1.0, 0.0)
        n = (0.0, -float(sign_px))  # pixel y-down flips to DXF y-up
    else:
        x_face = op.x0 + sign_px * half_t
        p0 = plan.to_metres(x_face, max(op.y0, op.y1))  # larger pixel y = smaller DXF y
        p1 = plan.to_metres(x_face, min(op.y0, op.y1))  # smaller pixel y = larger DXF y
        width_m = abs(p1[1] - p0[1])
        u = (0.0, 1.0)
        n = (float(sign_px), 0.0)

    if width_m <= 1e-9:
        return
    if width_m > DOUBLE_DOOR_M:
        r = 0.5 * width_m
        _add_door_leaf(msp, p0, u, n, r, extents)
        _add_door_leaf(msp, p1, (-u[0], -u[1]), n, r, extents)
    else:
        _add_door_leaf(msp, p0, u, n, width_m, extents)


def _add_window(msp, plan: Plan, op: Opening, extents: _Extents) -> None:
    half_t = 0.5 * op.thickness
    if op.horizontal:
        x0, x1 = min(op.x0, op.x1), max(op.x0, op.x1)
        y = op.y0
        segs = (
            ((x0, y - half_t), (x1, y - half_t)),
            ((x0, y), (x1, y)),
            ((x0, y + half_t), (x1, y + half_t)),
            ((x0, y - half_t), (x0, y + half_t)),
            ((x1, y - half_t), (x1, y + half_t)),
        )
    else:
        y0, y1 = min(op.y0, op.y1), max(op.y0, op.y1)
        x = op.x0
        segs = (
            ((x - half_t, y0), (x - half_t, y1)),
            ((x, y0), (x, y1)),
            ((x + half_t, y0), (x + half_t, y1)),
            ((x - half_t, y0), (x + half_t, y0)),
            ((x - half_t, y1), (x + half_t, y1)),
        )

    for a, b in segs:
        p0 = plan.to_metres(a[0], a[1])
        p1 = plan.to_metres(b[0], b[1])
        msp.add_line(p0, p1, dxfattribs={"layer": "WINDOWS"})
        extents.add(p0)
        extents.add(p1)


def _add_rooms_and_text(msp, plan: Plan, extents: _Extents) -> None:
    for room in plan.rooms:
        ext = _ring_metres(plan, room.polygon.exterior.coords)
        if len(ext) >= 3:
            msp.add_lwpolyline(ext, close=True, dxfattribs={"layer": "ROOMS"})
            extents.add_many(ext)

        holes_m = [_ring_metres(plan, h.coords) for h in room.polygon.interiors]
        holes_m = [h for h in holes_m if len(h) >= 3]
        room_poly_m = Polygon(ext, holes_m) if len(ext) >= 3 else Polygon()

        lx, ly = plan.to_metres(*room.label_point())
        dy_up = NAME_OFFSET_M
        dy_down = AREA_OFFSET_M
        if not room_poly_m.is_empty:
            if not (room_poly_m.covers(Point(lx, ly + dy_up)) and room_poly_m.covers(Point(lx, ly - dy_down))):
                margin = Point(lx, ly).distance(room_poly_m.boundary)
                dy_up = min(NAME_OFFSET_M, 0.5 * margin)
                dy_down = min(AREA_OFFSET_M, 0.5 * margin)

        t_name = msp.add_text(
            room.name,
            height=NAME_HEIGHT_M,
            dxfattribs={"layer": "TEXT", "style": "Standard"},
        )
        t_name.set_placement((lx, ly + dy_up), align=TextEntityAlignment.MIDDLE_CENTER)

        area_text = f"{plan.room_area_m2(room):.2f} m²"
        t_area = msp.add_text(
            area_text,
            height=AREA_HEIGHT_M,
            dxfattribs={"layer": "TEXT", "style": "Standard"},
        )
        t_area.set_placement((lx, ly - dy_down), align=TextEntityAlignment.MIDDLE_CENTER)

        extents.add((lx, ly + dy_up))
        extents.add((lx, ly - dy_down))


def plan_document(plan: Plan) -> ezdxf.document.Drawing:
    """Build an AutoCAD R2010 DXF drawing in metres for ``plan``."""
    doc = ezdxf.new("R2010", setup=True)
    doc.units = ezdxf.units.M
    doc.header["$INSUNITS"] = 6
    doc.header["$MEASUREMENT"] = 1
    doc.styles.get("Standard").dxf.font = "arial.ttf"

    for name, color in LAYERS.items():
        lay = doc.layers.get(name) if name in doc.layers else doc.layers.add(name)
        lay.dxf.color = color
        if name == "WALLS":
            lay.dxf.lineweight = WALL_LINEWEIGHT
        elif name == "WALL-AXES":
            lay.dxf.linetype = "CENTER"

    msp = doc.modelspace()
    extents = _Extents()

    _add_walls(msp, plan, extents)
    _add_wall_axes(msp, plan, extents)
    for op in plan.openings:
        if op.kind == "door":
            _add_door(msp, plan, op, extents)
        else:
            _add_window(msp, plan, op, extents)
    _add_rooms_and_text(msp, plan, extents)

    if extents.empty:
        doc.set_modelspace_vport(10.0, center=(0.0, 0.0))
    else:
        cx = 0.5 * (extents.min_x + extents.max_x)
        cy = 0.5 * (extents.min_y + extents.max_y)
        span = max(extents.max_y - extents.min_y, extents.max_x - extents.min_x, 1.0)
        doc.set_modelspace_vport(span * 1.15, center=(cx, cy))

    return doc


def write_dxf(plan: Plan, path: str | Path) -> Path:
    """Write ``plan`` to a DXF file at ``path`` and return its :class:`~pathlib.Path`."""
    out = Path(path)
    doc = plan_document(plan)
    doc.saveas(str(out))
    return out


def write_dwg(
    plan: Plan,
    path: str | Path,
    *,
    version: str | None = None,
    converter=None,
) -> Path:
    """Write ``plan`` to a binary AutoCAD DWG file at ``path`` via the local DWG converter."""
    import tempfile

    from .. import dwg

    out = Path(path)
    with tempfile.TemporaryDirectory(prefix="pt_plan_dwg_") as tmp:
        tmp_dxf = Path(tmp) / "floorplan.dxf"
        write_dxf(plan, tmp_dxf)
        return dwg.dxf_to_dwg(tmp_dxf, out, version=version or dwg.DEFAULT_VERSION, converter=converter)
