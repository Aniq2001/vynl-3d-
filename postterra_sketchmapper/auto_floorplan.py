"""Zero-AI Automatic Floor Plan Generator for PostTerra SketchMapper.

100% offline, deterministic, undo-safe procedural floor plan layouts producing real
editable :class:`~postterra_sketchmapper.rooms.Room` geometry with shared wall centre
lines, labeled rooms, multi-storey stacking, and real cut-through doors & windows
from ``designs.py``.

Supports two workflows:
1. **Standalone generation**: choose an architectural preset (3-Bed Bungalow,
   2-Bed Terrace, Studio, Office Suite, Shop / Retail), target width × depth, wall
   height, and storeys (1-3). Automatically shifts clear of existing rooms.
2. **Partition a selected building**: fits the room layout directly inside a
   selected building's footprint and base elevation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from . import designs as ds
from . import rectpoly as rp
from . import room_ops
from . import rooms as rm

PRESETS: dict[str, dict] = {
    "3-Bed Bungalow": {
        "key": "bungalow_3bed",
        "width_m": 12.0,
        "depth_m": 10.0,
        "entry_door": "door_double",
        "front_window": "window_casement",
    },
    "2-Bed Terrace": {
        "key": "terrace_2bed",
        "width_m": 7.0,
        "depth_m": 12.0,
        "entry_door": "door_panel",
        "front_window": "window_casement",
    },
    "Studio": {
        "key": "studio",
        "width_m": 6.5,
        "depth_m": 5.5,
        "entry_door": "door_panel",
        "front_window": "window_casement",
    },
    "Office Suite": {
        "key": "office",
        "width_m": 12.0,
        "depth_m": 9.0,
        "entry_door": "door_glass",
        "front_window": "window_picture",
    },
    "Shop / Retail": {
        "key": "shop",
        "width_m": 7.0,
        "depth_m": 14.0,
        "entry_door": "door_glass",
        "front_window": "window_shop",
    },
}

DEFAULT_PRESET = "3-Bed Bungalow"
DEFAULT_WALL_HEIGHT = 3.0
DEFAULT_WALL_THICKNESS = 0.15
FLOOR_SLAB_GAP = 0.15
CLEAR_GAP_M = 1.5


@dataclass(frozen=True)
class RoomSpec:
    """One rectangular room box in local floor-plan coordinates (metres, centre-lines)."""
    name: str
    x0: float
    y0: float
    x1: float
    y1: float
    kind: str  # "living", "bedroom", "bath", "kitchen", "hall", "office", "shop", "storage"
    is_entry: bool = False


@dataclass
class FloorPlanResult:
    """Summary returned after adding an auto-generated floor plan to a Project."""
    preset: str
    width_m: float
    depth_m: float
    floors: int
    room_ids: list[int]
    room_names: list[str]
    doors: int
    windows: int
    total_area_m2: float


def _q(v: float) -> float:
    """Round centre-line coordinates to 1 cm so touching rooms share exact edges."""
    return round(float(v), 2)


def _layout_specs(preset_name: str, W: float, D: float, floor_idx: int = 0) -> list[RoomSpec]:
    """Return a clean, non-overlapping partition of [0, W] x [0, D] for *preset_name* and storey *floor_idx*."""
    W = max(4.5, _q(W))
    D = max(4.0, _q(D))
    info = PRESETS.get(preset_name, PRESETS[DEFAULT_PRESET])
    key = info["key"]

    # Upper floors of multi-storey residential/commercial buildings get an upper bedroom/office layout
    if floor_idx > 0:
        if key in ("office", "shop"):
            y_mid = _q(D * 0.45)
            x_left = _q(W * 0.42)
            x_right = _q(W * 0.72)
            return [
                RoomSpec("Upper Hall", 0.0, 0.0, W, y_mid, "hall"),
                RoomSpec("Office 1", 0.0, y_mid, x_left, D, "office"),
                RoomSpec("Meeting Room", x_left, y_mid, x_right, D, "office"),
                RoomSpec("Restroom", x_right, y_mid, W, D, "bath"),
            ]
        # Residential upper storey: Family Hall + Master Suite + Bedroom + Bathroom
        y_hall = _q(D * 0.42)
        x_m = _q(W * 0.48)
        x_b = _q(W * 0.78)
        return [
            RoomSpec("Family Hall", 0.0, 0.0, x_m, y_hall, "living"),
            RoomSpec("Study", x_m, 0.0, W, y_hall, "office"),
            RoomSpec("Master Bedroom", 0.0, y_hall, x_m, D, "bedroom"),
            RoomSpec("Bedroom", x_m, y_hall, x_b, D, "bedroom"),
            RoomSpec("Bathroom", x_b, y_hall, W, D, "bath"),
        ]

    if key == "studio":
        # Compact studio: Living/Sleep across front-left, Kitchenette back-left, Bathroom right
        x_split = _q(W * 0.66)
        y_bath = _q(D * 0.48)
        return [
            RoomSpec("Living & Studio", 0.0, 0.0, x_split, D, "living", is_entry=True),
            RoomSpec("Kitchenette", x_split, 0.0, W, y_bath, "kitchen"),
            RoomSpec("Bathroom", x_split, y_bath, W, D, "bath"),
        ]

    if key == "terrace_2bed":
        # Classic 2-bedroom terrace (front south y=0 -> back north y=D):
        # Front: Living Room (full width)
        # Middle: Dining + Hallway (left) | Bedroom 2 (right)
        # Back: Kitchen (left) | Bathroom (mid-right) | Master Bedroom (right) -> clean 2-col or 3-row grid
        y1 = _q(D * 0.36)
        y2 = _q(D * 0.68)
        x_cor = _q(W * 0.46)
        x_bath = _q(W * 0.44)
        return [
            RoomSpec("Living Room", 0.0, 0.0, W, y1, "living", is_entry=True),
            RoomSpec("Dining & Hall", 0.0, y1, x_cor, y2, "hall"),
            RoomSpec("Bedroom 2", x_cor, y1, W, y2, "bedroom"),
            RoomSpec("Kitchen", 0.0, y2, x_bath, D, "kitchen"),
            RoomSpec("Master Bedroom", x_bath, y2, W, _q(y2 + (D - y2) * 0.62), "bedroom"),
            RoomSpec("Bathroom", x_bath, _q(y2 + (D - y2) * 0.62), W, D, "bath"),
        ]

    if key == "office":
        # Front: Reception (left) + Conference Room (right)
        # Middle/Back: Open Workspace (left) + Manager Office (top-right) + Pantry & Restroom (mid/top-right)
        y1 = _q(D * 0.36)
        y2 = _q(D * 0.68)
        x1 = _q(W * 0.58)
        x_rec = _q(W * 0.42)
        return [
            RoomSpec("Reception", 0.0, 0.0, x_rec, y1, "hall", is_entry=True),
            RoomSpec("Conference Room", x_rec, 0.0, W, y1, "office"),
            RoomSpec("Open Workspace", 0.0, y1, x1, D, "living"),
            RoomSpec("Manager Office", x1, y1, W, y2, "office"),
            RoomSpec("Pantry", x1, y2, _q(x1 + (W - x1) * 0.56), D, "kitchen"),
            RoomSpec("Restroom", _q(x1 + (W - x1) * 0.56), y2, W, D, "bath"),
        ]

    if key == "shop":
        # Retail shophouse: wide Shopfront in front, Back Office + Storage + Restroom behind
        y1 = _q(D * 0.58)
        y2 = _q(D * 0.80)
        x_mid = _q(W * 0.56)
        return [
            RoomSpec("Main Shopfront", 0.0, 0.0, W, y1, "shop", is_entry=True),
            RoomSpec("Back Office", 0.0, y1, x_mid, y2, "office"),
            RoomSpec("Storage", x_mid, y1, W, D, "storage"),
            RoomSpec("Restroom", 0.0, y2, x_mid, D, "bath"),
        ]

    # Default: 3-Bed Bungalow (clean architectural zoning: Public front/left, Private bedrooms right/back, Hallway core)
    x_l = _q(W * 0.38)
    x_r = _q(W * 0.64)
    y_front = _q(D * 0.46)
    y_mid = _q(D * 0.66)
    return [
        RoomSpec("Living Room", 0.0, 0.0, x_r, y_front, "living", is_entry=True),
        RoomSpec("Master Bedroom", x_r, 0.0, W, _q(D * 0.48), "bedroom"),
        RoomSpec("Kitchen & Dining", 0.0, y_front, x_l, D, "kitchen"),
        RoomSpec("Hallway", x_l, y_front, x_r, y_mid, "hall"),
        RoomSpec("Bathroom", x_l, y_mid, x_r, D, "bath"),
        RoomSpec("Bedroom 2", x_r, _q(D * 0.48), W, _q(D * 0.74), "bedroom"),
        RoomSpec("Bedroom 3", x_r, _q(D * 0.74), W, D, "bedroom"),
    ]


def _clear_origin_xy(prj, width_m: float, depth_m: float, thickness: float) -> tuple[float, float]:
    """Place a standalone floor plan cleanly to the right of any existing rooms/buildings."""
    max_x: float | None = None
    for r in getattr(prj, "rooms", ()):
        bx0, _by0, bx1, _by1 = rp.bbox(r.world_outline())
        hi = bx1 + r.thickness / 2.0
        max_x = hi if max_x is None else max(max_x, hi)
    for b in getattr(prj, "buildings", ()):
        _bx0, _by0, bx1, _by1 = b.polygon.bounds
        max_x = bx1 if max_x is None else max(max_x, bx1)
    if max_x is None:
        return (0.0, 0.0)
    return (_q(max_x + CLEAR_GAP_M + thickness / 2.0), 0.0)


def _try_place_opening(
    prj,
    key: str,
    seg: tuple[tuple[float, float], tuple[float, float]],
    at: float,
    thickness: float,
    base_z: float,
    height: float,
    sill: float = 0.9,
    values: dict | None = None,
    occupied: list[tuple[bool, float, float, float]] | None = None,
) -> bool:
    """Place a single door or window design along wall segment *seg* without creating its own undo step."""
    d = ds.BY_KEY.get(key)
    if d is None or d.place != "wall":
        return False
    vals = d.values(values or {})
    length = math.dist(*seg)
    if length < 0.6:
        return False
    xs = ds.opening_shape(key, vals)
    x_min, x_max = float(xs[:, 0].min()), float(xs[:, 0].max())
    half = thickness / 2.0
    z0 = base_z + (ds.THRESHOLD if d.category == "Doors" else float(sill))
    if (at + x_min < half + ds.MARGIN - 1e-6
            or at + x_max > length - half - ds.MARGIN + 1e-6
            or z0 + float(xs[:, 1].max()) > base_z + height - ds.MARGIN + 1e-6):
        return False

    a = np.asarray(seg[0], float)
    b = np.asarray(seg[1], float)
    u2 = (b - a) / length
    n2 = room_ops._seg_normal(seg)
    horiz = abs(seg[0][1] - seg[1][1]) < 1e-5
    v_line = float(seg[0][1] if horiz else seg[0][0])
    mid = a + at * u2
    coord = float(mid[0] if horiz else mid[1])
    o_lo, o_hi = coord + x_min, coord + x_max
    if occupied is not None:
        for ph, pv, plo, phi in occupied:
            if ph == horiz and abs(pv - v_line) < thickness * 1.5 and min(o_hi, phi) - max(o_lo, plo) > -ds.MARGIN:
                return False

    origin = np.array([*(mid + half * n2), z0])
    axes = np.eye(4)
    axes[:3, 0], axes[:3, 1], axes[:3, 2], axes[:3, 3] = (*u2, 0.0), (*-n2, 0.0), (0.0, 0.0, 1.0), origin
    ds._add_component(prj, d, vals, ds.build(key, vals), axes, undo=False)
    if occupied is not None:
        occupied.append((horiz, v_line, o_lo, o_hi))
    return True


def _shared_segment(a: RoomSpec, b: RoomSpec) -> tuple[tuple[float, float], tuple[float, float]] | None:
    """Return the shared wall centre-line segment between two axis-aligned RoomSpecs, if >= 1.15 m long."""
    eps = 1e-4
    # Vertical shared wall (a.x1 == b.x0 or b.x1 == a.x0)
    if abs(a.x1 - b.x0) < eps or abs(b.x1 - a.x0) < eps:
        x = a.x1 if abs(a.x1 - b.x0) < eps else a.x0
        y0, y1 = max(a.y0, b.y0), min(a.y1, b.y1)
        if y1 - y0 >= 1.15:
            return ((x, y0), (x, y1))
    # Horizontal shared wall (a.y1 == b.y0 or b.y1 == a.y0)
    if abs(a.y1 - b.y0) < eps or abs(b.y1 - a.y0) < eps:
        y = a.y1 if abs(a.y1 - b.y0) < eps else a.y0
        x0, x1 = max(a.x0, b.x0), min(a.x1, b.x1)
        if x1 - x0 >= 1.15:
            return ((x0, y), (x1, y))
    return None


def _place_floor_openings(
    prj,
    specs: list[RoomSpec],
    ox: float,
    oy: float,
    W: float,
    D: float,
    preset_info: dict,
    thickness: float,
    base_z: float,
    height: float,
    floor_idx: int,
) -> tuple[int, int]:
    """Automatically place main entry door, interior connecting doors, and exterior windows."""
    doors = 0
    windows = 0
    occupied: list[tuple[bool, float, float, float]] = []
    eps = 1e-4

    def _world(p):
        return (ox + p[0], oy + p[1])

    # 1. Main Entry Door on south (y == 0) exterior wall of ground floor
    if floor_idx == 0:
        entry = next((s for s in specs if s.is_entry), specs[0])
        if abs(entry.y0) < eps:
            seg = (_world((entry.x0, 0.0)), _world((entry.x1, 0.0)))
            length = math.dist(*seg)
            at = length * (0.35 if length >= 4.2 else 0.5)
            key = preset_info.get("entry_door", "door_panel")
            if _try_place_opening(prj, key, seg, at, thickness, base_z, height, occupied=occupied):
                doors += 1
            elif _try_place_opening(prj, "door_panel", seg, length * 0.5, thickness, base_z, height, occupied=occupied):
                doors += 1

    # 2. Interior doors connecting every room into a single connected graph (BFS from entry/hall)
    hub_kinds = {"hall", "living", "shop"}
    connected = {0}
    queue = [0]
    while queue:
        cur = queue.pop(0)
        # Prefer connecting from hubs first
        for nxt in range(len(specs)):
            if nxt in connected:
                continue
            seg_local = _shared_segment(specs[cur], specs[nxt])
            if seg_local is None:
                continue
            seg = (_world(seg_local[0]), _world(seg_local[1]))
            length = math.dist(*seg)
            if _try_place_opening(
                prj, "door_panel", seg, length * 0.5, thickness, base_z, height,
                values={"width": 0.85, "height": min(2.1, height - 0.35)},
                occupied=occupied,
            ):
                doors += 1
                connected.add(nxt)
                if specs[nxt].kind in hub_kinds:
                    queue.insert(0, nxt)
                else:
                    queue.append(nxt)

    # Catch any room that only touches a non-hub room
    for nxt in range(len(specs)):
        if nxt in connected:
            continue
        for cur in list(connected):
            seg_local = _shared_segment(specs[cur], specs[nxt])
            if seg_local is None:
                continue
            seg = (_world(seg_local[0]), _world(seg_local[1]))
            length = math.dist(*seg)
            if _try_place_opening(
                prj, "door_panel", seg, length * 0.5, thickness, base_z, height,
                values={"width": 0.85, "height": min(2.1, height - 0.35)},
                occupied=occupied,
            ):
                doors += 1
                connected.add(nxt)
                break

    # 3. Exterior windows on outer perimeter walls (south, east, north, west)
    front_win = preset_info.get("front_window", "window_casement")
    for s in specs:
        if s.kind == "storage":
            continue
        outer_segs: list[tuple[tuple[float, float], tuple[float, float], bool]] = []
        if abs(s.y0) < eps:
            outer_segs.append((_world((s.x0, 0.0)), _world((s.x1, 0.0)), True))
        if abs(s.x1 - W) < eps:
            outer_segs.append((_world((W, s.y0)), _world((W, s.y1)), False))
        if abs(s.y1 - D) < eps:
            outer_segs.append((_world((s.x1, D)), _world((s.x0, D)), False))
        if abs(s.x0) < eps:
            outer_segs.append((_world((0.0, s.y1)), _world((0.0, s.y0)), False))

        placed_here = 0
        max_wins = 2 if s.kind in ("living", "shop") else 1
        for seg_a, seg_b, is_front in outer_segs:
            if placed_here >= max_wins:
                break
            seg = (seg_a, seg_b)
            length = math.dist(*seg)
            if length < 1.3:
                continue
            if s.kind == "bath":
                w_key, sill, vals = "window_awning", min(1.5, height - 0.9), {"width": 0.7, "height": 0.6}
            elif is_front and s.kind == "shop" and length >= 3.0:
                w_key, sill, vals = "window_shop", 0.45, {"width": min(2.4, length * 0.4), "height": min(2.0, height - 0.75)}
            elif is_front and front_win in ds.BY_KEY and length >= 2.2:
                w_key, sill, vals = front_win, 0.9, {"width": min(1.6, length * 0.35), "height": min(1.3, height - 1.2)}
            else:
                w_key, sill, vals = "window_casement", 0.9, {"width": min(1.3, length * 0.42), "height": min(1.25, height - 1.2)}

            # For front walls that already have an entry door near 35%, place window near 72%
            at = length * 0.72 if (is_front and s.is_entry and floor_idx == 0 and length >= 4.2) else length * 0.5
            if _try_place_opening(prj, w_key, seg, at, thickness, base_z, height, sill=sill, values=vals, occupied=occupied):
                windows += 1
                placed_here += 1

    return doors, windows


def generate_floor_plan(
    prj,
    *,
    preset: str = DEFAULT_PRESET,
    width_m: float | None = None,
    depth_m: float | None = None,
    height_m: float = DEFAULT_WALL_HEIGHT,
    floors: int = 1,
    thickness_m: float = DEFAULT_WALL_THICKNESS,
    add_openings: bool = True,
    target_building_id: int | None = None,
) -> FloorPlanResult:
    """Generate a complete, labeled, editable 2D+3D floor plan in *prj* in ONE undo step.

    When *target_building_id* is given (and exists in *prj*), fits the floor plan cleanly
    inside that building's footprint and base elevation; otherwise uses *preset* defaults
    (or *width_m* × *depth_m*) placed clear of existing items.
    """
    preset_name = preset if preset in PRESETS else DEFAULT_PRESET
    info = PRESETS[preset_name]
    thickness = max(0.08, min(0.45, float(thickness_m)))
    height = max(2.2, min(6.0, float(height_m)))
    n_floors = max(1, min(3, int(floors)))

    ox, oy, base_z = 0.0, 0.0, float(prj.ground_z()) if hasattr(prj, "ground_z") else 0.0
    W = float(width_m) if width_m is not None and float(width_m) > 0 else float(info["width_m"])
    D = float(depth_m) if depth_m is not None and float(depth_m) > 0 else float(info["depth_m"])

    # If partitioning a selected building, align origin, size, and elevation to that building
    if target_building_id is not None:
        b = prj.building(int(target_building_id))
        if b is not None:
            bx0, by0, bx1, by1 = b.polygon.bounds
            bw, bd = float(bx1 - bx0), float(by1 - by0)
            if bw >= 4.5 and bd >= 4.0:
                W = _q(bw - thickness)
                D = _q(bd - thickness)
                ox = _q(bx0 + thickness / 2.0)
                oy = _q(by0 + thickness / 2.0)
                base_z = float(b.base_z)
                if 2.4 <= float(b.height) <= 4.5:
                    height = float(b.height)
            else:
                ox, oy = _clear_origin_xy(prj, W, D, thickness)
        else:
            ox, oy = _clear_origin_xy(prj, W, D, thickness)
    else:
        ox, oy = _clear_origin_xy(prj, W, D, thickness)

    W = max(4.5, _q(W))
    D = max(4.0, _q(D))

    rid = rm.next_id(prj.rooms)
    all_rooms: list[rm.Room] = []
    floor_batches: list[tuple[int, float, list[RoomSpec]]] = []

    for f_idx in range(n_floors):
        z_floor = _q(base_z + f_idx * (height + FLOOR_SLAB_GAP))
        specs = _layout_specs(preset_name, W, D, floor_idx=f_idx)
        floor_batches.append((f_idx, z_floor, specs))
        prefix = f"L{f_idx + 1} " if n_floors > 1 else ""
        for s in specs:
            rw = _q(s.x1 - s.x0)
            rd = _q(s.y1 - s.y0)
            outline = ((0.0, 0.0), (rw, 0.0), (rw, rd), (0.0, rd))
            all_rooms.append(
                rm.Room(
                    id=rid,
                    name=f"{prefix}{s.name}",
                    outline=outline,
                    origin=(_q(ox + s.x0), _q(oy + s.y0)),
                    angle=0.0,
                    thickness=thickness,
                    height=height,
                    floor=FLOOR_SLAB_GAP,
                    base_z=z_floor,
                    layer=prj.current_layer,
                )
            )
            rid += 1

    prj.checkpoint()
    total_doors = 0
    total_windows = 0
    try:
        prj.rooms.extend(all_rooms)
        if add_openings:
            for f_idx, z_floor, specs in floor_batches:
                d_cnt, w_cnt = _place_floor_openings(
                    prj, specs, ox, oy, W, D, info, thickness, z_floor, height, f_idx,
                )
                total_doors += d_cnt
                total_windows += w_cnt
    except Exception:
        prj.undo()
        if prj._redo:
            prj._redo.pop()
        raise

    total_area = sum(float(r.area()) for r in all_rooms)
    return FloorPlanResult(
        preset=preset_name,
        width_m=W,
        depth_m=D,
        floors=n_floors,
        room_ids=[r.id for r in all_rooms],
        room_names=[r.name for r in all_rooms],
        doors=total_doors,
        windows=total_windows,
        total_area_m2=total_area,
    )
