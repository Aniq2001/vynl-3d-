"""Multi-storey floor / level data model and pure-Python helpers.

Pure logic (no Qt/GUI code). All elevations and heights are stored in metres (Z-up).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import shapely
from shapely.geometry import MultiPolygon, Polygon

DEFAULT_STOREY_HEIGHT = 3.0
DEFAULT_SLAB_THICKNESS = 0.15
LEVEL_TOL = 0.25  # metres: tolerance for matching an unassigned building/room base_z to a level

_STANDARD_NAMES = (
    "Ground Floor",
    "First Floor",
    "Second Floor",
    "Third Floor",
    "Fourth Floor",
    "Fifth Floor",
    "Terrace",
)


@dataclass
class Storey:
    """One architectural level / floor in a multi-storey design."""

    id: int
    name: str
    elevation: float = 0.0
    height: float = DEFAULT_STOREY_HEIGHT
    visible: bool = True
    locked: bool = False

    def __post_init__(self):
        self.id = int(self.id)
        self.name = str(self.name or "").strip() or f"Level {self.id}"
        self.elevation = float(self.elevation)
        self.height = float(self.height)
        self.visible = bool(self.visible)
        self.locked = bool(self.locked)

    @property
    def top_elevation(self) -> float:
        return self.elevation + self.height

    def to_dict(self) -> dict:
        return {
            "id": int(self.id),
            "name": self.name,
            "elevation": float(self.elevation),
            "height": float(self.height),
            "visible": bool(self.visible),
            "locked": bool(self.locked),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Storey":
        elev = float(d.get("elevation", 0.0))
        height = float(d.get("height", DEFAULT_STOREY_HEIGHT))
        if not math.isfinite(elev):
            elev = 0.0
        if not math.isfinite(height) or height <= 0:
            height = DEFAULT_STOREY_HEIGHT
        return cls(
            id=int(d["id"]),
            name=str(d.get("name", "") or f"Level {d['id']}"),
            elevation=elev,
            height=height,
            visible=bool(d.get("visible", True)),
            locked=bool(d.get("locked", False)),
        )


def next_storey_id(existing: list[Storey]) -> int:
    return max((int(s.id) for s in existing), default=0) + 1


def next_storey_name(existing: list[Storey]) -> str:
    used = {s.name.strip().lower() for s in existing}
    for candidate in _STANDARD_NAMES:
        if candidate.lower() not in used:
            return candidate
    n = len(existing) + 1
    while f"Level {n}".lower() in used:
        n += 1
    return f"Level {n}"


def next_storey_elevation(existing: list[Storey]) -> float:
    if not existing:
        return 0.0
    return float(max(s.elevation + s.height for s in existing))


def sorted_storeys(storeys: list[Storey]) -> list[Storey]:
    return sorted(storeys, key=lambda s: (float(s.elevation), int(s.id)))


def building_on_storey(building, storey: Storey, tol: float = LEVEL_TOL) -> bool:
    """True when *building* is assigned to *storey* or sits on *storey*'s elevation."""
    bid_sid = getattr(building, "storey_id", None)
    if bid_sid is not None:
        return int(bid_sid) == int(storey.id)
    return abs(float(building.base_z) - float(storey.elevation)) <= float(tol)


def room_on_storey(room, storey: Storey, tol: float = LEVEL_TOL) -> bool:
    """True when *room*'s base_z sits on *storey*'s elevation."""
    return abs(float(room.base_z) - float(storey.elevation)) <= float(tol)


def footprint_polygon(footprint) -> Polygon | None:
    """Coerce a Polygon, MultiPolygon, coordinate ring, or iterable of Polygons into a single valid Polygon."""
    if footprint is None:
        return None
    if isinstance(footprint, Polygon):
        poly = footprint if footprint.is_valid else footprint.buffer(0)
        return _largest_polygon(poly)
    if isinstance(footprint, MultiPolygon):
        return _largest_polygon(footprint.buffer(0))
    if isinstance(footprint, (list, tuple)):
        if not footprint:
            return None
        first = footprint[0]
        if isinstance(first, (Polygon, MultiPolygon)):
            polys = [p for p in footprint if p is not None and not p.is_empty]
            if not polys:
                return None
            merged = shapely.union_all(polys)
            return _largest_polygon(merged)
        # Sequence of (x, y) coordinates
        poly = Polygon([(float(pt[0]), float(pt[1])) for pt in footprint])
        if not poly.is_valid:
            poly = poly.buffer(0)
        return _largest_polygon(poly)
    return None


def _largest_polygon(geom) -> Polygon | None:
    if geom is None or geom.is_empty:
        return None
    if isinstance(geom, Polygon):
        return geom if geom.area > 0 else None
    parts = [p for p in shapely.get_parts(geom) if isinstance(p, Polygon) and p.area > 0]
    if not parts:
        return None
    return max(parts, key=lambda p: p.area)


def storeys_to_doc(storeys: list[Storey]) -> list[dict]:
    return [s.to_dict() for s in sorted_storeys(storeys)]


def storeys_from_doc(raw) -> list[Storey]:
    """Parse a JSON list of storey dicts; ignores malformed entries."""
    if not isinstance(raw, list):
        return []
    out: list[Storey] = []
    seen: set[int] = set()
    for item in raw:
        if not isinstance(item, dict) or "id" not in item:
            continue
        try:
            st = Storey.from_dict(item)
        except (TypeError, ValueError):
            continue
        if st.id in seen:
            continue
        seen.add(st.id)
        out.append(st)
    return sorted_storeys(out)
