"""Manual SketchUp-style complicated roof geometry engine (pure Python / NumPy / Shapely).

ZERO Qt, ZERO AI. Enables users to manually construct ANY real-life complex roof piece-by-piece:
- Multi-wing roof builder (`ManualRoofWingSpec`, `build_roof_wing_solid`, `build_roof_wing_model`)
  supporting `"gable"`, `"hip"`, `"shed"`, `"half_hip"` (jerkinhead), and `"flat"` wings at
  arbitrary polygons, eave heights, pitches, cantilevered overhangs, and shed slope directions.
- 3D roof profile Push/Pull extrusion (`gable_profile_2d`, `shed_profile_2d`,
  `butterfly_profile_2d`, `extrude_roof_profile_solid`, `build_profile_roof_model`).
- Roof face split line (`split_roof_solid_by_line`) for SketchUp Autofold sculpting and
  per-edge eave push/pull extension (`extend_roof_eave_edge`) along the sloped roof plane.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import shapely
from shapely.geometry import LineString, Point, Polygon
from shapely.geometry.polygon import orient
from shapely.ops import split as shapely_split

from .loaders import MeshPart
from .outlines import ROOF, WALL
from .project import DEFAULT_LAYER, ModelObject
from .roof_complex import (
    _clean_ring,
    _triangulate_face_with_segment,
    is_complex_footprint,
    straight_skeleton_facets,
)
from .roofs import RoofPiece, _axes, face_kinds
from .solid import FaceError, Solid, _pairs, _polygons, envelope_facets
from .texturing import box_uv

WING_KINDS: tuple[str, ...] = ("gable", "hip", "shed", "half_hip", "flat")
WING_LABELS: dict[str, str] = {
    "gable": "Gable",
    "hip": "Hip",
    "shed": "Shed",
    "half_hip": "Half-Hip",
    "flat": "Flat",
}
PROFILE_KINDS: tuple[str, ...] = ("gable", "asymmetric_gable", "shed", "butterfly")
PROFILE_LABELS: dict[str, str] = {
    "gable": "Gable",
    "asymmetric_gable": "Asymmetric Gable",
    "shed": "Cantilever Shed",
    "butterfly": "Butterfly",
}

MANUAL_ROOF_SOURCE_PREFIX = "manual-roof:"
WING_SOURCE_PREFIX = "manual-roof:wing:"
EXTRUDE_SOURCE_PREFIX = "manual-roof:extrude"

DEFAULT_ROOF_COLOR: tuple[int, int, int] = (62, 68, 76)
DEFAULT_WALL_COLOR: tuple[int, int, int] = (228, 224, 214)

_HALF_HIP_BREAK = 0.55  # lower 55% of gable end stays vertical trapezoid; upper 45% clips into a mini-hip


# =========================================================================== Spec & Metadata
@dataclass(frozen=True)
class ManualRoofWingSpec:
    """Parameters for an independent manual roof wing drawn over any footprint polygon."""

    kind: str = "gable"
    polygon_xy: tuple[tuple[float, float], ...] = ()
    eave_z: float = 3.0
    pitch_deg: float = 28.0
    rise: float | None = None
    overhang: float = 0.45
    thickness: float = 0.22
    turn: bool = False
    flip: bool = False
    slope_edge: int = 0
    name: str = ""

    def __post_init__(self):
        pts = tuple((float(p[0]), float(p[1])) for p in (self.polygon_xy or ()))
        object.__setattr__(self, "polygon_xy", pts)
        object.__setattr__(self, "kind", str(self.kind).lower().strip())
        object.__setattr__(self, "eave_z", float(self.eave_z))
        object.__setattr__(self, "pitch_deg", float(self.pitch_deg))
        object.__setattr__(self, "rise", None if self.rise is None else float(self.rise))
        object.__setattr__(self, "overhang", max(0.0, float(self.overhang)))
        object.__setattr__(self, "thickness", float(self.thickness))
        object.__setattr__(self, "turn", bool(self.turn))
        object.__setattr__(self, "flip", bool(self.flip))
        object.__setattr__(self, "slope_edge", int(self.slope_edge))
        object.__setattr__(self, "name", str(self.name or ""))

    def to_dict(self) -> dict:
        return {
            "kind": self.kind,
            "polygon_xy": [[round(float(x), 6), round(float(y), 6)] for x, y in self.polygon_xy],
            "eave_z": round(float(self.eave_z), 6),
            "pitch_deg": round(float(self.pitch_deg), 6),
            "rise": None if self.rise is None else round(float(self.rise), 6),
            "overhang": round(float(self.overhang), 6),
            "thickness": round(float(self.thickness), 6),
            "turn": bool(self.turn),
            "flip": bool(self.flip),
            "slope_edge": int(self.slope_edge),
            "name": self.name,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ManualRoofWingSpec":
        data = dict(d or {})
        raw_pts = data.get("polygon_xy") or ()
        data["polygon_xy"] = tuple((float(p[0]), float(p[1])) for p in raw_pts)
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in data.items() if k in known})

    def to_source(self) -> str:
        payload = json.dumps(self.to_dict(), separators=(",", ":"))
        return f"{WING_SOURCE_PREFIX}{payload}"


def parse_manual_roof_source(source: str | None) -> dict | None:
    """Parse a manual roof `ModelObject.source` tag back into structured metadata.

    Returns:
    - ``{"mode": "wing", "spec": ManualRoofWingSpec, "data": dict}`` for wing models,
    - ``{"mode": "extrude", "data": dict}`` for extruded profile roof models,
    - ``None`` for non-manual-roof sources.
    """
    src = str(source or "")
    if src.startswith(WING_SOURCE_PREFIX):
        raw = src[len(WING_SOURCE_PREFIX):]
        try:
            data = json.loads(raw) if raw else {}
        except (ValueError, TypeError):
            return {"mode": "wing", "spec": None, "data": {}}
        if isinstance(data, dict):
            try:
                spec = ManualRoofWingSpec.from_dict(data)
            except (ValueError, TypeError):
                spec = None
            return {"mode": "wing", "spec": spec, "data": data}
        return {"mode": "wing", "spec": None, "data": {}}
    if src == EXTRUDE_SOURCE_PREFIX or src.startswith(EXTRUDE_SOURCE_PREFIX + ":"):
        raw = src[len(EXTRUDE_SOURCE_PREFIX) + 1:] if ":" in src[len(MANUAL_ROOF_SOURCE_PREFIX):] else ""
        try:
            data = json.loads(raw) if raw else {}
        except (ValueError, TypeError):
            data = {}
        return {"mode": "extrude", "data": data if isinstance(data, dict) else {}}
    return None


def is_manual_roof_model(model) -> bool:
    """True when *model* is a manual roof wing or extruded profile roof."""
    return bool(model is not None and str(getattr(model, "source", "")).startswith(MANUAL_ROOF_SOURCE_PREFIX))


# =========================================================================== Geometry Helpers
def _wing_polygon(polygon_xy) -> Polygon:
    """Convert polygon_xy (sequence of 2D/3D points or Shapely Polygon) to a valid CCW Polygon."""
    if isinstance(polygon_xy, Polygon):
        poly = polygon_xy
    else:
        pts = [(float(p[0]), float(p[1])) for p in (polygon_xy or ())]
        if len(pts) < 3:
            raise FaceError("A roof wing needs at least 3 footprint corners.")
        poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    parts = _polygons(poly, 1e-4)
    if not parts:
        raise FaceError("The roof wing footprint has no usable area.")
    best = max(parts, key=lambda p: p.area)
    return orient(best, 1.0)


def _plane_through(pt_xy, inward_xy, slope: float, z0: float) -> tuple[float, float, float]:
    """Plane (a, b, c) with z = a*x + b*y + c passing through *pt_xy* at *z0* rising along *inward_xy*."""
    inw = np.asarray(inward_xy, float)[:2]
    ln = float(np.hypot(inw[0], inw[1]))
    if ln < 1e-12:
        return (0.0, 0.0, float(z0))
    inw = inw / ln
    a = float(slope * inw[0])
    b = float(slope * inw[1])
    c = float(z0 - (a * float(pt_xy[0]) + b * float(pt_xy[1])))
    return (a, b, c)


def _offset_outline(F: Polygon, overhang: float) -> Polygon:
    """Return *F* buffered outward by *overhang* with crisp mitred corners."""
    over = max(0.0, float(overhang))
    if over <= 1e-9:
        return F
    buf = F.buffer(over, join_style="mitre", mitre_limit=4.0)
    parts = _polygons(buf, 1e-4)
    if not parts:
        return F
    return orient(max(parts, key=lambda p: p.area), 1.0)


def _layered_wing(
    F: Polygon,
    O: Polygon,
    eave: float,
    thick: float,
    facets: Sequence[tuple[Polygon, tuple[float, float, float]]],
) -> Solid:
    """Build a watertight roof slab over *O* seated on *F* at *eave* with normal slab thickness *thick*."""
    top: list[tuple[Polygon, tuple[float, float, float]]] = []
    bottom: list[tuple[Polygon, tuple[float, float, float]]] = [(F, (0.0, 0.0, float(eave)))]
    strip = O.difference(F) if O is not F else None
    for p, (a, b, cc) in facets:
        part = p.intersection(O)
        for sub in _polygons(part, 1e-8):
            top.append((orient(sub, 1.0), (float(a), float(b), float(cc + thick * math.sqrt(1.0 + a * a + b * b)))))
        if strip is not None and not strip.is_empty:
            under = p.intersection(strip)
            for sub in _polygons(under, 1e-8):
                bottom.append((orient(sub, 1.0), (float(a), float(b), float(cc))))
    if not top:
        raise FaceError("Could not build roof faces over that footprint.")
    solid = Solid.from_layers(O, top, bottom)
    if not solid.is_closed() or solid.volume() <= 0.0:
        raise FaceError("Could not close the manual roof wing solid.")
    return solid


def _resolve_slope_and_rise(spec: ManualRoofWingSpec, run: float) -> tuple[float, float]:
    """Return ``(slope, rise)`` for horizontal run *run*, validating pitch or explicit rise."""
    run = max(float(run), 1e-3)
    if spec.rise is not None:
        rise = float(spec.rise)
        if rise <= 1e-3:
            raise FaceError("A sloped roof wing needs a positive rise (or choose Flat).")
        return rise / run, rise
    pitch = float(spec.pitch_deg)
    if not (0.0 < pitch < 89.0):
        raise FaceError("Roof pitch must be between 0° and 89°.")
    slope = math.tan(math.radians(pitch))
    return slope, slope * run


def _projected_extents(F: Polygon, c: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, float, float, float]:
    """Return ``(u_min, u_max, v_min, v_max)`` of *F* in local axes ``(a, b)`` centred at *c*."""
    xy = np.asarray(F.exterior.coords, float)[:-1, :2]
    rel = xy - c
    us = rel @ a
    vs = rel @ b
    return float(us.min()), float(us.max()), float(vs.min()), float(vs.max())


def _rgb_tuple(color, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if color is None:
        return fallback
    return tuple(int(np.clip(round(float(v)), 0, 255)) for v in list(color)[:3])  # type: ignore[return-value]


def _centered_model(
    parts: list[MeshPart],
    solid_bounds: tuple[np.ndarray, np.ndarray],
    name: str,
    source: str,
    *,
    model_id: int = 0,
    layer: str = DEFAULT_LAYER,
) -> ModelObject:
    """Wrap world-space *parts* into a base-centred `ModelObject` with matching translation matrix."""
    lo, hi = np.asarray(solid_bounds[0], float), np.asarray(solid_bounds[1], float)
    base = np.array([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2]], float)
    local_parts = [
        MeshPart(
            vertices=np.asarray(p.vertices, float) - base,
            faces=np.asarray(p.faces, np.int64).copy(),
            uv=None if p.uv is None else np.asarray(p.uv, float).copy(),
            image=p.image,
            color=p.color,
            name=p.name,
        )
        for p in parts
    ]
    mat = np.eye(4, dtype=float)
    mat[:3, 3] = base
    return ModelObject(
        id=int(model_id),
        name=str(name),
        parts=local_parts,
        matrix=mat,
        layer=str(layer),
        source=str(source),
    )


# =========================================================================== 1. Multi-Wing Roof Builder
def build_roof_wing_solid(spec: ManualRoofWingSpec) -> Solid:
    """Build a watertight closed `Solid` (`solid.is_closed() == True`) for a manual roof wing."""
    kind = spec.kind
    if kind not in WING_KINDS:
        raise FaceError(f"Unknown manual roof wing kind {kind!r}. Choose from {', '.join(WING_KINDS)}.")
    thick = float(spec.thickness)
    if thick <= 1e-4:
        raise FaceError("Roof thickness must be greater than 0.")

    F = _wing_polygon(spec.polygon_xy)
    eave = float(spec.eave_z)
    over = max(0.0, float(spec.overhang))
    O = _offset_outline(F, over)
    env_region = O.buffer(max(0.5, over * 0.25 + 0.5), join_style="mitre", mitre_limit=4.0)

    if kind == "flat":
        solid = Solid.from_layers(O, [(O, (0.0, 0.0, eave + thick))], [(O, (0.0, 0.0, eave))])
        if not solid.is_closed() or solid.volume() <= 0.0:
            raise FaceError("Could not close flat roof wing solid.")
        return solid

    if kind == "shed":
        ring = _clean_ring(np.asarray(F.exterior.coords, float))
        if len(ring) < 3:
            raise FaceError("The shed wing footprint has fewer than 3 valid corners.")
        idx = int(spec.slope_edge) % len(ring)
        p0 = ring[idx]
        p1 = ring[(idx + 1) % len(ring)]
        edge_d = p1 - p0
        edge_len = float(np.hypot(edge_d[0], edge_d[1]))
        if edge_len < 1e-6:
            c, a, b, _L, _Wd = _axes(F, spec.turn, spec.flip)
            n_in = b
        else:
            t_dir = edge_d / edge_len
            n_in = np.array([-t_dir[1], t_dir[0]], float)  # CCW exterior -> left is inward
            if spec.turn:
                n_in = np.array([-n_in[1], n_in[0]], float)
            if spec.flip:
                n_in = -n_in
        proj = ring @ n_in
        proj_min = float(proj.min())
        proj_max = float(proj.max())
        run = max(proj_max - proj_min, 1e-3)
        slope, _rise = _resolve_slope_and_rise(spec, run)
        # Anchor low eave at proj_min so z >= eave everywhere on F (even on irregular/concave footprints)
        a_p = float(slope * n_in[0])
        b_p = float(slope * n_in[1])
        c_p = float(eave - slope * proj_min)
        return _layered_wing(F, O, eave, thick, [(env_region, (a_p, b_p, c_p))])

    if kind == "gable":
        c, a, b, _L, _Wd = _axes(F, spec.turn, spec.flip)
        _u0, _u1, v0, v1 = _projected_extents(F, c, a, b)
        W_eff = max(0.5 * (v1 - v0), 1e-3)
        slope, _rise = _resolve_slope_and_rise(spec, W_eff)
        pl_n = _plane_through(c + v1 * b, -b, slope, eave)
        pl_s = _plane_through(c + v0 * b, b, slope, eave)
        facets = envelope_facets(env_region, [pl_n, pl_s], upper=False)
        return _layered_wing(F, O, eave, thick, facets)

    if kind == "half_hip":
        c, a, b, _L, _Wd = _axes(F, spec.turn, spec.flip)
        u0, u1, v0, v1 = _projected_extents(F, c, a, b)
        L_eff = max(0.5 * (u1 - u0), 1e-3)
        W_eff = max(0.5 * (v1 - v0), 1e-3)
        u_mid = 0.5 * (u0 + u1)
        v_mid = 0.5 * (v0 + v1)
        slope, rise = _resolve_slope_and_rise(spec, W_eff)
        pl_n = _plane_through(c + u_mid * a + v1 * b, -b, slope, eave)
        pl_s = _plane_through(c + u_mid * a + v0 * b, b, slope, eave)
        z_hip_eave = eave + _HALF_HIP_BREAK * rise
        d_clip = min((1.0 - _HALF_HIP_BREAK) * W_eff, 0.38 * L_eff)
        s_end = ((1.0 - _HALF_HIP_BREAK) * rise) / max(d_clip, 0.05)
        pl_e = _plane_through(c + u1 * a + v_mid * b, -a, s_end, z_hip_eave)
        pl_w = _plane_through(c + u0 * a + v_mid * b, a, s_end, z_hip_eave)
        facets = envelope_facets(env_region, [pl_n, pl_s, pl_e, pl_w], upper=False)
        return _layered_wing(F, O, eave, thick, facets)

    # kind == "hip"
    c, a, b, _L, _Wd = _axes(F, False, False)
    u0, u1, v0, v1 = _projected_extents(F, c, a, b)
    L_eff = max(0.5 * (u1 - u0), 1e-3)
    W_eff = max(0.5 * (v1 - v0), 1e-3)
    short_half = min(L_eff, W_eff)
    slope, _rise = _resolve_slope_and_rise(spec, short_half)
    pitch_deg = math.degrees(math.atan(slope))

    if is_complex_footprint(F):
        try:
            facets = straight_skeleton_facets(F, eave, pitch_deg, grow=over + 1.0)
            return _layered_wing(F, O, eave, thick, facets)
        except (FaceError, ValueError):
            pass

    u_mid = 0.5 * (u0 + u1)
    v_mid = 0.5 * (v0 + v1)
    pl_n = _plane_through(c + u_mid * a + v1 * b, -b, slope, eave)
    pl_s = _plane_through(c + u_mid * a + v0 * b, b, slope, eave)
    pl_e = _plane_through(c + u1 * a + v_mid * b, -a, slope, eave)
    pl_w = _plane_through(c + u0 * a + v_mid * b, a, slope, eave)
    facets = envelope_facets(env_region, [pl_n, pl_s, pl_e, pl_w], upper=False)
    return _layered_wing(F, O, eave, thick, facets)


def solid_to_roof_parts(
    solid: Solid,
    outline: Polygon,
    thickness: float,
    *,
    roof_color: tuple[int, int, int] = DEFAULT_ROOF_COLOR,
    wall_color: tuple[int, int, int] = DEFAULT_WALL_COLOR,
) -> list[MeshPart]:
    """Split a roof `Solid`'s triangles into `ROOF` and `WALL` `MeshPart`s with clean planar/box UVs."""
    V, F, owner = solid.triangles()
    if len(F) == 0:
        return []
    F_poly = _wing_polygon(outline)
    fk = face_kinds(solid, F_poly, float(thickness))
    tri_kind = fk[owner]
    z_min = float(V[:, 2].min()) if len(V) else 0.0

    rc = _rgb_tuple(roof_color, DEFAULT_ROOF_COLOR)
    wc = _rgb_tuple(wall_color, DEFAULT_WALL_COLOR)
    parts: list[MeshPart] = []

    roof_mask = tri_kind == ROOF
    if np.any(roof_mask):
        vr, fr, uvr = box_uv(V, F[roof_mask], tile_w=2.0, tile_h=2.0, wall_limit=0.15, z_ref=z_min)
        parts.append(MeshPart(vertices=vr, faces=fr.astype(np.int64), uv=uvr, color=rc, name="Roof"))

    wall_mask = tri_kind == WALL
    if np.any(wall_mask):
        vw, fw, uvw = box_uv(V, F[wall_mask], tile_w=2.0, tile_h=2.0, wall_limit=0.5, z_ref=z_min)
        parts.append(MeshPart(vertices=vw, faces=fw.astype(np.int64), uv=uvw, color=wc, name="Gable Wall"))

    return parts


def build_roof_wing_model(
    spec: ManualRoofWingSpec,
    *,
    roof_color: tuple[int, int, int] = DEFAULT_ROOF_COLOR,
    wall_color: tuple[int, int, int] = DEFAULT_WALL_COLOR,
    name: str | None = None,
    model_id: int = 0,
    layer: str = DEFAULT_LAYER,
) -> ModelObject:
    """Build a standalone editable `ModelObject` for a manual roof wing."""
    F = _wing_polygon(spec.polygon_xy)
    solid = build_roof_wing_solid(spec)
    parts = solid_to_roof_parts(solid, F, spec.thickness, roof_color=roof_color, wall_color=wall_color)
    label = (name if name is not None else spec.name).strip()
    if not label:
        label = f"{WING_LABELS.get(spec.kind, spec.kind.title())} Roof Wing"
    return _centered_model(parts, solid.bounds, label, spec.to_source(), model_id=model_id, layer=layer)


# =========================================================================== 2. 3D Roof Profile Extrusion
def gable_profile_2d(
    span: float,
    rise: float,
    *,
    overhang: float = 0.45,
    thickness: float = 0.22,
    ridge_t: float = 0.5,
) -> list[tuple[float, float]]:
    """Return a closed CCW 2D ``(u, z_local)`` gable roof cross-section over ``u in [0, span]``.

    Supports symmetric (``ridge_t=0.5``) and asymmetric gables with crisp overhanging eaves and
    filled gable attic sitting flush on ``z_local = 0``.
    """
    span = float(span)
    rise = float(rise)
    overhang = max(0.0, float(overhang))
    thickness = float(thickness)
    if span <= 0.05:
        raise FaceError("Roof span must be greater than 0.05 m.")
    if rise <= 0.02:
        raise FaceError("Gable rise must be greater than 0.02 m.")
    if thickness <= 0.01:
        raise FaceError("Roof thickness must be greater than 0.01 m.")

    rt = float(np.clip(ridge_t, 0.1, 0.9))
    u_r = rt * span
    run_l = max(u_r, 1e-4)
    run_r = max(span - u_r, 1e-4)
    s_l = rise / run_l
    s_r = rise / run_r
    t_l = thickness * math.hypot(1.0, s_l)
    t_r = thickness * math.hypot(1.0, s_r)

    # Exact mitre peak intersection of left top line z = s_l*u + t_l and right top line z = s_r*(span - u) + t_r
    u_peak = (s_r * span + t_r - t_l) / (s_l + s_r)
    u_peak = float(np.clip(u_peak, 0.02 * span, 0.98 * span))
    z_peak = max(s_l * u_peak + t_l, s_r * (span - u_peak) + t_r)

    if overhang <= 1e-6:
        pts = [
            (0.0, 0.0),
            (span, 0.0),
            (span, t_r),
            (u_peak, z_peak),
            (0.0, t_l),
        ]
    else:
        z_re_bot = -s_r * overhang
        z_le_bot = -s_l * overhang
        pts = [
            (0.0, 0.0),
            (span, 0.0),
            (span + overhang, z_re_bot),
            (span + overhang, z_re_bot + t_r),
            (u_peak, z_peak),
            (-overhang, z_le_bot + t_l),
            (-overhang, z_le_bot),
        ]
    return [(float(u), float(z)) for u, z in pts]


def shed_profile_2d(
    span: float,
    rise: float,
    *,
    overhang_low: float = 0.5,
    overhang_high: float = 0.6,
    thickness: float = 0.24,
    flip: bool = False,
) -> list[tuple[float, float]]:
    """Return a closed CCW 2D ``(u, z_local)`` cantilevered modern shed roof slab over ``u in [0, span]``."""
    span = float(span)
    rise = float(rise)
    over_lo = max(0.0, float(overhang_low))
    over_hi = max(0.0, float(overhang_high))
    thickness = float(thickness)
    if span <= 0.05:
        raise FaceError("Roof span must be greater than 0.05 m.")
    if rise < 0.0:
        raise FaceError("Shed rise cannot be negative (use flip=True to reverse slope direction).")
    if thickness <= 0.01:
        raise FaceError("Roof thickness must be greater than 0.01 m.")

    s = rise / span
    t_v = thickness * math.hypot(1.0, s)
    if not flip:
        u0 = -over_lo
        z0 = -s * over_lo
        u1 = span + over_hi
        z1 = rise + s * over_hi
    else:
        u0 = -over_hi
        z0 = rise + s * over_hi
        u1 = span + over_lo
        z1 = -s * over_lo

    return [
        (float(u0), float(z0)),
        (float(u1), float(z1)),
        (float(u1), float(z1 + t_v)),
        (float(u0), float(z0 + t_v)),
    ]


def butterfly_profile_2d(
    span: float,
    rise_left: float,
    rise_right: float,
    *,
    valley_t: float = 0.5,
    overhang: float = 0.5,
    thickness: float = 0.24,
) -> list[tuple[float, float]]:
    """Return a closed CCW 2D ``(u, z_local)`` butterfly roof slab with central/offset valley."""
    span = float(span)
    rise_l = float(rise_left)
    rise_r = float(rise_right)
    overhang = max(0.0, float(overhang))
    thickness = float(thickness)
    if span <= 0.05:
        raise FaceError("Roof span must be greater than 0.05 m.")
    if rise_l <= 0.02 or rise_r <= 0.02:
        raise FaceError("Butterfly roof rises must be greater than 0.02 m.")
    if thickness <= 0.01:
        raise FaceError("Roof thickness must be greater than 0.01 m.")

    vt = float(np.clip(valley_t, 0.15, 0.85))
    u_val = vt * span
    s_l = rise_l / max(u_val, 1e-4)
    s_r = rise_r / max(span - u_val, 1e-4)
    t_l = thickness * math.hypot(1.0, s_l)
    t_r = thickness * math.hypot(1.0, s_r)

    u_vtop = u_val + (t_l - t_r) / (s_l + s_r)
    u_vtop = float(np.clip(u_vtop, 0.05 * span, 0.95 * span))
    z_vtop = max(s_l * (u_val - u_vtop) + t_l, s_r * (u_vtop - u_val) + t_r, 0.02)

    u_le = -overhang
    z_le = rise_l + s_l * overhang
    u_re = span + overhang
    z_re = rise_r + s_r * overhang

    return [
        (float(u_le), float(z_le)),
        (float(u_val), 0.0),
        (float(u_re), float(z_re)),
        (float(u_re), float(z_re + t_r)),
        (float(u_vtop), float(z_vtop)),
        (float(u_le), float(z_le + t_l)),
    ]


def extrude_roof_profile_solid(
    origin_xyz,
    u_axis,
    v_axis,
    profile_2d,
    depth: float,
    *,
    overhang_start: float = 0.0,
    overhang_end: float = 0.0,
) -> Solid:
    """Extrude a 2D ``(u, z)`` closed profile in plane ``(origin_xyz, u_axis, +Z)`` along ``v_axis``
    from ``-overhang_start`` to ``depth + overhang_end`` into a watertight closed `Solid`."""
    origin = np.asarray(origin_xyz, float).reshape(3)
    u = np.asarray(u_axis, float).reshape(3)
    u_len = float(np.linalg.norm(u))
    if u_len < 1e-9:
        raise FaceError("Profile horizontal axis cannot be zero.")
    u = u / u_len

    z_world = np.array([0.0, 0.0, 1.0], float)
    w = z_world - float(np.dot(z_world, u)) * u
    w_len = float(np.linalg.norm(w))
    if w_len < 1e-6:
        raise FaceError("Profile horizontal axis cannot be vertical.")
    w = w / w_len

    v = np.asarray(v_axis, float).reshape(3)
    v_len = float(np.linalg.norm(v))
    if v_len < 1e-9:
        raise FaceError("Extrusion direction cannot be zero.")
    v = v / v_len

    det = float(np.dot(np.cross(u, w), v))
    if abs(det) < 1e-6:
        raise FaceError("Extrusion axis must not lie in the profile plane.")

    t0 = -float(overhang_start)
    t1 = float(depth) + float(overhang_end)
    if abs(t1 - t0) < 1e-4:
        raise FaceError("Extrusion depth must be greater than 0.")
    if t1 < t0:
        t0, t1 = t1, t0

    # Ensure (u, w, v_eff) is right-handed with t1_eff > t0_eff so outward normals are guaranteed
    if det < 0.0:
        v_eff = -v
        t0_eff, t1_eff = -t1, -t0
    else:
        v_eff = v
        t0_eff, t1_eff = t0, t1

    if isinstance(profile_2d, Polygon):
        poly = profile_2d
    else:
        pts = [(float(p[0]), float(p[1])) for p in (profile_2d or ())]
        if len(pts) < 3:
            raise FaceError("A roof profile needs at least 3 points.")
        poly = Polygon(pts)
    if not poly.is_valid:
        poly = poly.buffer(0)
    parts = _polygons(poly, 1e-6)
    if not parts:
        raise FaceError("The roof profile has no usable area.")
    poly = orient(max(parts, key=lambda p: p.area), 1.0)

    V: list[np.ndarray] = []
    start_cap: list[list[int]] = []
    end_cap: list[list[int]] = []
    side_faces: list[list[list[int]]] = []

    for ring in [poly.exterior, *poly.interiors]:
        uz = _clean_ring(np.asarray(ring.coords, float))
        n = len(uz)
        if n < 3:
            continue
        base = len(V)
        for uu, zz in uz:
            V.append(origin + uu * u + zz * w + t0_eff * v_eff)
        for uu, zz in uz:
            V.append(origin + uu * u + zz * w + t1_eff * v_eff)
        s_loop = list(range(base, base + n))
        e_loop = list(range(base + n, base + 2 * n))
        start_cap.append(s_loop[::-1])
        end_cap.append(e_loop)
        for i in range(n):
            j = (i + 1) % n
            side_faces.append([[s_loop[i], s_loop[j], e_loop[j], e_loop[i]]])

    if not start_cap:
        raise FaceError("The roof profile could not be extruded.")

    solid = Solid._cleaned(np.asarray(V, float), [start_cap, end_cap, *side_faces], drop_degenerate=True).merged_coplanar()
    if not solid.is_closed() or solid.volume() <= 0.0:
        raise FaceError("Could not build a watertight extruded roof solid.")
    return solid


def build_profile_roof_model(
    origin_xyz,
    u_axis,
    v_axis,
    profile_2d,
    depth: float,
    *,
    overhang_start: float = 0.0,
    overhang_end: float = 0.0,
    roof_color: tuple[int, int, int] = DEFAULT_ROOF_COLOR,
    wall_color: tuple[int, int, int] = DEFAULT_WALL_COLOR,
    name: str = "Extruded Roof",
    model_id: int = 0,
    layer: str = DEFAULT_LAYER,
) -> ModelObject:
    """Extrude *profile_2d* into a standalone `ModelObject` with `ROOF` (`normal_z > 0.15`) and `WALL` parts."""
    solid = extrude_roof_profile_solid(
        origin_xyz,
        u_axis,
        v_axis,
        profile_2d,
        depth,
        overhang_start=overhang_start,
        overhang_end=overhang_end,
    )
    V, F, owner = solid.triangles()
    normals = solid.normals()
    nz = normals[owner, 2]
    z_min = float(V[:, 2].min()) if len(V) else 0.0

    rc = _rgb_tuple(roof_color, DEFAULT_ROOF_COLOR)
    wc = _rgb_tuple(wall_color, DEFAULT_WALL_COLOR)
    parts: list[MeshPart] = []

    roof_mask = nz > 0.15
    if np.any(roof_mask):
        vr, fr, uvr = box_uv(V, F[roof_mask], tile_w=2.0, tile_h=2.0, wall_limit=0.1, z_ref=z_min)
        parts.append(MeshPart(vertices=vr, faces=fr.astype(np.int64), uv=uvr, color=rc, name="Roof"))

    wall_mask = ~roof_mask
    if np.any(wall_mask):
        vw, fw, uvw = box_uv(V, F[wall_mask], tile_w=2.0, tile_h=2.0, wall_limit=0.5, z_ref=z_min)
        parts.append(MeshPart(vertices=vw, faces=fw.astype(np.int64), uv=uvw, color=wc, name="Gable Wall"))

    label = str(name or "Extruded Roof").strip() or "Extruded Roof"
    return _centered_model(parts, solid.bounds, label, EXTRUDE_SOURCE_PREFIX, model_id=model_id, layer=layer)


# =========================================================================== 3. Roof Face Split & Per-Edge Eave Pull
def _split_poly2d_by_segment(poly2d: Polygon, a_uv: np.ndarray, b_uv: np.ndarray) -> list[Polygon] | None:
    """Split a 2D face polygon along segment *a_uv -> b_uv* (cleanly by line split when boundary-to-boundary,
    or via constrained triangulation when either endpoint lies in the interior)."""
    poly2d = orient(poly2d, 1.0)
    d = b_uv - a_uv
    seg_len = float(np.hypot(d[0], d[1]))
    if seg_len < 1e-4:
        return None
    bdy = poly2d.boundary
    on_a = bdy.distance(Point(float(a_uv[0]), float(a_uv[1]))) < 1e-3
    on_b = bdy.distance(Point(float(b_uv[0]), float(b_uv[1]))) < 1e-3

    if on_a and on_b:
        du = d / seg_len
        ext = LineString([tuple(a_uv - du * 1e-4), tuple(b_uv + du * 1e-4)])
        halves = _polygons(shapely_split(poly2d, ext), 1e-8)
        if len(halves) >= 2:
            return [orient(h, 1.0) for h in halves]

    # Interior endpoint (e.g. partial hip / valley fold line): constrained triangulation keeping edge a_uv -> b_uv
    tris = _triangulate_face_with_segment(poly2d, a_uv, b_uv)
    polys = [orient(Polygon(t), 1.0) for t in tris if Polygon(t).area > 1e-9]
    return polys if len(polys) >= 2 else None


def split_roof_solid_by_line(piece: RoofPiece, p_xy, q_xy) -> RoofPiece:
    """Split every top roof face of *piece.solid* crossed by 2D line segment ``p_xy -> q_xy``,
    returning a watertight custom `RoofPiece` ready for SketchUp Fold/Pull (Autofold)."""
    solid = piece.solid
    p2 = np.asarray(p_xy, float)[:2]
    q2 = np.asarray(q_xy, float)[:2]
    if float(np.hypot(*(q2 - p2))) < 1e-4:
        raise FaceError("Draw a longer split line across the roof.")

    normals = solid.normals()
    top_faces = [f for f in range(len(solid.faces)) if normals[f][2] > 0.05]
    if not top_faces:
        raise FaceError("This roof has no top faces to split.")

    replacements: dict[int, list[Polygon]] = {}
    for f in top_faces:
        poly2d, o, u, v = solid.polygon2d(f)
        if not poly2d.is_valid:
            poly2d = poly2d.buffer(0)
        if poly2d.is_empty or poly2d.area < 1e-8:
            continue
        n = normals[f]

        def _proj_uv(xy2: np.ndarray) -> np.ndarray:
            z0 = float(o[2] - (n[0] * (xy2[0] - o[0]) + n[1] * (xy2[1] - o[1])) / n[2])
            p3 = np.array([float(xy2[0]), float(xy2[1]), z0], float)
            return np.array([float((p3 - o) @ u), float((p3 - o) @ v)], float)

        p_uv = _proj_uv(p2)
        q_uv = _proj_uv(q2)
        seg_uv = LineString([tuple(p_uv), tuple(q_uv)])
        clipped = poly2d.intersection(seg_uv)
        if clipped.is_empty or clipped.length < 1e-4:
            continue

        # Extract all LineString segments overlapping the face interior
        segs = []
        if clipped.geom_type == "LineString":
            segs = [clipped]
        elif hasattr(clipped, "geoms"):
            segs = [g for g in clipped.geoms if g.geom_type == "LineString" and g.length >= 1e-4]
        if not segs:
            continue

        # Ignore segments that lie entirely along the existing boundary of the face
        interior_segs = []
        for s in segs:
            mid = s.interpolate(0.5, normalized=True)
            if poly2d.boundary.distance(mid) > 1e-4:
                interior_segs.append(s)
        if not interior_segs:
            continue

        current_polys = [orient(poly2d, 1.0)]
        did_split = False
        for s in interior_segs:
            coords = np.asarray(s.coords, float)
            a_uv, b_uv = coords[0], coords[-1]
            next_polys: list[Polygon] = []
            for cp in current_polys:
                sub_inter = cp.intersection(LineString([tuple(a_uv), tuple(b_uv)]))
                if sub_inter.is_empty or sub_inter.length < 1e-4:
                    next_polys.append(cp)
                    continue
                if sub_inter.geom_type == "LineString":
                    sc = np.asarray(sub_inter.coords, float)
                    sa, sb = sc[0], sc[-1]
                elif hasattr(sub_inter, "geoms"):
                    best_g = max((g for g in sub_inter.geoms if g.length > 0), key=lambda g: g.length)
                    sc = np.asarray(best_g.coords, float)
                    sa, sb = sc[0], sc[-1]
                else:
                    next_polys.append(cp)
                    continue
                split_res = _split_poly2d_by_segment(cp, sa, sb)
                if split_res is not None and len(split_res) >= 2:
                    next_polys.extend(split_res)
                    did_split = True
                else:
                    next_polys.append(cp)
            current_polys = next_polys

        if did_split and len(current_polys) >= 2:
            replacements[f] = current_polys

    if not replacements:
        raise FaceError("Draw the split line across a top roof face.")

    out = solid._replace_faces(replacements)
    if not out.is_closed() or out.volume() <= 0.0:
        raise FaceError("Could not split that roof face cleanly.")
    return piece.with_solid(out)


def _find_fascia_faces(solid: Solid, p: np.ndarray, q: np.ndarray, out_dir: np.ndarray) -> list[int]:
    """Find outer vertical fascia face(s) lying on eave segment ``p -> q`` facing ``out_dir``."""
    normals = solid.normals()
    V = solid.vertices
    d2 = q[:2] - p[:2]
    L = float(np.hypot(d2[0], d2[1]))
    if L < 1e-6:
        return []
    t2 = d2 / L
    n2 = out_dir[:2]
    plane_d = float(p[:2] @ n2)

    hits: list[int] = []
    for f, face in enumerate(solid.faces):
        if float(normals[f] @ out_dir) < 0.96:
            continue
        pts = V[face[0]]
        if float(np.abs(pts[:, :2] @ n2 - plane_d).max()) > 5e-3:
            continue
        proj = (pts[:, :2] - p[:2]) @ t2
        if float(proj.max()) > 1e-4 and float(proj.min()) < L - 1e-4:
            hits.append(f)
    return hits


def _slope_direction_for_fascia(solid: Solid, fascia_faces: Sequence[int], out_dir: np.ndarray) -> np.ndarray:
    """Compute the 3D vector ``(ox, oy, dz)`` per unit horizontal outward extension staying in the top roof plane."""
    normals = solid.normals()
    ef = solid._edge_faces()
    fascia_set = set(fascia_faces)
    candidates: list[tuple[float, np.ndarray]] = []

    for f in fascia_faces:
        for a, b in _pairs(solid.faces[f][0]):
            for g in ef.get((min(a, b), max(a, b)), []):
                if g in fascia_set:
                    continue
                ng = normals[g]
                if ng[2] > 0.05:
                    # Prefer the highest / largest adjacent top face
                    z_hi = float(solid.vertices[solid.faces[g][0], 2].max())
                    candidates.append((z_hi, ng))

    if not candidates:
        return np.array([out_dir[0], out_dir[1], 0.0], float)

    candidates.sort(key=lambda item: item[0], reverse=True)
    n_top = candidates[0][1]
    dz = -float(np.dot(n_top, out_dir)) / float(n_top[2])
    return np.array([float(out_dir[0]), float(out_dir[1]), dz], float)


def _all_faces_planar(solid: Solid, tol: float = 1e-3) -> bool:
    return all(solid._planar(f, tol=tol) for f in range(len(solid.faces)))


def extend_roof_eave_edge(piece: RoofPiece, edge_index: int, delta: float) -> RoofPiece:
    """Push or pull one specific eave edge of *piece* outward (``delta > 0``) or inward (``delta < 0``)
    by horizontal distance *delta* along its sloped roof plane, returning a watertight custom `RoofPiece`."""
    edges = piece.eave_edges()
    if not edges:
        raise FaceError("This roof has no eave edges to extend.")
    idx = int(edge_index)
    if not (0 <= idx < len(edges)):
        raise FaceError(f"Eave edge index {idx} is out of range (0..{len(edges) - 1}).")

    delta = float(delta)
    if abs(delta) < 1e-6:
        return piece.with_solid(piece.solid.copy())

    p, q, out = edges[idx]
    p = np.asarray(p, float)
    q = np.asarray(q, float)
    out = np.asarray(out, float)
    out_h = float(np.hypot(out[0], out[1]))
    if out_h < 1e-9:
        raise FaceError("Could not determine outward direction for that eave edge.")
    out = np.array([out[0] / out_h, out[1] / out_h, 0.0], float)

    work = piece.solid
    fascia_faces = _find_fascia_faces(work, p, q, out)
    if not fascia_faces:
        raise FaceError("Could not find a fascia face for that eave edge.")

    vec = _slope_direction_for_fascia(work, fascia_faces, out)
    vlen = float(np.linalg.norm(vec))
    dir_unit = vec / vlen
    d_along = delta * vlen

    # If pulling outward on a tall zero-overhang wall (e.g. high side of a shed roof), split off the top slab band
    thick = max(0.05, float(piece.spec.thickness))
    if delta > 0.0 and len(fascia_faces) == 1:
        f0 = fascia_faces[0]
        zlo, zhi = work._z_range(f0)
        if zhi - zlo > max(0.5, 2.2 * thick):
            # Vertical slab thickness along the sloped plane
            n_top_z = 1.0 / max(vlen, 1.0)
            thick_v = thick / max(n_top_z, 0.25)
            z_cut = zhi - thick_v
            if zlo + 0.05 < z_cut < zhi - 0.05:
                try:
                    cut = work.cut_walls(z_cut, faces=[f0])
                    band = [
                        g for g in _find_fascia_faces(cut, p, q, out)
                        if cut._z_range(g)[0] >= z_cut - 1e-3
                    ]
                    if band:
                        work = cut
                        fascia_faces = band
                except FaceError:
                    pass

    # Attempt 1: smooth stretch along sloped roof plane (crisp on gable, shed, flat eaves)
    try:
        cand = work.push_pull(fascia_faces, d_along, direction=dir_unit, new_sides=False, through=False)
        if cand.is_closed() and cand.volume() > 0.0 and _all_faces_planar(cand):
            return piece.with_solid(cand.merged_coplanar())
    except FaceError:
        pass

    # Attempt 2: clean cantilevered bump-out (delta > 0) or swept trim (delta < 0), e.g. hip roof eaves
    if delta > 0.0:
        try:
            cand = work.push_pull(fascia_faces, d_along, direction=dir_unit, new_sides=True, through=False)
            cand = cand.merged_coplanar()
            if cand.is_closed() and cand.volume() > 0.0:
                return piece.with_solid(cand)
        except FaceError:
            pass
    else:
        try:
            cand = work.push_pull(fascia_faces[0], d_along, direction=dir_unit, new_sides=False, through=True)
            cand = cand.merged_coplanar()
            if cand.is_closed() and cand.volume() > 0.0:
                return piece.with_solid(cand)
        except FaceError:
            pass

    raise FaceError("Can't extend that roof eave edge that far.")


# =========================================================================== Convenience Project Helpers
def add_roof_wing_to_project(
    prj,
    spec: ManualRoofWingSpec,
    *,
    roof_color: tuple[int, int, int] = DEFAULT_ROOF_COLOR,
    wall_color: tuple[int, int, int] = DEFAULT_WALL_COLOR,
    name: str | None = None,
    checkpoint: bool = True,
) -> ModelObject:
    """Create a manual roof wing `ModelObject` and append it to *prj* (optionally with one undo step)."""
    base_name = (name if name is not None else spec.name).strip() or f"{WING_LABELS.get(spec.kind, spec.kind.title())} Roof Wing"
    model = build_roof_wing_model(
        spec,
        roof_color=roof_color,
        wall_color=wall_color,
        name=prj._unique_model_name(base_name),
        model_id=prj._next_model_id(),
        layer=prj.current_layer,
    )
    if checkpoint:
        prj.checkpoint()
    prj.models.append(model)
    return model


def add_profile_roof_to_project(
    prj,
    origin_xyz,
    u_axis,
    v_axis,
    profile_2d,
    depth: float,
    *,
    overhang_start: float = 0.0,
    overhang_end: float = 0.0,
    roof_color: tuple[int, int, int] = DEFAULT_ROOF_COLOR,
    wall_color: tuple[int, int, int] = DEFAULT_WALL_COLOR,
    name: str = "Extruded Roof",
    checkpoint: bool = True,
) -> ModelObject:
    """Create an extruded profile roof `ModelObject` and append it to *prj* (optionally with one undo step)."""
    model = build_profile_roof_model(
        origin_xyz,
        u_axis,
        v_axis,
        profile_2d,
        depth,
        overhang_start=overhang_start,
        overhang_end=overhang_end,
        roof_color=roof_color,
        wall_color=wall_color,
        name=prj._unique_model_name(str(name or "Extruded Roof")),
        model_id=prj._next_model_id(),
        layer=prj.current_layer,
    )
    if checkpoint:
        prj.checkpoint()
    prj.models.append(model)
    return model
