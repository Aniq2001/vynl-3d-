"""Manual 3D Structural Framing Builder — 100% offline, deterministic, zero AI.

Enables manual stick-by-stick 3D construction of timber & galvanized steel frames
like raised pier + joist sub-frames, decking, A-frame / pitched roof skeletons,
and arbitrary point-to-point structural members:

1. **Single Member Builders**:
   - :func:`place_member_between` — connect any two 3D points ``p0 -> p1`` with a
     real structural profile (Timber Beam/Rafter, Timber Post, Galvanized C-Purlin 2"x4",
     Hollow Steel RHS 1.5"x3", Deck Plank, or Concrete Pier).
   - :func:`place_member_polar` — place a member from an origin using exact
     ``length``, ``pitch_deg``, and ``yaw_deg``.
   - :func:`place_pier` — place a detailed concrete footing pier with pad & cap plate.
2. **Layer-by-Layer Sub-Frame & Skeleton Builders**:
   - :func:`build_pier_joist_frame` — customizable raised concrete pier grid +
     primary bearers + perimeter rim + cross joists + optional timber deck planks,
     with per-layer toggles and separate editable parts (or grouped).
   - :func:`build_aframe_skeleton` — customizable A-frame / pitched roof skeleton
     with sole plates, paired sloped rafters, collar ties / loft beams, ridge beam,
     and slope-aligned roof purlins/battens.
3. **1D Linear & 2D Grid Array Tool**:
   - :func:`array_selection` — duplicate any selected piers, beams, purlins,
     trusses, or buildings in a 1D or 2D array (by spacing or total span), in one
     undo step.

Pure Python + NumPy + Shapely (zero Qt dependency).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Sequence

import numpy as np
from shapely.geometry import Polygon

from .loaders import MeshPart
from .outlines import triangulate_polygon
from .project import ModelObject, Project

# =========================================================================== Profiles & Materials
@dataclass(frozen=True)
class MemberProfile:
    key: str
    label: str
    default_width: float   # m (across local Y)
    default_depth: float   # m (across local Z)
    default_material: str
    wall_thickness: float = 0.003
    description: str = ""


PROFILES: dict[str, MemberProfile] = {
    "timber_beam": MemberProfile(
        "timber_beam", "Timber Beam / Rafter", 0.075, 0.15, "timber",
        description="Solid structural timber rafter, bearer, collar tie or ridge beam.",
    ),
    "timber_post": MemberProfile(
        "timber_post", "Timber Post / Column", 0.10, 0.10, "timber_dark",
        description="Square timber post, stud or vertical support column.",
    ),
    "cpurlin_2x4": MemberProfile(
        "cpurlin_2x4", 'Galvanized C-Purlin (2"×4")', 0.050, 0.100, "steel_galv",
        wall_thickness=0.003,
        description="Cold-formed lipped steel C-channel purlin / primary bearer.",
    ),
    "hollow_steel": MemberProfile(
        "hollow_steel", 'Hollow Steel RHS (1.5"×3")', 0.038, 0.075, "steel_galv",
        wall_thickness=0.0025,
        description="Rectangular hollow steel section for joists, studs & battens.",
    ),
    "deck_plank": MemberProfile(
        "deck_plank", "Timber Deck Plank", 0.145, 0.032, "timber",
        description="Timber floorboard / deck plank for raised platforms.",
    ),
    "concrete_pier": MemberProfile(
        "concrete_pier", "Concrete Pier / Footing", 0.22, 0.22, "concrete",
        description="Precast concrete pedestal pier with footing pad and cap plate.",
    ),
}

PROFILE_ORDER: tuple[str, ...] = (
    "timber_beam",
    "cpurlin_2x4",
    "hollow_steel",
    "timber_post",
    "deck_plank",
    "concrete_pier",
)

MATERIALS: dict[str, tuple[str, tuple[int, int, int]]] = {
    "timber": ("Warm Timber", (174, 118, 66)),
    "timber_dark": ("Dark Hardwood", (122, 82, 48)),
    "steel_galv": ("Galvanized Steel", (168, 174, 182)),
    "steel_black": ("Matte Black Steel", (48, 52, 58)),
    "concrete": ("Concrete", (184, 182, 176)),
}

MATERIAL_ORDER: tuple[str, ...] = (
    "timber",
    "timber_dark",
    "steel_galv",
    "steel_black",
    "concrete",
)

_BOX_FACES = np.array([
    (0, 3, 2), (0, 2, 1),  # -Z
    (4, 5, 6), (4, 6, 7),  # +Z
    (0, 1, 5), (0, 5, 4),  # -Y
    (3, 7, 6), (3, 6, 2),  # +Y
    (0, 4, 7), (0, 7, 3),  # -X
    (1, 2, 6), (1, 6, 5),  # +X
], dtype=np.int64)


# =========================================================================== Low-level 3D mesh builders
def _box_vf(x0: float, y0: float, z0: float, x1: float, y1: float, z1: float) -> tuple[np.ndarray, np.ndarray]:
    xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
    ya, yb = (y0, y1) if y0 <= y1 else (y1, y0)
    za, zb = (z0, z1) if z0 <= z1 else (z1, z0)
    if xb - xa < 1e-7 or yb - ya < 1e-7 or zb - za < 1e-7:
        return np.zeros((0, 3), float), np.zeros((0, 3), np.int64)
    V = np.array([
        (xa, ya, za), (xb, ya, za), (xb, yb, za), (xa, yb, za),
        (xa, ya, zb), (xb, ya, zb), (xb, yb, zb), (xa, yb, zb),
    ], dtype=float)
    return V, _BOX_FACES.copy()


def _extrude_yz_along_x(poly: Polygon, x0: float, x1: float) -> tuple[np.ndarray, np.ndarray]:
    """Extrude a 2D cross-section polygon in (Y, Z) along X from *x0* to *x1* (closed outward mesh)."""
    xa, xb = (x0, x1) if x0 <= x1 else (x1, x0)
    if xb - xa < 1e-7 or poly.is_empty:
        return np.zeros((0, 3), float), np.zeros((0, 3), np.int64)
    verts_list: list[np.ndarray] = []
    faces_list: list[np.ndarray] = []
    n0 = 0

    # End caps via polygon triangulation
    tris = triangulate_polygon(poly)
    if len(tris):
        k = len(tris) * 3
        yz = tris.reshape(-1, 2)
        # -X cap (normal -X -> flip winding)
        v_lo = np.column_stack([np.full(k, xa), yz[:, 0], yz[:, 1]])
        f_lo = np.arange(k, dtype=np.int64).reshape(-1, 3)[:, [0, 2, 1]] + n0
        verts_list.append(v_lo)
        faces_list.append(f_lo)
        n0 += k
        # +X cap (normal +X)
        v_hi = np.column_stack([np.full(k, xb), yz[:, 0], yz[:, 1]])
        f_hi = np.arange(k, dtype=np.int64).reshape(-1, 3) + n0
        verts_list.append(v_hi)
        faces_list.append(f_hi)
        n0 += k

    # Side walls for exterior (CCW -> outward) and interiors (CW -> inward)
    rings = [poly.exterior, *poly.interiors]
    for ring in rings:
        coords = np.asarray(ring.coords, float)
        if len(coords) < 3:
            continue
        for i in range(len(coords) - 1):
            y0, z0 = float(coords[i, 0]), float(coords[i, 1])
            y1, z1 = float(coords[i + 1, 0]), float(coords[i + 1, 1])
            if math.hypot(y1 - y0, z1 - z0) < 1e-8:
                continue
            v_quad = np.array([
                (xa, y0, z0), (xa, y1, z1),
                (xb, y1, z1), (xb, y0, z0),
            ], dtype=float)
            f_quad = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int64) + n0
            verts_list.append(v_quad)
            faces_list.append(f_quad)
            n0 += 4

    if not verts_list:
        return np.zeros((0, 3), float), np.zeros((0, 3), np.int64)
    return np.vstack(verts_list), np.vstack(faces_list)


def _merge_vf(items: Sequence[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    valid = [(V, F) for V, F in items if len(V) and len(F)]
    if not valid:
        return np.zeros((0, 3), float), np.zeros((0, 3), np.int64)
    offs = np.cumsum([0] + [len(V) for V, _ in valid[:-1]])
    return np.vstack([V for V, _ in valid]), np.vstack([F + int(o) for (_, F), o in zip(valid, offs)])


def material_rgb(material: str | tuple[int, int, int]) -> tuple[int, int, int]:
    if isinstance(material, (tuple, list)) and len(material) == 3:
        return (int(material[0]), int(material[1]), int(material[2]))
    return MATERIALS.get(str(material), MATERIALS["timber"])[1]


def build_profile_parts(
    profile: str,
    length: float,
    width: float | None = None,
    depth: float | None = None,
    material: str | tuple[int, int, int] | None = None,
    wall_t: float | None = None,
    part_name: str = "",
) -> list[MeshPart]:
    """Build closed local-space ``MeshPart`` geometry along ``+X`` in ``[0, length]``.

    Cross-section is centred around ``(Y=0, Z=0)`` for beams/posts/steel/planks so
    connecting Point A to Point B aligns along the member's centreline. For
    ``concrete_pier``, the pier runs along ``+X`` from base ``0`` to top ``length``
    with a wider footing pad at ``0`` and a steel cap plate at ``length``.
    """
    prof = PROFILES.get(profile, PROFILES["timber_beam"])
    L = max(0.02, float(length))
    W = max(0.01, float(prof.default_width if width is None else width))
    D = max(0.01, float(prof.default_depth if depth is None else depth))
    rgb = material_rgb(prof.default_material if material is None else material)
    t = max(0.0015, min(min(W, D) * 0.22, float(prof.wall_thickness if wall_t is None else wall_t)))
    label = part_name or prof.label

    if prof.key == "cpurlin_2x4":
        # True lipped C-channel cross-section in (Y, Z)
        hy, hz = W * 0.5, D * 0.5
        lip = min(D * 0.22, max(0.012, 4.0 * t))
        # Outer CCW trace of C-section (web on -Y, opening on +Y)
        pts = [
            (-hy, -hz), (hy, -hz), (hy, -hz + lip), (hy - t, -hz + lip),
            (hy - t, -hz + t), (-hy + t, -hz + t), (-hy + t, hz - t),
            (hy - t, hz - t), (hy - t, hz - lip), (hy, hz - lip),
            (hy, hz), (-hy, hz),
        ]
        poly = Polygon(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        V, F = _extrude_yz_along_x(poly, 0.0, L)
        return [MeshPart(vertices=V, faces=F, color=rgb, name=label)]

    if prof.key == "hollow_steel":
        # True hollow rectangular section (outer box with inner void)
        hy, hz = W * 0.5, D * 0.5
        iy, iz = max(0.002, hy - t), max(0.002, hz - t)
        outer = [(-hy, -hz), (hy, -hz), (hy, hz), (-hy, hz)]
        inner = [(-iy, -iz), (-iy, iz), (iy, iz), (iy, -iz)]  # CW hole
        poly = Polygon(outer, [inner])
        if not poly.is_valid:
            poly = poly.buffer(0)
        V, F = _extrude_yz_along_x(poly, 0.0, L)
        return [MeshPart(vertices=V, faces=F, color=rgb, name=label)]

    if prof.key == "concrete_pier":
        # Concrete footing pad (at x=0) + pedestal shaft + galvanized top cap plate (at x=L)
        pad_h = min(0.08, L * 0.22)
        cap_h = min(0.016, L * 0.08)
        pad_w, pad_d = W * 1.32, D * 1.32
        shaft_w, shaft_d = W * 0.88, D * 0.88
        V_conc, F_conc = _merge_vf([
            _box_vf(0.0, -pad_w * 0.5, -pad_d * 0.5, pad_h, pad_w * 0.5, pad_d * 0.5),
            _box_vf(pad_h, -shaft_w * 0.5, -shaft_d * 0.5, max(pad_h + 0.01, L - cap_h), shaft_w * 0.5, shaft_d * 0.5),
        ])
        V_cap, F_cap = _box_vf(max(pad_h + 0.01, L - cap_h), -W * 0.52, -D * 0.52, L, W * 0.52, D * 0.52)
        parts = [MeshPart(vertices=V_conc, faces=F_conc, color=rgb, name=f"{label} concrete")]
        if len(V_cap):
            parts.append(MeshPart(vertices=V_cap, faces=F_cap, color=MATERIALS["steel_galv"][1], name=f"{label} cap"))
        return parts

    # Solid rectangular member (timber_beam, timber_post, deck_plank)
    V, F = _box_vf(0.0, -W * 0.5, -D * 0.5, L, W * 0.5, D * 0.5)
    return [MeshPart(vertices=V, faces=F, color=rgb, name=label)]


# =========================================================================== 3D Orientation Math
def member_matrix_between(
    p0: Sequence[float],
    p1: Sequence[float],
    roll_deg: float = 0.0,
) -> tuple[np.ndarray, float, float, float]:
    """Compute a 4x4 local->world matrix placing local ``+X`` from *p0* to *p1*.

    Returns ``(matrix, length, pitch_deg, yaw_deg)``.
    Local ``+Z`` stays as close to world ``+Z`` as possible (with a clean horizontal
    reference when the member is vertical), then rotates by *roll_deg* around local ``+X``.
    """
    a = np.asarray(p0, dtype=float).reshape(3)
    b = np.asarray(p1, dtype=float).reshape(3)
    d = b - a
    length = float(np.linalg.norm(d))
    if length < 1e-6:
        raise ValueError("Start and end points must be separated by at least 1 mm.")
    ux = d / length
    horiz = math.hypot(float(d[0]), float(d[1]))
    pitch_deg = math.degrees(math.atan2(float(d[2]), horiz))
    yaw_deg = math.degrees(math.atan2(float(d[1]), float(d[0]))) if horiz > 1e-9 else 0.0

    world_z = np.array([0.0, 0.0, 1.0], dtype=float)
    if abs(float(np.dot(ux, world_z))) > 0.998:
        # Nearly vertical: pick +Y as side axis so local +Z aligns with -X/+X predictably
        ref = np.array([0.0, 1.0, 0.0], dtype=float)
        uz = np.cross(ux, ref)
        uz /= np.linalg.norm(uz)
        uy = np.cross(uz, ux)
        uy /= np.linalg.norm(uy)
    else:
        uy = np.cross(world_z, ux)
        uy /= np.linalg.norm(uy)
        uz = np.cross(ux, uy)
        uz /= np.linalg.norm(uz)

    if abs(float(roll_deg)) > 1e-6:
        rad = math.radians(float(roll_deg))
        c, s = math.cos(rad), math.sin(rad)
        uy, uz = c * uy + s * uz, -s * uy + c * uz

    M = np.eye(4, dtype=float)
    M[:3, 0] = ux
    M[:3, 1] = uy
    M[:3, 2] = uz
    M[:3, 3] = a
    return M, length, pitch_deg, yaw_deg


def _append_model(
    prj: Project,
    name: str,
    parts: list[MeshPart],
    matrix: np.ndarray,
    source: str,
) -> ModelObject:
    m = ModelObject(
        id=prj._next_model_id(),
        name=prj._unique_model_name(name),
        parts=parts,
        matrix=np.asarray(matrix, dtype=float),
        layer=prj.current_layer,
        source=source,
    )
    prj.models.append(m)
    return m


# =========================================================================== Single Member API
def place_member_between(
    prj: Project,
    p0: Sequence[float],
    p1: Sequence[float],
    *,
    profile: str = "timber_beam",
    width: float | None = None,
    depth: float | None = None,
    material: str | tuple[int, int, int] | None = None,
    roll_deg: float = 0.0,
    name: str = "",
    checkpoint: bool = True,
) -> ModelObject:
    """Place a single editable structural 3D member connecting *p0* to *p1*."""
    M, length, _pitch, _yaw = member_matrix_between(p0, p1, roll_deg=roll_deg)
    prof = PROFILES.get(profile, PROFILES["timber_beam"])
    parts = build_profile_parts(prof.key, length, width=width, depth=depth, material=material)
    if checkpoint:
        prj.checkpoint()
    label = name.strip() or f"{prof.label} ({length:.2f} m)"
    return _append_model(prj, label, parts, M, source=f"manual_frame:{prof.key}")


def place_member_polar(
    prj: Project,
    origin: Sequence[float],
    length: float,
    pitch_deg: float = 0.0,
    yaw_deg: float = 0.0,
    *,
    profile: str = "timber_beam",
    width: float | None = None,
    depth: float | None = None,
    material: str | tuple[int, int, int] | None = None,
    roll_deg: float = 0.0,
    name: str = "",
    checkpoint: bool = True,
) -> ModelObject:
    """Place a single editable structural member from *origin* with exact length, pitch° and yaw°."""
    L = max(0.02, float(length))
    p = math.radians(float(pitch_deg))
    y = math.radians(float(yaw_deg))
    a = np.asarray(origin, dtype=float).reshape(3)
    direction = np.array([math.cos(p) * math.cos(y), math.cos(p) * math.sin(y), math.sin(p)], dtype=float)
    b = a + direction * L
    return place_member_between(
        prj, a, b, profile=profile, width=width, depth=depth,
        material=material, roll_deg=roll_deg, name=name, checkpoint=checkpoint,
    )


def place_pier(
    prj: Project,
    x: float,
    y: float,
    z0: float = 0.0,
    height: float = 0.45,
    width: float = 0.22,
    *,
    name: str = "",
    checkpoint: bool = True,
) -> ModelObject:
    """Place a vertical concrete footing pier at ``(x, y, z0)`` rising to ``z0 + height``."""
    h = max(0.10, float(height))
    w = max(0.10, float(width))
    return place_member_between(
        prj, (float(x), float(y), float(z0)), (float(x), float(y), float(z0) + h),
        profile="concrete_pier", width=w, depth=w, material="concrete",
        name=name or "Concrete Pier", checkpoint=checkpoint,
    )


# =========================================================================== Grid / Spacing Helper
def grid_positions(lo: float, hi: float, max_spacing: float, min_count: int = 2) -> list[float]:
    """Return evenly spaced coordinates from *lo* to *hi* with step <= *max_spacing*."""
    span = float(hi) - float(lo)
    if span <= 1e-6:
        return [float(lo)]
    sp = max(0.05, float(max_spacing))
    n = max(int(min_count), int(math.ceil(span / sp)) + 1)
    return [float(v) for v in np.linspace(lo, hi, n)]


# =========================================================================== Pier & Joist Sub-Frame Builder
@dataclass
class PierJoistSpec:
    origin_x: float = 0.0
    origin_y: float = 0.0
    base_z: float = 0.0
    width: float = 6.1             # X span (m)
    length: float = 6.1            # Y span (m)
    pier_height: float = 0.45      # Concrete pier height (m)
    pier_width: float = 0.22       # Pier footing width (m)
    pier_spacing_x: float = 1.60   # Max pier spacing along X (m)
    pier_spacing_y: float = 1.60   # Max pier spacing along Y (m)
    bearer_profile: str = "cpurlin_2x4"
    joist_profile: str = "hollow_steel"
    joist_spacing: float = 0.61    # ~2 ft framing grid (m)
    material: str = "steel_galv"
    deck_material: str = "timber"
    plank_width: float = 0.145
    plank_thickness: float = 0.032
    plank_gap: float = 0.012
    include_piers: bool = True
    include_bearers: bool = True
    include_rim: bool = True
    include_joists: bool = True
    include_deck: bool = False
    separate_parts: bool = True    # True: every stick is editable; False: grouped cleanly

    @property
    def bearer_depth(self) -> float:
        return PROFILES.get(self.bearer_profile, PROFILES["cpurlin_2x4"]).default_depth

    @property
    def joist_depth(self) -> float:
        return PROFILES.get(self.joist_profile, PROFILES["hollow_steel"]).default_depth

    @property
    def deck_top_z(self) -> float:
        z = float(self.base_z) + float(self.pier_height)
        if self.include_bearers or self.include_rim:
            z += self.bearer_depth
        if self.include_joists:
            z += self.joist_depth
        if self.include_deck:
            z += float(self.plank_thickness)
        return z


def preview_pier_joist_counts(spec: PierJoistSpec) -> dict[str, int]:
    """Compute exact piece counts for live UI preview without modifying the project."""
    W, L = max(0.5, float(spec.width)), max(0.5, float(spec.length))
    inset_x = min(0.20, W * 0.12)
    inset_y = min(0.20, L * 0.12)
    xs_p = grid_positions(inset_x, W - inset_x, spec.pier_spacing_x, min_count=2)
    ys_p = grid_positions(inset_y, L - inset_y, spec.pier_spacing_y, min_count=2)
    ys_j = grid_positions(0.04, L - 0.04, spec.joist_spacing, min_count=2)
    n_planks = max(2, int(round(L / max(0.05, spec.plank_width + spec.plank_gap))))
    counts = {
        "piers": (len(xs_p) * len(ys_p)) if spec.include_piers else 0,
        "bearers": len(xs_p) if spec.include_bearers else 0,
        "rim": 4 if spec.include_rim else 0,
        "joists": len(ys_j) if spec.include_joists else 0,
        "planks": n_planks if spec.include_deck else 0,
    }
    counts["total"] = sum(counts.values())
    return counts


def build_pier_joist_frame(prj: Project, spec: PierJoistSpec, *, checkpoint: bool = True) -> dict[str, Any]:
    """Build a manual raised concrete pier + bearer + rim + joist + optional deck frame.

    Shares ``MeshPart`` geometry across identical members so even 100+ individual
    editable sticks render smoothly via GPU instancing.
    """
    W, L = max(0.5, float(spec.width)), max(0.5, float(spec.length))
    ox, oy, z0 = float(spec.origin_x), float(spec.origin_y), float(spec.base_z)
    pier_h = max(0.10, float(spec.pier_height))
    pier_w = max(0.10, float(spec.pier_width))

    b_prof = PROFILES.get(spec.bearer_profile, PROFILES["cpurlin_2x4"])
    j_prof = PROFILES.get(spec.joist_profile, PROFILES["hollow_steel"])
    b_w, b_d = b_prof.default_width, b_prof.default_depth
    j_w, j_d = j_prof.default_width, j_prof.default_depth

    inset_x = min(0.20, W * 0.12)
    inset_y = min(0.20, L * 0.12)
    xs_p = grid_positions(ox + inset_x, ox + W - inset_x, spec.pier_spacing_x, min_count=2)
    ys_p = grid_positions(oy + inset_y, oy + L - inset_y, spec.pier_spacing_y, min_count=2)

    if checkpoint:
        prj.checkpoint()

    created_ids: list[int] = []
    counts = {"piers": 0, "bearers": 0, "rim": 0, "joists": 0, "planks": 0}

    # 1. Concrete piers (shared parts for instancing!)
    if spec.include_piers:
        pier_parts = build_profile_parts("concrete_pier", pier_h, width=pier_w, depth=pier_w, material="concrete")
        idx = 1
        for x in xs_p:
            for y in ys_p:
                M, _, _, _ = member_matrix_between((x, y, z0), (x, y, z0 + pier_h))
                m = _append_model(prj, f"Concrete Pier {idx}", pier_parts, M, "manual_frame:concrete_pier")
                created_ids.append(m.id)
                idx += 1
        counts["piers"] = idx - 1

    z_bearer_mid = z0 + pier_h + b_d * 0.5
    z_bearer_top = z0 + pier_h + b_d

    # 2. Primary longitudinal bearers (along Y on pier lines)
    if spec.include_bearers:
        bearer_parts = build_profile_parts(b_prof.key, L, width=b_w, depth=b_d, material=spec.material)
        for i, x in enumerate(xs_p, 1):
            M, _, _, _ = member_matrix_between((x, oy, z_bearer_mid), (x, oy + L, z_bearer_mid))
            m = _append_model(prj, f"Primary Bearer {i}", bearer_parts, M, f"manual_frame:{b_prof.key}")
            created_ids.append(m.id)
        counts["bearers"] = len(xs_p)

    # 3. Perimeter rim beams enclosing the sub-frame
    if spec.include_rim:
        rim_x_parts = build_profile_parts(b_prof.key, W, width=b_w, depth=b_d, material=spec.material)
        rim_y_parts = build_profile_parts(b_prof.key, L, width=b_w, depth=b_d, material=spec.material)
        rim_specs = [
            ("Rim Beam Front", rim_x_parts, (ox, oy + b_w * 0.5, z_bearer_mid), (ox + W, oy + b_w * 0.5, z_bearer_mid)),
            ("Rim Beam Back", rim_x_parts, (ox, oy + L - b_w * 0.5, z_bearer_mid), (ox + W, oy + L - b_w * 0.5, z_bearer_mid)),
            ("Rim Beam Left", rim_y_parts, (ox + b_w * 0.5, oy, z_bearer_mid), (ox + b_w * 0.5, oy + L, z_bearer_mid)),
            ("Rim Beam Right", rim_y_parts, (ox + W - b_w * 0.5, oy, z_bearer_mid), (ox + W - b_w * 0.5, oy + L, z_bearer_mid)),
        ]
        for label, parts, p0, p1 in rim_specs:
            M, _, _, _ = member_matrix_between(p0, p1)
            m = _append_model(prj, label, parts, M, f"manual_frame:{b_prof.key}")
            created_ids.append(m.id)
        counts["rim"] = 4

    # 4. Cross joists resting on top of bearers (along X)
    z_joist_base = z_bearer_top if (spec.include_bearers or spec.include_rim) else (z0 + pier_h)
    z_joist_mid = z_joist_base + j_d * 0.5
    z_joist_top = z_joist_base + j_d
    if spec.include_joists:
        ys_j = grid_positions(oy + j_w * 0.5, oy + L - j_w * 0.5, spec.joist_spacing, min_count=2)
        joist_parts = build_profile_parts(j_prof.key, W, width=j_w, depth=j_d, material=spec.material)
        for i, y in enumerate(ys_j, 1):
            M, _, _, _ = member_matrix_between((ox, y, z_joist_mid), (ox + W, y, z_joist_mid))
            m = _append_model(prj, f"Floor Joist {i}", joist_parts, M, f"manual_frame:{j_prof.key}")
            created_ids.append(m.id)
        counts["joists"] = len(ys_j)

    # 5. Optional timber deck planks across X
    z_deck_base = z_joist_top if spec.include_joists else z_joist_base
    z_top = z_deck_base
    if spec.include_deck:
        pt = max(0.015, float(spec.plank_thickness))
        gap = max(0.0, float(spec.plank_gap))
        pitch = max(0.05, float(spec.plank_width) + gap)
        n_planks = max(2, int(round(L / pitch)))
        step = L / n_planks
        pw = max(0.03, step - gap)
        plank_parts = build_profile_parts("deck_plank", W, width=pw, depth=pt, material=spec.deck_material)
        z_pm = z_deck_base + pt * 0.5
        for i in range(n_planks):
            y_mid = oy + (i + 0.5) * step
            M, _, _, _ = member_matrix_between((ox, y_mid, z_pm), (ox + W, y_mid, z_pm))
            m = _append_model(prj, f"Deck Plank {i + 1}", plank_parts, M, "manual_frame:deck_plank")
            created_ids.append(m.id)
        counts["planks"] = n_planks
        z_top = z_deck_base + pt

    group_id = None
    if not spec.separate_parts and len(created_ids) > 1 and hasattr(prj, "make_group"):
        try:
            g = prj.make_group([], created_ids, name="Pier & Joist Frame")
            group_id = getattr(g, "id", None)
        except Exception:
            group_id = None

    return {
        "model_ids": created_ids,
        "group_id": group_id,
        "counts": counts,
        "total": len(created_ids),
        "deck_top_z": z_top,
    }


# =========================================================================== A-Frame / Pitched Roof Skeleton Builder
@dataclass
class AFrameSkeletonSpec:
    origin_x: float = 0.0
    origin_y: float = 0.0
    base_z: float = 0.65            # Floor / deck surface elevation (m)
    span_width: float = 6.1         # Base width across X (m)
    run_length: float = 6.1         # Length along Y (m)
    peak_height: float = 6.8        # Rise from base_z to apex peak (m)
    rafter_spacing: float = 0.80    # Spacing between A-frame bays along Y (m)
    collar_height: float = 2.65     # Height of loft collar ties above base_z (m)
    purlin_rows: int = 5            # Horizontal purlin/batten rows per slope side
    rafter_profile: str = "timber_beam"
    purlin_profile: str = "timber_beam"
    material: str = "timber"
    include_sole_plates: bool = True
    include_rafters: bool = True
    include_collar_ties: bool = True
    include_ridge: bool = True
    include_purlins: bool = True
    separate_parts: bool = True

    @property
    def pitch_deg(self) -> float:
        hw = max(0.25, float(self.span_width) * 0.5)
        return math.degrees(math.atan2(max(0.5, float(self.peak_height)), hw))

    @property
    def rafter_length(self) -> float:
        hw = max(0.25, float(self.span_width) * 0.5)
        return math.hypot(hw, max(0.5, float(self.peak_height)))


def preview_aframe_counts(spec: AFrameSkeletonSpec) -> dict[str, int]:
    L = max(0.5, float(spec.run_length))
    ys = grid_positions(0.05, L - 0.05, spec.rafter_spacing, min_count=2)
    n_bays = len(ys)
    rows = max(0, int(spec.purlin_rows))
    counts = {
        "sole_plates": 2 if spec.include_sole_plates else 0,
        "rafters": (n_bays * 2) if spec.include_rafters else 0,
        "collar_ties": n_bays if spec.include_collar_ties else 0,
        "ridge": 1 if spec.include_ridge else 0,
        "purlins": (rows * 2) if spec.include_purlins else 0,
    }
    counts["total"] = sum(counts.values())
    return counts


def build_aframe_skeleton(prj: Project, spec: AFrameSkeletonSpec, *, checkpoint: bool = True) -> dict[str, Any]:
    """Build a manual stick-by-stick A-frame / pitched roof skeleton.

    Every rafter, collar tie, sole plate, ridge beam, and slope purlin is placed with
    accurate 3D pitch & roll orientation and shares ``MeshPart`` arrays per member type.
    """
    W = max(0.8, float(spec.span_width))
    L = max(0.5, float(spec.run_length))
    H = max(0.6, float(spec.peak_height))
    ox, oy, z0 = float(spec.origin_x), float(spec.origin_y), float(spec.base_z)
    hw = W * 0.5
    cx = ox + hw

    r_prof = PROFILES.get(spec.rafter_profile, PROFILES["timber_beam"])
    p_prof = PROFILES.get(spec.purlin_profile, PROFILES["timber_beam"])
    r_w, r_d = r_prof.default_width, r_prof.default_depth
    # Purlins/battens are slightly slimmer than primary rafters if using timber_beam
    p_w = 0.055 if p_prof.key == "timber_beam" else p_prof.default_width
    p_d = 0.075 if p_prof.key == "timber_beam" else p_prof.default_depth

    ys = grid_positions(oy + r_w * 0.5, oy + L - r_w * 0.5, spec.rafter_spacing, min_count=2)
    slope_len = math.hypot(hw, H)
    pitch_deg = math.degrees(math.atan2(H, hw))

    if checkpoint:
        prj.checkpoint()

    created_ids: list[int] = []
    counts = {"sole_plates": 0, "rafters": 0, "collar_ties": 0, "ridge": 0, "purlins": 0}

    # 1. Left & right bottom sole plates along Y
    sole_h = 0.055
    if spec.include_sole_plates:
        sole_parts = build_profile_parts(r_prof.key, L, width=max(0.09, r_w), depth=sole_h, material="timber_dark" if spec.material == "timber" else spec.material)
        for label, sx in (("Sole Plate Left", ox + r_w * 0.5), ("Sole Plate Right", ox + W - r_w * 0.5)):
            M, _, _, _ = member_matrix_between((sx, oy, z0 + sole_h * 0.5), (sx, oy + L, z0 + sole_h * 0.5))
            m = _append_model(prj, label, sole_parts, M, f"manual_frame:{r_prof.key}")
            created_ids.append(m.id)
        counts["sole_plates"] = 2

    # 2. Paired sloped rafters at every bay along Y
    z_foot = z0 + (sole_h if spec.include_sole_plates else 0.0)
    z_peak = z0 + H
    rafter_parts = build_profile_parts(r_prof.key, slope_len, width=r_w, depth=r_d, material=spec.material)
    if spec.include_rafters:
        for i, y in enumerate(ys, 1):
            # Left rafter: (ox, y, z_foot) -> (cx, y, z_peak)
            M_l, _, _, _ = member_matrix_between((ox, y, z_foot), (cx, y, z_peak))
            ml = _append_model(prj, f"Rafter L{i}", rafter_parts, M_l, f"manual_frame:{r_prof.key}")
            created_ids.append(ml.id)
            # Right rafter: (ox + W, y, z_foot) -> (cx, y, z_peak)
            M_r, _, _, _ = member_matrix_between((ox + W, y, z_foot), (cx, y, z_peak))
            mr = _append_model(prj, f"Rafter R{i}", rafter_parts, M_r, f"manual_frame:{r_prof.key}")
            created_ids.append(mr.id)
        counts["rafters"] = len(ys) * 2

    # 3. Horizontal collar ties / loft beams spanning between each rafter pair at collar_height
    if spec.include_collar_ties:
        ch = max(0.4, min(H - 0.5, float(spec.collar_height)))
        frac = ch / max(0.01, z_peak - z_foot)
        half_span = hw * max(0.12, 1.0 - frac)
        tie_len = max(0.3, 2.0 * half_span)
        tie_z = z_foot + ch
        tie_parts = build_profile_parts(r_prof.key, tie_len, width=r_w * 0.9, depth=r_d * 0.9, material=spec.material)
        for i, y in enumerate(ys, 1):
            M, _, _, _ = member_matrix_between((cx - half_span, y, tie_z), (cx + half_span, y, tie_z))
            m = _append_model(prj, f"Collar Tie {i}", tie_parts, M, f"manual_frame:{r_prof.key}")
            created_ids.append(m.id)
        counts["collar_ties"] = len(ys)

    # 4. Longitudinal ridge beam along Y at the apex
    if spec.include_ridge:
        ridge_parts = build_profile_parts(r_prof.key, L, width=r_w * 1.05, depth=r_d * 1.15, material=spec.material)
        M, _, _, _ = member_matrix_between((cx, oy, z_peak - r_d * 0.35), (cx, oy + L, z_peak - r_d * 0.35))
        m = _append_model(prj, "Ridge Beam", ridge_parts, M, f"manual_frame:{r_prof.key}")
        created_ids.append(m.id)
        counts["ridge"] = 1

    # 5. Horizontal roof purlins / battens along Y seated cleanly on the outer face of both slopes
    rows = max(0, int(spec.purlin_rows))
    if spec.include_purlins and rows > 0:
        purlin_parts = build_profile_parts(p_prof.key, L, width=p_w, depth=p_d, material=spec.material)
        # Outward slope normals (in XZ plane)
        inv_s = 1.0 / max(1e-6, slope_len)
        n_left = np.array([-H * inv_s, 0.0, hw * inv_s], dtype=float)
        n_right = np.array([H * inv_s, 0.0, hw * inv_s], dtype=float)
        out_offset = (r_d * 0.5) + (p_d * 0.45)
        fracs = np.linspace(0.14, 0.90, rows)
        for idx, t in enumerate(fracs, 1):
            # Left slope point
            pl = np.array([ox + hw * t, oy, z_foot + (z_peak - z_foot) * t]) + n_left * out_offset
            M_l, _, _, _ = member_matrix_between(pl, pl + np.array([0.0, L, 0.0]), roll_deg=-pitch_deg)
            ml = _append_model(prj, f"Slope Purlin L{idx}", purlin_parts, M_l, f"manual_frame:{p_prof.key}")
            created_ids.append(ml.id)
            # Right slope point
            pr = np.array([ox + W - hw * t, oy, z_foot + (z_peak - z_foot) * t]) + n_right * out_offset
            M_r, _, _, _ = member_matrix_between(pr, pr + np.array([0.0, L, 0.0]), roll_deg=pitch_deg)
            mr = _append_model(prj, f"Slope Purlin R{idx}", purlin_parts, M_r, f"manual_frame:{p_prof.key}")
            created_ids.append(mr.id)
        counts["purlins"] = rows * 2

    group_id = None
    if not spec.separate_parts and len(created_ids) > 1 and hasattr(prj, "make_group"):
        try:
            g = prj.make_group([], created_ids, name="A-Frame Skeleton")
            group_id = getattr(g, "id", None)
        except Exception:
            group_id = None

    return {
        "model_ids": created_ids,
        "group_id": group_id,
        "counts": counts,
        "total": len(created_ids),
        "pitch_deg": pitch_deg,
        "rafter_length": slope_len,
    }


# =========================================================================== 1D Linear & 2D Grid Array
def array_selection(
    prj: Project,
    building_ids: Sequence[int],
    model_ids: Sequence[int],
    *,
    count1: int = 5,
    step1: Sequence[float] = (0.0, 0.80, 0.0),
    count2: int = 1,
    step2: Sequence[float] = (0.0, 0.0, 0.0),
    mode: str = "spacing",
    checkpoint: bool = True,
) -> dict[str, Any]:
    """Duplicate selected buildings/models in a 1D linear or 2D grid array.

    *count1* and *count2* include the original item at ``(0, 0)``, so ``count1=5, count2=1``
    creates 4 new copies (total 5). In ``mode="span"``, *step1* / *step2* are treated as
    the total span from first to last copy and divided evenly across ``count - 1`` intervals.
    All copies are created in a single undo step.
    """
    from .ui.clipboard_tools import paste_snapshot, snapshot_selection

    snap = snapshot_selection(prj, building_ids, model_ids)
    if not snap or (not snap.get("buildings") and not snap.get("models")):
        raise ValueError("Select at least one pier, beam, truss, model, or building to array.")

    n1 = max(1, min(100, int(count1)))
    n2 = max(1, min(50, int(count2)))
    if n1 * n2 <= 1:
        return {"building_ids": [], "model_ids": [], "created": 0}
    if n1 * n2 > 400:
        raise ValueError(f"Array of {n1}×{n2} ({n1 * n2}) exceeds safety limit of 400 instances.")

    v1 = np.asarray(step1, dtype=float).reshape(3)
    v2 = np.asarray(step2, dtype=float).reshape(3)
    if mode == "span":
        if n1 > 1:
            v1 = v1 / float(n1 - 1)
        if n2 > 1:
            v2 = v2 / float(n2 - 1)

    if checkpoint:
        prj.checkpoint()

    new_b: list[int] = []
    new_m: list[int] = []
    for i1 in range(n1):
        for i2 in range(n2):
            if i1 == 0 and i2 == 0:
                continue
            off = v1 * float(i1) + v2 * float(i2)
            res = paste_snapshot(prj, snap, offset=tuple(float(c) for c in off), checkpoint=False)
            new_b.extend(res.get("building_ids", []))
            new_m.extend(res.get("model_ids", []))

    return {
        "building_ids": new_b,
        "model_ids": new_m,
        "created": len(new_b) + len(new_m),
    }


def frame_summary(prj: Project) -> dict[str, Any]:
    """Summarize manually placed framing members in *prj*."""
    members = [m for m in getattr(prj, "models", []) if str(getattr(m, "source", "")).startswith("manual_frame:")]
    by_profile: dict[str, int] = {}
    for m in members:
        k = m.source.split(":", 1)[1]
        by_profile[k] = by_profile.get(k, 0) + 1
    return {
        "count": len(members),
        "by_profile": by_profile,
    }
