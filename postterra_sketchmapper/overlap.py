"""3D model overlap prevention with clean vertical stacking support (pure Python, zero Qt).

Rules:
- No two collidable 3D models (buildings, drawn flat faces, placed/imported 3D models) may overlap /
  interpenetrate in 3D space.
- Side-by-side flush contact (shared wall edge / corner, XY intersection area <= ``XY_EPS``) is ALLOWED.
- Stacking cleanly on top (flush vertical contact ``upper.z0 >= lower.z1 - Z_EPS``, or a flat face drawn
  on top of a solid at ``abs(face.z0 - solid.z1) <= Z_EPS``) is ALLOWED.
- A door, a window or another component copy that sticks to a wall is meant to be IN its building: while it sits on a
  wall (or sloping roof) of a building, the two don't block each other. Off its wall it is a model like any other.
- What two things already share when one of them is taken (an old file, a chair under a table's box) never holds it:
  that thing lets it go, and every other one still stops it (``let_go``).
- Locked map/terrain/GeoTIFF/photo layers, 1D lines/edges, cut planes, guides, measurements, hidden items,
  and stickers/decals are EXCLUDED and never block drawing, placing, or moving.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import MultiPoint, MultiPolygon, Polygon

from . import face_make, lines3d, map_texture_copy, opening_fit, roofs
from .solid import _polygons

XY_EPS = 1e-4  # m²: footprints touching flush along an edge or corner have overlap <= XY_EPS
Z_EPS = 1e-3  # m: vertical flush contact tolerance for stacking on top
STACK_SUPPORT_RATIO = 0.85  # minimum fraction of candidate XY area supported by flat top(s) to auto-stack
_MAX_EXACT_TRIS = 2000  # above this triangle count, use XY convex hull for fast collider footprint
_MAX_STACK_LEVELS = 16

BLOCKED_MSG = "Models cannot overlap — place beside it or stack on top"

_NON_COLLIDABLE_SOURCES = (
    "map-photo:",
    "mapphoto:",
    "map:",
    "terrain:",
    "sandbox:",
    "auto:terrain",
    "auto:ground",
    "photo:",
    "tile:",
    "geotiff:",
    "cutplane",
    "lines:",
)
_IMAGE_EXTS = frozenset({".tif", ".tiff", ".geotiff", ".jpg", ".jpeg", ".png", ".bmp", ".webp", ".jp2"})


def stacked_msg(name: str) -> str:
    return f"Stacked on top of {name}"


def stopped_msg(name: str) -> str:
    return f"Stopped at {name} — models cannot overlap"


@dataclass(frozen=True)
class Collider:
    """2.5D/3D collision volume for a building, drawn flat face, or 3D model."""

    kind: str  # "building" | "model"
    item_id: int
    name: str
    footprint: Polygon | MultiPolygon
    z0: float
    z1: float
    is_flat: bool
    is_flat_top: bool
    top_footprint: Polygon | MultiPolygon | None
    bounds_xy: tuple[float, float, float, float]
    on_wall: tuple = ()  # ((where it sticks to a wall, the way it looks there), ...) of a door, a window, ...
    house: object = field(default=None, compare=False, repr=False)  # the Building it is of,
    went: object = field(default=None, compare=False, repr=False)  # and the 4x4 it was moved by since

    @property
    def height(self) -> float:
        return max(0.0, float(self.z1) - float(self.z0))


# =========================================================================== geometry helpers
def _clean_poly(geom) -> Polygon | MultiPolygon | None:
    """Return a valid non-empty polygonal geometry with area > XY_EPS, else None."""
    if geom is None or getattr(geom, "is_empty", True):
        return None
    if not geom.is_valid:
        try:
            geom = geom.buffer(0)
        except Exception:
            return None
    if isinstance(geom, Polygon):
        return geom if geom.area > XY_EPS else None
    polys = [p for p in _polygons(geom) if p.area > XY_EPS]
    if not polys:
        return None
    if len(polys) == 1:
        return polys[0]
    u = shapely.unary_union(polys)
    return u if (isinstance(u, (Polygon, MultiPolygon)) and not u.is_empty and u.area > XY_EPS) else None


def _solid_top_polygon(solid, z1: float, fallback_area: float) -> Polygon | MultiPolygon | None:
    """Union of upward horizontal faces of *solid* lying at *z1* (within Z_EPS), or None if pitched/non-flat."""
    if solid is None or not getattr(solid, "faces", None):
        return None
    V = np.asarray(solid.vertices, float)
    if not len(V):
        return None
    is_sheet = len(solid.faces) == 1
    top_polys = []
    for f in range(len(solid.faces)):
        try:
            n = solid.normal(f)
        except Exception:
            continue
        nz = float(n[2])
        if not (nz > 0.99 or (is_sheet and abs(nz) > 0.99)):
            continue
        loops = solid.faces[f]
        if not loops or len(loops[0]) < 3:
            continue
        ext_v = V[loops[0]]
        if float(np.max(np.abs(ext_v[:, 2] - z1))) > Z_EPS * 2.0:
            continue
        try:
            holes = [V[r][:, :2] for r in loops[1:] if len(r) >= 3]
            p = Polygon(ext_v[:, :2], holes)
            if not p.is_valid:
                p = p.buffer(0)
            if not p.is_empty and p.area > XY_EPS:
                top_polys.append(p)
        except Exception:
            continue
    if not top_polys:
        return None
    u = _clean_poly(shapely.unary_union(top_polys))
    if u is None:
        return None
    if fallback_area > XY_EPS and u.area < 0.05 * fallback_area:
        return None
    return u


def _mesh_footprint_and_top(V: np.ndarray, F: np.ndarray, z0: float, z1: float) -> tuple[
    Polygon | MultiPolygon | None, bool, Polygon | MultiPolygon | None
]:
    """Compute (footprint, is_flat_top, top_footprint) from world mesh (V, F)."""
    if len(V) < 3 or not len(F):
        return None, False, None
    lo, hi = V.min(axis=0), V.max(axis=0)
    dx, dy = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    if dx * dy <= XY_EPS:
        return None, False, None

    footprint = None
    if len(F) <= _MAX_EXACT_TRIS:
        T = V[F, :2]
        e1 = T[:, 1] - T[:, 0]
        e2 = T[:, 2] - T[:, 0]
        area2 = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
        keep = area2 > 1e-10
        if np.any(keep):
            try:
                footprint = _clean_poly(shapely.unary_union(shapely.polygons(T[keep])))
            except Exception:
                footprint = None
    if footprint is None:
        try:
            hull = MultiPoint(V[:, :2]).convex_hull
            footprint = _clean_poly(hull)
        except Exception:
            footprint = None
    if footprint is None:
        footprint = _clean_poly(shapely.box(float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1])))
    if footprint is None:
        return None, False, None

    if z1 - z0 <= Z_EPS:
        return footprint, True, footprint

    # Check for upward horizontal top triangles at z1
    V0, V1, V2 = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    cross = np.cross(V1 - V0, V2 - V0)
    lens = np.linalg.norm(cross, axis=1)
    good = lens > 1e-10
    top_poly = None
    if np.any(good):
        nz = np.zeros(len(F), float)
        nz[good] = cross[good, 2] / lens[good]
        z_min_tri = np.minimum(np.minimum(V0[:, 2], V1[:, 2]), V2[:, 2])
        top_mask = good & (nz > 0.99) & (z_min_tri >= z1 - Z_EPS * 2.0)
        if np.any(top_mask):
            top_tris = V[F[top_mask], :2]
            if len(top_tris) <= _MAX_EXACT_TRIS:
                try:
                    top_poly = _clean_poly(shapely.unary_union(shapely.polygons(top_tris)))
                except Exception:
                    top_poly = None
            if top_poly is None:
                try:
                    pts = top_tris.reshape(-1, 2)
                    top_poly = _clean_poly(MultiPoint(pts).convex_hull)
                except Exception:
                    top_poly = None
            if top_poly is not None and top_poly.area < 0.05 * footprint.area:
                top_poly = None
    return footprint, (top_poly is not None), top_poly


# =========================================================================== classification
def is_ground_or_terrain_model(m) -> bool:
    """True for map plates, GeoTIFFs, ground aerial photos, terrains, 1D lines, and cut planes."""
    if m is None:
        return True
    if lines3d.is_lines(m):
        return True
    src = str(getattr(m, "source", "") or "").strip().lower()
    if any(src.startswith(prefix) for prefix in _NON_COLLIDABLE_SOURCES):
        return True

    parts = getattr(m, "parts", None)
    if not parts:
        return True

    # Single-quad flat ground photo (mirrors ui/photo_grips.is_photo_ground without Qt)
    if len(parts) == 1:
        p = parts[0]
        pname = str(getattr(p, "name", "") or "").strip().lower()
        verts = np.asarray(getattr(p, "vertices", ()), float)
        faces = np.asarray(getattr(p, "faces", ()), int)
        if pname == "photo" and getattr(p, "image", None) is not None and verts.shape == (4, 3) and len(faces) == 2:
            if np.all(np.isfinite(verts)) and float(np.max(np.abs(verts[:, 2]))) <= 1e-3:
                return True
        if src:
            try:
                if Path(src).suffix.lower() in _IMAGE_EXTS and verts.shape == (4, 3) and len(faces) == 2:
                    if np.all(np.isfinite(verts)) and float(np.max(np.abs(verts[:, 2]))) <= 1e-3:
                        return True
            except Exception:
                pass

    try:
        if map_texture_copy.is_ground_map_model(m):
            return True
    except Exception:
        pass
    return False


def is_collidable_model(
    m,
    project=None,
    *,
    hidden_models: set[int] | None = None,
    locked_models: set[int] | None = None,
) -> bool:
    """True when ModelObject *m* participates in 3D overlap checks."""
    if m is None or not getattr(m, "parts", None):
        return False
    if bool(getattr(m, "locked", False)):
        return False
    mid = int(m.id)
    if locked_models is not None:
        if mid in locked_models:
            return False
    elif project is not None and hasattr(project, "locked_items"):
        if mid in project.locked_items()[1]:
            return False
    if hidden_models is not None:
        if mid in hidden_models:
            return False
    elif project is not None and hasattr(project, "hidden_items"):
        if mid in project.hidden_items()[1]:
            return False
    if is_ground_or_terrain_model(m):
        return False
    if m.triangles <= 0:
        return False
    return True


def is_collidable_building(
    b,
    project=None,
    *,
    hidden_buildings: set[int] | None = None,
    locked_buildings: set[int] | None = None,
) -> bool:
    """True when Building *b* participates in 3D overlap checks."""
    if b is None or getattr(b, "polygon", None) is None:
        return False
    bid = int(b.id)
    if locked_buildings is not None:
        if bid in locked_buildings:
            return False
    elif project is not None and hasattr(project, "locked_items"):
        if bid in project.locked_items()[0]:
            return False
    if hidden_buildings is not None:
        if bid in hidden_buildings:
            return False
    elif project is not None and hasattr(project, "hidden_items"):
        if bid in project.hidden_items()[0]:
            return False
    if b.polygon.is_empty or float(b.polygon.area) <= XY_EPS:
        return False
    return True


# =========================================================================== collider construction
def collider_from_building(b) -> Collider | None:
    """Build a Collider for a Building (including shaped Solid and RoofPiece heights)."""
    if b is None:
        return None
    poly = _clean_poly(b.polygon)
    if poly is None:
        return None
    z0 = float(b.base_z)
    z1 = max(float(b.roof_z), float(b.top_z) if b.top_z is not None else float(b.roof_z))
    if b.solid is not None and len(b.solid.vertices):
        sv_z = np.asarray(b.solid.vertices, float)[:, 2]
        z0 = min(z0, float(sv_z.min()))
        z1 = max(z1, float(sv_z.max()))
    if getattr(b, "roof", None) is not None and len(b.roof.solid.vertices):
        rv_z = np.asarray(b.roof.solid.vertices, float)[:, 2]
        z0 = min(z0, float(rv_z.min()))
        z1 = max(z1, float(rv_z.max()))
    if not (math.isfinite(z0) and math.isfinite(z1)):
        return None
    if z1 < z0:
        z0, z1 = z1, z0
    is_flat = (z1 - z0) <= Z_EPS

    if getattr(b, "roof", None) is not None:
        top_poly = _solid_top_polygon(b.roof.solid, z1, poly.area)
        is_flat_top = top_poly is not None
    elif b.solid is not None:
        top_poly = _solid_top_polygon(b.solid, z1, poly.area)
        is_flat_top = top_poly is not None
    else:
        is_flat_top = True
        top_poly = poly

    name = str(getattr(b, "name", "") or "").strip() or f"Building #{b.id}"
    return Collider(
        kind="building",
        item_id=int(b.id),
        name=name,
        footprint=poly,
        z0=z0,
        z1=z1,
        is_flat=is_flat,
        is_flat_top=is_flat_top,
        top_footprint=top_poly,
        bounds_xy=poly.bounds,
        house=b,
    )


def collider_from_model(m, matrix=None) -> Collider | None:
    """Build a Collider for a ModelObject (drawn flat face or 3D mesh model)."""
    if m is None or not getattr(m, "parts", None):
        return None
    mat = m.matrix if matrix is None else np.asarray(matrix, float).reshape(4, 4)

    # Fast exact path for drawn flat faces when using model's own matrix
    if matrix is None and str(getattr(m, "source", "") or "").startswith(face_make.SOURCE):
        flat = face_make.face_of(m)
        if flat is not None:
            plane, poly2d = flat
            if abs(float(plane.n[2])) > 0.99:
                ext = plane.world(np.asarray(poly2d.exterior.coords, float)[:-1])
                holes = [plane.world(np.asarray(r.coords, float)[:-1])[:, :2] for r in poly2d.interiors]
                fp = _clean_poly(Polygon(ext[:, :2], holes))
                if fp is None:
                    return None
                z = float(ext[:, 2].mean())
                name = str(getattr(m, "name", "") or "").strip() or f"Model #{m.id}"
                return Collider(
                    kind="model",
                    item_id=int(m.id),
                    name=name,
                    footprint=fp,
                    z0=z,
                    z1=z,
                    is_flat=True,
                    is_flat_top=True,
                    top_footprint=fp,
                    bounds_xy=fp.bounds,
                )
            # Vertical/sloped drawn flat face: check XY projection; pure vertical faces have ~0 XY area
            V, F = m.world_mesh()
            if not len(V) or not len(F):
                return None
            z0, z1 = float(V[:, 2].min()), float(V[:, 2].max())
            fp, is_flat_top, top_fp = _mesh_footprint_and_top(V, F, z0, z1)
            if fp is None:
                return None
            name = str(getattr(m, "name", "") or "").strip() or f"Model #{m.id}"
            return Collider(
                kind="model",
                item_id=int(m.id),
                name=name,
                footprint=fp,
                z0=z0,
                z1=z1,
                is_flat=(z1 - z0) <= Z_EPS,
                is_flat_top=is_flat_top,
                top_footprint=top_fp,
                bounds_xy=fp.bounds,
            )

    # General 3D model (supports custom transform matrix)
    V_list, F_list, base = [], [], 0
    flip = float(np.linalg.det(mat[:3, :3])) < 0
    for p in m.parts:
        pv = np.asarray(p.vertices, float)
        pf = np.asarray(p.faces, np.int64)
        if not len(pv) or not len(pf):
            continue
        wv = pv @ mat[:3, :3].T + mat[:3, 3]
        V_list.append(wv)
        F_list.append((pf[:, ::-1] if flip else pf) + base)
        base += len(wv)
    if not V_list:
        return None
    V = np.vstack(V_list)
    F = np.vstack(F_list)
    if not np.all(np.isfinite(V)):
        return None
    z0, z1 = float(V[:, 2].min()), float(V[:, 2].max())
    fp, is_flat_top, top_fp = _mesh_footprint_and_top(V, F, z0, z1)
    if fp is None:
        return None
    name = str(getattr(m, "name", "") or "").strip() or f"Model #{m.id}"
    return Collider(
        kind="model",
        item_id=int(m.id),
        name=name,
        footprint=fp,
        z0=z0,
        z1=z1,
        is_flat=(z1 - z0) <= Z_EPS,
        is_flat_top=is_flat_top,
        top_footprint=top_fp,
        bounds_xy=fp.bounds,
    )


def collider_from_polygon(
    poly,
    z0: float,
    z1: float,
    *,
    name: str = "Candidate",
    kind: str = "building",
    item_id: int = -1,
    is_flat_top: bool = True,
) -> Collider | None:
    """Build a Collider from a 2D shapely polygon and world Z span [z0, z1]."""
    fp = _clean_poly(poly)
    if fp is None:
        return None
    z0, z1 = float(z0), float(z1)
    if not (math.isfinite(z0) and math.isfinite(z1)):
        return None
    if z1 < z0:
        z0, z1 = z1, z0
    is_flat = (z1 - z0) <= Z_EPS
    flat_top = True if is_flat else bool(is_flat_top)
    return Collider(
        kind=kind,
        item_id=int(item_id),
        name=str(name),
        footprint=fp,
        z0=z0,
        z1=z1,
        is_flat=is_flat,
        is_flat_top=flat_top,
        top_footprint=fp if flat_top else None,
        bounds_xy=fp.bounds,
    )


def collider_from_solid(
    solid,
    *,
    name: str = "Candidate",
    kind: str = "building",
    item_id: int = -1,
) -> Collider | None:
    """Build a Collider directly from a Solid (e.g. during Push/Pull preview/commit)."""
    if solid is None or not len(getattr(solid, "vertices", ())):
        return None
    try:
        fp = _clean_poly(solid.footprint())
    except Exception:
        fp = None
    if fp is None:
        V = np.asarray(solid.vertices, float)
        fp = _clean_poly(MultiPoint(V[:, :2]).convex_hull)
    if fp is None:
        return None
    V = np.asarray(solid.vertices, float)
    z0, z1 = float(V[:, 2].min()), float(V[:, 2].max())
    is_flat = (z1 - z0) <= Z_EPS
    top_fp = _solid_top_polygon(solid, z1, fp.area)
    return Collider(
        kind=kind,
        item_id=int(item_id),
        name=str(name),
        footprint=fp,
        z0=z0,
        z1=z1,
        is_flat=is_flat,
        is_flat_top=top_fp is not None,
        top_footprint=top_fp,
        bounds_xy=fp.bounds,
    )


def collider_from_points(
    points,
    *,
    name: str = "Face",
    kind: str = "model",
    item_id: int = -1,
) -> Collider | None:
    """Build a Collider from a closed 3D loop of points (for flat face validation before commit)."""
    P = np.asarray(points, float)
    if P.ndim != 2 or len(P) < 3 or P.shape[1] < 3 or not np.all(np.isfinite(P)):
        return None
    z0, z1 = float(P[:, 2].min()), float(P[:, 2].max())
    if z1 - z0 > Z_EPS * 5.0:
        # Sloped / vertical loop: check if its XY projection has meaningful area
        fp = _clean_poly(Polygon(P[:, :2]))
        if fp is None:
            return None
        return Collider(
            kind=kind,
            item_id=int(item_id),
            name=str(name),
            footprint=fp,
            z0=z0,
            z1=z1,
            is_flat=False,
            is_flat_top=False,
            top_footprint=None,
            bounds_xy=fp.bounds,
        )
    fp = _clean_poly(Polygon(P[:, :2]))
    if fp is None:
        return None
    z = 0.5 * (z0 + z1)
    return Collider(
        kind=kind,
        item_id=int(item_id),
        name=str(name),
        footprint=fp,
        z0=z,
        z1=z,
        is_flat=True,
        is_flat_top=True,
        top_footprint=fp,
        bounds_xy=fp.bounds,
    )


def _cut_opening_models_for(project, bids: set[int]) -> set[int]:
    """Model IDs inside cut_opening component groups (windows/doors recessed in walls of *bids*), and of what else
    sticks to a wall of them (a balcony)."""
    if not bids or not getattr(project, "groups", None):
        return set()
    b_polys = []
    for bid in bids:
        b = project.building(bid)
        if b is not None and b.polygon is not None and not b.polygon.is_empty:
            b_polys.append((b.polygon.buffer(0.25), float(b.base_z) - 0.1,
                            max(float(b.roof_z), float(b.top_z) if b.top_z is not None else float(b.roof_z)) + 0.1))
    if not b_polys:
        return set()
    out: set[int] = set()
    for g in project.groups:
        cdef = project.definition(g.definition) if g.definition else None
        if cdef is None or not getattr(cdef, "cut_opening", False):
            continue
        _gb, gm = project.group_items(g.id)
        for mid in gm:
            m = project.model(mid)
            if m is None:
                continue
            lo, hi = m.bounds()
            box_xy = shapely.box(float(lo[0]), float(lo[1]), float(hi[0]), float(hi[1]))
            for bpoly, bz0, bz1 in b_polys:
                if float(hi[2]) >= bz0 and float(lo[2]) <= bz1 and bpoly.intersects(box_xy):
                    out.add(int(mid))
                    break
    homes = [roofs.whole(b) for b in map(project.building, bids) if b is not None]
    for mid, (p, n) in opening_fit.on_walls(project).items():
        m = project.model(mid)
        if mid not in out and m is not None:
            ends = np.array(m.bounds(), float)
            corners = np.array([[ends[i, 0], ends[j, 1], ends[k, 2]] for i in (0, 1) for j in (0, 1) for k in (0, 1)])
            if any(opening_fit.sits_on(s, p, n, corners) for s in homes):
                out.add(int(mid))
    return out


def iter_colliders(
    project,
    ignore_buildings: Iterable[int] = (),
    ignore_models: Iterable[int] = (),
    *,
    hidden_buildings: Iterable[int] | None = None,
    hidden_models: Iterable[int] | None = None,
    include_drawn_faces: bool = True,
    exclude_attached_to_ignored: bool = True,
) -> list[Collider]:
    """Return all active collidable buildings and models in *project*, excluding ignored, locked, hidden,
    map/terrain/photo, and 1D line items."""
    if project is None:
        return []
    ign_b = {int(i) for i in (ignore_buildings or ())}
    ign_m = {int(i) for i in (ignore_models or ())}
    if exclude_attached_to_ignored and ign_b:
        if hasattr(project, "_with_attached"):
            ign_m = set(project._with_attached(ign_b, ign_m))
        ign_m |= _cut_opening_models_for(project, ign_b)

    prj_hb, prj_hm = project.hidden_items() if hasattr(project, "hidden_items") else (set(), set())
    hb = set(prj_hb) | ({int(i) for i in hidden_buildings} if hidden_buildings is not None else set())
    hm = set(prj_hm) | ({int(i) for i in hidden_models} if hidden_models is not None else set())
    lb, lm = project.locked_items() if hasattr(project, "locked_items") else (set(), set())

    out: list[Collider] = []
    for b in getattr(project, "buildings", ()):
        if int(b.id) in ign_b:
            continue
        if not is_collidable_building(b, hidden_buildings=hb, locked_buildings=lb):
            continue
        c = collider_from_building(b)
        if c is not None:
            out.append(c)

    for m in getattr(project, "models", ()):
        if int(m.id) in ign_m:
            continue
        if not include_drawn_faces and str(getattr(m, "source", "") or "").startswith(face_make.SOURCE):
            continue
        if not is_collidable_model(m, hidden_models=hm, locked_models=lm):
            continue
        c = collider_from_model(m)
        if c is not None:
            out.append(c)

    return mark_on_walls(project, out)


def mark_on_walls(project, colliders: Iterable[Collider | None], pose: dict | None = None) -> list[Collider]:
    """*colliders* (without the Nones), with ``on_wall`` set for the doors, windows, ... that stick to a wall. *pose*:
    {number of a model: its matrix} when the colliders are where the models were, not where they are."""
    out = [c for c in colliders if c is not None]
    if not any(c.kind == "model" for c in out) or not getattr(project, "groups", None):
        return out
    hung = opening_fit.on_walls(project)
    for i, c in enumerate(out):
        if c.kind == "model" and c.item_id in hung:
            spots = (hung[c.item_id],)
            if pose is not None and pose.get(c.item_id) is not None:
                was = np.asarray(pose[c.item_id], float).reshape(4, 4)
                spots = _moved_spots(spots, was @ np.linalg.inv(project.model(c.item_id).matrix))
            out[i] = replace(c, on_wall=spots)
    return out


def _moved_spots(spots: tuple, a: np.ndarray) -> tuple:
    """Collider.on_wall of a thing moved by the 4x4 *a*."""
    turn = np.linalg.inv(a[:3, :3]).T
    rows = [(a[:3, :3] @ p + a[:3, 3], turn @ n) for p, n in spots]
    return tuple((p, n / max(float(np.linalg.norm(n)), 1e-12)) for p, n in rows)


def _on_its_wall(thing: Collider, house: Collider) -> bool:
    """Does the door, window, ... *thing* sit on a wall or a sloping roof of the building *house*?"""
    if not thing.on_wall or house.house is None:
        return False
    xy = np.asarray(thing.footprint.convex_hull.exterior.coords, float)[:-1]
    body = np.vstack([np.column_stack([xy, np.full(len(xy), z)]) for z in (thing.z0, thing.z1)])
    spots = thing.on_wall
    if house.went is not None:  # looked at where the building was
        back = np.linalg.inv(house.went)
        spots, body = _moved_spots(spots, back), body @ back[:3, :3].T + back[:3, 3]
    s = roofs.whole(house.house)
    return all(opening_fit.sits_on(s, p, n, body) for p, n in spots)


def colliders_from_pose(project, base: dict, bids: Iterable[int] = (), mids: Iterable[int] = ()) -> list[Collider]:
    """Build Colliders for items captured in a Project.item_pose / building_pose dict *base*."""
    out: list[Collider] = []
    lb, lm = project.locked_items() if hasattr(project, "locked_items") else (set(), set())
    hb, hm = project.hidden_items() if hasattr(project, "hidden_items") else (set(), set())

    b_map = base.get("buildings") or {}
    m_map = base.get("models") or {}
    want_b = {int(i) for i in bids} if bids else set(b_map)
    want_m = {int(i) for i in mids} | set(base.get("along", ())) if mids else set(m_map)

    for bid in want_b:
        if bid in lb or bid in hb:
            continue
        b = b_map.get(bid)
        if b is not None:
            c = collider_from_building(b)
            if c is not None:
                out.append(c)

    for mid in want_m:
        if mid in lm or mid in hm:
            continue
        mat = m_map.get(mid)
        m = project.model(mid)
        if m is not None and mat is not None and is_collidable_model(m, hidden_models=hm, locked_models=lm):
            c = collider_from_model(m, matrix=mat)
            if c is not None:
                out.append(c)

    return mark_on_walls(project, out, m_map)


# =========================================================================== fast transforms
def shift_collider(c: Collider, dx: float, dy: float, dz: float = 0.0) -> Collider:
    """Translate *c* by (dx, dy, dz) without rebuilding meshes."""
    fp = affinity.translate(c.footprint, xoff=dx, yoff=dy) if (dx or dy) else c.footprint
    top_fp = None
    if c.top_footprint is not None:
        top_fp = affinity.translate(c.top_footprint, xoff=dx, yoff=dy) if (dx or dy) else c.top_footprint
    x0, y0, x1, y1 = c.bounds_xy
    went = None
    if c.house is not None:
        went = np.eye(4) if c.went is None else c.went.copy()
        went[:3, 3] += (dx, dy, dz)
    return Collider(
        kind=c.kind,
        item_id=c.item_id,
        name=c.name,
        footprint=fp,
        z0=c.z0 + dz,
        z1=c.z1 + dz,
        is_flat=c.is_flat,
        is_flat_top=c.is_flat_top,
        top_footprint=top_fp,
        bounds_xy=(x0 + dx, y0 + dy, x1 + dx, y1 + dy),
        on_wall=tuple((p + (dx, dy, dz), n) for p, n in c.on_wall),
        house=c.house,
        went=went,
    )


def transform_collider(c: Collider, matrix: np.ndarray) -> Collider | None:
    """Apply a vertical-preserving 4x4 affine transform (move/rotate-Z/scale/mirror) to *c*."""
    a = np.asarray(matrix, float).reshape(4, 4)
    params = [float(a[0, 0]), float(a[0, 1]), float(a[1, 0]), float(a[1, 1]), float(a[0, 3]), float(a[1, 3])]
    fp = _clean_poly(affinity.affine_transform(c.footprint, params))
    if fp is None:
        return None
    top_fp = None
    if c.top_footprint is not None:
        top_fp = _clean_poly(affinity.affine_transform(c.top_footprint, params))
    zs, zo = float(a[2, 2]), float(a[2, 3])
    za, zb = zs * c.z0 + zo, zs * c.z1 + zo
    z0, z1 = min(za, zb), max(za, zb)
    is_flat = (z1 - z0) <= Z_EPS
    is_flat_top = is_flat or (c.is_flat_top and zs > 0 and top_fp is not None)
    return Collider(
        kind=c.kind,
        item_id=c.item_id,
        name=c.name,
        footprint=fp,
        z0=z0,
        z1=z1,
        is_flat=is_flat,
        is_flat_top=is_flat_top,
        top_footprint=fp if is_flat else (top_fp if is_flat_top else None),
        bounds_xy=fp.bounds,
        on_wall=_moved_spots(c.on_wall, a) if c.on_wall else (),
        house=c.house,
        went=None if c.house is None else a if c.went is None else a @ c.went,
    )


# =========================================================================== core overlap test
def _aabb_xy_overlap(a_xy: tuple[float, float, float, float], b_xy: tuple[float, float, float, float]) -> bool:
    return not (
        a_xy[2] <= b_xy[0] + 1e-7
        or b_xy[2] <= a_xy[0] + 1e-7
        or a_xy[3] <= b_xy[1] + 1e-7
        or b_xy[3] <= a_xy[1] + 1e-7
    )


def xy_overlap_area(a: Collider | Polygon | MultiPolygon, b: Collider | Polygon | MultiPolygon) -> float:
    """Exact 2D XY intersection area in m² (0.0 for disjoint or edge-touching shapes)."""
    if isinstance(a, Collider) and isinstance(b, Collider):
        if not _aabb_xy_overlap(a.bounds_xy, b.bounds_xy):
            return 0.0
        pa, pb = a.footprint, b.footprint
    else:
        pa = a.footprint if isinstance(a, Collider) else a
        pb = b.footprint if isinstance(b, Collider) else b
        if pa is None or pb is None or pa.is_empty or pb.is_empty:
            return 0.0
        if not _aabb_xy_overlap(pa.bounds, pb.bounds):
            return 0.0
    try:
        inter = pa.intersection(pb)
    except Exception:
        try:
            inter = pa.buffer(0).intersection(pb.buffer(0))
        except Exception:
            return 0.0
    return float(inter.area) if not inter.is_empty else 0.0


def shapes_overlap(a: Collider, b: Collider) -> bool:
    """Exact 3D + flat-face overlap test.

    - Side-by-side touching flush (``xy_overlap_area <= XY_EPS``) -> False (allowed).
    - Stacked flush vertically (``a.z0 >= b.z1 - Z_EPS`` or ``b.z0 >= a.z1 - Z_EPS``) -> False (allowed).
    - 3D solid vs 3D solid -> True iff ``xy_overlap_area > XY_EPS`` and Z overlap > ``Z_EPS``.
    - Flat face vs 3D solid:
        * On top of solid (``abs(face.z0 - solid.z1) <= Z_EPS``) -> False (stacking allowed).
        * Strictly inside solid OR coplanar at solid's base -> True iff ``xy_overlap_area > XY_EPS``.
    - Flat face vs flat face at same Z (``abs(a.z0 - b.z0) <= Z_EPS``) -> True iff ``xy_overlap_area > XY_EPS``.
    - What sticks to a wall (``on_wall``) vs the building whose wall it sits on -> False: it is meant to be in it.
    """
    return _shapes_meet(a, b) and not _on_its_wall(a, b) and not _on_its_wall(b, a)


def _shapes_meet(a: Collider, b: Collider) -> bool:
    if not _aabb_xy_overlap(a.bounds_xy, b.bounds_xy):
        return False

    if a.is_flat and b.is_flat:
        if abs(a.z0 - b.z0) > Z_EPS:
            return False
        return xy_overlap_area(a, b) > XY_EPS

    if a.is_flat or b.is_flat:
        face, solid = (a, b) if a.is_flat else (b, a)
        fz = 0.5 * (face.z0 + face.z1)
        # On top of solid -> stacking allowed!
        if abs(fz - solid.z1) <= Z_EPS:
            return False
        # Strictly above or strictly below solid -> no overlap
        if fz > solid.z1 + Z_EPS or fz < solid.z0 - Z_EPS:
            return False
        # Strictly inside solid or coplanar at solid's base
        return xy_overlap_area(face, solid) > XY_EPS

    # Both are 3D solids
    if a.z0 >= b.z1 - Z_EPS or b.z0 >= a.z1 - Z_EPS:
        return False
    if min(a.z1, b.z1) - max(a.z0, b.z0) <= Z_EPS:
        return False
    return xy_overlap_area(a, b) > XY_EPS


def first_overlap(candidates: Sequence[Collider], colliders: Sequence[Collider]) -> str | None:
    """Return the name of the first collider overlapped by any candidate, or None if all clear."""
    for cand in candidates:
        for col in colliders:
            if shapes_overlap(cand, col):
                return col.name
    return None


def let_go(moving: Sequence[Collider], static: Sequence[Collider], originals=None) -> list[Collider]:
    """Those of *static* that stop *moving* (where it is before the change): not what it is in already, or it could
    never be taken out bit by bit. *originals* ((building ids, model ids) or None): what *moving* is a fresh copy of.
    A copy begins right in it and is not to be left there, so it stays solid."""
    kept = {(kind, int(i)) for kind, ids in zip(("building", "model"), originals or ()) for i in ids}
    return [c for c in static if (c.kind, c.item_id) in kept or first_overlap(moving, [c]) is None]


# =========================================================================== stack-on-top resolution
def resolve_placement(
    candidate: Collider,
    colliders: Sequence[Collider],
    *,
    allow_stack: bool = True,
    support_ratio: float = STACK_SUPPORT_RATIO,
) -> tuple[bool, float, str | None]:
    """Check whether *candidate* can be placed without overlapping *colliders*, optionally stacking cleanly on top.

    Returns ``(ok, resolved_z0, ref_name)``:
    - ``(True, candidate.z0, None)``: valid directly as-is (no overlap, no shift needed).
    - ``(True, stack_z, support_name)``: overlapped a flat-topped model and cleanly stacked on top at ``stack_z``.
    - ``(False, candidate.z0, blocker_name)``: blocked (cannot place or stack cleanly without overlap).
    """
    hits = [c for c in colliders if shapes_overlap(candidate, c)]
    if not hits:
        return True, float(candidate.z0), None
    if not allow_stack:
        return False, float(candidate.z0), hits[0].name

    cand_area = float(candidate.footprint.area)
    if cand_area <= XY_EPS:
        return False, float(candidate.z0), hits[0].name

    cur = candidate
    cur_hits = hits
    support_name: str | None = None

    for _level in range(_MAX_STACK_LEVELS):
        stack_z = max(float(c.z1) for c in cur_hits)
        if stack_z <= cur.z0 + Z_EPS:
            return False, float(candidate.z0), cur_hits[0].name

        # Flat-topped 3D colliders whose top lies at stack_z
        supporters = [
            c for c in colliders
            if c.is_flat_top
            and not c.is_flat
            and c.top_footprint is not None
            and abs(float(c.z1) - stack_z) <= Z_EPS
            and _aabb_xy_overlap(cur.bounds_xy, c.bounds_xy)
        ]
        if not supporters:
            return False, float(candidate.z0), cur_hits[0].name

        try:
            support_union = shapely.unary_union([c.top_footprint for c in supporters])
            supported_area = float(cur.footprint.intersection(support_union).area)
        except Exception:
            supported_area = 0.0

        if supported_area / cand_area < float(support_ratio):
            return False, float(candidate.z0), cur_hits[0].name

        # Primary supporter name (largest contact area)
        best_sup = max(supporters, key=lambda c: xy_overlap_area(cur.footprint, c.top_footprint))
        support_name = best_sup.name

        dz = stack_z - cur.z0
        cur = shift_collider(cur, 0.0, 0.0, dz)
        cur_hits = [c for c in colliders if shapes_overlap(cur, c)]
        if not cur_hits:
            return True, float(cur.z0), support_name

    return False, float(candidate.z0), cur_hits[0].name


def resolve_group_placement(
    candidates: Sequence[Collider],
    colliders: Sequence[Collider],
    *,
    allow_stack: bool = True,
    support_ratio: float = STACK_SUPPORT_RATIO,
) -> tuple[bool, float, str | None]:
    """Multi-item version of :func:`resolve_placement`.

    Returns ``(ok, dz_shift, ref_name)`` where ``dz_shift == 0.0`` when clear as-is, ``dz_shift > 0.0`` when
    stacked on top of ``ref_name``, or ``ok == False`` with ``ref_name`` set to the blocking collider's name.
    """
    if not candidates:
        return True, 0.0, None
    if len(candidates) == 1:
        ok, rz, ref = resolve_placement(candidates[0], colliders, allow_stack=allow_stack, support_ratio=support_ratio)
        return ok, (rz - candidates[0].z0 if ok else 0.0), ref

    blocker = first_overlap(candidates, colliders)
    if blocker is None:
        return True, 0.0, None
    if not allow_stack:
        return False, 0.0, blocker

    # Build combined footprint of bottom-most items in the group
    min_z0 = min(c.z0 for c in candidates)
    max_z1 = max(c.z1 for c in candidates)
    union_fp = _clean_poly(shapely.unary_union([c.footprint for c in candidates]))
    if union_fp is None:
        return False, 0.0, blocker

    env = Collider(
        kind="group",
        item_id=-1,
        name="Selection",
        footprint=union_fp,
        z0=min_z0,
        z1=max_z1,
        is_flat=(max_z1 - min_z0) <= Z_EPS,
        is_flat_top=False,
        top_footprint=None,
        bounds_xy=union_fp.bounds,
        on_wall=tuple(s for c in candidates for s in c.on_wall) if all(c.on_wall for c in candidates) else (),
    )
    ok, resolved_z, ref = resolve_placement(env, colliders, allow_stack=True, support_ratio=support_ratio)
    if not ok:
        return False, 0.0, ref or blocker
    dz = resolved_z - min_z0
    shifted = [shift_collider(c, 0.0, 0.0, dz) for c in candidates]
    still = first_overlap(shifted, colliders)
    if still is not None:
        return False, 0.0, still
    return True, dz, ref


# =========================================================================== clamp helpers (Push/Pull, Move, etc.)
def clamp_push_z(
    footprint,
    z0: float,
    z1: float,
    delta_z: float,
    colliders: Sequence[Collider],
    *,
    moving_top: bool = True,
) -> tuple[float, str | None]:
    """Clamp a vertical Push/Pull or height delta so it never penetrates models above or below.

    - For a flat level sheet (``z1 - z0 <= Z_EPS``):
      * ``delta_z > 0`` grows ``[z0, z0 + delta_z]`` up and clamps at ``min(upper.z0)``.
      * ``delta_z < 0`` grows ``[z0 + delta_z, z0]`` down and clamps at ``max(lower.z1)``.
    - For a 3D solid (``z1 - z0 > Z_EPS``):
      * ``moving_top=True, delta_z > 0`` grows ``z1`` up and clamps at ``min(upper.z0)``.
      * ``moving_top=False, delta_z < 0`` pulls bottom ``z0`` down and clamps at ``max(lower.z1)``.

    Returns ``(clamped_delta_z, blocker_name_or_None)``.
    """
    fp = footprint.footprint if isinstance(footprint, Collider) else _clean_poly(footprint)
    if fp is None or not colliders or abs(float(delta_z)) <= 1e-9:
        return float(delta_z), None

    z0, z1, dz = float(z0), float(z1), float(delta_z)
    if z1 < z0:
        z0, z1 = z1, z0
    is_sheet = (z1 - z0) <= Z_EPS
    fp_bounds = fp.bounds

    if dz > 0 and (moving_top or is_sheet):
        limit = z1 + dz
        blocker: str | None = None
        for c in colliders:
            if not _aabb_xy_overlap(fp_bounds, c.bounds_xy):
                continue
            if c.z0 < z1 - Z_EPS:  # beside it, or in it already: that doesn't hold it
                continue
            if c.z0 > z1 + dz + Z_EPS:
                continue
            if xy_overlap_area(fp, c.footprint) <= XY_EPS:
                continue
            if c.z0 < limit:
                limit = max(z1, float(c.z0))
                blocker = c.name
        clamped = max(0.0, limit - z1)
        if clamped < dz - 1e-6:
            return clamped, blocker
        return dz, None

    if dz < 0 and (not moving_top or is_sheet):
        limit = z0 + dz
        blocker = None
        for c in colliders:
            if not _aabb_xy_overlap(fp_bounds, c.bounds_xy):
                continue
            if c.z1 > z0 + Z_EPS:
                continue
            if c.z1 < z0 + dz - Z_EPS:
                continue
            if xy_overlap_area(fp, c.footprint) <= XY_EPS:
                continue
            if c.z1 > limit:
                limit = min(z0, float(c.z1))
                blocker = c.name
        clamped = min(0.0, limit - z0)
        if clamped > dz + 1e-6:
            return clamped, blocker
        return dz, None

    return dz, None


def clamp_move_delta(
    moving_colliders: Sequence[Collider],
    dx: float,
    dy: float,
    dz: float,
    static_colliders: Sequence[Collider],
    *,
    iters: int = 14,
) -> tuple[float, float, float, bool, str | None]:
    """Clamp a 3D translation ``(dx, dy, dz)`` of *moving_colliders* against *static_colliders*.

    Returns ``(cdx, cdy, cdz, clamped, blocker_name)``:
    - If target pose has zero overlap -> ``(dx, dy, dz, False, None)``.
    - If target pose overlaps -> binary-searches to exact flush contact along the motion vector (with
      single-axis wall-slide fallback if already touching flush while moving diagonally).
    """
    dx, dy, dz = float(dx), float(dy), float(dz)
    if not moving_colliders or not static_colliders:
        return dx, dy, dz, False, None

    def _hit(tx: float, ty: float, tz: float) -> str | None:
        shifted = [shift_collider(c, tx, ty, tz) for c in moving_colliders]
        return first_overlap(shifted, static_colliders)

    blocker = _hit(dx, dy, dz)
    if blocker is None:
        return dx, dy, dz, False, None

    # Check if starting pose itself is free
    start_hit = first_overlap(moving_colliders, static_colliders)
    if start_hit is not None:
        # In it from the start and not let go (let_go): a fresh copy waits until it is clear of its original
        return 0.0, 0.0, 0.0, True, blocker

    # Exact analytic vertical clamp for pure-Z moves (zero Z_EPS creep when already flush!)
    if abs(dx) <= 1e-7 and abs(dy) <= 1e-7 and abs(dz) > 1e-7:
        best_dz = dz
        best_blocker = blocker
        for mc in moving_colliders:
            if dz > 0.0:
                limit = mc.z1 + dz
                for sc in static_colliders:
                    if not _aabb_xy_overlap(mc.bounds_xy, sc.bounds_xy):
                        continue
                    if sc.z0 >= mc.z1 - Z_EPS and sc.z0 < limit and xy_overlap_area(mc.footprint, sc.footprint) > XY_EPS:
                        limit = float(sc.z0)
                        best_blocker = sc.name
                cand_dz = max(0.0, limit - mc.z1)
                if cand_dz < best_dz:
                    best_dz = cand_dz
            else:
                limit = mc.z0 + dz
                for sc in static_colliders:
                    if not _aabb_xy_overlap(mc.bounds_xy, sc.bounds_xy):
                        continue
                    if sc.z1 <= mc.z0 + Z_EPS and sc.z1 > limit and xy_overlap_area(mc.footprint, sc.footprint) > XY_EPS:
                        limit = float(sc.z1)
                        best_blocker = sc.name
                cand_dz = min(0.0, limit - mc.z0)
                if cand_dz > best_dz:
                    best_dz = cand_dz
        if abs(best_dz) <= Z_EPS:
            return 0.0, 0.0, 0.0, True, best_blocker
        return 0.0, 0.0, best_dz, True, best_blocker

    lo, hi = 0.0, 1.0
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if _hit(dx * mid, dy * mid, dz * mid) is None:
            lo = mid
        else:
            hi = mid

    cdx, cdy, cdz = dx * lo, dy * lo, dz * lo

    # Smooth wall-slide fallback when already flush against a wall and dragging diagonally
    if math.sqrt(cdx * cdx + cdy * cdy + cdz * cdz) <= Z_EPS and abs(dx) > 1e-5 and abs(dy) > 1e-5:
        slide_options = []
        for sx, sy in ((dx, 0.0), (0.0, dy)):
            if _hit(sx, sy, dz) is None:
                slide_options.append((math.hypot(sx - dx, sy - dy), sx, sy, dz))
            else:
                slo, shi = 0.0, 1.0
                for _ in range(iters):
                    smid = 0.5 * (slo + shi)
                    if _hit(sx * smid, sy * smid, dz * smid) is None:
                        slo = smid
                    else:
                        shi = smid
                rx, ry, rz = sx * slo, sy * slo, dz * slo
                if math.sqrt(rx * rx + ry * ry + rz * rz) > Z_EPS:
                    slide_options.append((math.hypot(rx - dx, ry - dy), rx, ry, rz))
        if slide_options:
            slide_options.sort(key=lambda r: r[0])
            _, cdx, cdy, cdz = slide_options[0]

    if math.sqrt(cdx * cdx + cdy * cdy + cdz * cdz) <= Z_EPS:
        return 0.0, 0.0, 0.0, True, blocker

    return cdx, cdy, cdz, True, blocker


def clamp_param(
    make_colliders: Callable[[float], Sequence[Collider] | None],
    target: float,
    static_colliders: Sequence[Collider],
    *,
    zero: float = 0.0,
    iters: int = 14,
) -> tuple[float, bool, str | None]:
    """Generic 1D binary-search clamp for a parameterized edit (wall push, face push, scale, rotate).

    ``make_colliders(t)`` returns the candidate Collider list at parameter ``t`` (or None/empty if invalid).
    Returns ``(clamped_t, clamped, blocker_name)``.
    """
    target, zero = float(target), float(zero)
    if not static_colliders or abs(target - zero) <= 1e-9:
        return target, False, None

    try:
        cand_t = make_colliders(target)
    except Exception:
        return target, False, None
    if not cand_t:
        return target, False, None
    blocker = first_overlap(cand_t, static_colliders)
    if blocker is None:
        return target, False, None

    try:
        cand_0 = make_colliders(zero)
    except Exception:
        cand_0 = None
    if cand_0 and first_overlap(cand_0, static_colliders) is not None:
        return zero, True, blocker

    lo, hi = zero, target
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        try:
            cand_m = make_colliders(mid)
        except Exception:
            hi = mid
            continue
        if not cand_m or first_overlap(cand_m, static_colliders) is None:
            lo = mid
        else:
            hi = mid
    return lo, True, blocker


# =========================================================================== high-level scene helpers
def check_new_items(
    project,
    new_bids: Sequence[int],
    new_mids: Sequence[int],
    *,
    allow_stack: bool = True,
    hidden: tuple[Iterable[int], Iterable[int]] | None = None,
    base: dict | None = None,
    originals=None,
) -> tuple[bool, float, str | None]:
    """Validate newly added buildings/models against all other colliders in *project*.

    If they overlap a flat-topped collider and ``allow_stack=True`` and stacking is geometrically supported,
    this shifts the new items up by ``dz`` in place (without adding an extra undo step) and returns
    ``(True, dz, support_name)``.
    If clear as-is, returns ``(True, 0.0, None)``.
    If blocked, leaves *project* untouched for the caller to undo and returns ``(False, 0.0, blocker_name)``.
    For things that were there and were changed: *base* is their Project.item_pose before it, and what they were in
    already doesn't count (*originals*: see let_go).
    """
    nb = [int(i) for i in (new_bids or ())]
    nm = [int(i) for i in (new_mids or ())]
    if not nb and not nm:
        return True, 0.0, None

    hb, hm = hidden if hidden is not None else (None, None)
    static = iter_colliders(
        project,
        ignore_buildings=nb,
        ignore_models=nm,
        hidden_buildings=hb,
        hidden_models=hm,
    )
    if static and base is not None:
        static = let_go(colliders_from_pose(project, base, nb, nm), static, originals)
    if not static:
        return True, 0.0, None

    cands: list[Collider] = []
    for bid in nb:
        b = project.building(bid)
        if b is not None:
            c = collider_from_building(b)
            if c is not None:
                cands.append(c)
    for mid in nm:
        m = project.model(mid)
        if m is not None and not is_ground_or_terrain_model(m):
            c = collider_from_model(m)
            if c is not None:
                cands.append(c)
    if not cands:
        return True, 0.0, None

    cands = mark_on_walls(project, cands)
    ok, dz, ref = resolve_group_placement(cands, static, allow_stack=allow_stack)
    if not ok:
        return False, 0.0, ref
    if abs(dz) > 1e-6:
        project.move_new(nb, nm, 0.0, 0.0, dz)
    return True, dz, ref


def find_clear_paste_offset(
    candidates: Sequence[Collider],
    static_colliders: Sequence[Collider],
    step: tuple[float, float, float],
    *,
    start_count: int = 1,
    max_steps: int = 24,
) -> tuple[float, float, float] | None:
    """Find the first multiple ``k * step`` (starting at ``start_count``) where *candidates* do not overlap."""
    if not candidates or not static_colliders:
        return (step[0] * start_count, step[1] * start_count, step[2] * start_count)
    sx, sy, sz = float(step[0]), float(step[1]), float(step[2])
    if abs(sx) < 1e-6 and abs(sy) < 1e-6 and abs(sz) < 1e-6:
        sx = 1.0
    for k in range(max(1, int(start_count)), max(1, int(start_count)) + int(max_steps)):
        dx, dy, dz = sx * k, sy * k, sz * k
        shifted = [shift_collider(c, dx, dy, dz) for c in candidates]
        if first_overlap(shifted, static_colliders) is None:
            return (dx, dy, dz)
    return None
