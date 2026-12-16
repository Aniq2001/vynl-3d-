"""Built-in SketchUp-Equivalent Extension Pack for PostTerra SketchMapper.

100% offline Python / NumPy / Shapely — zero AI dependencies, zero Qt imports at module load time.
Provides both clean, testable pure-geometry helpers and ``register_builtin_plugins(manager)``
registering 8 SketchUp-equivalent built-in extensions:

1. ``solid-inspector``   — Solid Inspector (Check Solid / Fix Solid)
2. ``round-corner``      — RoundCorner & Bevel
3. ``pipe-and-path``     — Pipe & Copy Along Path
4. ``curtain-lattice``   — Curtain Wall & Lattice
5. ``bits-1001``         — 1001bit Architectural Tools (Grid Array, Divide Edges, Louvres, Drop to Ground)
6. ``cleanup3``          — CleanUp³ — Model Cleanup (Purge, Simplify Collinear, Remove Tiny)
7. ``selection-toys``    — Selection Toys (Invert, Select Buildings/Models, Deselect Locked)
8. ``material-takeoff``  — Material Area & Volume Calculator (m² / m³ + CSV export)
"""
from __future__ import annotations

import csv
import io
import math
from dataclasses import replace
from typing import Iterable

import numpy as np
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from . import quick_ops
from .loaders import MeshPart
from .outlines import FLOOR, ROOF, WALL

__all__ = [
    "BUILTIN_VERSION",
    "BUILTIN_AUTHOR",
    "array_grid_selection",
    "divide_building_edges",
    "build_wall_louvres_mesh",
    "drop_selection_to_ground",
    "run_cleanup3",
    "invert_selection",
    "compute_material_takeoff",
    "format_takeoff_csv",
    "register_builtin_plugins",
]

BUILTIN_VERSION = "1.0.0"
BUILTIN_AUTHOR = "PostTerra Built-in"
LOUVRE_COLOUR = (186, 174, 156)


# =========================================================================== pure geometry helpers

def _ring_vertex_count(poly: Polygon) -> int:
    """Count unique vertices across exterior and interior rings of *poly*."""
    n = max(0, len(poly.exterior.coords) - 1)
    for ring in poly.interiors:
        n += max(0, len(ring.coords) - 1)
    return n


def _make_box_mesh(origin: np.ndarray, ax: np.ndarray, ay: np.ndarray, az: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closed 8-vertex, 12-triangle rectangular prism with guaranteed outward-facing normals.

    Spans ``origin + s*ax + t*ay + u*az`` for ``s, t, u in [0, 1]``.
    """
    ax = np.asarray(ax, dtype=float)
    ay = np.asarray(ay, dtype=float)
    az = np.asarray(az, dtype=float)
    o = np.asarray(origin, dtype=float)
    # Ensure right-handed basis so triangle winding always faces outward.
    if float(np.dot(np.cross(ax, ay), az)) < 0.0:
        o = o + ay
        ay = -ay
    verts = np.array(
        [
            o,
            o + ax,
            o + ax + ay,
            o + ay,
            o + az,
            o + ax + az,
            o + ax + ay + az,
            o + ay + az,
        ],
        dtype=np.float64,
    )
    faces = np.array(
        [
            # Bottom (-az)
            [0, 3, 2],
            [0, 2, 1],
            # Top (+az)
            [4, 5, 6],
            [4, 6, 7],
            # Front (-ay)
            [0, 1, 5],
            [0, 5, 4],
            # Back (+ay)
            [3, 7, 6],
            [3, 6, 2],
            # Left (-ax)
            [0, 4, 7],
            [0, 7, 3],
            # Right (+ax)
            [1, 2, 6],
            [1, 6, 5],
        ],
        dtype=np.int64,
    )
    return verts, faces


def array_grid_selection(
    project,
    bids: Iterable[int],
    mids: Iterable[int],
    rows: int,
    cols: int,
    dx: float,
    dy: float,
) -> tuple[list[int], list[int]]:
    """Copy selected buildings and/or models into a ``rows × cols`` rectangular grid spaced by ``(dx, dy)``.

    Skips the ``(0, 0)`` original, records a single ``project.checkpoint()``, and returns
    ``(new_bids, new_mids)``.
    """
    r_cnt = int(rows)
    c_cnt = int(cols)
    if r_cnt < 1 or c_cnt < 1:
        raise ValueError("Rows and columns must each be at least 1.")
    sx = float(dx)
    sy = float(dy)
    if not (math.isfinite(sx) and math.isfinite(sy)):
        raise ValueError("Grid spacing (dx, dy) must be finite numbers.")
    bid_list = [int(i) for i in (bids or ())]
    mid_list = [int(i) for i in (mids or ())]
    if not bid_list and not mid_list:
        raise ValueError("Select at least one building or model first.")
    if r_cnt == 1 and c_cnt == 1:
        return [], []
    new_b, new_m = project.array_items(bid_list, mid_list, r_cnt, c_cnt, sx, sy)
    return [int(i) for i in new_b], [int(i) for i in new_m]


def divide_building_edges(project, bids: Iterable[int], segments: int = 4) -> int:
    """Add ``(segments - 1)`` interior guide points along every exterior edge of each selected building.

    Points are placed at both ``base_z`` and ``base_z + height`` (when ``height > 0``) and appended
    to ``project.guide_points`` in one undo step. Returns the number of guide points added.
    """
    segs = int(segments)
    if segs < 2:
        raise ValueError("Segments must be at least 2.")

    new_points: list[np.ndarray] = []
    seen_bids: set[int] = set()
    for raw_bid in bids or ():
        bid = int(raw_bid)
        if bid in seen_bids:
            continue
        seen_bids.add(bid)
        b = project.building(bid)
        if b is None or b.polygon is None or b.polygon.is_empty:
            continue
        coords = list(b.polygon.exterior.coords)
        if len(coords) < 2:
            continue
        z_base = float(b.base_z)
        z_top = float(b.base_z + b.height)
        has_top = abs(z_top - z_base) > 1e-9
        for i in range(len(coords) - 1):
            x0, y0 = float(coords[i][0]), float(coords[i][1])
            x1, y1 = float(coords[i + 1][0]), float(coords[i + 1][1])
            if math.hypot(x1 - x0, y1 - y0) < 1e-9:
                continue
            for k in range(1, segs):
                t = k / float(segs)
                px = x0 + (x1 - x0) * t
                py = y0 + (y1 - y0) * t
                new_points.append(np.array([px, py, z_base], dtype=np.float64))
                if has_top:
                    new_points.append(np.array([px, py, z_top], dtype=np.float64))

    if not new_points:
        return 0
    project.checkpoint()
    project.guide_points.extend(new_points)
    return len(new_points)


def build_wall_louvres_mesh(
    building,
    wall_index: int = 0,
    count: int = 10,
    depth: float = 0.25,
    thickness: float = 0.04,
    orientation: str = "vertical",
) -> list[MeshPart]:
    """Build 3D architectural shading louvre fins along ``wall_index`` of *building*.

    Uses ``building.polygon.exterior.coords``, outward wall normal, and elevation range
    ``[base_z, base_z + height]``. Returns a ``list[MeshPart]`` ready to add as a model.
    """
    if building is None or building.polygon is None or building.polygon.is_empty:
        raise ValueError("Building has no valid footprint polygon.")
    coords = list(building.polygon.exterior.coords)
    n_edges = len(coords) - 1
    if n_edges < 1:
        raise ValueError("Building footprint has no wall edges.")
    idx = int(wall_index)
    if not (0 <= idx < n_edges):
        raise ValueError(f"wall_index {idx} is out of range (0..{n_edges - 1}).")

    n_fins = int(count)
    if n_fins < 1:
        raise ValueError("Louvre count must be at least 1.")
    d = float(depth)
    t = float(thickness)
    if not (math.isfinite(d) and d > 0.0):
        raise ValueError("Louvre depth must be a positive number.")
    if not (math.isfinite(t) and t > 0.0):
        raise ValueError("Louvre thickness must be a positive number.")

    mode = str(orientation or "vertical").strip().lower()
    if mode not in ("vertical", "horizontal"):
        raise ValueError("Orientation must be 'vertical' or 'horizontal'.")

    p0 = np.array([float(coords[idx][0]), float(coords[idx][1])], dtype=np.float64)
    p1 = np.array([float(coords[idx + 1][0]), float(coords[idx + 1][1])], dtype=np.float64)
    edge = p1 - p0
    wall_len = float(np.linalg.norm(edge))
    if wall_len < 1e-6:
        raise ValueError("Selected wall edge has zero length.")

    z0 = float(building.base_z)
    wall_h = float(building.height)
    if not (math.isfinite(wall_h) and wall_h > 1e-6):
        raise ValueError("Building height must be positive.")

    u2 = edge / wall_len
    if building.polygon.exterior.is_ccw:
        n2 = np.array([u2[1], -u2[0]], dtype=np.float64)
    else:
        n2 = np.array([-u2[1], u2[0]], dtype=np.float64)

    u3 = np.array([u2[0], u2[1], 0.0], dtype=np.float64)
    n3 = np.array([n2[0], n2[1], 0.0], dtype=np.float64)
    v3 = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    base_origin = np.array([p0[0], p0[1], z0], dtype=np.float64)
    gap = 0.01  # slight offset off wall to avoid coplanar z-fighting

    all_v: list[np.ndarray] = []
    all_f: list[np.ndarray] = []
    v_offset = 0

    if mode == "vertical":
        half_t = min(0.5 * t, wall_len / (2.2 * n_fins))
        for i in range(n_fins):
            center_s = wall_len * (i + 0.5) / n_fins
            s0 = max(0.0, center_s - half_t)
            s1 = min(wall_len, center_s + half_t)
            width_s = s1 - s0
            if width_s <= 1e-9:
                continue
            box_o = base_origin + s0 * u3 + gap * n3
            bv, bf = _make_box_mesh(box_o, width_s * u3, d * n3, wall_h * v3)
            all_v.append(bv)
            all_f.append(bf + v_offset)
            v_offset += len(bv)
    else:
        half_t = min(0.5 * t, wall_h / (2.2 * n_fins))
        for i in range(n_fins):
            center_z = wall_h * (i + 0.5) / n_fins
            za = max(0.0, center_z - half_t)
            zb = min(wall_h, center_z + half_t)
            thick_z = zb - za
            if thick_z <= 1e-9:
                continue
            box_o = base_origin + gap * n3 + za * v3
            bv, bf = _make_box_mesh(box_o, wall_len * u3, d * n3, thick_z * v3)
            all_v.append(bv)
            all_f.append(bf + v_offset)
            v_offset += len(bv)

    if not all_v:
        raise ValueError("Unable to construct louvre geometry on the selected wall.")

    part = MeshPart(
        vertices=np.vstack(all_v),
        faces=np.vstack(all_f).astype(np.int64),
        color=LOUVRE_COLOUR,
        name=f"Louvres ({mode})",
    )
    return [part]


def drop_selection_to_ground(project, bids: Iterable[int], mids: Iterable[int]) -> int:
    """Drop selected buildings (``base_z = ground_z``) and models (``min_z = ground_z``) onto terrain/ground.

    Uses ``project.ground_z((cx, cy))`` for each item's XY center, skips locked items, records a
    single ``project.checkpoint()``, and returns the count of items moved.
    """
    locked_b, locked_m = project.locked_items()
    bid_set = {int(i) for i in (bids or ())} - locked_b
    mid_set = {int(i) for i in (mids or ())} - locked_m

    # Compute all target Z shifts BEFORE mutating any building so ground_z stays consistent.
    b_moves: list[tuple[int, float]] = []
    for b in project.buildings:
        if b.id not in bid_set:
            continue
        c = b.polygon.centroid
        gz = float(project.ground_z((float(c.x), float(c.y))))
        dz = gz - float(b.base_z)
        if abs(dz) > 1e-9:
            b_moves.append((b.id, dz))

    moved_bid_set = {bid for bid, _ in b_moves}
    attached_map = getattr(project, "attached", {}) or {}

    m_moves: list[tuple[int, float]] = []
    for m in project.models:
        if m.id not in mid_set:
            continue
        # Models attached to a moved building travel automatically with that building.
        if attached_map.get(m.id) in moved_bid_set:
            continue
        lo, hi = m.bounds()
        cx = 0.5 * float(lo[0] + hi[0])
        cy = 0.5 * float(lo[1] + hi[1])
        gz = float(project.ground_z((cx, cy)))
        dz = gz - float(lo[2])
        if abs(dz) > 1e-9:
            m_moves.append((m.id, dz))

    if not b_moves and not m_moves:
        return 0

    project.checkpoint()
    for bid, dz in b_moves:
        project.move_items([bid], [], 0.0, 0.0, dz, checkpoint=False)
    for mid, dz in m_moves:
        project.move_items([], [mid], 0.0, 0.0, dz, checkpoint=False)
    return len(b_moves) + len(m_moves)


def run_cleanup3(
    project,
    *,
    purge_unused: bool = True,
    simplify_tol: float = 0.01,
    remove_tiny_area: float = 0.05,
) -> dict:
    """CleanUp³: purge unused tags/components, simplify collinear vertices, remove tiny degenerate buildings.

    All changes are collapsed into at most one undo checkpoint. Returns::

        {
            "purged_components": int,
            "purged_tags": int,
            "simplified_buildings": int,
            "removed_tiny": int,
        }
    """
    tol = float(simplify_tol)
    min_area = float(remove_tiny_area)
    if not math.isfinite(tol) or tol < 0.0:
        raise ValueError("simplify_tol must be a non-negative finite number.")
    if not math.isfinite(min_area) or min_area < 0.0:
        raise ValueError("remove_tiny_area must be a non-negative finite number.")

    undo_before = len(project._undo)
    locked_b, _ = project.locked_items()

    tiny_ids: list[int] = []
    simplified_polys: dict[int, Polygon] = {}

    for b in project.buildings:
        if b.id in locked_b:
            continue
        poly = b.polygon
        if min_area > 0.0 and (poly is None or poly.is_empty or float(poly.area) < min_area):
            tiny_ids.append(b.id)
            continue
        if tol > 0.0 and b.solid is None and poly is not None and not poly.is_empty:
            old_verts = _ring_vertex_count(poly)
            old_area = float(poly.area)
            cand = poly.simplify(tol, preserve_topology=True)
            if (
                isinstance(cand, Polygon)
                and not cand.is_empty
                and cand.is_valid
                and _ring_vertex_count(cand) < old_verts
                and old_area > 0.0
                and abs(float(cand.area) - old_area) <= max(1e-4, 0.02 * old_area)
            ):
                simplified_polys[b.id] = orient(cand, 1.0)

    if tiny_ids or simplified_polys:
        project.checkpoint()
        if tiny_ids:
            project.remove_buildings(tiny_ids)
        if simplified_polys:
            for i, b in enumerate(project.buildings):
                new_poly = simplified_polys.get(b.id)
                if new_poly is not None:
                    project.buildings[i] = replace(b, polygon=new_poly)
            project._rebuild()

    purged_components = 0
    purged_tags = 0
    if purge_unused:
        purged = quick_ops.purge_unused(project)
        purged_components = len(purged.get("components", ()))
        purged_tags = len(purged.get("tags", ()))

    # Collapse multiple sub-checkpoints into a single atomic undo step for CleanUp³.
    if len(project._undo) > undo_before + 1:
        del project._undo[undo_before + 1 :]

    return {
        "purged_components": purged_components,
        "purged_tags": purged_tags,
        "simplified_buildings": len(simplified_polys),
        "removed_tiny": len(tiny_ids),
    }


def invert_selection(project, cur_bids: Iterable[int], cur_mids: Iterable[int]) -> tuple[set[int], set[int]]:
    """Return ``(inverted_bids, inverted_mids)`` across all visible buildings and models in *project*."""
    hidden_b, hidden_m = project.hidden_items()
    all_b = {b.id for b in project.buildings} - hidden_b
    all_m = {m.id for m in project.models} - hidden_m
    sel_b = {int(i) for i in (cur_bids or ())}
    sel_m = {int(i) for i in (cur_mids or ())}
    return all_b - sel_b, all_m - sel_m


def _rgb_label(rgb) -> str | None:
    if rgb is None:
        return None
    try:
        r, g, b = int(rgb[0]), int(rgb[1]), int(rgb[2])
        return f"#{r:02x}{g:02x}{b:02x}"
    except Exception:
        return None


def _surface_material_label(project, building, surface_key: str, kind_const: int) -> str:
    """Resolve human-readable material label for a building surface (walls or roof)."""
    btex = getattr(project, "building_textures", {}).get(building.id, {}).get(surface_key)
    if btex is not None:
        name = getattr(btex, "name", "")
        if isinstance(name, str) and name.strip():
            return name.strip()
        return f"Custom {surface_key}"

    # Optional direct attributes (if populated on a custom/mock building)
    singular = "wall" if surface_key == "walls" else surface_key
    attr_tex = getattr(building, f"{singular}_texture", None)
    if attr_tex is not None:
        name = getattr(attr_tex, "name", attr_tex)
        if str(name).strip():
            return str(name).strip()

    ptex = getattr(project, "textures", {}).get(surface_key)
    if ptex is not None:
        name = getattr(ptex, "name", "")
        if isinstance(name, str) and name.strip():
            return name.strip()
        return f"Texture ({surface_key})"

    attr_col = getattr(building, f"{singular}_color", None)
    lbl = _rgb_label(attr_col)
    if lbl is not None:
        return lbl

    proj_col = getattr(project, "colors", {}).get(kind_const)
    lbl = _rgb_label(proj_col)
    if lbl is not None:
        return lbl

    return f"Default {surface_key}"


def _building_quantities(building) -> tuple[float, float, float, float]:
    """Return ``(wall_area_m2, roof_area_m2, floor_area_m2, volume_m3)`` for *building*."""
    solid = getattr(building, "solid", None)
    if solid is not None and getattr(solid, "faces", None):
        wall_a = roof_a = floor_a = 0.0
        for f_idx in range(len(solid.faces)):
            area = float(solid.area(f_idx))
            nz = float(solid.normal(f_idx)[2])
            if nz < -0.5:
                floor_a += area
            elif nz > 0.3:
                roof_a += area
            else:
                wall_a += area
        vol_attr = getattr(solid, "volume", None)
        if callable(vol_attr):
            vol = abs(float(vol_attr()))
        elif vol_attr is not None:
            vol = abs(float(vol_attr))
        else:
            vol = float(building.polygon.area) * max(0.0, float(building.height))
    else:
        poly = building.polygon
        if poly is None or poly.is_empty:
            return 0.0, 0.0, 0.0, 0.0
        floor_a = float(poly.area)
        roof_a = floor_a
        perim = float(poly.exterior.length) + sum(float(r.length) for r in poly.interiors)
        h = max(0.0, float(building.height))
        wall_a = perim * h
        vol = floor_a * h

    roof_piece = getattr(building, "roof", None)
    roof_solid = getattr(roof_piece, "solid", None) if roof_piece is not None else None
    if roof_solid is not None and getattr(roof_solid, "faces", None):
        sloped_roof_a = 0.0
        for f_idx in range(len(roof_solid.faces)):
            if float(roof_solid.normal(f_idx)[2]) > 0.3:
                sloped_roof_a += float(roof_solid.area(f_idx))
        if sloped_roof_a > 0.0:
            roof_a = sloped_roof_a
        rvol_attr = getattr(roof_solid, "volume", None)
        if callable(rvol_attr):
            vol += abs(float(rvol_attr()))

    return wall_a, roof_a, floor_a, vol


def compute_material_takeoff(project, bids: Iterable[int] | None = None) -> list[dict]:
    """Compute wall/roof/floor area (m²) and volume (m³) aggregated by building material label.

    If *bids* is given, computes only for those building IDs; otherwise uses all visible buildings.
    Each returned dict has keys: ``material``, ``count``, ``wall_area``, ``roof_area``,
    ``floor_area``, ``volume``.
    """
    if bids is not None:
        wanted = {int(i) for i in bids}
        buildings = [b for b in project.buildings if b.id in wanted]
    else:
        hidden_b, _ = project.hidden_items()
        buildings = [b for b in project.buildings if b.id not in hidden_b]

    buckets: dict[str, dict] = {}
    for b in buildings:
        wall_lbl = _surface_material_label(project, b, "walls", WALL)
        roof_lbl = _surface_material_label(project, b, "roof", ROOF)
        mat_label = wall_lbl if wall_lbl == roof_lbl else f"Walls: {wall_lbl} / Roof: {roof_lbl}"
        wall_a, roof_a, floor_a, vol = _building_quantities(b)
        entry = buckets.get(mat_label)
        if entry is None:
            buckets[mat_label] = {
                "material": mat_label,
                "count": 1,
                "wall_area": wall_a,
                "roof_area": roof_a,
                "floor_area": floor_a,
                "volume": vol,
            }
        else:
            entry["count"] += 1
            entry["wall_area"] += wall_a
            entry["roof_area"] += roof_a
            entry["floor_area"] += floor_a
            entry["volume"] += vol

    return sorted(buckets.values(), key=lambda r: (-r["volume"], r["material"]))


def format_takeoff_csv(rows: list[dict]) -> str:
    """Format *rows* from :func:`compute_material_takeoff` as RFC-4180 CSV text."""
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(["Material", "Buildings", "Wall Area (m2)", "Roof Area (m2)", "Floor Area (m2)", "Volume (m3)"])
    for r in rows:
        writer.writerow([
            r.get("material", ""),
            int(r.get("count", 0)),
            f"{float(r.get('wall_area', 0.0)):.2f}",
            f"{float(r.get('roof_area', 0.0)):.2f}",
            f"{float(r.get('floor_area', 0.0)):.2f}",
            f"{float(r.get('volume', 0.0)):.2f}",
        ])
    if len(rows) > 1:
        writer.writerow([
            "TOTAL",
            sum(int(r.get("count", 0)) for r in rows),
            f"{sum(float(r.get('wall_area', 0.0)) for r in rows):.2f}",
            f"{sum(float(r.get('roof_area', 0.0)) for r in rows):.2f}",
            f"{sum(float(r.get('floor_area', 0.0)) for r in rows):.2f}",
            f"{sum(float(r.get('volume', 0.0)) for r in rows):.2f}",
        ])
    return buf.getvalue()


# =========================================================================== host / UI helpers (lazy Qt)

def _get_selection(api) -> tuple[list[int], list[int]]:
    win = getattr(api, "window", None)
    if win is not None and hasattr(win, "_selection"):
        bids, mids = win._selection()
        return [int(i) for i in bids], [int(i) for i in mids]
    bids = [int(b.id) for b in api.selected_buildings()] if hasattr(api, "selected_buildings") else []
    mids = [int(m.id) for m in api.selected_models()] if hasattr(api, "selected_models") else []
    return bids, mids


def _set_selection(api, bids: Iterable[int], mids: Iterable[int]) -> None:
    win = getattr(api, "window", None)
    bset = {int(i) for i in bids}
    mset = {int(i) for i in mids}
    if win is not None and hasattr(win, "_set_selection"):
        win._set_selection(bset, mset)
        plotter = getattr(win, "plotter", None)
        if plotter is not None and hasattr(plotter, "render"):
            plotter.render()
    elif win is not None and hasattr(win, "selected_models"):
        win.selected_models = mset


def _refresh_after_edit(api, select_bids: list[int] | None = None, select_mids: list[int] | None = None) -> None:
    win = getattr(api, "window", None)
    if win is not None and hasattr(win, "_after_model_change"):
        win._after_model_change(select=select_bids)
        if select_mids is not None and hasattr(win, "_set_selection"):
            win._set_selection(set(select_bids or ()), set(select_mids))
        plotter = getattr(win, "plotter", None)
        if plotter is not None and hasattr(plotter, "render"):
            plotter.render()
    elif hasattr(api, "refresh"):
        api.refresh()


def _refresh_guides(api) -> None:
    win = getattr(api, "window", None)
    if win is not None and hasattr(win, "render_guides"):
        win.render_guides(render=True)
    elif hasattr(api, "refresh"):
        api.refresh()


def _hidden_now(api) -> tuple[set[int], set[int]]:
    win = getattr(api, "window", None)
    if win is not None and hasattr(win, "_hidden_now"):
        hb, hm = win._hidden_now()
        return set(hb), set(hm)
    prj = getattr(api, "project", None)
    if prj is not None and hasattr(prj, "hidden_items"):
        return prj.hidden_items()
    return set(), set()


def _prompt_grid_params(parent) -> tuple[int, int, float, float] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("1001bit — Rectangular Array Grid")
    form = QtWidgets.QFormLayout(dlg)

    rows_sb = QtWidgets.QSpinBox(dlg)
    rows_sb.setRange(1, 50)
    rows_sb.setValue(2)
    cols_sb = QtWidgets.QSpinBox(dlg)
    cols_sb.setRange(1, 50)
    cols_sb.setValue(3)
    dx_sb = QtWidgets.QDoubleSpinBox(dlg)
    dx_sb.setRange(-10000.0, 10000.0)
    dx_sb.setDecimals(2)
    dx_sb.setSuffix(" m")
    dx_sb.setValue(12.0)
    dy_sb = QtWidgets.QDoubleSpinBox(dlg)
    dy_sb.setRange(-10000.0, 10000.0)
    dy_sb.setDecimals(2)
    dy_sb.setSuffix(" m")
    dy_sb.setValue(12.0)

    form.addRow("Rows (Y):", rows_sb)
    form.addRow("Columns (X):", cols_sb)
    form.addRow("Column spacing dX:", dx_sb)
    form.addRow("Row spacing dY:", dy_sb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        dlg,
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)

    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return rows_sb.value(), cols_sb.value(), dx_sb.value(), dy_sb.value()


def _prompt_louvres_params(parent, n_walls: int) -> tuple[int, int, float, float, str] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("1001bit — Wall Shading Louvres")
    form = QtWidgets.QFormLayout(dlg)

    wall_sb = QtWidgets.QSpinBox(dlg)
    wall_sb.setRange(0, max(0, n_walls - 1))
    wall_sb.setValue(0)
    count_sb = QtWidgets.QSpinBox(dlg)
    count_sb.setRange(1, 200)
    count_sb.setValue(10)
    depth_sb = QtWidgets.QDoubleSpinBox(dlg)
    depth_sb.setRange(0.02, 5.0)
    depth_sb.setDecimals(3)
    depth_sb.setSuffix(" m")
    depth_sb.setValue(0.25)
    thick_sb = QtWidgets.QDoubleSpinBox(dlg)
    thick_sb.setRange(0.005, 1.0)
    thick_sb.setDecimals(3)
    thick_sb.setSuffix(" m")
    thick_sb.setValue(0.04)
    orient_cb = QtWidgets.QComboBox(dlg)
    orient_cb.addItems(["vertical", "horizontal"])

    form.addRow("Wall edge index:", wall_sb)
    form.addRow("Louvre count:", count_sb)
    form.addRow("Projection depth:", depth_sb)
    form.addRow("Blade thickness:", thick_sb)
    form.addRow("Orientation:", orient_cb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        dlg,
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)

    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return (
        wall_sb.value(),
        count_sb.value(),
        depth_sb.value(),
        thick_sb.value(),
        orient_cb.currentText(),
    )


def _prompt_cleanup3_params(parent) -> tuple[bool, float, float] | None:
    from PySide6 import QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("CleanUp³ — Model Cleanup")
    form = QtWidgets.QFormLayout(dlg)

    purge_cb = QtWidgets.QCheckBox("Purge unused components and tags", dlg)
    purge_cb.setChecked(True)
    tol_sb = QtWidgets.QDoubleSpinBox(dlg)
    tol_sb.setRange(0.0, 5.0)
    tol_sb.setDecimals(3)
    tol_sb.setSingleStep(0.01)
    tol_sb.setSuffix(" m")
    tol_sb.setValue(0.01)
    area_sb = QtWidgets.QDoubleSpinBox(dlg)
    area_sb.setRange(0.0, 100.0)
    area_sb.setDecimals(3)
    area_sb.setSingleStep(0.05)
    area_sb.setSuffix(" m²")
    area_sb.setValue(0.05)

    form.addRow(purge_cb)
    form.addRow("Simplify collinear tolerance:", tol_sb)
    form.addRow("Remove buildings smaller than:", area_sb)

    buttons = QtWidgets.QDialogButtonBox(
        QtWidgets.QDialogButtonBox.StandardButton.Ok | QtWidgets.QDialogButtonBox.StandardButton.Cancel,
        dlg,
    )
    buttons.accepted.connect(dlg.accept)
    buttons.rejected.connect(dlg.reject)
    form.addRow(buttons)

    if dlg.exec() != QtWidgets.QDialog.DialogCode.Accepted:
        return None
    return purge_cb.isChecked(), tol_sb.value(), area_sb.value()


def _show_takeoff_dialog(parent, rows: list[dict], api) -> None:
    from PySide6 import QtCore, QtWidgets

    dlg = QtWidgets.QDialog(parent)
    dlg.setObjectName("MaterialTakeoffDialog")
    dlg.setWindowTitle("Material Area & Volume Takeoff")
    dlg.resize(700, 380)

    layout = QtWidgets.QVBoxLayout(dlg)
    table = QtWidgets.QTableWidget(len(rows), 6, dlg)
    table.setHorizontalHeaderLabels(
        ["Material", "Buildings", "Wall Area (m²)", "Roof Area (m²)", "Floor Area (m²)", "Volume (m³)"]
    )
    table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectionBehavior.SelectRows)
    table.verticalHeader().setVisible(False)

    for r_idx, row in enumerate(rows):
        vals = [
            str(row.get("material", "")),
            str(int(row.get("count", 0))),
            f"{float(row.get('wall_area', 0.0)):,.2f}",
            f"{float(row.get('roof_area', 0.0)):,.2f}",
            f"{float(row.get('floor_area', 0.0)):,.2f}",
            f"{float(row.get('volume', 0.0)):,.2f}",
        ]
        for c_idx, txt in enumerate(vals):
            item = QtWidgets.QTableWidgetItem(txt)
            if c_idx > 0:
                item.setTextAlignment(QtCore.Qt.AlignmentFlag.AlignRight | QtCore.Qt.AlignmentFlag.AlignVCenter)
            table.setItem(r_idx, c_idx, item)

    table.resizeColumnsToContents()
    table.horizontalHeader().setStretchLastSection(True)
    layout.addWidget(table)

    tot_b = sum(int(r.get("count", 0)) for r in rows)
    tot_w = sum(float(r.get("wall_area", 0.0)) for r in rows)
    tot_r = sum(float(r.get("roof_area", 0.0)) for r in rows)
    tot_f = sum(float(r.get("floor_area", 0.0)) for r in rows)
    tot_v = sum(float(r.get("volume", 0.0)) for r in rows)
    summary = QtWidgets.QLabel(
        f"Total: {tot_b} building(s) · Walls {tot_w:,.2f} m² · Roof {tot_r:,.2f} m² · "
        f"Floor {tot_f:,.2f} m² · Volume {tot_v:,.2f} m³",
        dlg,
    )
    layout.addWidget(summary)

    btn_row = QtWidgets.QHBoxLayout()
    copy_btn = QtWidgets.QPushButton("Copy CSV", dlg)
    close_btn = QtWidgets.QPushButton("Close", dlg)
    btn_row.addWidget(copy_btn)
    btn_row.addStretch(1)
    btn_row.addWidget(close_btn)
    layout.addLayout(btn_row)

    csv_text = format_takeoff_csv(rows)

    def _copy_csv(*_args):
        cb = QtWidgets.QApplication.clipboard()
        if cb is not None:
            cb.setText(csv_text)
        api.notify("Material takeoff CSV copied to clipboard.")

    copy_btn.clicked.connect(_copy_csv)
    close_btn.clicked.connect(dlg.close)

    if parent is not None:
        setattr(parent, "_takeoff_dialog", dlg)
    dlg.show()
    dlg.raise_()


# =========================================================================== plugin registration functions

def _register_solid_inspector(api) -> None:
    def _check(*_args):
        win = api.window
        if win is not None and hasattr(win, "check_solid"):
            win.check_solid()
        else:
            api.notify("Solid Inspector: Check Solid is unavailable in headless mode.")

    def _fix(*_args):
        win = api.window
        if win is not None and hasattr(win, "fix_solid"):
            win.fix_solid()
        else:
            api.notify("Solid Inspector: Fix Solid is unavailable in headless mode.")

    api.add_menu_item(
        "Check Solid",
        _check,
        submenu="Solid Inspector",
        tooltip="Inspect the selected building or model for open or non-manifold edges.",
    )
    api.add_menu_item(
        "Fix Solid",
        _fix,
        submenu="Solid Inspector",
        tooltip="Attempt to automatically repair open edges on the selected 3D model.",
    )


def _register_round_corner(api) -> None:
    def _round(*_args):
        win = api.window
        if win is not None and hasattr(win, "start_round"):
            win.start_round()
        else:
            api.notify("RoundCorner requires an active 3D window.")

    api.add_menu_item(
        "Round / Bevel Selected Buildings",
        _round,
        submenu="RoundCorner",
        tooltip="Round or bevel corners and roof edges on selected buildings.",
    )


def _register_pipe_and_path(api) -> None:
    def _pipe(*_args):
        win = api.window
        if win is not None and hasattr(win, "set_mode"):
            win.set_mode("pipe")
        else:
            api.notify("Pipe Along Path requires an active 3D window.")

    def _copypath(*_args):
        win = api.window
        if win is not None and hasattr(win, "set_mode"):
            win.set_mode("copypath")
        else:
            api.notify("Copy Along Path requires an active 3D window.")

    api.add_menu_item(
        "Pipe Along Path",
        _pipe,
        submenu="Pipe & Path Tools",
        tooltip="Sweep a round pipe along a clicked 3D path.",
    )
    api.add_menu_item(
        "Copy Along Path",
        _copypath,
        submenu="Pipe & Path Tools",
        tooltip="Distribute copies of selected buildings or models along a path.",
    )


def _register_curtain_lattice(api) -> None:
    def _curtain(*_args):
        win = api.window
        if win is not None and hasattr(win, "set_mode"):
            win.set_mode("curtain")
        else:
            api.notify("Curtain Wall requires an active 3D window.")

    def _lattice(*_args):
        win = api.window
        if win is not None and hasattr(win, "set_mode"):
            win.set_mode("lattice")
        else:
            api.notify("Lattice requires an active 3D window.")

    api.add_menu_item(
        "Curtain Wall",
        _curtain,
        submenu="Curtain Wall & Lattice",
        tooltip="Cover a building wall with parametric mullions and glass panes.",
    )
    api.add_menu_item(
        "Lattice",
        _lattice,
        submenu="Curtain Wall & Lattice",
        tooltip="Build a parametric square or diagonal bar lattice on a building face.",
    )


def _parse_tokens(arg: str) -> list[str]:
    return [tok for tok in str(arg or "").replace(",", " ").split() if tok]


def _register_bits_1001(api) -> None:
    def _run_array_grid(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, mids = _get_selection(api)
        if not bids and not mids:
            api.notify("1001bit Array Grid: select at least one building or model first.")
            return
        tokens = _parse_tokens(arg)
        if len(tokens) >= 4:
            try:
                rows, cols = int(tokens[0]), int(tokens[1])
                dx, dy = float(tokens[2]), float(tokens[3])
            except ValueError:
                api.notify("Usage: ARRAYGRID <rows> <cols> <dx> <dy>")
                return
        elif interactive and api.window is not None:
            params = _prompt_grid_params(api.window)
            if params is None:
                return
            rows, cols, dx, dy = params
        else:
            rows, cols, dx, dy = 2, 2, 12.0, 12.0
        try:
            new_b, new_m = array_grid_selection(prj, bids, mids, rows, cols, dx, dy)
        except ValueError as exc:
            api.notify(str(exc))
            return
        _refresh_after_edit(api, select_bids=new_b, select_mids=new_m)
        api.notify(
            f"1001bit Array Grid ({rows}×{cols}): created {len(new_b)} building(s) and {len(new_m)} model(s) "
            "(Ctrl+Z to undo)"
        )

    def _run_divide_edges(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        if not bids:
            api.notify("1001bit Divide Edges: select at least one building first.")
            return
        tokens = _parse_tokens(arg)
        if tokens:
            try:
                segments = int(tokens[0])
            except ValueError:
                api.notify("Usage: DIVIDEEDGE <segments>")
                return
        elif interactive and api.window is not None:
            from PySide6 import QtWidgets

            segments, ok = QtWidgets.QInputDialog.getInt(
                api.window,
                "1001bit — Divide Building Edges",
                "Equal segments per wall edge:",
                4,
                2,
                100,
                1,
            )
            if not ok:
                return
        else:
            segments = 4
        try:
            added = divide_building_edges(prj, bids, segments=segments)
        except ValueError as exc:
            api.notify(str(exc))
            return
        _refresh_guides(api)
        api.notify(f"1001bit Divide Edges: added {added} guide point(s) (Ctrl+Z to undo)")

    def _run_louvres(arg: str = "", *, interactive: bool = False):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        if not bids:
            api.notify("1001bit Louvres: select a building first.")
            return
        b = prj.building(bids[0])
        if b is None:
            return
        n_walls = max(1, len(b.polygon.exterior.coords) - 1)
        tokens = _parse_tokens(arg)
        wall_index, count, depth, thickness, orientation = 0, 10, 0.25, 0.04, "vertical"
        if tokens:
            try:
                if len(tokens) >= 1:
                    wall_index = int(tokens[0])
                if len(tokens) >= 2:
                    count = int(tokens[1])
                if len(tokens) >= 3:
                    depth = float(tokens[2])
                if len(tokens) >= 4:
                    thickness = float(tokens[3])
                if len(tokens) >= 5:
                    orientation = tokens[4].lower()
            except ValueError:
                api.notify("Usage: LOUVRES [wall_idx count depth thickness vertical|horizontal]")
                return
        elif interactive and api.window is not None:
            params = _prompt_louvres_params(api.window, n_walls)
            if params is None:
                return
            wall_index, count, depth, thickness, orientation = params
        try:
            parts = build_wall_louvres_mesh(
                b,
                wall_index=wall_index,
                count=count,
                depth=depth,
                thickness=thickness,
                orientation=orientation,
            )
        except ValueError as exc:
            api.notify(str(exc))
            return
        prj.checkpoint()
        m = prj._add_geo_model(f"Louvres (Wall {wall_index + 1})", parts, "builtin:louvres")
        prj.attach_model(m.id, b.id)
        _refresh_after_edit(api, select_bids=[], select_mids=[m.id])
        api.notify(f"1001bit Louvres: added {count} {orientation} fin(s) on wall #{wall_index + 1} (Ctrl+Z to undo)")

    def _run_drop_ground(arg: str = ""):
        prj = api.project
        if prj is None:
            return
        bids, mids = _get_selection(api)
        if not bids and not mids:
            api.notify("1001bit Drop to Ground: select buildings or models first.")
            return
        moved = drop_selection_to_ground(prj, bids, mids)
        if moved:
            _refresh_after_edit(api, select_bids=bids, select_mids=mids)
            api.notify(f"Dropped {moved} item(s) onto ground (Ctrl+Z to undo)")
        else:
            api.notify("Selected item(s) are already at ground elevation (or locked).")

    api.add_menu_item(
        "Rectangular Array Grid…",
        lambda *_a: _run_array_grid(interactive=True),
        submenu="1001bit Tools",
        tooltip="Copy selected buildings or models into a rectangular rows × cols grid.",
    )
    api.add_menu_item(
        "Divide Building Edges…",
        lambda *_a: _run_divide_edges(interactive=True),
        submenu="1001bit Tools",
        tooltip="Place equal-spaced division guide points along selected building edges.",
    )
    api.add_menu_item(
        "Wall Shading Louvres…",
        lambda *_a: _run_louvres(interactive=True),
        submenu="1001bit Tools",
        tooltip="Generate 3D vertical or horizontal shading louvre fins on a building wall.",
    )
    api.add_menu_item(
        "Drop Selection to Ground",
        lambda *_a: _run_drop_ground(),
        submenu="1001bit Tools",
        tooltip="Drop selected buildings and models straight down onto terrain/ground Z.",
    )

    api.add_command(
        "ARRAYGRID",
        lambda arg="": _run_array_grid(arg, interactive=False),
        help_text="Copy selected buildings/models in a grid: ARRAYGRID [rows cols dx dy]",
    )
    api.add_command(
        "DIVIDEEDGE",
        lambda arg="": _run_divide_edges(arg, interactive=False),
        help_text="Place division guide points along selected building edges: DIVIDEEDGE [segments]",
    )
    api.add_command(
        "LOUVRES",
        lambda arg="": _run_louvres(arg, interactive=False),
        help_text="Generate 3D wall louvre fins: LOUVRES [wall_idx count depth thickness vertical|horizontal]",
    )
    api.add_command(
        "DROPGC",
        lambda arg="": _run_drop_ground(arg),
        help_text="Drop selected buildings and models onto the ground / terrain surface",
    )


def _register_cleanup3(api) -> None:
    def _execute(purge_unused: bool = True, simplify_tol: float = 0.01, remove_tiny_area: float = 0.05):
        prj = api.project
        if prj is None:
            return
        rep = run_cleanup3(
            prj,
            purge_unused=purge_unused,
            simplify_tol=simplify_tol,
            remove_tiny_area=remove_tiny_area,
        )
        total = sum(rep.values())
        if total > 0:
            _refresh_after_edit(api)
            api.notify(
                f"CleanUp³: purged {rep['purged_components']} component(s), {rep['purged_tags']} tag(s); "
                f"simplified {rep['simplified_buildings']} building(s); removed {rep['removed_tiny']} tiny "
                "(Ctrl+Z to undo)"
            )
        else:
            api.notify("CleanUp³: model is already clean.")

    def _menu_cleanup(*_args):
        if api.window is not None:
            params = _prompt_cleanup3_params(api.window)
            if params is None:
                return
            _execute(*params)
        else:
            _execute()

    def _cmd_cleanup(arg: str = ""):
        _execute()

    api.add_menu_item(
        "Clean Up Model…",
        _menu_cleanup,
        submenu="CleanUp³",
        tooltip="Purge unused tags & components, simplify collinear polygon vertices, and remove tiny degenerate footprints.",
    )
    api.add_command(
        "CLEANUP3",
        _cmd_cleanup,
        help_text="Run CleanUp³ (purge unused tags/components, simplify collinear vertices, remove tiny footprints)",
    )


def _register_selection_toys(api) -> None:
    def _invert(arg: str = ""):
        prj = api.project
        if prj is None:
            return
        cur_b, cur_m = _get_selection(api)
        inv_b, inv_m = invert_selection(prj, cur_b, cur_m)
        hb, hm = _hidden_now(api)
        inv_b -= hb
        inv_m -= hm
        _set_selection(api, inv_b, inv_m)
        api.notify(f"Selection inverted: {len(inv_b)} building(s), {len(inv_m)} model(s) selected.")

    def _select_all_buildings(*_args):
        prj = api.project
        if prj is None:
            return
        hb, _ = _hidden_now(api)
        bids = {b.id for b in prj.buildings} - hb
        _set_selection(api, bids, set())
        api.notify(f"Selected all {len(bids)} visible building(s).")

    def _select_all_models(*_args):
        prj = api.project
        if prj is None:
            return
        _, hm = _hidden_now(api)
        mids = {m.id for m in prj.models} - hm
        _set_selection(api, set(), mids)
        api.notify(f"Selected all {len(mids)} visible model(s).")

    def _deselect_locked(*_args):
        prj = api.project
        if prj is None:
            return
        cur_b, cur_m = _get_selection(api)
        lb, lm = prj.locked_items()
        new_b = set(cur_b) - lb
        new_m = set(cur_m) - lm
        removed = (len(cur_b) - len(new_b)) + (len(cur_m) - len(new_m))
        _set_selection(api, new_b, new_m)
        api.notify(f"Deselected {removed} locked item(s); {len(new_b) + len(new_m)} remaining.")

    api.add_menu_item(
        "Invert Selection",
        lambda *_a: _invert(),
        submenu="Selection Toys",
        tooltip="Flip the current building and model selection across all visible items.",
    )
    api.add_menu_item(
        "Select All Buildings",
        _select_all_buildings,
        submenu="Selection Toys",
        tooltip="Select every visible building in the project.",
    )
    api.add_menu_item(
        "Select All Models",
        _select_all_models,
        submenu="Selection Toys",
        tooltip="Select every visible 3D model in the project.",
    )
    api.add_menu_item(
        "Deselect Locked",
        _deselect_locked,
        submenu="Selection Toys",
        tooltip="Remove locked buildings and models from the current selection.",
    )
    api.add_command(
        "INVERTSEL",
        _invert,
        help_text="Invert the current building and model selection",
    )


def _register_material_takeoff(api) -> None:
    def _run_takeoff(arg: str = ""):
        prj = api.project
        if prj is None:
            return
        bids, _mids = _get_selection(api)
        rows = compute_material_takeoff(prj, bids=bids if bids else None)
        tot_w = sum(float(r["wall_area"]) for r in rows)
        tot_r = sum(float(r["roof_area"]) for r in rows)
        tot_f = sum(float(r["floor_area"]) for r in rows)
        tot_v = sum(float(r["volume"]) for r in rows)
        api.notify(
            f"Material Takeoff: {len(rows)} material group(s) · Walls {tot_w:,.1f} m² · "
            f"Roof {tot_r:,.1f} m² · Floor {tot_f:,.1f} m² · Volume {tot_v:,.1f} m³"
        )
        if api.window is not None:
            try:
                _show_takeoff_dialog(api.window, rows, api)
            except Exception:
                pass

    api.add_menu_item(
        "Area & Volume by Material…",
        lambda *_a: _run_takeoff(),
        submenu="Material Takeoff",
        tooltip="Calculate wall, roof, floor areas (m²) and volumes (m³) grouped by material with CSV export.",
    )
    api.add_command(
        "TAKEOFF",
        _run_takeoff,
        help_text="Compute Material Area & Volume takeoff table (m² / m³) for selected or all visible buildings",
    )


# =========================================================================== public entrypoint

def register_builtin_plugins(manager) -> list:
    """Register all 8 SketchUp-equivalent built-in extensions on *manager*."""
    specs = [
        (
            "solid-inspector",
            "Solid Inspector",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Inspect 3D buildings and models for open or non-manifold edges and auto-repair closed solids.",
            "Analysis",
            _register_solid_inspector,
        ),
        (
            "round-corner",
            "RoundCorner & Bevel",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Round or bevel vertical corners and roof edges on selected buildings.",
            "Modeling",
            _register_round_corner,
        ),
        (
            "pipe-and-path",
            "Pipe & Copy Along Path",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Sweep circular pipes along 3D paths and distribute copies of selected items along paths.",
            "Modeling",
            _register_pipe_and_path,
        ),
        (
            "curtain-lattice",
            "Curtain Wall & Lattice",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Generate parametric glazed curtain walls and architectural bar lattices on building faces.",
            "Architecture",
            _register_curtain_lattice,
        ),
        (
            "bits-1001",
            "1001bit Architectural Tools",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Architectural geometry pack: rectangular grid array, edge division guides, 3D wall shading louvres, and drop-to-ground.",
            "Architecture",
            _register_bits_1001,
        ),
        (
            "cleanup3",
            "CleanUp³ — Model Cleanup",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Purge unused tags and components, simplify collinear footprint vertices, and remove tiny degenerate buildings.",
            "Utilities",
            _register_cleanup3,
        ),
        (
            "selection-toys",
            "Selection Toys",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Fast selection utilities: invert selection, select all buildings or models, and deselect locked items.",
            "Selection",
            _register_selection_toys,
        ),
        (
            "material-takeoff",
            "Material Area & Volume Calculator",
            BUILTIN_VERSION,
            BUILTIN_AUTHOR,
            "Compute wall, roof, and floor areas (m²) and volumes (m³) grouped by material with one-click CSV export.",
            "Analysis",
            _register_material_takeoff,
        ),
    ]
    records = []
    for plugin_id, name, version, author, description, category, fn in specs:
        records.append(
            manager.register_builtin(
                plugin_id,
                name,
                version,
                author,
                description,
                category,
                fn,
            )
        )
    return records
