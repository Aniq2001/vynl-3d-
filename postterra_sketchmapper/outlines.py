"""Building outline extraction (point clouds and meshes) and LOD1 extrusion."""
from __future__ import annotations

import importlib
import math
import re
from dataclasses import dataclass

import numpy as np
import shapely
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

from . import fast


class _OnFirstUse:
    """A module imported the first time it is used. SciPy and contourpy are needed only to find outlines in a
    scan, so the app starts about half a second sooner without them."""

    def __init__(self, name: str):
        self._name = name
        self._module = None

    def __getattr__(self, attr):
        if self._module is None:
            self._module = importlib.import_module(self._name)
        return getattr(self._module, attr)


ndimage = _OnFirstUse("scipy.ndimage")
contourpy = _OnFirstUse("contourpy")

WALL, ROOF, FLOOR = 0, 1, 2

# LAS classes that are never buildings (ground, vegetation, noise, water, bridge, high noise)
NON_BUILDING_CLASSES = [2, 3, 4, 5, 7, 9, 17, 18]


@dataclass
class Building:
    polygon: Polygon  # local XY
    base_z: float
    roof_z: float
    id: int = 0
    top_z: float | None = None
    name: str = ""  # e.g. the outline's name in a CloudCompare file
    layer: str = "0"  # the layer it is on (Project.layers)
    solid: object = None  # solid.Solid when it is more than a block (shaped roof, SketchUp-style face edits)
    # roofs.RoofPiece: a roof of its own sitting on the walls (polygon, solid, roof_z stay the walls; roof_z its eaves)
    roof: object = None
    storey_id: int | None = None  # optional Storey.id this building belongs to (storeys.py)
    # 16 floats (a 4x4, row by row): where the building's own frame is now, after every move, turn and copy since it
    # was drawn. Pictures glued to it (SurfaceTexture.pinned, map_piece.py) are laid in that frame. None: not moved.
    tex_frame: tuple | None = None
    exploded: bool = False  # taken apart (loose_faces.py): a click takes one face or edge of it, not all of it

    @property
    def height(self) -> float:
        return self.roof_z - self.base_z

    @property
    def area(self) -> float:
        return self.polygon.area


@dataclass
class OutlineParams:
    cell_size: float = 0.5  # raster resolution (m)
    min_height: float = 2.5  # above ground, for unclassified clouds (m)
    min_area: float = 20.0  # smallest building kept (m²)
    min_hole_area: float = 25.0  # smaller holes are filled; bigger ones are courtyards (m²)
    gap_fill: float = 1.0  # close gaps between scan lines up to this width (m)
    simplify: float = 0.6  # Douglas-Peucker tolerance (m)
    regularize: bool = True  # square up corners along the dominant direction
    angle_tol: float = 15.0  # edges within this many degrees are snapped
    use_classification: bool = True  # trust LAS class 6 (building) when present
    drop_vegetation: bool = True  # drop non-last returns of multi-return pulses
    drop_rough: bool = True  # drop blobs that are not made of flat surfaces (trees), unclassified data only
    rough_threshold: float = 0.05  # local surface variation above which a point counts as "rough"
    rough_fraction: float = 0.5  # blobs with more rough points than this are vegetation
    max_building_size: float = 60.0  # ground filter window (m); raise for huge halls
    ground_cell: float = 1.0


# =========================================================================== geometry helpers
def _polygons_of(geom) -> list:
    if geom is None or geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for g in shapely.get_parts(geom) if isinstance(g, Polygon) and not g.is_empty]


def _largest(geom):
    polys = _polygons_of(geom)
    return max(polys, key=lambda p: p.area) if polys else Polygon()


def _remove_small_holes(poly: Polygon, min_hole_area: float) -> Polygon:
    keep = [r for r in poly.interiors if Polygon(r).area >= min_hole_area]
    return Polygon(poly.exterior, keep)


def _wrap_pi(a):
    """Wrap an angle difference to (-pi, pi]."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def dominant_angle(poly: Polygon) -> float:
    pts = np.asarray(poly.exterior.coords)
    d = np.diff(pts, axis=0)
    length = np.hypot(d[:, 0], d[:, 1])
    a = np.arctan2(d[:, 1], d[:, 0])
    return 0.25 * math.atan2((length * np.sin(4 * a)).sum(), (length * np.cos(4 * a)).sum())


def _regularize_ring(pts: np.ndarray, theta: float, tol: float, min_edge: float):
    n = len(pts)
    lines = []
    for i in range(n):
        p, q = pts[i], pts[(i + 1) % n]
        d = q - p
        length = math.hypot(*d)
        if length < 1e-9:
            continue
        a = math.atan2(d[1], d[0])
        k = round((a - theta) / (math.pi / 2))
        s = theta + k * math.pi / 2
        snapped = abs(_wrap_pi(a - s)) <= tol
        lines.append({"m": (p + q) / 2, "a": s if snapped else a, "L": length, "snapped": snapped,
                      "start": p.copy(), "end": q.copy()})

    # drop short edges that do not follow the main directions (corner chamfers, noise)
    changed = True
    while changed and len(lines) > 3:
        changed = False
        for j, ln in enumerate(lines):
            if not ln["snapped"] and ln["L"] < min_edge:
                prev, nxt = lines[j - 1], lines[(j + 1) % len(lines)]
                prev["end"] = ln["m"].copy()
                nxt["start"] = ln["m"].copy()
                del lines[j]
                changed = True
                break

    # merge consecutive edges that now point the same way
    merged = True
    while merged and len(lines) > 3:
        merged = False
        for j in range(len(lines)):
            k = (j + 1) % len(lines)
            a, b = lines[j], lines[k]
            if abs(_wrap_pi(a["a"] - b["a"])) < 1e-6:
                total = a["L"] + b["L"]
                new = {"m": (a["m"] * a["L"] + b["m"] * b["L"]) / total, "a": a["a"], "L": total,
                       "snapped": a["snapped"] and b["snapped"], "start": a["start"], "end": b["end"]}
                lines[j] = new
                del lines[k]
                merged = True
                break
    if len(lines) < 3:
        return pts

    def proj(v, ln):
        d = np.array([math.cos(ln["a"]), math.sin(ln["a"])])
        return ln["m"] + np.dot(v - ln["m"], d) * d

    out = []
    nl = len(lines)
    for j in range(nl):
        A, B = lines[j], lines[(j + 1) % nl]
        v = (A["end"] + B["start"]) / 2
        da = np.array([math.cos(A["a"]), math.sin(A["a"])])
        db = np.array([math.cos(B["a"]), math.sin(B["a"])])
        cr = da[0] * db[1] - da[1] * db[0]
        if abs(cr) < math.sin(math.radians(15)):
            out.extend([proj(v, A), proj(v, B)])
            continue
        w = B["m"] - A["m"]
        t = (w[0] * db[1] - w[1] * db[0]) / cr
        x = A["m"] + t * da
        if np.linalg.norm(x - v) > 2 * max(min_edge, 0.5 * min(A["L"], B["L"])):
            out.extend([proj(v, A), proj(v, B)])
        else:
            out.append(x)
    return np.array(out)


def regularize_polygon(poly: Polygon, angle_tol: float = 15.0, min_edge: float = 1.0) -> Polygon:
    """Snap edges to the building's dominant direction (and its perpendicular)."""
    if poly.is_empty or poly.area <= 0:
        return poly
    theta = dominant_angle(poly)
    tol = math.radians(angle_tol)
    ext = _regularize_ring(np.asarray(poly.exterior.coords)[:-1], theta, tol, min_edge)
    holes = []
    for r in poly.interiors:
        h = _regularize_ring(np.asarray(r.coords)[:-1], theta, tol, min_edge)
        if len(h) >= 3:
            holes.append(h)
    if len(ext) < 3:
        return poly
    out = Polygon(ext, holes)
    if not out.is_valid:
        out = _largest(out.buffer(0))
    if out.is_empty or abs(out.area - poly.area) > 0.2 * poly.area:
        return poly
    return out


def _clean(poly: Polygon, simplify: float, regularize: bool, angle_tol: float, min_edge: float,
           min_hole_area: float) -> Polygon:
    poly = _largest(poly.buffer(0))
    if poly.is_empty:
        return poly
    if simplify > 0:
        poly = _largest(poly.simplify(simplify, preserve_topology=True))
    if regularize:
        poly = regularize_polygon(poly, angle_tol, min_edge)
    poly = _remove_small_holes(poly, min_hole_area)
    return orient(poly, 1.0)


# =========================================================================== rasters
class _Grid:
    def __init__(self, origin, cell, shape):
        self.origin = np.asarray(origin, float)
        self.cell = float(cell)
        self.shape = tuple(int(s) for s in shape)

    @classmethod
    def covering(cls, xy, cell, margin_cells=4):
        # column by column: on the (N, 2) slice of a scan's (N, 3) points, min(axis=0) and max(axis=0) took ~150 ms
        # for 5 million points, this ~30 ms (same numbers)
        lo = np.array([xy[:, 0].min(), xy[:, 1].min()])
        hi = np.array([xy[:, 0].max(), xy[:, 1].max()])
        origin = lo - margin_cells * cell
        shape = np.floor((hi - origin) / cell).astype(int) + margin_cells + 1
        return cls(origin, cell, shape)

    def index(self, xy):
        return fast.grid_index(xy, self.origin, self.cell, self.shape)

    def centers(self, ii, jj):
        return np.column_stack([self.origin[0] + (ii + 0.5) * self.cell, self.origin[1] + (jj + 0.5) * self.cell])


class GroundModel:
    """Digital terrain model from a min-z grid and a morphological opening."""

    def __init__(self, ground_points, extent_xy, cell=1.0, window_m=60.0):
        self.grid = _Grid.covering(extent_xy, cell)
        zmin = fast.grid_min(ground_points[:, :2], ground_points[:, 2], self.grid.origin, self.grid.cell,
                             self.grid.shape)
        valid = np.isfinite(zmin)
        if not valid.any():
            zmin[:] = 0.0
        elif not valid.all():
            _, ind = ndimage.distance_transform_edt(~valid, return_indices=True)
            zmin = zmin[ind[0], ind[1]]
        w = max(3, int(round(window_m / cell)) | 1)
        opened = ndimage.maximum_filter(ndimage.minimum_filter(zmin, size=w, mode="nearest"), size=w, mode="nearest")
        self.dtm = ndimage.uniform_filter(opened, size=3, mode="nearest")

    def sample(self, xy):
        idx = self.grid.index(np.atleast_2d(xy))
        return self.dtm[idx[:, 0], idx[:, 1]]


def _mask_to_polygon(mask: np.ndarray, x0: float, y0: float, cell: float) -> Polygon:
    """Polygon (with holes) tracing a single connected component of a boolean raster.

    ``mask[i, j]`` is the cell whose lower-left corner is (x0 + i*cell, y0 + j*cell).
    """
    padded = np.pad(mask, 1).astype(float)
    xs = x0 + (np.arange(padded.shape[0]) - 0.5) * cell
    ys = y0 + (np.arange(padded.shape[1]) - 0.5) * cell
    gen = contourpy.contour_generator(x=xs, y=ys, z=padded.T, line_type="Separate")
    rings = [np.asarray(r) for r in gen.lines(0.5) if len(r) >= 4]
    polys = sorted((Polygon(r) for r in rings), key=lambda p: p.area, reverse=True)
    polys = [p.buffer(0) for p in polys if p.area > 0]
    if not polys:
        return Polygon()
    shell = _largest(polys[0])
    holes = [_largest(p).exterior for p in polys[1:] if shell.contains(_largest(p).representative_point())]
    return Polygon(shell.exterior, holes)


def _close_and_fill(occ: np.ndarray, cell: float, gap_fill: float, min_hole_area: float) -> np.ndarray:
    k = max(1, int(math.ceil(gap_fill / (2 * cell))))
    occ = ndimage.binary_closing(occ, structure=np.ones((3, 3)), iterations=k)
    holes = ndimage.binary_fill_holes(occ) & ~occ
    lab, nh = ndimage.label(holes)
    if nh:
        sizes = ndimage.sum(holes, lab, index=np.arange(1, nh + 1)) * cell * cell
        small_ids = np.nonzero(sizes < min_hole_area)[0] + 1
        occ = occ | np.isin(lab, small_ids)
    return occ


# =========================================================================== point clouds
def _has_building_class(pc, p: OutlineParams) -> bool:
    cls = pc.classification
    return bool(p.use_classification and cls is not None and np.count_nonzero(cls == 6) >= 10)


def surface_variation(points: np.ndarray, kdtree, samples: np.ndarray, k: int = 12, workers: int = 1) -> np.ndarray:
    """λ_min / Σλ of each sample's k-neighbourhood: ~0 on flat surfaces (roofs, walls), up to 1/3 in foliage."""
    k = min(k, len(points))
    _, idx = kdtree.query(samples, k=k, workers=workers)
    return fast.surface_variation(points, idx)


def building_candidates(pc, p: OutlineParams, ground: GroundModel) -> np.ndarray:
    """Boolean mask of points that belong to buildings."""
    pts, cls = pc.points, pc.classification
    if _has_building_class(pc, p):
        return cls == 6
    hag = pts[:, 2] - ground.sample(pts[:, :2])
    cand = hag > p.min_height
    if p.use_classification and cls is not None:
        cand &= ~np.isin(cls, NON_BUILDING_CLASSES)
    if p.drop_vegetation and pc.return_number is not None and pc.number_of_returns is not None:
        rn = np.asarray(pc.return_number)
        nr = np.asarray(pc.number_of_returns)
        cand &= ~((nr > 1) & (rn < nr))
    return cand


def scan_ground(pc, p: OutlineParams) -> GroundModel:
    """The terrain of a point cloud: its class 2 (ground) points when it has them, else the lowest points."""
    pts, cls = pc.points, pc.classification
    ground_pts = pts
    if p.use_classification and cls is not None and np.count_nonzero(cls == 2) >= 10:
        ground_pts = pts[cls == 2]
    return GroundModel(ground_pts, pts[:, :2], p.ground_cell, p.max_building_size)


def outlines_from_points(pc, params: OutlineParams | None = None, ground: GroundModel | None = None) -> list:
    """Extract building footprints (with roof/base heights) from a PointCloud."""
    p = params or OutlineParams()
    pts = pc.points
    if len(pts) == 0:
        return []
    ground = ground or scan_ground(pc, p)

    bp = pts[building_candidates(pc, p, ground)]
    if len(bp) == 0:
        return []

    grid = _Grid.covering(pts[:, :2], p.cell_size, margin_cells=max(4, int(p.gap_fill / p.cell_size) + 4))
    idx = grid.index(bp[:, :2])
    occ = np.zeros(grid.shape, bool)
    occ[idx[:, 0], idx[:, 1]] = True
    zmax = fast.grid_max(bp[:, :2], bp[:, 2], grid.origin, grid.cell, grid.shape)

    occ = _close_and_fill(occ, p.cell_size, p.gap_fill, p.min_hole_area)
    labels, n = ndimage.label(occ)
    if n == 0:
        return []
    areas = ndimage.sum(occ, labels, index=np.arange(1, n + 1)) * p.cell_size ** 2
    min_edge = max(1.0, 2 * p.cell_size)

    rough = np.zeros(n + 1, bool)
    if p.drop_rough and not _has_building_class(pc, p) and len(bp) >= 12:
        from scipy.spatial import cKDTree

        # the tree is asked about at most 2000 points a blob but holds every candidate (3.5 million on St Peter's
        # scan): a midpoint-split tree is built in under half the time and finds the very same neighbours
        tree = cKDTree(bp, balanced_tree=False, compact_nodes=False)
        pt_lab = labels[idx[:, 0], idx[:, 1]]
        order = np.argsort(pt_lab, kind="stable")  # each building's points together, in their original order
        by_label = pt_lab[order]
        rng = np.random.default_rng(0)
        picks = []  # (label, sample points) of every big enough blob
        for k in np.nonzero(areas >= p.min_area)[0] + 1:
            lo, hi = np.searchsorted(by_label, [k, k + 1])
            members = order[lo:hi]
            if len(members) < 12:
                continue
            if len(members) > 2000:
                members = rng.choice(members, 2000, replace=False)
            picks.append((k, members))
        if picks:  # one neighbour search for all blobs, on every CPU core
            sv_all = surface_variation(bp, tree, bp[np.concatenate([m for _, m in picks])], workers=-1)
            start = 0
            for k, members in picks:
                sv = sv_all[start:start + len(members)]
                start += len(members)
                rough[k] = np.mean(sv > p.rough_threshold) > p.rough_fraction

    out = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        if sl is None or areas[k - 1] < p.min_area or rough[k]:
            continue
        comp = labels[sl] == k
        x0 = grid.origin[0] + sl[0].start * grid.cell
        y0 = grid.origin[1] + sl[1].start * grid.cell
        poly = _mask_to_polygon(comp, x0, y0, grid.cell)
        # raster cells reach on average half a cell past the real wall
        poly = _largest(poly.buffer(-0.5 * grid.cell, join_style="mitre"))
        poly = _clean(poly, p.simplify, p.regularize, p.angle_tol, min_edge, p.min_hole_area)
        if poly.is_empty or poly.area < p.min_area:
            continue

        ii, jj = np.nonzero(comp)
        ii, jj = ii + sl[0].start, jj + sl[1].start
        zc = zmax[ii, jj]
        zc = zc[np.isfinite(zc)]
        base = float(np.median(ground.sample(grid.centers(ii, jj))))
        roof = float(np.median(zc)) if len(zc) else base + p.min_height
        top = float(np.percentile(zc, 98)) if len(zc) else roof
        out.append(Building(polygon=poly, base_z=base, roof_z=roof, top_z=top, id=len(out) + 1))
    return out


# =========================================================================== meshes
def _mesh_footprint(v, f, raster_above=200_000):
    tri = v[f][:, :, :2]
    e1, e2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    area = 0.5 * np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    tri = tri[area > 1e-10]
    if len(tri) == 0:
        return Polygon()
    if len(tri) > raster_above:
        return _mesh_footprint_raster(v, f)
    rings = np.concatenate([tri, tri[:, :1]], axis=1)
    geom = shapely.union_all(shapely.polygons(rings), grid_size=1e-5)
    return geom.buffer(1e-3, join_style="mitre").buffer(-1e-3, join_style="mitre")


def _mesh_footprint_raster(v, f):
    import trimesh

    m = trimesh.Trimesh(v, f, process=False)
    ext = v[:, :2].max(0) - v[:, :2].min(0)
    cell = max(0.05, float(ext.max()) / 1500)
    n = int(min(5_000_000, max(100_000, m.area / cell ** 2 * 2)))
    samples, _ = trimesh.sample.sample_surface(m, n)
    xy = np.vstack([samples[:, :2], v[:, :2]])
    grid = _Grid.covering(xy, cell, margin_cells=6)
    idx = grid.index(xy)
    occ = np.zeros(grid.shape, bool)
    occ[idx[:, 0], idx[:, 1]] = True
    occ = _close_and_fill(occ, cell, 3 * cell, 0.0)
    labels, nlab = ndimage.label(occ)
    polys = []
    for k, sl in enumerate(ndimage.find_objects(labels), start=1):
        x0 = grid.origin[0] + sl[0].start * cell
        y0 = grid.origin[1] + sl[1].start * cell
        polys.append(_mask_to_polygon(labels[sl] == k, x0, y0, cell))
    return shapely.union_all(polys) if polys else Polygon()


def _mesh_section(v, f, z):
    import trimesh

    m = trimesh.Trimesh(v, f, process=False)
    segs = trimesh.intersections.mesh_plane(m, plane_normal=[0, 0, 1], plane_origin=[0, 0, z])
    if len(segs) == 0:
        return Polygon()
    lines = shapely.union_all(shapely.linestrings(np.round(segs[:, :, :2], 6)))
    merged = shapely.line_merge(lines)
    rings = [g for g in shapely.get_parts(merged) if g.is_ring and len(g.coords) >= 4]
    if not rings:
        return shapely.union_all(shapely.get_parts(shapely.polygonize(shapely.get_parts(merged))))
    result = Polygon()
    for r in rings:  # even-odd fill: nested rings become courtyards
        result = result.symmetric_difference(Polygon(r).buffer(0))
    return result


def outlines_from_mesh(vertices, faces, method: str = "footprint", section_height: float = 1.0,
                       simplify: float = 0.05, regularize: bool = False, angle_tol: float = 15.0,
                       min_area: float = 1.0, min_hole_area: float = 1.0) -> list:
    """Outlines of a triangle mesh.

    method="footprint": everything seen from above (includes roof overhangs).
    method="section":   horizontal cut ``section_height`` above the lowest point (wall outline).
    """
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces, dtype=np.int64)
    if len(v) == 0 or len(f) == 0:
        return []
    if method == "section":
        geom = _mesh_section(v, f, v[:, 2].min() + section_height)
    else:
        geom = _mesh_footprint(v, f)

    out = []
    for poly in sorted(_polygons_of(geom), key=lambda q: q.area, reverse=True):
        poly = _clean(poly, simplify, regularize, angle_tol, max(0.5, 4 * simplify), min_hole_area)
        if poly.is_empty or poly.area < min_area:
            continue
        inside = shapely.contains_xy(poly.buffer(1e-3 + simplify), v[:, 0], v[:, 1])
        zs = v[inside, 2] if inside.any() else v[:, 2]
        out.append(Building(polygon=poly, base_z=float(zs.min()), roof_z=float(zs.max()),
                            top_z=float(zs.max()), id=len(out) + 1))
    return out


# =========================================================================== saved outlines (polylines)
_NUMBER = re.compile(r"-?\d+(?:\.\d+)?")


def _ring_polygon(points) -> Polygon:
    """Plan-view polygon of a closed 3D ring (largest valid piece)."""
    xy = np.asarray(points, float)[:, :2]
    if len(xy) < 3:
        return Polygon()
    return orient(_largest(Polygon(xy).buffer(0)), 1.0)


def _hull_polygon(points) -> Polygon:
    hull = shapely.MultiPoint(np.asarray(points, float)[:, :2]).convex_hull
    return orient(hull, 1.0) if isinstance(hull, Polygon) else Polygon()


def _number_after(text: str, word: str):
    """First number after *word* in *text* ("upper part 2 at 57.56" -> 57.56), or None."""
    i = text.lower().find(word)
    if i < 0:
        return None
    m = _NUMBER.search(text, i + len(word))
    return float(m.group()) if m else None


def _cloud_mapper_buildings(lines, z_off: float, min_area: float) -> list:
    """Cloud Mapper: a closed polyline per building with Base Z / Eave Z / Roof Z metadata.

    Its child polylines hold the courtyards (holes) and the towers standing on the roof.
    """
    kids: dict = {}
    for q in lines:
        kids.setdefault(q.parent_key, []).append(q)
    out = []
    for p in lines:
        if not p.closed or "Base Z" not in p.meta:
            continue
        poly = _ring_polygon(p.points)
        if poly.is_empty or poly.area < min_area:
            continue
        children = kids.get(p.key, [])
        holes = [_ring_polygon(q.points) for q in children if q.closed and q.name.lower().startswith("courtyard")]
        holes = [h for h in holes if not h.is_empty]
        if holes:
            poly = orient(_largest(poly.difference(shapely.union_all(holes))), 1.0)
        meta = p.meta
        base = float(meta["Base Z"]) - z_off
        eave = meta.get("Eave Z")
        roof = meta.get("Roof Z")
        roof_z = float(eave if eave is not None else roof if roof is not None else p.points[:, 2].max() + z_off) - z_off
        top_z = float(roof) - z_off if roof is not None else roof_z
        if roof_z <= base:
            roof_z = max(top_z, base + 3.0)
        out.append(Building(polygon=poly, base_z=base, roof_z=roof_z, top_z=top_z, name=p.name))
        for q in children:
            low = q.name.lower()
            if "tower" in low and "spire" not in low and len(q.points) >= 3:
                hull = _hull_polygon(q.points)
                z0, z1 = float(q.points[:, 2].min()), float(q.points[:, 2].max())
                if hull.area >= 0.5 and z1 - z0 > 0.5:
                    out.append(Building(polygon=hull, base_z=z0, roof_z=z1, top_z=z1, name=q.name))
    return out


def _postterra_buildings(lines, min_area: float) -> list:
    """PostTerra: one group per building holding 'outline at the ground (z)', 'roof edge at a to b',
    'upper part n at z' (higher roof levels, stacked on the eaves) and 'column' boxes."""
    groups: dict = {}
    for q in lines:
        for depth in range(len(q.group_meta) - 1, -1, -1):
            if q.group_meta[depth].get("PT.OutlineBuilding"):
                groups.setdefault(tuple(q.group[:depth + 1]), []).append(q)
                break
    out = []
    for key, members in groups.items():
        def first(prefix, closed=True):
            return next((q for q in members if q.name.lower().startswith(prefix) and (q.closed or not closed)), None)

        ground, edge, walls = first("outline at the ground"), first("roof edge"), first("walls", closed=False)
        src = ground or edge
        if src is None:
            continue
        poly = _ring_polygon(src.points)
        if poly.is_empty or poly.area < min_area:
            continue
        all_z = np.concatenate([q.points[:, 2] for q in members])
        if ground is not None:
            base = float(np.median(ground.points[:, 2]))
        else:
            base = float((walls or src).points[:, 2].min())
        eave = float(edge.points[:, 2].min()) if edge is not None else float(np.median(all_z))
        if eave <= base + 0.5:
            eave = float(np.median(all_z[all_z > base + 0.5])) if (all_z > base + 0.5).any() else base + 3.0
        name = key[-1]
        out.append(Building(polygon=poly, base_z=base, roof_z=eave, top_z=float(all_z.max()), name=name))

        for q in members:
            low = q.name.lower()
            if q.closed and low.startswith("upper part") and not low.endswith("walls"):
                part = _ring_polygon(q.points)
                level = _number_after(q.name, " at ")
                level = float(np.median(q.points[:, 2])) if level is None else level
                if not part.is_empty and part.area >= 0.5 and level > eave + 0.05:
                    out.append(Building(polygon=part, base_z=eave, roof_z=level, top_z=level,
                                        name=f"{name} · {q.name}"))
            elif low.startswith("column") and len(q.points) >= 3:
                hull = _hull_polygon(q.points)
                z0, z1 = float(q.points[:, 2].min()), float(q.points[:, 2].max())
                if hull.area >= 0.01 and z1 - z0 > 0.5:
                    out.append(Building(polygon=hull, base_z=z0, roof_z=z1, top_z=z1, name=f"{name} · {q.name}"))
    return out


def _generic_buildings(lines, min_area: float, default_height: float, cloud=None) -> list:
    """Any other file: every closed, roughly level polyline is a footprint.

    Heights come from the point cloud saved with it when there is one, else the polyline's
    height is the base and *default_height* is added.
    """
    cands = []
    for q in lines:
        if not q.closed or len(q.points) < 3:
            continue
        poly = _ring_polygon(q.points)
        if poly.is_empty or poly.area < min_area:
            continue
        zr = float(np.ptp(q.points[:, 2]))
        if zr > max(1.0, 0.25 * math.sqrt(poly.area)):  # a wall, window or other upright shape
            continue
        cands.append((poly, q))
    cands.sort(key=lambda c: c[0].area, reverse=True)
    kept = []
    for poly, q in cands:  # drop copies of the same outline (e.g. "true edge" next to the simplified one)
        if any(poly.intersection(k).area > 0.8 * poly.area for k, _ in kept):
            continue
        kept.append((poly, q))

    pts = getattr(cloud, "points", None)
    out = []
    for poly, q in kept:
        z = float(np.median(q.points[:, 2]))
        base, roof = z, z + default_height
        if pts is not None and len(pts):
            x0, y0, x1, y1 = poly.bounds
            m = (pts[:, 0] >= x0 - 3) & (pts[:, 0] <= x1 + 3) & (pts[:, 1] >= y0 - 3) & (pts[:, 1] <= y1 + 3)
            near = pts[m]
            if len(near) > 20:
                inside = shapely.contains_xy(poly, near[:, 0], near[:, 1])
                ring = ~inside & shapely.contains_xy(poly.buffer(3.0), near[:, 0], near[:, 1])
                if inside.sum() > 10:
                    base = float(np.percentile(near[ring, 2], 5)) if ring.sum() > 10 else float(near[inside, 2].min())
                    roof = float(np.median(near[inside, 2]))
                    if roof < base + 1.0:
                        roof = float(near[inside, 2].max())
            if roof <= base + 0.5:
                base, roof = z, z + default_height
        out.append(Building(polygon=poly, base_z=base, roof_z=roof, top_z=roof, name=q.name))
    return out


def outlines_from_polylines(lines, offset=(0.0, 0.0, 0.0), min_area: float = 1.0, default_height: float = 10.0,
                            cloud=None):
    """Buildings from outlines saved as polylines (CloudCompare / Cloud Mapper BIN files).

    *lines* are ``ccbin.Polyline`` objects already in local coordinates; *offset* is what was
    subtracted (heights in the metadata are real-world). Understands the Cloud Mapper and
    PostTerra layouts, and falls back to "every closed, level polyline is a footprint".

    Returns ``(buildings, layout)`` where layout is "Cloud Mapper", "PostTerra" or "Polylines".
    """
    z_off = float(offset[2])
    for layout, blds in (("Cloud Mapper", lambda: _cloud_mapper_buildings(lines, z_off, min_area)),
                         ("PostTerra", lambda: _postterra_buildings(lines, min_area)),
                         ("Polylines", lambda: _generic_buildings(lines, min_area, default_height, cloud))):
        found = blds()
        if found:
            for i, b in enumerate(found, start=1):
                b.id = i
            return found, layout
    return [], ""


# =========================================================================== extrusion
@dataclass
class BuildingMesh:
    vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    kinds: np.ndarray  # (M,) WALL / ROOF / FLOOR
    building_ids: np.ndarray  # (M,)
    parts: np.ndarray | None = None  # (M,) 0 the walls, 1 the building's roof piece (roofs.py); None: all walls
    face_keys: np.ndarray | None = None  # (M,) object array of stable face keys ("wall:0:0", "roof:0", "solid:3", ...)


def triangulate_polygon(poly: Polygon) -> np.ndarray:
    """(n, 3, 2) counter-clockwise triangles covering a polygon (holes respected)."""
    return _triangulate(poly)


def _triangulate(poly: Polygon) -> np.ndarray:
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    if len(tris) == 0:
        return np.zeros((0, 3, 2))
    t = shapely.get_coordinates(tris).reshape(len(tris), 4, 2)[:, :3]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    cw = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) < 0
    t[cw] = t[cw][:, ::-1]
    return t


def solid_kinds(s) -> np.ndarray:
    """WALL / ROOF / FLOOR of each face of solid *s*: sloping and flat tops are roof, faces looking down on the
    ground are floor; looking down higher up (under a band pulled out, a balcony, an overhang): the wall's own colour.
    Worked out once for each solid (a solid never changes: every edit makes a new one)."""
    def make():
        nz = s.normals()[:, 2]
        zmin = float(s.vertices[:, 2].min())
        ground = np.array([bool(np.all(s.vertices[face[0], 2] - zmin < 0.05)) for face in s.faces])
        return np.where(s.roof_faces(), ROOF, np.where((nz < -0.7) & ground, FLOOR, WALL)).astype(np.uint8)
    return s.kept("kinds", make).copy()


def solid_mesh(s) -> tuple:
    """(vertices, (n, 3) triangles, kind of each triangle) of solid *s*, as the building model draws it."""
    v, f, owner = s.triangles()
    if not len(f):
        return v, f, np.zeros(0, np.uint8)
    return v, f, solid_kinds(s)[owner]


def _building_block(b) -> tuple:
    """(vertices, triangles, kinds, parts, face_keys) of one building."""
    V, F, K, P, FK = [], [], [], [], []
    base = 0

    def add(verts, faces, kind, part=0, fkeys=None):
        nonlocal base
        nf = len(faces)
        V.append(verts)
        F.append(faces + base)
        K.append(np.full(nf, kind, np.uint8) if np.isscalar(kind) else np.asarray(kind, np.uint8))
        P.append(np.full(nf, part, np.uint8))
        if isinstance(fkeys, str):
            FK.append(np.full(nf, fkeys, dtype=object))
        elif fkeys is not None:
            FK.append(np.asarray(fkeys, dtype=object))
        else:
            FK.append(np.full(nf, "", dtype=object))
        base += len(verts)

    if b.solid is not None:
        v, f, owner = b.solid.triangles()
        if len(f):
            add(v, f, solid_kinds(b.solid)[owner], 0, [f"solid:{int(fi)}" for fi in owner])
    else:
        poly = orient(b.polygon, 1.0)
        z0, z1 = float(b.base_z), float(b.roof_z)
        for ring_idx, ring in enumerate([poly.exterior, *poly.interiors]):
            p = np.asarray(ring.coords)[:-1, :2]
            q = np.roll(p, -1, axis=0)
            n = len(p)
            quads = np.stack([
                np.column_stack([p, np.full(n, z0)]), np.column_stack([q, np.full(n, z0)]),
                np.column_stack([q, np.full(n, z1)]), np.column_stack([p, np.full(n, z1)]),
            ], axis=1).reshape(-1, 3)
            i = 4 * np.arange(n)
            faces = np.vstack([np.column_stack([i, i + 1, i + 2]), np.column_stack([i, i + 2, i + 3])])
            edge_keys = [f"wall:{ring_idx}:{e}" for e in range(n)]
            add(quads, faces, WALL, 0, edge_keys + edge_keys)
        tri = _triangulate(poly)
        if len(tri):
            nt = len(tri)
            idx = np.arange(nt * 3).reshape(nt, 3)
            roof = np.column_stack([tri.reshape(-1, 2), np.full(nt * 3, z1)])
            add(roof, idx, ROOF, 0, "roof:0")
            floor = np.column_stack([tri.reshape(-1, 2), np.full(nt * 3, z0)])
            add(floor, idx[:, ::-1].copy(), FLOOR, 0, "floor:0")
    roof = getattr(b, "roof", None)
    if roof is not None:  # the roof piece on top of the walls, after them
        v, f, owner = roof.solid.triangles()
        if len(f):
            add(v, f, roof.kinds()[owner], 1, [f"roof_solid:{int(fi)}" for fi in owner])
    if not V:
        return (np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros(0, np.uint8),
                np.zeros(0, np.uint8), np.empty(0, dtype=object))
    return (np.vstack(V), np.vstack(F).astype(np.int64), np.concatenate(K),
            np.concatenate(P), np.concatenate(FK))


def extrude_buildings(buildings, kept: dict | None = None) -> BuildingMesh:
    """LOD1 block model: walls + flat roof + floor for every building. *kept* (a dict the caller holds on to): each
    building's piece from the last time, used again while its outline, solid, roof and heights are the same (those
    never change in place: an edit makes new ones), so one edit in a big design works out one building."""
    blocks, ids = [], []
    for b in buildings:
        roof = getattr(b, "roof", None)
        made_of = (b.polygon, b.solid, roof, None if roof is None else roof.solid)
        heights = (float(b.base_z), float(b.roof_z))
        hit = None if kept is None else kept.get(b.id)
        if hit is None or hit[1] != heights or not all(x is y for x, y in zip(hit[0], made_of)):
            hit = (made_of, heights, _building_block(b))
            if kept is not None:
                kept[b.id] = hit
        blocks.append(hit[2])
        ids.append(b.id)
    if kept is not None and len(kept) > 2 * len(blocks) + 100:  # forget the buildings that are gone
        here = set(ids)
        for i in [i for i in kept if i not in here]:
            del kept[i]
    if not any(len(v) for v, *_ in blocks):
        z = np.zeros((0, 3))
        return BuildingMesh(z, np.zeros((0, 3), np.int64), np.zeros(0, np.uint8), np.zeros(0, np.int32),
                            np.zeros(0, np.uint8), np.empty(0, dtype=object))
    V, F, K, P, FK = (np.concatenate(part) for part in zip(*blocks))
    nv, nf = (np.array([len(block[k]) for block in blocks], np.int64) for k in (0, 1))
    F += np.repeat(np.cumsum(nv) - nv, nf)[:, None]
    return BuildingMesh(V, F, K, np.repeat(np.array(ids, np.int32), nf), P, FK)
