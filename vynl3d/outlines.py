"""Building outline extraction (point clouds and meshes) and LOD1 extrusion."""
from __future__ import annotations

import math
from dataclasses import dataclass

import contourpy
import numpy as np
import shapely
from scipy import ndimage
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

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
        origin = xy.min(axis=0) - margin_cells * cell
        shape = np.floor((xy.max(axis=0) - origin) / cell).astype(int) + margin_cells + 1
        return cls(origin, cell, shape)

    def index(self, xy):
        idx = np.floor((xy - self.origin) / self.cell).astype(np.int64)
        idx[:, 0] = np.clip(idx[:, 0], 0, self.shape[0] - 1)
        idx[:, 1] = np.clip(idx[:, 1], 0, self.shape[1] - 1)
        return idx

    def centers(self, ii, jj):
        return np.column_stack([self.origin[0] + (ii + 0.5) * self.cell, self.origin[1] + (jj + 0.5) * self.cell])


class GroundModel:
    """Digital terrain model from a min-z grid and a morphological opening."""

    def __init__(self, ground_points, extent_xy, cell=1.0, window_m=60.0):
        self.grid = _Grid.covering(extent_xy, cell)
        idx = self.grid.index(ground_points[:, :2])
        zmin = np.full(self.grid.shape, np.inf)
        np.minimum.at(zmin, (idx[:, 0], idx[:, 1]), ground_points[:, 2])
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


def surface_variation(points: np.ndarray, kdtree, samples: np.ndarray, k: int = 12) -> np.ndarray:
    """λ_min / Σλ of each sample's k-neighbourhood: ~0 on flat surfaces (roofs, walls), up to 1/3 in foliage."""
    k = min(k, len(points))
    _, idx = kdtree.query(samples, k=k)
    nb = points[idx]
    nb = nb - nb.mean(axis=1, keepdims=True)
    cov = np.einsum("ski,skj->sij", nb, nb) / k
    ev = np.linalg.eigvalsh(cov)
    return ev[:, 0] / np.maximum(ev.sum(axis=1), 1e-12)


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


def outlines_from_points(pc, params: OutlineParams | None = None) -> list:
    """Extract building footprints (with roof/base heights) from a PointCloud."""
    p = params or OutlineParams()
    pts = pc.points
    if len(pts) == 0:
        return []
    cls = pc.classification
    ground_pts = pts
    if p.use_classification and cls is not None and np.count_nonzero(cls == 2) >= 10:
        ground_pts = pts[cls == 2]
    ground = GroundModel(ground_pts, pts[:, :2], p.ground_cell, p.max_building_size)

    bp = pts[building_candidates(pc, p, ground)]
    if len(bp) == 0:
        return []

    grid = _Grid.covering(pts[:, :2], p.cell_size, margin_cells=max(4, int(p.gap_fill / p.cell_size) + 4))
    idx = grid.index(bp[:, :2])
    occ = np.zeros(grid.shape, bool)
    occ[idx[:, 0], idx[:, 1]] = True
    zmax = np.full(grid.shape, -np.inf)
    np.maximum.at(zmax, (idx[:, 0], idx[:, 1]), bp[:, 2])

    occ = _close_and_fill(occ, p.cell_size, p.gap_fill, p.min_hole_area)
    labels, n = ndimage.label(occ)
    if n == 0:
        return []
    areas = ndimage.sum(occ, labels, index=np.arange(1, n + 1)) * p.cell_size ** 2
    min_edge = max(1.0, 2 * p.cell_size)

    rough = np.zeros(n + 1, bool)
    if p.drop_rough and not _has_building_class(pc, p) and len(bp) >= 12:
        from scipy.spatial import cKDTree

        tree = cKDTree(bp)
        pt_lab = labels[idx[:, 0], idx[:, 1]]
        rng = np.random.default_rng(0)
        for k in np.nonzero(areas >= p.min_area)[0] + 1:
            members = np.nonzero(pt_lab == k)[0]
            if len(members) < 12:
                continue
            if len(members) > 2000:
                members = rng.choice(members, 2000, replace=False)
            sv = surface_variation(bp, tree, bp[members])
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


# =========================================================================== extrusion
@dataclass
class BuildingMesh:
    vertices: np.ndarray  # (N, 3)
    faces: np.ndarray  # (M, 3)
    kinds: np.ndarray  # (M,) WALL / ROOF / FLOOR
    building_ids: np.ndarray  # (M,)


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


def extrude_buildings(buildings) -> BuildingMesh:
    """LOD1 block model: walls + flat roof + floor for every building."""
    V, F, K, B = [], [], [], []
    base = 0

    def add(verts, faces, kind, bid):
        nonlocal base
        V.append(verts)
        F.append(faces + base)
        K.append(np.full(len(faces), kind, np.uint8))
        B.append(np.full(len(faces), bid, np.int32))
        base += len(verts)

    for b in buildings:
        poly = orient(b.polygon, 1.0)
        z0, z1 = float(b.base_z), float(b.roof_z)
        for ring in [poly.exterior, *poly.interiors]:
            p = np.asarray(ring.coords)[:-1, :2]
            q = np.roll(p, -1, axis=0)
            n = len(p)
            quads = np.stack([
                np.column_stack([p, np.full(n, z0)]), np.column_stack([q, np.full(n, z0)]),
                np.column_stack([q, np.full(n, z1)]), np.column_stack([p, np.full(n, z1)]),
            ], axis=1).reshape(-1, 3)
            i = 4 * np.arange(n)
            faces = np.vstack([np.column_stack([i, i + 1, i + 2]), np.column_stack([i, i + 2, i + 3])])
            add(quads, faces, WALL, b.id)
        tri = _triangulate(poly)
        if len(tri):
            nt = len(tri)
            idx = np.arange(nt * 3).reshape(nt, 3)
            roof = np.column_stack([tri.reshape(-1, 2), np.full(nt * 3, z1)])
            add(roof, idx, ROOF, b.id)
            floor = np.column_stack([tri.reshape(-1, 2), np.full(nt * 3, z0)])
            add(floor, idx[:, ::-1].copy(), FLOOR, b.id)

    if not V:
        z = np.zeros((0, 3))
        return BuildingMesh(z, np.zeros((0, 3), np.int64), np.zeros(0, np.uint8), np.zeros(0, np.int32))
    return BuildingMesh(np.vstack(V), np.vstack(F).astype(np.int64), np.concatenate(K), np.concatenate(B))
