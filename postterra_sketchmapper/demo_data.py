"""Synthetic demo scene: a few buildings, sloped-free ground and trees.

Used by the "Generate demo files" menu item and by the tests.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box

GROUND, VEGETATION, BUILDING = 2, 5, 6


def demo_footprints():
    """(polygon, height) pairs for the demo scene."""
    rotated = affinity.translate(affinity.rotate(box(-11, -7, 11, 7), 25), 35, 35)
    l_shape = Polygon([(62, 12), (95, 12), (95, 26), (78, 26), (78, 46), (62, 46)])
    courtyard = box(45, 60, 80, 95).difference(box(56, 71, 69, 84))
    return [(rotated, 10.0), (l_shape, 7.0), (courtyard, 14.0)]


DEMO_TREES = [(15.0, 80.0, 4.0, 9.0), (92.0, 60.0, 3.5, 8.0), (20.0, 12.0, 3.0, 7.0)]
DEMO_EXTENT = (0.0, 0.0, 110.0, 110.0)


def _ground_z(x, y, slope):
    return slope[0] * x + slope[1] * y


def make_point_cloud(footprints, extent=DEMO_EXTENT, spacing=0.5, ground_slope=(0.0, 0.0), noise=0.02,
                     trees=(), seed=0, walls=True):
    """Return (points, classification, return_number, number_of_returns)."""
    rng = np.random.default_rng(seed)
    x0, y0, x1, y1 = extent
    chunks, classes, rets = [], [], []

    def jitter(n):
        return rng.normal(0, spacing * 0.1, (n, 2))

    # ground
    gx, gy = np.meshgrid(np.arange(x0, x1, spacing), np.arange(y0, y1, spacing))
    g = np.column_stack([gx.ravel(), gy.ravel()]) + jitter(gx.size)
    inside = np.zeros(len(g), bool)
    for poly, _h in footprints:
        inside |= shapely.contains_xy(poly, g[:, 0], g[:, 1])
    g = g[~inside]
    gz = _ground_z(g[:, 0], g[:, 1], ground_slope) + rng.normal(0, noise, len(g))
    chunks.append(np.column_stack([g, gz]))
    classes.append(np.full(len(g), GROUND))
    rets.append(np.ones((len(g), 2), int))

    for poly, h in footprints:
        c = poly.centroid
        top = _ground_z(c.x, c.y, ground_slope) + h
        bx0, by0, bx1, by1 = poly.bounds
        rx, ry = np.meshgrid(np.arange(bx0, bx1, spacing), np.arange(by0, by1, spacing))
        r = np.column_stack([rx.ravel(), ry.ravel()]) + jitter(rx.size)
        r = r[shapely.contains_xy(poly, r[:, 0], r[:, 1])]
        rz = np.full(len(r), top) + rng.normal(0, noise, len(r))
        chunks.append(np.column_stack([r, rz]))
        classes.append(np.full(len(r), BUILDING))
        rets.append(np.ones((len(r), 2), int))
        if walls:
            for ring in [poly.exterior, *poly.interiors]:
                d = np.arange(0, ring.length, spacing)
                bp = shapely.get_coordinates(shapely.line_interpolate_point(ring, d))
                for xb, yb in bp:
                    zg = _ground_z(xb, yb, ground_slope)
                    zs = np.arange(zg, top, spacing)
                    w = np.column_stack([np.full(len(zs), xb), np.full(len(zs), yb), zs])
                    w[:, :2] += jitter(len(zs)) * 0.3
                    chunks.append(w)
                    classes.append(np.full(len(zs), BUILDING))
                    rets.append(np.ones((len(zs), 2), int))

    for tx, ty, radius, h in trees:
        zg = _ground_z(tx, ty, ground_slope)
        n = int(np.pi * radius ** 2 / spacing ** 2 * 1.5)
        u = rng.normal(size=(n, 3))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        rad = radius * rng.random(n) ** (1 / 3)
        crown = np.array([tx, ty, zg + h - radius]) + u * rad[:, None]
        chunks.append(crown)
        classes.append(np.full(n, VEGETATION))
        # canopy hits are first returns of two-return pulses (the last return reaches the ground)
        rets.append(np.column_stack([np.ones(n, int), np.full(n, 2)]))
        trunk_z = np.arange(zg, zg + h - radius, spacing)
        trunk = np.column_stack([np.full(len(trunk_z), tx), np.full(len(trunk_z), ty), trunk_z])
        chunks.append(trunk)
        classes.append(np.full(len(trunk), VEGETATION))
        rets.append(np.ones((len(trunk), 2), int))

    pts = np.vstack(chunks).astype(np.float64)
    cls = np.concatenate(classes).astype(np.uint8)
    rr = np.vstack(rets)
    return pts, cls, rr[:, 0].astype(np.uint8), rr[:, 1].astype(np.uint8)


def _colors_for(points, cls):
    col = np.zeros((len(points), 3), np.uint8)
    col[cls == GROUND] = (120, 140, 95)
    col[cls == VEGETATION] = (50, 120, 45)
    col[cls == BUILDING] = (200, 190, 175)
    roof = (cls == BUILDING)
    zmax = points[roof, 2].max() if roof.any() else 1
    col[roof] = np.column_stack([
        160 + 60 * points[roof, 2] / zmax, 90 + 40 * points[roof, 2] / zmax, np.full(roof.sum(), 80)
    ]).astype(np.uint8)
    return col


DEMO_ORIGIN = np.array([500000.0, 4100000.0, 120.0])  # pretend UTM coordinates


def write_demo_outline_bin(path, origin=DEMO_ORIGIN):
    """A CloudCompare BIN laid out like Cloud Mapper's building outlines.

    One closed polyline per building (metadata Base Z / Eave Z / Roof Z), the courtyard as a
    child polyline, and a tower standing on the first building's roof.
    """
    from .ccbin import write_cc_bin

    def ring(coords, z):
        xy = np.asarray(coords)[:-1]  # shapely repeats the first point; CloudCompare closes the loop itself
        return np.column_stack([xy, np.full(len(xy), z)]) + origin

    items = []
    for i, (poly, h) in enumerate(demo_footprints(), start=1):
        eave = h - 1.5
        meta = {"Building ID": i, "Base Z": float(origin[2]), "Eave Z": float(origin[2] + eave),
                "Roof Z": float(origin[2] + h), "Height (m)": h, "Area (m2)": round(poly.area, 1)}
        children = [("polyline", (f"Courtyard {k}", {}, ring(hole.coords, eave), True, (0, 200, 255)))
                    for k, hole in enumerate(poly.interiors, start=1)]
        if i == 1:
            c = poly.centroid
            sq = box(c.x - 2, c.y - 2, c.x + 2, c.y + 2).exterior.coords
            tower = np.vstack([ring(sq, eave), ring(sq, eave + 8.0)])
            children.append(("polyline", ("Building 1 tower 1 (on the roof)", {}, tower, False, (255, 120, 0))))
        items.append(("polyline", (f"Building {i} ({poly.area:.0f} m², {h:.1f} m high)", meta,
                                   ring(poly.exterior.coords, eave), True, (255, 210, 31), children)))
    write_cc_bin(path, ("group", ("Buildings", {}, items)))
    return Path(path)


def write_demo_files(folder) -> dict:
    """Write demo.las, demo_kitti.bin, demo_buildings.obj and demo_outlines.bin into *folder*."""
    import laspy
    import trimesh

    from .outlines import Building, extrude_buildings
    from .loaders import z_up_to_y_up

    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fps = demo_footprints()
    pts, cls, rn, nr = make_point_cloud(fps, trees=DEMO_TREES)
    world = pts + DEMO_ORIGIN

    header = laspy.LasHeader(point_format=3, version="1.2")
    header.offsets = world.min(axis=0)
    header.scales = np.array([0.001, 0.001, 0.001])
    las = laspy.LasData(header)
    las.x, las.y, las.z = world[:, 0], world[:, 1], world[:, 2]
    las.classification = cls
    las.return_number = rn
    las.number_of_returns = nr
    rgb = _colors_for(pts, cls).astype(np.uint16) * 257
    las.red, las.green, las.blue = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    las_path = folder / "demo.las"
    las.write(str(las_path))

    bin_path = folder / "demo_kitti.bin"
    inten = np.where(cls == BUILDING, 0.8, 0.3).astype(np.float32)
    np.column_stack([pts.astype(np.float32), inten]).astype(np.float32).tofile(bin_path)

    blds = [Building(polygon=p, base_z=0.0, roof_z=h, id=i + 1) for i, (p, h) in enumerate(fps)]
    bm = extrude_buildings(blds)
    obj_path = folder / "demo_buildings.obj"
    trimesh.Trimesh(z_up_to_y_up(bm.vertices), bm.faces, process=True).export(obj_path)
    outline_path = write_demo_outline_bin(folder / "demo_outlines.bin")
    return {"las": las_path, "bin": bin_path, "obj": obj_path, "outlines": outline_path}


def write_demo_obj(path) -> Path:
    """Just the sample block of buildings as an OBJ model (Y up, like most OBJ files)."""
    import trimesh

    from .loaders import z_up_to_y_up
    from .outlines import Building, extrude_buildings

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    blds = [Building(polygon=p, base_z=0.0, roof_z=h, id=i + 1) for i, (p, h) in enumerate(demo_footprints())]
    bm = extrude_buildings(blds)
    trimesh.Trimesh(z_up_to_y_up(bm.vertices), bm.faces, process=True).export(path)
    return path

