"""Stickers that wrap around a building like vinyl: round its corners and over the top edge onto the roof.

The building's walls are unrolled into one flat strip (distance along the footprint, height). The sticker is laid on
that strip where it was placed, cut into one piece per wall, and every piece is folded back onto its wall. Whatever
reaches above the roof edge folds over onto the roof, and whatever hangs below the ground is cut off. Distances along
the surface are kept, so a 4 m sticker covers 4 m of wall however many corners it goes round, and its picture is
never stretched.
"""
from __future__ import annotations

import math

import numpy as np
import shapely
from shapely import affinity
from shapely.geometry import Polygon, box
from shapely.geometry.polygon import orient

from .texturing import Decal

WALL_TOLERANCE = 0.3  # how far (m) the sticker centre may be from the wall it is placed on
WALL_PLANE_TOL = 0.005  # how far (m) a building triangle may sit off a footprint wall plane and still belong to it
_BIG = 1.0e4


def _rings(polygon: Polygon) -> list:
    """Every ring of the footprint as an (n, 2) array without the closing point; outside counter-clockwise, so
    walking along a ring the building is on the left and its outside (where stickers are seen from) on the right."""
    p = orient(polygon, 1.0)
    return [np.asarray(r.coords, float)[:-1, :2] for r in [p.exterior, *p.interiors]]


def _wall_under(rings, center, normal):
    """(ring index, edge index) of the wall the sticker sits on, or None."""
    n = np.asarray(normal, float)
    if abs(n[2]) > 0.5:  # on a roof or a floor: not a wall
        return None
    flat = n[:2] / max(np.linalg.norm(n[:2]), 1e-12)
    c = np.asarray(center, float)[:2]
    best = None
    for ri, ring in enumerate(rings):
        for k in range(len(ring)):
            a, b = ring[k], ring[(k + 1) % len(ring)]
            d = b - a
            length = float(np.hypot(*d))
            if length < 1e-9:
                continue
            t = d / length
            outward = np.array([t[1], -t[0]])
            if float(flat @ outward) < 0.7:
                continue
            s = float(np.clip((c - a) @ t, 0.0, length))
            dist = float(np.hypot(*(c - (a + t * s))))
            if dist <= WALL_TOLERANCE and (best is None or dist < best[0]):
                best = (dist, ri, k)
    return None if best is None else best[1:]


def _sticker_shape(s0, z0, width, height, rotation_deg):
    """The sticker as a polygon on the unrolled strip (along-wall distance s, height z)."""
    r = math.radians(rotation_deg)
    cr, sr = math.cos(r), math.sin(r)
    corners = [(x, y) for x, y in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    pts = [(s0 + cr * x * width / 2 - sr * y * height / 2, z0 + sr * x * width / 2 + cr * y * height / 2)
           for x, y in corners]
    return Polygon(pts)


def _uv(s, z, s0, z0, width, height, rotation_deg):
    """Picture coordinates of strip points: u to the viewer's right, v up, both 0..1 across the sticker
    (the same frame as texturing.make_decal, so wrapping on and off shows the picture the same way)."""
    r = math.radians(rotation_deg)
    du, dv = np.asarray(s) - s0, np.asarray(z) - z0
    x = math.cos(r) * du + math.sin(r) * dv
    y = -math.sin(r) * du + math.cos(r) * dv
    return np.column_stack([x / width + 0.5, y / height + 0.5])


def _triangles(poly):
    """Counter-clockwise triangles (n, 3, 2) of a polygon, multipolygon, or collection."""
    if poly.is_empty:
        return np.zeros((0, 3, 2))
    if poly.geom_type == "GeometryCollection":
        parts = [g for g in shapely.get_parts(poly) if g.geom_type in ("Polygon", "MultiPolygon") and g.area > 1e-12]
        if not parts:
            return np.zeros((0, 3, 2))
        poly = shapely.union_all(parts)
    tris = shapely.get_parts(shapely.constrained_delaunay_triangles(poly))
    if len(tris) == 0:
        return np.zeros((0, 3, 2))
    t = shapely.get_coordinates(tris).reshape(len(tris), 4, 2)[:, :3]
    e1, e2 = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    cw = (e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]) < 0
    t[cw] = t[cw][:, ::-1]
    return t


def _prep_wall_mesh(wall_mesh):
    """Filter a building's (V, F) mesh to non-degenerate vertical wall triangles: (T (M, 3, 3), normals (M, 3))."""
    if wall_mesh is None:
        return None
    V = np.asarray(wall_mesh[0], float)
    F = np.asarray(wall_mesh[1], np.int64)
    if len(F) == 0:
        return None
    T = V[F]
    cross = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    norm = np.linalg.norm(cross, axis=1)
    keep = norm > 1e-12
    if not np.any(keep):
        return None
    T = T[keep]
    fn = cross[keep] / norm[keep, None]
    vert_wall = np.abs(fn[:, 2]) < 0.3
    if not np.any(vert_wall):
        return None
    return T[vert_wall], fn[vert_wall]


def _has_wall_face_at(prep, a, t, out, center) -> bool:
    """True when *prep* has a wall triangle facing *out* directly under *center* (e.g. a recessed niche back wall
    or bumped-out wall face offset from the building's footprint edge)."""
    T, fn = prep
    c = np.asarray(center, float)
    facing = fn[:, 0] * out[0] + fn[:, 1] * out[1] > 0.98
    if not np.any(facing):
        return False
    Ts = T[facing]
    d_plane = (Ts[:, :, 0] - c[0]) * out[0] + (Ts[:, :, 1] - c[1]) * out[1]
    on_plane = np.all(np.abs(d_plane) <= WALL_PLANE_TOL, axis=1)
    if not np.any(on_plane):
        return False
    Ts = Ts[on_plane]
    tu = (Ts[:, :, 0] - c[0]) * t[0] + (Ts[:, :, 1] - c[1]) * t[1]
    tv = Ts[:, :, 2] - c[2]
    e1 = np.stack([tu[:, 1] - tu[:, 0], tv[:, 1] - tv[:, 0]], axis=-1)
    e2 = np.stack([tu[:, 2] - tu[:, 0], tv[:, 2] - tv[:, 0]], axis=-1)
    e0 = np.stack([-tu[:, 0], -tv[:, 0]], axis=-1)
    d11, d12, d22 = (e1 * e1).sum(1), (e1 * e2).sum(1), (e2 * e2).sum(1)
    d01, d02 = (e0 * e1).sum(1), (e0 * e2).sum(1)
    den = d11 * d22 - d12 * d12
    ok = np.abs(den) > 1e-12
    if not np.any(ok):
        return False
    den_s = np.where(ok, den, 1.0)
    b1 = (d22 * d01 - d12 * d02) / den_s
    b2 = (d11 * d02 - d12 * d01) / den_s
    b0 = 1.0 - b1 - b2
    return bool(np.any(ok & (b0 >= -1e-4) & (b1 >= -1e-4) & (b2 >= -1e-4)))


def _edge_wall_surface(prep, a, t, out, length, base_z, z_cap):
    """2D (multi)polygon in edge-local (along in [0, length], z) of the building's exterior wall triangles on edge k.
    Doors, windows, Cut-tool recesses and cut-opening holes are absent from the exterior plane, so they appear as
    holes/notches automatically."""
    T, fn = prep
    facing = fn[:, 0] * out[0] + fn[:, 1] * out[1] > 0.98
    if not np.any(facing):
        return Polygon()
    Ts = T[facing]
    dx = Ts[:, :, 0] - a[0]
    dy = Ts[:, :, 1] - a[1]
    d_plane = dx * out[0] + dy * out[1]
    on_plane = np.all(np.abs(d_plane) <= WALL_PLANE_TOL, axis=1)
    if not np.any(on_plane):
        return Polygon()
    dx, dy, dz = dx[on_plane], dy[on_plane], Ts[on_plane, :, 2]
    along = dx * t[0] + dy * t[1]
    in_span = (along.max(axis=1) > -1e-6) & (along.min(axis=1) < length + 1e-6)
    if z_cap is not None:
        in_span &= (dz.max(axis=1) > base_z - 1e-6) & (dz.min(axis=1) < z_cap + 1e-6)
    if not np.any(in_span):
        return Polygon()
    tris2d = np.stack([along[in_span], dz[in_span]], axis=-1)
    e1 = tris2d[:, 1] - tris2d[:, 0]
    e2 = tris2d[:, 2] - tris2d[:, 0]
    area2 = np.abs(e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0])
    tris2d = tris2d[area2 > 1e-10]
    if len(tris2d) == 0:
        return Polygon()
    polys = shapely.polygons(tris2d)
    try:
        surf = shapely.union_all(polys)
    except shapely.errors.GEOSException:
        surf = shapely.union_all(shapely.make_valid(polys))
    if not surf.is_valid:
        surf = surf.buffer(0)
    hi_z = float(dz[in_span].max()) + 1.0 if z_cap is None else float(z_cap)
    return surf.intersection(box(0.0, float(base_z), float(length), hi_z))


def _half_plane(point, along, towards):
    """The half of the plan on the *towards* side of the line through *point* in direction *along*."""
    p, a = np.asarray(point, float), np.asarray(along, float)
    side = np.array([-a[1], a[0]])
    if float(side @ (np.asarray(towards, float) - p)) < 0:
        side = -side
    return Polygon([p - a * _BIG, p + a * _BIG, p + a * _BIG + side * _BIG, p - a * _BIG + side * _BIG])


def _roof_share(ring, k, polygon):
    """The part of the roof that folds over from wall k: bounded by the corner bisectors at both of its ends."""
    n = len(ring)
    a, b = ring[k], ring[(k + 1) % n]

    def inward(i):
        d = ring[(i + 1) % n] - ring[i]
        d = d / max(np.hypot(*d), 1e-12)
        return np.array([-d[1], d[0]])  # the building side

    region = polygon
    for corner, prev_k, next_k, other in ((a, (k - 1) % n, k, b), (b, k, (k + 1) % n, a)):
        bis = inward(prev_k) + inward(next_k)
        if np.hypot(*bis) < 1e-9:
            continue
        region = region.intersection(_half_plane(corner, bis / np.hypot(*bis), other))
    return region


def wrap_decal(polygon, base_z, roof_z, center, normal, width, height, rotation_deg=0.0, offset=0.01,
               wall_mesh=None, fold_roof: bool = True):
    """The sticker wrapped round the walls (and over the roof edge) of the building with this footprint.

    *wall_mesh*: optional (vertices, faces) of the building's actual exterior mesh. When given, each wrapped wall
    piece is clipped to the actual exterior wall triangles on that plane so recessed doors, windows, Cut-tool
    openings, and component cutouts are never covered over by the sticker.
    *fold_roof*: fold the part reaching above *roof_z* onto a flat roof at *roof_z* (False for pitched roofs whose
    gable/shed wall faces may continue above *roof_z*).

    Returns None when the sticker is not on one of its walls (on the roof, on a recessed/offset wall face, or
    another building): the caller then projects it the usual way.
    """
    polygon = orient(polygon, 1.0)
    rings = _rings(polygon)
    wall = _wall_under(rings, center, normal)
    if wall is None or width <= 0 or height <= 0:
        return None
    ri, k0 = wall
    ring = rings[ri]
    n = len(ring)
    edges = [(ring[k], ring[(k + 1) % n]) for k in range(n)]
    lengths = np.array([float(np.hypot(*(b - a))) for a, b in edges])
    starts = np.concatenate([[0.0], np.cumsum(lengths)[:-1]])
    perimeter = float(lengths.sum())

    a0, b0 = edges[k0]
    t0 = (b0 - a0) / lengths[k0]
    out0 = np.array([t0[1], -t0[0]])
    c = np.asarray(center, float)
    prep = _prep_wall_mesh(wall_mesh)
    if prep is not None:
        signed_dist = float((c[:2] - a0) @ out0)
        if abs(signed_dist) > WALL_PLANE_TOL and _has_wall_face_at(prep, a0, t0, out0, c):
            # Clicked directly on a recessed alcove back wall or bumped-out wall face offset from the footprint:
            # let make_decal project onto that offset face rather than snapping it onto the footprint plane.
            return None

    s0 = starts[k0] + float(np.clip((c[:2] - a0) @ t0, 0.0, lengths[k0]))
    z0 = float(c[2])
    shape = _sticker_shape(s0, z0, width, height, rotation_deg)
    z_top = z0 + width + height  # far enough up for anything that folds over

    verts, faces, uvs = [], [], []

    def add(points3d, strip_s, strip_z, tris_idx):
        base = sum(len(v) for v in verts)
        verts.append(points3d)
        uvs.append(_uv(strip_s, strip_z, s0, z0, width, height, rotation_deg))
        faces.append(tris_idx + base)

    for k, (a, b) in enumerate(edges):
        if lengths[k] < 1e-9:
            continue
        t = (b - a) / lengths[k]
        out = np.array([t[1], -t[0]])
        wall_surf = None
        wall_hi = z_top if (prep is not None and not fold_roof) else roof_z
        for shift in (-perimeter, 0.0, perimeter):  # a sticker over the ring's start point wraps on round
            s_from, s_to = starts[k] + shift, starts[k] + lengths[k] + shift
            # on the wall
            piece = shape.intersection(box(s_from, base_z, s_to, wall_hi))
            if piece.area > 1e-9:
                if prep is not None:
                    if wall_surf is None:
                        wall_surf = _edge_wall_surface(
                            prep, a, t, out, lengths[k], base_z, roof_z if fold_roof else None
                        )
                    if wall_surf.area <= 1e-9:
                        piece = Polygon()
                    else:
                        shifted = affinity.translate(wall_surf, xoff=s_from)
                        try:
                            piece = piece.intersection(shifted)
                        except shapely.errors.GEOSException:
                            piece = piece.buffer(0).intersection(shifted.buffer(0))
                if piece.area > 1e-9:
                    tri = _triangles(piece)
                    if len(tri):
                        pts2 = tri.reshape(-1, 2)
                        along = pts2[:, 0] - s_from
                        xyz = np.column_stack([a[0] + t[0] * along + out[0] * offset,
                                               a[1] + t[1] * along + out[1] * offset, pts2[:, 1]])
                        add(xyz, pts2[:, 0], pts2[:, 1], np.arange(len(pts2)).reshape(-1, 3))
            if not fold_roof:
                continue
            # over the roof edge
            over = shape.intersection(box(s_from, roof_z, s_to, z_top))
            if over.area <= 1e-9:
                continue
            # strip (s, z) -> plan: along the edge, then inwards by the height above the edge
            m = [t[0], -out[0], t[1], -out[1], a[0] - t[0] * s_from + out[0] * roof_z,
                 a[1] - t[1] * s_from + out[1] * roof_z]
            folded = affinity.affine_transform(over, m)
            on_roof = folded.intersection(_roof_share(ring, k, polygon))
            if on_roof.area <= 1e-9:
                continue
            tri = _triangles(on_roof)
            if len(tri):
                q = tri.reshape(-1, 2)
                s = s_from + (q - a) @ t
                z = roof_z - (q - a) @ out
                xyz = np.column_stack([q, np.full(len(q), roof_z + offset)])
                add(xyz, s, z, np.arange(len(q)).reshape(-1, 3))

    if not verts:
        return Decal(np.zeros((0, 3)), np.zeros((0, 3), np.int64), np.zeros((0, 2)))
    return Decal(np.vstack(verts), np.vstack(faces).astype(np.int64), np.clip(np.vstack(uvs), 0.0, 1.0))
