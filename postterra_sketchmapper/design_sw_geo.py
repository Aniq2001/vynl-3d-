"""Shared watertight 3D geometry helpers for the Sarawak and Church design modules.

Every helper returns closed, outward-facing (V, F) meshes (positive signed volume, matched directed edges) or adds
them directly to a designs._Mesh. Coordinates match designs.py: x across, y away from front (into wall for wall
pieces, y <= 0 for facade pieces), z up from bottom-middle."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import Point, Polygon, box as sbox
from shapely.geometry.polygon import orient

from . import design_sarawak as sw
from . import designs as ds
from .solid import _polygons

X, Y, Z = np.eye(3)
_BOX_F = np.array([
    [0, 2, 3], [0, 3, 1], [4, 5, 7], [4, 7, 6],
    [0, 1, 5], [0, 5, 4], [2, 6, 7], [2, 7, 3],
    [0, 4, 6], [0, 6, 2], [1, 3, 7], [1, 7, 5],
], np.int64)
_SIGNS = np.array([[sx, sy, sz] for sz in (-1, 1) for sy in (-1, 1) for sx in (-1, 1)], float)


def orient_out(V, F):
    """Return (V, F) guaranteed to face outwards (positive signed volume)."""
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64)
    if len(F):
        t = V[F]
        if np.einsum("ij,ij->i", t[:, 0], np.cross(t[:, 1], t[:, 2])).sum() < 0:
            F = F[:, ::-1]
    return V, F


def box(x0, y0, z0, x1, y1, z1):
    """Fast closed upright box (8 vertices, 12 triangles), guarded against zero thickness."""
    xs = sorted((float(x0), float(x1)))
    ys = sorted((float(y0), float(y1)))
    zs = sorted((float(z0), float(z1)))
    for arr in (xs, ys, zs):
        if arr[1] - arr[0] < 1e-5:
            mid = 0.5 * (arr[0] + arr[1])
            arr[0], arr[1] = mid - 5e-4, mid + 5e-4
    V = np.array([[xs[i & 1], ys[(i >> 1) & 1], zs[(i >> 2) & 1]] for i in range(8)], float)
    return V, _BOX_F.copy()


def obox(centre, u, v, w):
    """Closed oriented box centred at *centre* with half-axes u, v, w."""
    u, v, w = (np.asarray(a, float) for a in (u, v, w))
    V = np.asarray(centre, float) + _SIGNS[:, :1] * u + _SIGNS[:, 1:2] * v + _SIGNS[:, 2:] * w
    return orient_out(V, _BOX_F.copy())


def _basis(d):
    d = np.asarray(d, float)
    L = float(np.linalg.norm(d))
    if L < 1e-9:
        return X.copy(), Y.copy(), Z.copy()
    d = d / L
    ref = Z if abs(d[2]) < 0.9 else X
    u = np.cross(d, ref)
    u /= np.linalg.norm(u)
    return u, np.cross(d, u), d


def cyl(p0, p1, r0: float, r1: float | None = None, n: int = 12, phase: float = 0.0):
    """Closed cylinder or frustum from p0 (radius r0) to p1 (radius r1). Handles cone tips (r0=0 or r1=0)."""
    p0 = np.asarray(p0, float)
    p1 = np.asarray(p1, float)
    r0 = max(0.0, float(r0))
    r1 = r0 if r1 is None else max(0.0, float(r1))
    if r0 < 1e-5 and r1 < 1e-5:
        r0 = r1 = 0.01
    if float(np.linalg.norm(p1 - p0)) < 1e-5:
        p1 = p0 + np.array([0.0, 0.0, 1e-3])
    u, v, _d = _basis(p1 - p0)
    a = np.linspace(0.0, 2.0 * math.pi, max(3, int(n)), endpoint=False) + phase
    ring_dir = np.cos(a)[:, None] * u + np.sin(a)[:, None] * v
    n = len(a)
    i = np.arange(n)
    j = (i + 1) % n
    if r0 <= 1e-5:
        ring1 = p1 + r1 * ring_dir
        V = np.vstack([ring1, p0[None, :], p1[None, :]])
        tip, c1 = n, n + 1
        F = np.vstack([
            np.column_stack([np.full(n, tip), j, i]),
            np.column_stack([np.full(n, c1), i, j]),
        ])
        return orient_out(V, F)
    if r1 <= 1e-5:
        ring0 = p0 + r0 * ring_dir
        V = np.vstack([ring0, p0[None, :], p1[None, :]])
        c0, tip = n, n + 1
        F = np.vstack([
            np.column_stack([np.full(n, c0), j, i]),
            np.column_stack([np.full(n, tip), i, j]),
        ])
        return orient_out(V, F)
    ring0 = p0 + r0 * ring_dir
    ring1 = p1 + r1 * ring_dir
    V = np.vstack([ring0, ring1, p0[None, :], p1[None, :]])
    c0, c1 = 2 * n, 2 * n + 1
    F = np.vstack([
        np.column_stack([i, j, n + j]),
        np.column_stack([i, n + j, n + i]),
        np.column_stack([np.full(n, c0), j, i]),
        np.column_stack([np.full(n, c1), n + i, n + j]),
    ])
    return orient_out(V, F)


def prism_n(cx, cy, z0, z1, r0, r1=None, n: int = 8, phase: float = 0.0):
    """Vertical n-sided prism or tapered frustum centred at (cx, cy) from z0 to z1."""
    return cyl((cx, cy, z0), (cx, cy, z1), r0, r1, n=n, phase=phase)


def loft(rings, closed: bool = False):
    """Closed tube through *rings* of shape (k, n, 3); capped at ends unless *closed*."""
    R = np.asarray(rings, float)
    k, n = R.shape[:2]
    V = R.reshape(-1, 3)
    i = np.arange(n)
    j = (i + 1) % n
    F = []
    for s in range(k if closed else k - 1):
        a, b = s * n, ((s + 1) % k) * n
        F += [np.column_stack([a + i, a + j, b + j]), np.column_stack([a + i, b + j, b + i])]
    if not closed:
        c0 = len(V)
        V = np.vstack([V, R[0].mean(axis=0), R[-1].mean(axis=0)])
        F += [
            np.column_stack([np.full(n, c0), j, i]),
            np.column_stack([np.full(n, c0 + 1), (k - 1) * n + i, (k - 1) * n + j]),
        ]
    return orient_out(V, np.vstack(F))


def _frames(P):
    P = np.asarray(P, float)
    k = len(P)
    seg = np.diff(P, axis=0)
    lens = np.maximum(np.linalg.norm(seg, axis=1), 1e-12)
    seg = seg / lens[:, None]
    if k == 2:
        T = np.vstack([seg, seg])
    else:
        T = np.vstack([seg[:1], seg[:-1] + seg[1:], seg[-1:]])
        T = T / np.maximum(np.linalg.norm(T, axis=1), 1e-12)[:, None]
    ref = Z if abs(T[0, 2]) < 0.9 else X
    N = np.cross(T[0], ref)
    N /= np.linalg.norm(N)
    Ns = [N]
    for t in T[1:]:
        N = N - (N @ t) * t
        s = float(np.linalg.norm(N))
        N = N / s if s > 1e-9 else Ns[-1]
        Ns.append(N)
    N = np.asarray(Ns)
    return T, N, np.cross(T, N)


def pipe(pts, r, n: int = 10, closed: bool = False):
    """Closed round tube of radius *r* (scalar or per-point) along 3D polyline *pts*."""
    P = np.asarray(pts, float)
    if len(P) < 2:
        return box(P[0, 0] - 0.01, P[0, 1] - 0.01, P[0, 2] - 0.01,
                   P[0, 0] + 0.01, P[0, 1] + 0.01, P[0, 2] + 0.01)
    rr = np.broadcast_to(np.asarray(r, float), (len(P),))
    _T, N, B = _frames(P)
    a = np.linspace(0.0, 2.0 * math.pi, max(4, int(n)), endpoint=False)
    ring = np.cos(a)[None, :, None] * N[:, None, :] + np.sin(a)[None, :, None] * B[:, None, :]
    return loft(P[:, None, :] + rr[:, None, None] * ring, closed=closed)


def torus(centre, axis, R: float, r: float, n1: int = 20, n2: int = 8):
    """Closed ring of major radius R, tube radius r about *axis* through *centre*."""
    u = np.asarray(axis, float)
    u = u / max(float(np.linalg.norm(u)), 1e-12)
    e1, e2, _ = _basis(u)
    t = np.linspace(0.0, 2.0 * math.pi, max(6, int(n1)), endpoint=False)
    a = np.linspace(0.0, 2.0 * math.pi, max(4, int(n2)), endpoint=False)
    radial = np.cos(t)[:, None] * e1 + np.sin(t)[:, None] * e2
    P = np.asarray(centre, float) + R * radial
    ring = np.cos(a)[None, :, None] * radial[:, None, :] + np.sin(a)[None, :, None] * u[None, None, :]
    return loft(P[:, None, :] + r * ring, closed=True)


def lathe(profile, n: int = 24, cx: float = 0.0, cy: float = 0.0, cz: float = 0.0):
    """Closed turned solid from (r, z) loop *profile*, moved to (cx, cy, cz)."""
    V, F = sw.lathe(profile, n=n)
    if cx or cy or cz:
        V = V + np.array([cx, cy, cz], float)
    return V, F


def move(VF, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0):
    V, F = VF
    return np.asarray(V, float) + np.array([dx, dy, dz], float), F


def rot_z(VF, angle_rad: float, cx: float = 0.0, cy: float = 0.0):
    V, F = VF
    V = np.asarray(V, float).copy()
    c, s = math.cos(angle_rad), math.sin(angle_rad)
    dx, dy = V[:, 0] - cx, V[:, 1] - cy
    V[:, 0] = cx + c * dx - s * dy
    V[:, 1] = cy + s * dx + c * dy
    return V, F


def _clean_polys(geom):
    if geom is None or geom.is_empty:
        return []
    if not geom.is_valid:
        geom = geom.buffer(0)
    return [orient(p, 1.0) for p in _polygons(geom) if p.area > 1e-7]


def add_poly_z(m: ds._Mesh, col, geom, z0: float, z1: float, piece: str | None = None):
    if abs(z1 - z0) < 1e-5:
        return
    lo, hi = min(z0, z1), max(z0, z1)
    for p in _clean_polys(geom):
        m.add(col, *ds.prism(p, lo, hi), piece=piece)


def add_poly_y(m: ds._Mesh, col, geom_xz, y0: float, y1: float, piece: str | None = None):
    if abs(y1 - y0) < 1e-5:
        return
    lo, hi = min(y0, y1), max(y0, y1)
    for p in _clean_polys(geom_xz):
        m.add(col, *ds.front_profile(p, lo, hi), piece=piece)


def add_poly_x(m: ds._Mesh, col, geom_yz, x0: float, x1: float, piece: str | None = None):
    if abs(x1 - x0) < 1e-5:
        return
    lo, hi = min(x0, x1), max(x0, x1)
    for p in _clean_polys(geom_yz):
        m.add(col, *ds.side_profile(p, lo, hi), piece=piece)


# =========================================================================== arch & opening outlines
def arch_poly(w: float, h: float, kind: str = "round", n: int = 24, lobes: int = 5) -> Polygon:
    """Clean 2D Polygon in (x, z) inside [-w/2, w/2] x [0, h] for architectural arches and shaped openings."""
    hw = w / 2.0
    if kind == "rect":
        return sbox(-hw, 0.0, hw, h)
    if kind == "moon":
        r = min(hw, h * 0.56)
        cz = max(r * 0.65, h - r)
        circ = Point(0.0, cz).buffer(r, quad_segs=max(8, n // 2))
        poly = circ.intersection(sbox(-hw, 0.0, hw, h))
        return orient(poly, 1.0)
    if kind == "round":
        r = min(hw, h * 0.48)
        sp = h - r
        t = np.linspace(0.0, math.pi, max(10, n))
        pts = [(-hw, 0.0), (hw, 0.0)] + [(hw * math.cos(a), sp + r * math.sin(a)) for a in t]
        return orient(Polygon(pts).buffer(0), 1.0)
    if kind == "pointed":
        rise = min(hw * 1.15, h * 0.45)
        sp = h - rise
        t = np.linspace(0.0, 1.0, max(6, n // 2))
        right = [(hw * (1.0 - s ** 1.35), sp + rise * math.sin(s * math.pi / 2.0)) for s in t]
        left = [(-x, z) for x, z in reversed(right[:-1])]
        pts = [(-hw, 0.0), (hw, 0.0)] + right + left
        return orient(Polygon(pts).buffer(0), 1.0)
    if kind == "ogee":
        rise = min(hw * 1.25, h * 0.46)
        sp = h - rise
        t = np.linspace(0.0, 1.0, max(10, n // 2))
        # smooth S-curve: swells slightly out then curves in to pointed tip
        right = []
        for s in t:
            x = hw * (0.5 * (1.0 + math.cos(math.pi * s)) + 0.10 * math.sin(2.0 * math.pi * s))
            x = max(0.0, min(hw, x))
            z = sp + rise * (s ** 0.85)
            right.append((x, z))
        right[0] = (hw, sp)
        right[-1] = (0.0, h)
        left = [(-x, z) for x, z in reversed(right[:-1])]
        pts = [(-hw, 0.0), (hw, 0.0)] + right + left
        return orient(Polygon(pts).buffer(0), 1.0)
    if kind == "horseshoe":
        r = hw
        # centre slightly below top so circle narrows at springing
        cz = max(h - r, h * 0.55)
        r = min(hw, h - cz)
        a_start = -math.radians(24)
        a_end = math.pi + math.radians(24)
        t = np.linspace(a_start, a_end, max(14, n))
        arc = [(r * math.cos(a), cz + r * math.sin(a)) for a in t]
        x_in = arc[0][0]
        pts = [(-x_in, 0.0), (x_in, 0.0)] + arc
        return orient(Polygon(pts).buffer(0), 1.0)
    if kind == "cusped":
        rise = min(hw * 1.1, h * 0.44)
        sp = h - rise
        k = max(3, int(lobes))
        t = np.linspace(0.0, math.pi, k * 6 + 1)
        pts = [(-hw, 0.0), (hw, 0.0)]
        for a in t:
            lobe = abs(math.sin(k * a))
            rr = 1.0 - 0.14 * (1.0 - lobe)
            pts.append((hw * rr * math.cos(a), sp + rise * rr * math.sin(a)))
        return orient(Polygon(pts).buffer(0), 1.0)
    if kind == "four_center":
        rise = min(hw * 0.72, h * 0.36)
        sp = h - rise
        t = np.linspace(0.0, 1.0, max(10, n // 2))
        right = []
        for s in t:
            if s < 0.4:
                u = s / 0.4
                x = hw * (1.0 - 0.25 * (1.0 - math.cos(u * math.pi / 2)))
                z = sp + rise * 0.52 * math.sin(u * math.pi / 2)
            else:
                u = (s - 0.4) / 0.6
                x = hw * 0.75 * (1.0 - u)
                z = sp + rise * (0.52 + 0.48 * (u ** 0.85))
            right.append((x, z))
        right[-1] = (0.0, h)
        left = [(-x, z) for x, z in reversed(right[:-1])]
        pts = [(-hw, 0.0), (hw, 0.0)] + right + left
        return orient(Polygon(pts).buffer(0), 1.0)
    if kind == "vase":
        zs = np.linspace(0.0, h, 25)
        right = []
        for z in zs:
            u = z / h
            # wide belly at u=0.38, narrow neck at u=0.76, flared lip at u=1.0
            rx = hw * (0.62 + 0.38 * math.sin(math.pi * min(1.0, u / 0.72))
                       - 0.28 * math.exp(-((u - 0.78) / 0.11) ** 2)
                       + 0.14 * max(0.0, (u - 0.84) / 0.16))
            right.append((max(0.08 * hw, min(hw, rx)), z))
        left = [(-x, z) for x, z in reversed(right)]
        return orient(Polygon(right + left).buffer(0), 1.0)
    if kind == "gourd":
        zs = np.linspace(0.0, h, 29)
        right = []
        for z in zs:
            u = z / h
            lower = hw * math.sqrt(max(0.0, 1.0 - ((u - 0.30) / 0.34) ** 2))
            upper = hw * 0.76 * math.sqrt(max(0.0, 1.0 - ((u - 0.76) / 0.26) ** 2))
            rx = max(lower, upper, hw * 0.36 if 0.25 < u < 0.82 else hw * 0.18)
            right.append((min(hw, rx), z))
        left = [(-x, z) for x, z in reversed(right)]
        return orient(Polygon(right + left).buffer(0), 1.0)
    if kind == "octagon":
        c = 0.29 * min(w, h)
        pts = [(-hw + c, 0.0), (hw - c, 0.0), (hw, c), (hw, h - c),
               (hw - c, h), (-hw + c, h), (-hw, h - c), (-hw, c)]
        return orient(Polygon(pts), 1.0)
    if kind == "hexagon":
        c = 0.25 * h
        pts = [(-hw * 0.55, 0.0), (hw * 0.55, 0.0), (hw, h * 0.5),
               (hw * 0.55, h), (-hw * 0.55, h), (-hw, h * 0.5)]
        return orient(Polygon(pts), 1.0)
    return sbox(-hw, 0.0, hw, h)


def arch_outline(w: float, h: float, kind: str = "round", n: int = 24, **kw) -> np.ndarray:
    """(N, 2) outline array for ds.OUTLINES wall cutting."""
    poly = arch_poly(w, h, kind=kind, n=n, **kw).simplify(1e-3, preserve_topology=True)
    pts = np.asarray(poly.exterior.coords[:-1], float)
    return pts


# =========================================================================== domes & roofs
def dome_profile(r: float, h: float, kind: str = "onion", steps: int = 18) -> list:
    """2D (radius, z) closed profile loop from z=0 to z=h for sw.lathe."""
    ts = np.linspace(0.0, 1.0, max(8, steps))
    pts = [(0.0, 0.0)]
    for t in ts:
        z = h * t
        if kind == "onion":
            # bulbous belly up to 1.18*r around t=0.35, concave taper to pointed top
            if t < 0.72:
                u = t / 0.72
                rad = r * (0.92 + 0.26 * math.sin(u * math.pi * 0.88)) * (1.0 - 0.35 * (u ** 2.4))
            else:
                u = (t - 0.72) / 0.28
                rad = r * 0.65 * ((1.0 - u) ** 1.55)
        elif kind == "lotus":
            rad = r * (0.85 + 0.28 * math.sin(t * math.pi)) * ((1.0 - t) ** 0.75)
        elif kind == "ogee":
            rad = r * (0.5 * (1.0 + math.cos(t * math.pi)) + 0.14 * math.sin(2.0 * math.pi * t))
        elif kind == "bell":
            rad = r * (1.0 - 0.55 * (t ** 0.65) + 0.18 * math.sin(t * math.pi)) * (1.0 - t ** 3)
        elif kind == "low":
            rad = r * math.sqrt(max(0.0, 1.0 - (t ** 1.65)))
        else:  # hemisphere / pointed dome
            rad = r * math.sin((1.0 - t) * math.pi / 2.0) ** 0.85
        pts.append((max(0.0, rad), z))
    pts.append((0.0, h))
    return pts


def add_dome(m: ds._Mesh, col, r: float, h: float, z0: float = 0.0, kind: str = "onion",
             n: int = 24, ribs: int = 0, rib_col=None, cx: float = 0.0, cy: float = 0.0,
             piece: str = "dome"):
    """Add a closed turned dome at (cx, cy, z0), with optional vertical raised ribs."""
    prof = dome_profile(r, h, kind=kind)
    m.add(col, *lathe(prof, n=n, cx=cx, cy=cy, cz=z0), piece=piece)
    if ribs > 0:
        rc = rib_col or col
        rib_r = max(0.015, r * 0.032)
        p_arr = np.asarray(prof[1:-1], float)
        for k in range(int(ribs)):
            ang = 2.0 * math.pi * k / int(ribs)
            ca, sa = math.cos(ang), math.sin(ang)
            pts = np.column_stack([cx + p_arr[:, 0] * ca, cy + p_arr[:, 0] * sa, z0 + p_arr[:, 1]])
            m.add(rc, *pipe(pts, rib_r, n=6), piece=piece + " ribs")


def add_gable_roof(m: ds._Mesh, col, cx: float, cy: float, z0: float, w: float, d: float,
                   pitch_deg: float, thick: float = 0.10, overhang: float = 0.25,
                   ridge_along_x: bool = True, piece: str = "roof"):
    """Watertight gable roof slab (two slopes meeting at ridge)."""
    a = math.radians(max(5.0, min(75.0, pitch_deg)))
    if ridge_along_x:
        span = d / 2.0 + overhang
        rise = span * math.tan(a)
        length = w + 2.0 * overhang
        dz = thick / math.cos(a)
        prof = Polygon([
            (cy - span, z0), (cy, z0 + rise), (cy + span, z0),
            (cy + span, z0 + dz), (cy, z0 + rise + dz), (cy - span, z0 + dz),
        ])
        add_poly_x(m, col, prof, cx - length / 2.0, cx + length / 2.0, piece=piece)
        return z0 + rise + dz
    span = w / 2.0 + overhang
    rise = span * math.tan(a)
    length = d + 2.0 * overhang
    dz = thick / math.cos(a)
    prof = Polygon([
        (cx - span, z0), (cx, z0 + rise), (cx + span, z0),
        (cx + span, z0 + dz), (cx, z0 + rise + dz), (cx - span, z0 + dz),
    ])
    add_poly_y(m, col, prof, cy - length / 2.0, cy + length / 2.0, piece=piece)
    return z0 + rise + dz


def add_hip_roof(m: ds._Mesh, col, cx: float, cy: float, z0: float, w: float, d: float,
                 h: float, piece: str = "roof"):
    """Closed solid hip roof over rectangle w x d at z0, rising h to a ridge (or pyramid peak if square)."""
    hw, hd = w / 2.0, d / 2.0
    if w >= d:
        rx = max(0.02, (w - d) / 2.0)
        V = np.array([
            [cx - hw, cy - hd, z0], [cx + hw, cy - hd, z0],
            [cx + hw, cy + hd, z0], [cx - hw, cy + hd, z0],
            [cx - rx, cy, z0 + h], [cx + rx, cy, z0 + h],
        ], float)
    else:
        ry = max(0.02, (d - w) / 2.0)
        V = np.array([
            [cx - hw, cy - hd, z0], [cx + hw, cy - hd, z0],
            [cx + hw, cy + hd, z0], [cx - hw, cy + hd, z0],
            [cx, cy - ry, z0 + h], [cx, cy + ry, z0 + h],
        ], float)
        F = np.array([
            [0, 3, 2], [0, 2, 1],
            [0, 1, 4], [2, 3, 5],
            [1, 2, 5], [1, 5, 4],
            [3, 0, 4], [3, 4, 5],
        ], np.int64)
        m.add(col, *orient_out(V, F), piece=piece)
        return z0 + h
    F = np.array([
        [0, 3, 2], [0, 2, 1],
        [0, 1, 5], [0, 5, 4],
        [2, 3, 4], [2, 4, 5],
        [1, 2, 5], [3, 0, 4],
    ], np.int64)
    m.add(col, *orient_out(V, F), piece=piece)
    return z0 + h


def add_curved_roof(m: ds._Mesh, col, cx: float, cy: float, z0: float, w: float, d: float,
                    h: float, curve: float = 0.25, swallowtail: float = 0.0, thick: float = 0.09,
                    nx: int = 8, ny: int = 7, piece: str = "roof"):
    """Watertight Chinese curved gable roof (concave slope + optional upswept ridge/eave ends)."""
    hw, hd = w / 2.0, d / 2.0
    xs = np.linspace(-hw, hw, max(4, nx))
    ys = np.linspace(-hd, hd, max(5, ny * 2 - 1))
    rings = []
    for x in xs:
        ux = abs(x) / max(hw, 1e-6)
        lift = swallowtail * (ux ** 2.4)
        top_pts, bot_pts = [], []
        for y in ys:
            uy = abs(y) / max(hd, 1e-6)
            # concave droop down from ridge (uy=0) to eave (uy=1)
            z = z0 + h * ((1.0 - uy) ** (1.0 + 1.4 * curve)) + lift * (0.4 + 0.6 * (1.0 - uy))
            top_pts.append([cx + x, cy + y, z + thick])
            bot_pts.append([cx + x, cy + y, z])
        ring = np.array(top_pts + list(reversed(bot_pts)), float)
        rings.append(ring)
    m.add(col, *loft(rings, closed=False), piece=piece)
    return z0 + h + swallowtail + thick


def add_curved_pyramidal_roof(m: ds._Mesh, col, cx: float, cy: float, z0: float, r: float,
                              h: float, sides: int = 8, curve: float = 0.30, up: float = 0.12,
                              piece: str = "roof"):
    """Closed polygonal pagoda/pavilion curved roof with swept-up corners."""
    steps = 8
    rings = []
    a = np.linspace(0.0, 2.0 * math.pi, max(3, int(sides)), endpoint=False) + math.pi / sides
    # closed profile from base outer to tip, using loft of shrinking rings + bottom cap
    for k in range(steps):
        t = k / (steps - 1)
        rr = max(0.02 * r, r * (1.0 - t) ** 1.15)
        zz = z0 + h * (t ** (1.0 + 0.8 * curve)) + up * ((1.0 - t) ** 3)
        rings.append(np.column_stack([cx + rr * np.cos(a), cy + rr * np.sin(a), np.full(len(a), zz)]))
    m.add(col, *loft(rings, closed=False), piece=piece)
    return z0 + h


# =========================================================================== stairs, rails, lattices, finials
def add_stairs(m: ds._Mesh, col, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float,
               steps: int, piece: str = "steps"):
    n = max(1, int(steps))
    dy = (y1 - y0) / n
    dz = (z1 - z0) / n
    for i in range(n):
        m.add(col, *box(x0, y0 + i * dy, z0, x1, y0 + (i + 1) * dy, z0 + (i + 1) * dz), piece=piece)


def add_balustrade(m: ds._Mesh, col, p0, p1, h: float = 0.9, spacing: float = 0.20,
                   rail_col=None, post_r: float = 0.045, piece: str = "railing"):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    L = float(np.linalg.norm(p1 - p0))
    if L < 0.05:
        return
    rc = rail_col or col
    d = (p1 - p0) / L
    # top and bottom rails
    m.add(rc, *cyl(p0 + (0, 0, h), p1 + (0, 0, h), post_r * 0.85, n=8), piece=piece)
    m.add(rc, *cyl(p0 + (0, 0, 0.08), p1 + (0, 0, 0.08), post_r * 0.65, n=8), piece=piece)
    n = max(2, int(round(L / max(0.08, spacing))) + 1)
    for i in range(n):
        pt = p0 + d * (L * i / (n - 1))
        rad = post_r if i in (0, n - 1) else post_r * 0.55
        m.add(col, *cyl(pt, pt + (0, 0, h), rad, n=8), piece=piece)


def add_lattice(m: ds._Mesh, col, x0: float, x1: float, z0: float, z1: float, y0: float, y1: float,
                nx: int = 4, nz: int = 4, bar: float = 0.025, style: str = "grid", piece: str = "lattice"):
    """Lattice panel inside [x0, x1] x [z0, z1], extruded from y0 to y1."""
    hb = bar / 2.0
    # outer frame
    m.add(col, *box(x0, y0, z0, x1, y1, z0 + bar), piece=piece)
    m.add(col, *box(x0, y0, z1 - bar, x1, y1, z1), piece=piece)
    m.add(col, *box(x0, y0, z0, x0 + bar, y1, z1), piece=piece)
    m.add(col, *box(x1 - bar, y0, z0, x1, y1, z1), piece=piece)
    w, h = x1 - x0, z1 - z0
    if style in ("grid", "star"):
        for i in range(1, max(2, nx)):
            x = x0 + w * i / max(2, nx)
            m.add(col, *box(x - hb, y0, z0 + bar, x + hb, y1, z1 - bar), piece=piece)
        for j in range(1, max(2, nz)):
            z = z0 + h * j / max(2, nz)
            m.add(col, *box(x0 + bar, y0, z - hb, x1 - bar, y1, z + hb), piece=piece)
    if style in ("diamond", "star"):
        ym = 0.5 * (y0 + y1)
        r = max(0.008, min(hb, abs(y1 - y0) * 0.45))
        for i in range(max(1, nx)):
            xa, xb = x0 + w * i / max(1, nx), x0 + w * (i + 1) / max(1, nx)
            for j in range(max(1, nz)):
                za, zb = z0 + h * j / max(1, nz), z0 + h * (j + 1) / max(1, nz)
                xm, zm = 0.5 * (xa + xb), 0.5 * (za + zb)
                m.add(col, *cyl((xa, ym, zm), (xm, ym, zb), r, n=6), piece=piece)
                m.add(col, *cyl((xm, ym, zb), (xb, ym, zm), r, n=6), piece=piece)
                m.add(col, *cyl((xb, ym, zm), (xm, ym, za), r, n=6), piece=piece)
                m.add(col, *cyl((xm, ym, za), (xa, ym, zm), r, n=6), piece=piece)
    elif style == "vertical":
        for i in range(1, max(2, nx)):
            x = x0 + w * i / max(2, nx)
            m.add(col, *box(x - hb, y0, z0 + bar, x + hb, y1, z1 - bar), piece=piece)
    elif style == "louvre":
        n = max(3, nz)
        ym = 0.5 * (y0 + y1)
        t = abs(y1 - y0)
        for j in range(n):
            z = z0 + bar + (h - 2 * bar) * (j + 0.5) / n
            c = np.array([(x0 + x1) * 0.5, ym, z])
            m.add(col, *obox(c, ((w - 2 * bar) * 0.49, 0, 0), (0, t * 0.38, 0.012), (0, -0.008, 0.018)),
                  piece=piece)


def add_crescent_finial(m: ds._Mesh, col, cx: float, cy: float, z0: float, h: float,
                        star: bool = True, balls: int = 3, piece: str = "finial"):
    """Turned mosque spire rod with stacked bulbs, a true 3D crescent and optional star."""
    rod_h = h * 0.72
    r_base = max(0.03, h * 0.08)
    m.add(col, *cyl((cx, cy, z0), (cx, cy, z0 + rod_h), r_base * 0.45, r_base * 0.22, n=12), piece=piece)
    # stacked spheres / bulbs
    nb = max(1, int(balls))
    for i in range(nb):
        frac = (i + 0.6) / (nb + 0.8)
        bz = z0 + rod_h * frac
        br = r_base * (1.25 - 0.55 * frac)
        ts = np.linspace(-math.pi / 2, math.pi / 2, 10)
        prof = [(0.0, -br)] + [(br * math.cos(t), br * math.sin(t)) for t in ts] + [(0.0, br)]
        m.add(col, *lathe(prof, n=14, cx=cx, cy=cy, cz=bz), piece=piece)
    # crescent moon at top
    cr = h * 0.16
    cz = z0 + rod_h + cr * 0.82
    outer = Point(cx, cz).buffer(cr, quad_segs=16)
    inner = Point(cx, cz + cr * 0.34).buffer(cr * 0.82, quad_segs=16)
    cres = outer.difference(inner)
    add_poly_y(m, col, cres, cy - cr * 0.16, cy + cr * 0.16, piece=piece)
    if star:
        sr = cr * 0.38
        scz = cz + cr * 0.28
        pts = []
        for k in range(10):
            ang = math.pi / 2 + k * math.pi / 5
            rad = sr if k % 2 == 0 else sr * 0.42
            pts.append((cx + rad * math.cos(ang), scz + rad * math.sin(ang)))
        add_poly_y(m, col, Polygon(pts), cy - cr * 0.12, cy + cr * 0.12, piece=piece)


def cross_poly(h: float, thick: float, style: str = "latin") -> Polygon:
    """2D Shapely Polygon for crosses in (x, z) from z=0 to z=h."""
    arm_w = h * 0.68
    arm_z = h * 0.68
    ht = thick / 2.0
    if style == "maltese":
        r = h * 0.5
        cz = r
        arms = []
        for ang in (0, 90, 180, 270):
            rad = math.radians(ang)
            c, s = math.cos(rad), math.sin(rad)
            raw = [(0.0, 0.0), (r * 0.98, r * 0.42), (r * 0.72, 0.0), (r * 0.98, -r * 0.42)]
            pts = [(x * c - y * s, cz + x * s + y * c) for x, y in raw]
            arms.append(Polygon(pts))
        from shapely.ops import unary_union
        return orient(unary_union(arms).buffer(0), 1.0)
    vert = sbox(-ht, 0.0, ht, h)
    horiz = sbox(-arm_w / 2.0, arm_z - ht, arm_w / 2.0, arm_z + ht)
    base = vert.union(horiz)
    if style == "celtic":
        rr = arm_w * 0.36
        ring = Point(0.0, arm_z).buffer(rr, quad_segs=16).difference(
            Point(0.0, arm_z).buffer(max(rr * 0.68, rr - thick * 0.65), quad_segs=16))
        base = base.union(ring)
    elif style == "motif":
        # curled Orang Ulu scroll tips at the four arm ends
        r = thick * 0.85
        for px, pz in ((0.0, h), (-arm_w / 2.0, arm_z), (arm_w / 2.0, arm_z)):
            base = base.union(Point(px, pz).buffer(r, quad_segs=10))
            if px == 0.0:
                base = base.union(Point(-r * 0.9, h - r * 0.5).buffer(r * 0.55, quad_segs=8))
                base = base.union(Point(r * 0.9, h - r * 0.5).buffer(r * 0.55, quad_segs=8))
            else:
                sgn = 1.0 if px > 0 else -1.0
                base = base.union(Point(px - sgn * r * 0.4, arm_z + r * 0.9).buffer(r * 0.55, quad_segs=8))
                base = base.union(Point(px - sgn * r * 0.4, arm_z - r * 0.9).buffer(r * 0.55, quad_segs=8))
    return orient(base.buffer(0), 1.0)
