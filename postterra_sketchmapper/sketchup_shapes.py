"""Geometry for SketchUp's Follow Me and 3D Text (pure: no window), used by ui/sketchup_extras.py.

* **Follow Me round a building** (``sweep_ring``): a profile drawn across a wall, *s* metres out from the wall face
  (minus goes in) and *t* metres up from the line it follows, is carried round a footprint ring with mitred corners:
  a cornice under the roof edge, a plinth at the foot, a band, eaves, a gutter, a parapet. Courtyards (the rings of
  holes) get it too, still on the side away from the building.
* **Follow Me round a circle** (``lathe``, SketchUp's lathe): a profile drawn in (r, z) is spun round an upright axis:
  a dome, an onion dome, a spire, a column, a drum, a finial.
* **3D Text** (``text_polygons``, ``text_mesh``): the letters of any installed font as polygons (holes kept), as tall
  as asked (the height of a capital letter, as SketchUp measures it), filled or extruded.

Every mesh is (V, F) with outward-facing triangles; closed shapes are closed."""
from __future__ import annotations

import math

import numpy as np
from shapely.geometry import MultiPolygon, Polygon
from shapely.geometry.polygon import orient

# Follow Me profiles carried round a building: (s, t) metres, s out from the wall face, t up from the path's height.
# "at": where a click on a roof puts the path (its edge); a click on a wall puts it at that height, near the foot at
# the foot.
SWEEP_PROFILES = {
    "cornice": {"name": "Cornice", "at": "top", "pts": [(0.0, -0.32), (0.04, -0.32), (0.04, -0.26), (0.12, -0.22),
                                                        (0.20, -0.14), (0.26, -0.08), (0.30, -0.04), (0.30, 0.0),
                                                        (0.0, 0.0)]},
    "eaves": {"name": "Eaves overhang", "at": "top", "pts": [(0.0, -0.22), (0.6, -0.22), (0.6, 0.0), (0.0, 0.0)]},
    "gutter": {"name": "Gutter", "at": "top", "pts": [(0.0, -0.14), (0.16, -0.14), (0.18, 0.02), (0.16, 0.02),
                                                      (0.145, -0.12), (0.02, -0.12), (0.02, 0.0), (0.0, 0.0)]},
    "parapet": {"name": "Parapet with coping", "at": "top", "pts": [(-0.2, 0.0), (0.0, 0.0), (0.0, 0.95),
                                                                    (0.05, 0.95), (0.05, 1.05), (-0.25, 1.05),
                                                                    (-0.25, 0.95), (-0.2, 0.95)]},
    "band": {"name": "Band (string course)", "at": "here", "pts": [(0.0, -0.12), (0.08, -0.1), (0.1, -0.06),
                                                                  (0.1, 0.06), (0.08, 0.1), (0.0, 0.12)]},
    "plinth": {"name": "Plinth (base course)", "at": "foot", "pts": [(0.0, 0.0), (0.14, 0.0), (0.14, 0.42),
                                                                    (0.1, 0.48), (0.06, 0.5), (0.0, 0.5)]},
    "round": {"name": "Round moulding", "at": "here",
              "pts": [(0.0, -0.08)] + [(0.08 * math.sin(a), -0.08 * math.cos(a))
                                       for a in np.linspace(0.0, math.pi, 13)[1:-1]] + [(0.0, 0.08)]},
}

# Lathe profiles: (r, z) with r in 0..1 (times the radius) and z in 0..1 (times the height), from the axis at the
# bottom round to the axis at the top; "ratio" is the height for a radius of 1 when no height is given.
_ONION = [(0.0, 0.0), (0.78, 0.0), (0.86, 0.06), (0.97, 0.18), (1.0, 0.3), (0.96, 0.42), (0.84, 0.54), (0.64, 0.66),
          (0.42, 0.76), (0.24, 0.84), (0.12, 0.9), (0.05, 0.95), (0.0, 1.0)]
LATHE_PROFILES = {
    "dome": {"name": "Dome", "ratio": 1.0,
             "pts": [(0.0, 0.0)] + [(math.cos(a), math.sin(a)) for a in np.linspace(0.0, math.pi / 2, 13)]},
    "onion": {"name": "Onion dome", "ratio": 1.6, "pts": _ONION},
    "spire": {"name": "Spire", "ratio": 4.0, "pts": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.04), (0.0, 1.0)]},
    "column": {"name": "Column", "ratio": 12.0,
               "pts": [(0.0, 0.0), (1.35, 0.0), (1.35, 0.03), (1.2, 0.045), (1.0, 0.06), (0.9, 0.94), (1.1, 0.955),
                       (1.35, 0.97), (1.35, 1.0), (0.0, 1.0)]},
    "drum": {"name": "Drum", "ratio": 0.6, "pts": [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]},
    "finial": {"name": "Finial", "ratio": 3.0,
               "pts": [(0.0, 0.0), (1.0, 0.0), (1.0, 0.1), (0.5, 0.18), (0.45, 0.35), (0.9, 0.5), (0.95, 0.6),
                       (0.6, 0.72), (0.2, 0.8), (0.15, 0.95), (0.0, 1.0)]},
}
LATHE_SEGMENTS = 48


def _orient_out(V, F):
    """Turn every triangle round if the closed mesh's signed volume is negative (its faces pointed in)."""
    if len(F) == 0:
        return F
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    vol = float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())
    return F[:, ::-1].copy() if vol < 0 else F


def _clean_ring(xy) -> np.ndarray:
    """A ring's corners without the closing repeat and without corners that do not turn (or that repeat)."""
    r = np.asarray(xy, float)[:, :2]
    if len(r) > 1 and np.allclose(r[0], r[-1]):
        r = r[:-1]
    keep = []
    n = len(r)
    for i in range(n):
        p, q, s = r[i - 1], r[i], r[(i + 1) % n]
        if np.linalg.norm(q - p) < 1e-9:
            continue
        d1, d2 = q - p, s - q
        if abs(d1[0] * d2[1] - d1[1] * d2[0]) < 1e-9 * max(np.linalg.norm(d1) * np.linalg.norm(d2), 1e-12) \
                and float(d1 @ d2) > 0:
            continue  # straight on: no corner here
        keep.append(q)
    return np.array(keep)


def mitre_offsets(ring_xy, max_mitre: float = 4.0) -> np.ndarray:
    """(N, 2) per corner of a ring: the step out for 1 m out from every side (the right-hand side of the ring's
    direction: out of a counter-clockwise outline, into a clockwise courtyard), mitred at the corners."""
    r = np.asarray(ring_xy, float)
    d = np.roll(r, -1, axis=0) - r
    d /= np.linalg.norm(d, axis=1)[:, None]
    n_out = np.column_stack([d[:, 1], -d[:, 0]])  # side i: from corner i to corner i+1
    n_prev = np.roll(n_out, 1, axis=0)
    m = n_prev + n_out
    ln = np.linalg.norm(m, axis=1)
    m = np.where(ln[:, None] > 1e-9, m / np.maximum(ln, 1e-12)[:, None], n_out)
    cos = np.clip(np.einsum("ij,ij->i", m, n_out), 1.0 / max_mitre, 1.0)
    return m / cos[:, None]


def sweep_ring(ring_xy, z: float, profile, scale: float = 1.0, max_mitre: float = 4.0):
    """(V, F): the closed *profile* [(s, t)] (times *scale*) carried all the way round *ring_xy* at height *z*."""
    ring = _clean_ring(ring_xy)
    prof = np.asarray(profile, float) * float(scale)
    if len(ring) < 3 or len(prof) < 3:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    if np.allclose(prof[0], prof[-1]):
        prof = prof[:-1]
    off = mitre_offsets(ring, max_mitre)
    n, k = len(ring), len(prof)
    xy = ring[:, None, :] + off[:, None, :] * prof[None, :, 0:1]
    V = np.concatenate([xy, (z + prof[None, :, 1:2]).repeat(n, axis=0)], axis=2).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(n), np.arange(k), indexing="ij")
    a = i * k + j
    b = ((i + 1) % n) * k + j
    c = ((i + 1) % n) * k + (j + 1) % k
    d = i * k + (j + 1) % k
    F = np.vstack([np.column_stack([a.ravel(), b.ravel(), c.ravel()]),
                   np.column_stack([a.ravel(), c.ravel(), d.ravel()])]).astype(np.int64)
    return V, _orient_out(V, F)


def sweep_footprint(polygon, z: float, profile, scale: float = 1.0):
    """Follow Me round every ring of a footprint (its outline and its courtyards), facing away from the building."""
    polys = list(polygon.geoms) if isinstance(polygon, MultiPolygon) else [polygon]
    V, F, base = [], [], 0
    for poly in polys:
        poly = orient(poly, 1.0)
        for ring in [poly.exterior, *poly.interiors]:
            v, f = sweep_ring(np.asarray(ring.coords), z, profile, scale)
            if len(f):
                V.append(v)
                F.append(f + base)
                base += len(v)
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.vstack(V), np.vstack(F)


def lathe(profile_rz, radius: float = 1.0, height: float = 1.0, segments: int = LATHE_SEGMENTS):
    """(V, F): the (r, z) profile (r times *radius*, z times *height*) spun once round the upright axis through the
    origin. Points on the axis (r = 0) are poles: one vertex, no empty triangles."""
    prof = np.asarray(profile_rz, float) * (float(radius), float(height))
    seg = max(3, int(segments))
    ang = np.linspace(0.0, 2.0 * math.pi, seg, endpoint=False)
    cs, sn = np.cos(ang), np.sin(ang)
    V, idx = [], []
    for r, zz in prof:
        if r <= 1e-12:
            idx.append([len(V)] * seg)
            V.append((0.0, 0.0, zz))
        else:
            idx.append(list(range(len(V), len(V) + seg)))
            V.extend(zip(r * cs, r * sn, np.full(seg, zz)))
    F = []
    for p in range(len(prof) - 1):
        lo, hi = idx[p], idx[p + 1]
        for q in range(seg):
            a, b, c, d = lo[q], lo[(q + 1) % seg], hi[(q + 1) % seg], hi[q]
            for tri in ((a, b, c), (a, c, d)):
                if len(set(tri)) == 3:
                    F.append(tri)
    V = np.asarray(V, float)
    F = np.asarray(F, np.int64).reshape(-1, 3)
    return V, _orient_out(V, F)


# ---------------------------------------------------------------------------------------------------------- 3D Text
def _even_odd(rings) -> list:
    """Glyph outlines to polygons: inside an odd number of rings is ink (the hole of an O, the counter of an A)."""
    shapes = []
    for ring in rings:
        if len(ring) < 3:
            continue
        p = Polygon(ring)
        if not p.is_valid:
            p = p.buffer(0)
        if not p.is_empty and p.area > 1e-12:
            shapes.append(p)
    ink = None
    for p in shapes:
        ink = p if ink is None else ink.symmetric_difference(p)
    if ink is None or ink.is_empty:
        return []
    return [g for g in getattr(ink, "geoms", [ink]) if isinstance(g, Polygon) and g.area > 1e-12]


_FONTS_TRIED: set = set()


def _font_files(family: str) -> list:
    """The installed font files of *family* (its bold, italic ... too), from Windows' font list."""
    try:
        import winreg
    except ImportError:
        return []
    import os

    want = family.lower().strip()
    folder = os.path.join(os.environ.get("WINDIR", r"C:\Windows"), "Fonts")
    out = []
    for root in (winreg.HKEY_LOCAL_MACHINE, winreg.HKEY_CURRENT_USER):
        try:
            key = winreg.OpenKey(root, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion\Fonts")
        except OSError:
            continue
        with key:
            for i in range(10000):
                try:
                    name, value, _ = winreg.EnumValue(key, i)
                except OSError:
                    break
                label = name.lower().split(" (")[0]
                rest = label[len(want):]
                if label.startswith(want) and (not rest or rest[0] in " &"):
                    path = value if os.path.isabs(value) else os.path.join(folder, value)
                    if os.path.isfile(path):
                        out.append(path)
    return out


def ensure_font(family: str) -> str:
    """Make sure Qt knows *family* (a Qt with no font list, as in tests and hidden runs, gets it from the installed
    files; Arial when the family is not installed). Returns the family to ask for."""
    from PySide6 import QtGui

    known = set(QtGui.QFontDatabase.families())
    if family in known:
        return family
    for fam in (family, "Arial"):
        if fam not in _FONTS_TRIED:
            _FONTS_TRIED.add(fam)
            for path in _font_files(fam):
                QtGui.QFontDatabase.addApplicationFont(path)
        known = set(QtGui.QFontDatabase.families())
        if fam in known:
            return fam
    return family


def text_polygons(text: str, family: str = "Arial", height: float = 1.0, bold: bool = False,
                  italic: bool = False, line_gap: float = 0.5, align: str = "left") -> list:
    """The letters of *text* as polygons in metres: x to the right, y up, the first line's baseline at y = 0 and a
    capital letter *height* tall. Lines (\\n) go down, *line_gap* capital heights apart. Needs a Qt application."""
    from PySide6 import QtGui

    font = QtGui.QFont(ensure_font(family))
    font.setPixelSize(200)  # the outlines come in this many pixels: plenty of detail for the curves
    font.setBold(bool(bold))
    font.setItalic(bool(italic))
    metrics = QtGui.QFontMetricsF(font)
    cap = metrics.capHeight() or metrics.ascent() * 0.7
    scale = float(height) / cap
    lines = str(text).split("\n")
    widths = [metrics.horizontalAdvance(line) for line in lines]
    rings = []
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        path = QtGui.QPainterPath()
        x0 = {"left": 0.0, "center": -widths[i] / 2.0, "right": -widths[i]}.get(align, 0.0)
        path.addText(x0, 0.0, font, line)
        dy = i * (cap * (1.0 + line_gap))
        for poly in path.toSubpathPolygons():
            pts = [(p.x() * scale, -(p.y() + dy) * scale) for p in poly]
            rings.append(pts)
    return _even_odd(rings)


def text_mesh(polys, depth: float = 0.0):
    """(V, F) of text polygons in the x, y plane: extruded *depth* metres along +z, or one flat face (facing +z) when
    *depth* is 0."""
    from .designs import _cap, extrude

    X, Y = np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0])
    V, F, base = [], [], 0
    for p in polys:
        p = orient(p, 1.0)
        if depth > 0:
            v, f = extrude(p, X, Y, 0.0, float(depth))
        else:
            pts, tri = _cap(p)
            v, f = np.column_stack([pts, np.zeros(len(pts))]), tri
        V.append(v)
        F.append(np.asarray(f, np.int64) + base)
        base += len(v)
    if not V:
        return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
    return np.vstack(V), np.vstack(F)


def place_matrix(origin, right, up) -> np.ndarray:
    """4x4: local x -> *right*, y -> *up*, z -> right × up (out of the face), local origin -> *origin*."""
    r = np.asarray(right, float)
    r = r / np.linalg.norm(r)
    u = np.asarray(up, float)
    u = u - r * float(u @ r)
    u = u / np.linalg.norm(u)
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = r, u, np.cross(r, u), np.asarray(origin, float)
    return m


def transform(V, matrix) -> np.ndarray:
    m = np.asarray(matrix, float)
    return np.asarray(V, float) @ m[:3, :3].T + m[:3, 3]


def mesh_volume(V, F) -> float:
    """The signed volume of a closed mesh (positive when its faces point out)."""
    if len(F) == 0:
        return 0.0
    a, b, c = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def is_closed(F, V=None) -> bool:
    """Every edge used by exactly two triangles, once each way (a watertight, consistently turned mesh). With *V*,
    corners at the same place count as one (meshes whose faces keep their own corners for flat shading)."""
    F = np.asarray(F, np.int64)
    if V is not None and len(F):
        _, weld = np.unique(np.round(np.asarray(V, float), 6), axis=0, return_inverse=True)
        F = weld.reshape(-1)[F]
        F = F[(F[:, 0] != F[:, 1]) & (F[:, 1] != F[:, 2]) & (F[:, 0] != F[:, 2])]
    e = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    fwd = {tuple(x) for x in e}
    return len(fwd) == len(e) and all((b, a) in fwd for a, b in fwd)
