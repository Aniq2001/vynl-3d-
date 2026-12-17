"""The shapes of an IFC file as meshes in metres (ifc_import.py uses it): units, placements, colours, outlines, solids and
cuts. Our own code, no Qt. What it does not know raises LeftOut with words for it; nothing here can run for ever:
shapes inside shapes, triangles and the time are bounded."""
from __future__ import annotations

import math
import time
from collections import Counter

import numpy as np

from . import polygon_mesh as pm
from .step_text import Ref, StepFile, Typed

MAX_LEVEL = 60  # shapes inside shapes (mapped items in mapped items, cuts by cut shapes)
MAX_TRIANGLES = 30_000_000
MAX_SECONDS = 900.0
ROUND = 24  # sides of a circle
CUT_LIMIT = 60_000  # a shape with more triangles than this is not cut

SOLID_KINDS = ("IFCEXTRUDEDAREASOLID", "IFCEXTRUDEDAREASOLIDTAPERED", "IFCREVOLVEDAREASOLID", "IFCSWEPTDISKSOLID",
               "IFCSWEPTDISKSOLIDPOLYGONAL", "IFCFACETEDBREP", "IFCFACETEDBREPWITHVOIDS", "IFCSHELLBASEDSURFACEMODEL",
               "IFCFACEBASEDSURFACEMODEL", "IFCPOLYGONALFACESET", "IFCTRIANGULATEDFACESET", "IFCMAPPEDITEM",
               "IFCBOOLEANCLIPPINGRESULT", "IFCBOOLEANRESULT", "IFCCSGSOLID", "IFCBLOCK", "IFCRIGHTCIRCULARCYLINDER",
               "IFCRIGHTCIRCULARCONE", "IFCRECTANGULARPYRAMID", "IFCSPHERE", "IFCADVANCEDBREP")
CUTS = ("IFCBOOLEANCLIPPINGRESULT", "IFCBOOLEANRESULT")
HALF_SPACES = ("IFCHALFSPACESOLID", "IFCPOLYGONALBOUNDEDHALFSPACE", "IFCBOXEDHALFSPACE")

# what nonsense in a file makes of well-meant sums
DAMAGE = (TypeError, ValueError, LookupError, ArithmeticError, AttributeError, np.linalg.LinAlgError)


class LeftOut(Exception):
    """A shape (or a part of one) this reader does not know: its words say what it is."""


# =========================================================================== small geometry
def unit(v, other=None):
    v = np.asarray(v, float)
    n = float(np.linalg.norm(v))
    return v / n if np.isfinite(n) and n > 1e-12 else np.asarray(other, float) if other is not None else None


def frame(origin, z=None, x=None) -> np.ndarray:
    """4x4 of an axis placement: z its axis, x near its reference direction."""
    z = unit(z if z is not None else (0, 0, 1), (0, 0, 1))
    x = np.asarray(x if x is not None else ((1, 0, 0) if abs(z[0]) < 0.9 else (0, 1, 0)), float)
    x = unit(x - z * float(x @ z))
    if x is None:
        x = unit(np.cross((0, 1, 0) if abs(z[1]) < 0.9 else (1, 0, 0), z))
    m = np.eye(4)
    m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x, np.cross(z, x), z, origin
    return m


def moved(m, V) -> np.ndarray:
    return np.asarray(V, float) @ m[:3, :3].T + m[:3, 3]


def turned(F, m) -> np.ndarray:
    """Faces that still face out after transform *m* (a mirror turns them round)."""
    return F[:, ::-1] if np.linalg.det(m[:3, :3]) < 0 else F


def _polygons(geom) -> list:
    import shapely

    geom = geom if geom.is_valid else geom.buffer(0)
    return [p for p in shapely.get_parts(geom).tolist() if p.geom_type == "Polygon" and p.area > 1e-12]


def _rings(p) -> list:
    from shapely.geometry.polygon import orient

    p = orient(p, 1.0)
    return [np.asarray(r.coords)[:-1, :2] for r in (p.exterior, *p.interiors)]


def prism(polys, height: float, top=None) -> tuple:
    """Closed mesh of outlines in z = 0 pulled up to *height* (*top*: outlines with the same corners at the top)."""
    V, F, at = [], [], 0
    for k, p in enumerate(polys):
        rings = _rings(p)
        low = high = np.vstack(rings)
        if top is not None:
            high = np.vstack(_rings(top[k]))
            if high.shape != low.shape:
                raise LeftOut("tapered shape")
        n = len(low)
        V += [np.column_stack([low, np.zeros(n)]), np.column_stack([high, np.full(n, height)])]
        cap = pm.cut(np.column_stack([low, np.zeros(n)]), [len(r) for r in rings])
        F += [cap[:, ::-1] + at, cap + at + n]
        s = 0
        for r in rings:
            a = np.arange(len(r)) + s
            b = np.roll(a, -1)
            F += [np.column_stack([a, b, b + n]) + at, np.column_stack([a, b + n, a + n]) + at]
            s += len(r)
            a = b = None
        at += 2 * n
    if not V:
        raise LeftOut("shape without an area")
    V, F = np.vstack(V), np.vstack(F).astype(np.int64)
    return V, F[:, ::-1] if height < 0 else F


def _circle(r, r2=None, n: int = ROUND) -> np.ndarray:
    a = np.arange(n) * 2 * math.pi / n
    return np.column_stack([r * np.cos(a), (r if r2 is None else r2) * np.sin(a)])


def tube(path, r: float) -> tuple:
    """A round bar along the 3D points *path* (closed when it ends where it starts)."""
    P = np.asarray(path, float)
    P = P[np.r_[True, np.linalg.norm(np.diff(P, axis=0), axis=1) > 1e-7]]
    if len(P) < 2 or r <= 0:
        raise LeftOut("bar without a length")
    ring = len(P) > 3 and np.linalg.norm(P[0] - P[-1]) < 1e-6
    P = P[:-1] if ring else P
    d = np.array([unit(v, (0, 0, 1)) for v in (np.roll(P, -1, axis=0) - P if ring else np.diff(P, axis=0))])
    sides = 12
    x = unit(np.cross(d[0], (0, 0, 1) if abs(d[0][2]) < 0.9 else (1, 0, 0)))
    c = _circle(r, None, sides)
    rows = []
    for i in range(len(P)):
        before = d[i - 1] if ring or i else d[0]
        after = d[i] if i < len(d) else d[-1]
        t = unit(before + after, after)
        x = unit(x - t * float(x @ t), x)
        o = c[:, :1] * x + c[:, 1:] * np.cross(t, x)
        if np.linalg.norm(after - before) > 1e-6:  # the bar keeps its thickness through a bend
            bend = unit(after - before)
            o = o + (o @ bend)[:, None] * bend * (1.0 / max(0.3, float(t @ after)) - 1.0)
        rows.append(P[i] + o)
    n = len(rows)
    k = np.arange(sides)
    k2 = np.roll(k, -1)
    F = []
    for i in range(n if ring else n - 1):
        a, b = i * sides, (i + 1) % n * sides
        F += [np.column_stack([k + a, k2 + a, k2 + b]), np.column_stack([k + a, k2 + b, k + b])]
    if not ring:
        fan = np.column_stack([np.zeros(sides - 2, int), np.arange(1, sides - 1), np.arange(2, sides)])
        F += [fan[:, ::-1], fan + (n - 1) * sides]
    return np.vstack(rows), np.vstack(F).astype(np.int64)


def _arc_through(a, b, c) -> np.ndarray:
    """Points on the arc from *a* through *b* to *c* (3D, in one height)."""
    ax, ay = a[:2] - b[:2]
    cx, cy = c[:2] - b[:2]
    d = 2 * (ax * cy - ay * cx)
    if abs(d) < 1e-14 * max(1.0, np.abs([ax, ay, cx, cy]).max()) or not np.allclose([a[2], c[2]], b[2]):
        return np.array([a, b, c])
    ux = (cy * (ax * ax + ay * ay) - ay * (cx * cx + cy * cy)) / d
    uy = (ax * (cx * cx + cy * cy) - cx * (ax * ax + ay * ay)) / d
    o = b[:2] + (ux, uy)
    r = math.hypot(ux, uy)
    t = [math.atan2(p[1] - o[1], p[0] - o[0]) for p in (a, b, c)]
    turn = 1.0 if (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]) > 0 else -1.0
    sweep = (t[2] - t[0]) * turn % (2 * math.pi)
    n = max(2, int(math.ceil(ROUND * sweep / (2 * math.pi)))) + 1
    at = t[0] + turn * np.linspace(0, sweep, n)
    P = np.column_stack([o[0] + r * np.cos(at), o[1] + r * np.sin(at), np.full(n, b[2])])
    P[0], P[-1] = a, c
    return P


def _has_area(P) -> bool:
    return float(np.linalg.norm(pm.newell(P))) > 1e-12


# =========================================================================== the reader
class Shapes:
    def __init__(self, step: StepFile):
        self.s = step
        self.left = Counter()
        self.until = time.monotonic() + MAX_SECONDS
        self.triangles = 0
        self._busy: set = set()
        self._places: dict = {}
        self._shapes: dict = {}
        self._points: dict = {}
        self._colour_maps = None
        self.metre, self.angle = self._units()
        self.styles: dict[int, tuple] = {}  # item -> colour
        self.material_colour: dict = {}  # element -> colour of what it is made of
        self._read_styles()

    # ------------------------------------------------------------------ units, points, placements
    def _units(self) -> tuple:
        s = self.s
        metre, angle = 1.0, 1.0
        wanted = None
        for p in s.of("IFCPROJECT"):
            wanted = s.get(Ref(p), 8)
        for u in [wanted] if isinstance(wanted, Ref) else s.of("IFCUNITASSIGNMENT"):
            for one in s.refs(Ref(u), 0):
                kind = s.get(one, 1)
                if kind == "LENGTHUNIT":
                    metre = self._unit_size(one)
                elif kind == "PLANEANGLEUNIT":
                    angle = self._unit_size(one)
        return metre if 1e-9 < metre < 1e6 else 1.0, angle if 1e-9 < angle < 1e3 else 1.0

    _PREFIX = {"EXA": 1e18, "PETA": 1e15, "TERA": 1e12, "GIGA": 1e9, "MEGA": 1e6, "KILO": 1e3, "HECTO": 1e2,
               "DECA": 10.0, "DECI": 0.1, "CENTI": 0.01, "MILLI": 1e-3, "MICRO": 1e-6, "NANO": 1e-9, "PICO": 1e-12}

    def _unit_size(self, one, level: int = 0) -> float:
        s = self.s
        if s.kind(one) == "IFCSIUNIT":
            return self._PREFIX.get(s.get(one, 2, ""), 1.0)
        if s.kind(one).startswith("IFCCONVERSIONBASEDUNIT") and level < 4:
            measure = s.get(one, 3)
            value, base = s.get(measure, 0), s.get(measure, 1)
            value = value.value if isinstance(value, Typed) else value
            if isinstance(value, (int, float)):
                return float(value) * (self._unit_size(base, level + 1) if isinstance(base, Ref) else 1.0)
        return 1.0

    def point(self, i) -> np.ndarray:
        """A point in 3D, in metres."""
        got = self._points.get(i)
        if got is None:
            c = self.s.get(i, 0, []) if isinstance(i, Ref) else []
            c = [float(x) for x in c if isinstance(x, (int, float))][:3] if isinstance(c, list) else []
            got = np.array(c + [0.0] * (3 - len(c))) * self.metre
            if not np.all(np.abs(got) < 1e12):
                raise LeftOut("shape with impossible coordinates")
            self._points[i] = got
        return got

    def direction(self, i):
        c = self.s.get(i, 0)
        if not isinstance(c, list) or not c or not all(isinstance(x, (int, float)) for x in c):
            return None
        return np.array([*c, 0.0, 0.0][:3], float)

    def axes(self, i) -> np.ndarray:
        """4x4 of an IfcAxis2Placement2D / 3D or IfcAxis1Placement (None: where it is)."""
        s = self.s
        if not isinstance(i, Ref) or i not in s:
            return np.eye(4)
        o = self.point(s.get(i, 0))
        if s.kind(i) == "IFCAXIS2PLACEMENT2D":
            return frame(o, None, self.direction(s.get(i, 1)))
        return frame(o, self.direction(s.get(i, 1)), self.direction(s.get(i, 2)))

    def placement(self, i) -> np.ndarray:
        """4x4 of an element's placement in the whole file."""
        chain, at = [], i
        while isinstance(at, Ref) and at not in self._places and at not in chain and len(chain) < 1000:
            chain.append(at)
            at = self.s.get(at, 0) if self.s.kind(at) == "IFCLOCALPLACEMENT" else None
        m = self._places.get(at, np.eye(4)) if isinstance(at, Ref) else np.eye(4)
        for p in reversed(chain):
            if self.s.kind(p) == "IFCLOCALPLACEMENT":
                m = m @ self.axes(self.s.get(p, 1))
            self._places[p] = m
        return m

    def operator(self, i) -> np.ndarray:
        """4x4 of an IfcCartesianTransformationOperator (2D, 3D, with or without stretching)."""
        s = self.s
        if not isinstance(i, Ref) or i not in s:
            return np.eye(4)
        kind = s.kind(i)
        k = s.get(i, 3, 1.0)
        a1, a2, o = self.direction(s.get(i, 0)), self.direction(s.get(i, 1)), self.point(s.get(i, 2))
        uneven = "NONUNIFORM" in kind
        if "2D" in kind:
            z, (k2, k3) = np.array([0.0, 0, 1]), (s.get(i, 4, k) if uneven else k, 1.0)
        else:
            a3 = self.direction(s.get(i, 4))
            z = unit(a3, (0, 0, 1)) if a3 is not None else np.array([0.0, 0, 1])
            k2, k3 = (s.get(i, 5, k), s.get(i, 6, k)) if uneven else (k, k)
        f = frame((0, 0, 0), z, a1)
        x, y = f[:3, 0], f[:3, 1]
        if a2 is not None and float(a2 @ y) < 0:
            y = -y
        m = np.eye(4)
        m[:3, 0], m[:3, 1], m[:3, 2], m[:3, 3] = x * float(k), y * float(k2), z * float(k3), o
        return m if abs(np.linalg.det(m[:3, :3])) > 1e-12 else np.eye(4)

    # ------------------------------------------------------------------ colours
    def _read_styles(self):
        s = self.s
        for i in s.of("IFCSTYLEDITEM"):
            item = s.get(Ref(i), 0)
            rgb = self._style_colour(s.get(Ref(i), 1, []))
            if rgb is not None and isinstance(item, Ref):
                self.styles[item] = rgb
        of_material = {}
        for i in s.of("IFCMATERIALDEFINITIONREPRESENTATION"):
            for rep in s.refs(Ref(i), 2):
                for item in s.refs(rep, 3):
                    rgb = self._style_colour(s.get(item, 1, []))
                    if rgb is not None:
                        of_material.setdefault(s.get(Ref(i), 3), rgb)
        if of_material:
            for i in s.of("IFCRELASSOCIATESMATERIAL"):
                rgb = self._made_of(s.get(Ref(i), 5), of_material, 0)
                if rgb is not None:
                    for e in s.refs(Ref(i), 4):
                        self.material_colour[e] = rgb

    def _style_colour(self, styles, level: int = 0):
        s = self.s
        for st in styles if isinstance(styles, list) else []:
            kind = s.kind(st) if isinstance(st, Ref) else ""
            if kind == "IFCPRESENTATIONSTYLEASSIGNMENT" and level < 4:
                got = self._style_colour(s.get(st, 0, []), level + 1)
                if got is not None:
                    return got
            elif kind == "IFCSURFACESTYLE":
                for e in s.refs(st, 2):
                    if isinstance(e, Ref) and s.kind(e) in ("IFCSURFACESTYLERENDERING", "IFCSURFACESTYLESHADING"):
                        c = s.args(s.get(e, 0)) if isinstance(s.get(e, 0), Ref) else []
                        c = [x for x in c[-3:] if isinstance(x, (int, float))]
                        if len(c) == 3:
                            return tuple(int(round(255 * min(1.0, max(0.0, float(x))))) for x in c)
        return None

    def _made_of(self, m, of_material, level: int):
        """The colour of a material, or of the first of its layers (parts) that has one."""
        s = self.s
        if not isinstance(m, Ref) or level > 5:
            return None
        if m in of_material:
            return of_material[m]
        for a in s.args(m):
            for x in a if isinstance(a, list) else [a]:
                if isinstance(x, Ref) and s.kind(x).startswith("IFCMATERIAL"):
                    got = self._made_of(x, of_material, level + 1)
                    if got is not None:
                        return got
        return None

    # ------------------------------------------------------------------ curves and outlines
    def curve(self, i, level: int = 0) -> np.ndarray:
        """The points (n, 3) along a curve, in metres."""
        s, kind = self.s, self.s.kind(i) if isinstance(i, Ref) else ""
        if level > 12:
            raise LeftOut("curve inside curves")
        if kind == "IFCPOLYLINE":
            return np.array([self.point(p) for p in s.get(i, 0, [])]).reshape(-1, 3)
        if kind == "IFCINDEXEDPOLYCURVE":
            return self._indexed_curve(i)
        if kind in ("IFCCOMPOSITECURVE", "IFC2DCOMPOSITECURVE", "IFCCOMPOSITECURVEONSURFACE", "IFCBOUNDARYCURVE",
                    "IFCOUTERBOUNDARYCURVE"):
            rows = []
            for seg in s.get(i, 0, []):
                if s.kind(seg) not in ("IFCCOMPOSITECURVESEGMENT", "IFCREPARAMETRISEDCOMPOSITECURVESEGMENT"):
                    raise LeftOut("curve of a rare kind")
                P = self.curve(s.get(seg, 2), level + 1)
                P = P if s.get(seg, 1) != "F" else P[::-1]
                if not len(P):
                    continue
                if rows:
                    end = rows[-1][-1]
                    if np.linalg.norm(end - P[0]) > np.linalg.norm(end - P[-1]) + 1e-9:
                        P = P[::-1]  # written the wrong way round
                    P = P[1:] if np.linalg.norm(end - P[0]) < 1e-6 else P
                    if not len(P):
                        continue
                rows.append(P)
            if not rows:
                raise LeftOut("curve without points")
            return np.vstack(rows)
        if kind in ("IFCCIRCLE", "IFCELLIPSE"):
            return self._arc(i, 0.0, 2 * math.pi)
        if kind == "IFCTRIMMEDCURVE":
            return self._trimmed(i)
        if kind.startswith(("IFCBSPLINECURVE", "IFCRATIONALBSPLINECURVE")):
            return self._spline(i)
        if kind in ("IFCSURFACECURVE", "IFCSEAMCURVE", "IFCINTERSECTIONCURVE"):
            return self.curve(s.get(i, 0), level + 1)
        raise LeftOut("curve of a rare kind")

    def _conic(self, i) -> tuple:
        m = self.axes(self.s.get(i, 0))
        r1 = float(self.s.get(i, 1, 0)) * self.metre
        return m, r1, float(self.s.get(i, 2, 0)) * self.metre if self.s.kind(i) == "IFCELLIPSE" else r1

    def _arc(self, i, a: float, b: float) -> np.ndarray:
        m, r1, r2 = self._conic(i)
        if not (0 < r1 < 1e9 and 0 < r2 < 1e9):
            raise LeftOut("circle without a size")
        n = max(2, int(math.ceil(ROUND * abs(b - a) / (2 * math.pi) - 1e-9)) + 1)
        t = np.linspace(a, b, n)
        return moved(m, np.column_stack([r1 * np.cos(t), r2 * np.sin(t), np.zeros(n)]))

    def _trimmed(self, i) -> np.ndarray:
        s = self.s
        basis = s.get(i, 0)
        kind = s.kind(basis) if isinstance(basis, Ref) else ""
        ends = []
        for k in (1, 2):
            p = v = None
            for t in s.get(i, k, []) or []:
                if isinstance(t, Ref):
                    p = self.point(t)
                else:
                    v = t.value if isinstance(t, Typed) else t
            ends.append((p, v if isinstance(v, (int, float)) else None))
        if kind == "IFCLINE":
            o, vec = self.point(s.get(basis, 0)), s.get(basis, 1)
            d = unit(self.direction(s.get(vec, 0)), (1, 0, 0)) * float(s.get(vec, 1, 1.0)) * self.metre
            return np.array([p if p is not None else o + d * float(v or 0) for p, v in ends])
        if kind not in ("IFCCIRCLE", "IFCELLIPSE"):
            raise LeftOut("curve of a rare kind")
        m, r1, r2 = self._conic(basis)
        inv = np.linalg.inv(m)
        by_value = s.get(i, 4) != "CARTESIAN" and all(v is not None for _p, v in ends)
        at = []
        for p, v in ends:
            if by_value or p is None:
                at.append(float(v or 0) * self.angle)
            else:
                q = moved(inv, p[None])[0]
                at.append(math.atan2(q[1] / max(r2, 1e-12), q[0] / max(r1, 1e-12)))
        a, b = at
        if not (abs(a) < 1e6 and abs(b) < 1e6):
            raise LeftOut("curve of a rare kind")
        turn = 2 * math.pi
        if s.get(i, 3) != "F":  # the way the circle runs
            sweep = (b - a) % turn
            return self._arc(basis, a, a + (sweep if sweep > 1e-9 else turn))
        sweep = (a - b) % turn
        return self._arc(basis, a, a - (sweep if sweep > 1e-9 else turn))

    def _indexed_curve(self, i) -> np.ndarray:
        s = self.s
        pts = s.get(i, 0)
        width = 2 if s.kind(pts) == "IFCCARTESIANPOINTLIST2D" else 3
        P = s.numbers(pts, 0, width) * self.metre
        P = np.column_stack([P, np.zeros((len(P), 3 - width))])
        segs = s.get(i, 1)
        if not segs:
            return P
        out = []
        for seg in segs:
            ids = seg.value if isinstance(seg, Typed) else None
            ids = ids if isinstance(ids, list) else [ids]
            if not all(isinstance(k, int) and 1 <= k <= len(P) for k in ids):
                raise LeftOut("curve of a rare kind")
            Q = P[np.array(ids) - 1]
            if seg.name == "IFCARCINDEX" and len(Q) == 3:
                Q = _arc_through(*Q)
            out.append(Q if not out else Q[1:] if np.allclose(out[-1][-1], Q[0], atol=1e-7) else Q)
        return np.vstack(out)

    def _spline(self, i) -> np.ndarray:
        from scipy.interpolate import BSpline

        a = self.s.args(i)
        try:
            degree, ctrl = int(a[0]), np.array([self.point(p) for p in a[1]])
            many = np.array(a[5], int)
            if not (1 <= degree <= 12 and len(ctrl) <= 20_000 and many.min() >= 0 and many.sum() == len(ctrl) + degree + 1):
                raise ValueError
            t = np.repeat(np.array(a[6], float), many)
            w = np.array(a[8], float) if len(a) > 8 and isinstance(a[8], list) else np.ones(len(ctrl))
            u = np.linspace(t[degree], t[len(ctrl)], min(400, 6 * max(2, len(ctrl) - degree) + 1))
            f = BSpline(t, np.column_stack([ctrl * w[:, None], w]), degree)(u)
            P = f[:, :3] / f[:, 3:]
        except (TypeError, ValueError, IndexError, ZeroDivisionError) as e:
            raise LeftOut("curve of a rare kind") from e
        if not np.all(np.isfinite(P)):
            raise LeftOut("curve of a rare kind")
        return P

    def _ring(self, i) -> np.ndarray:
        P = self.curve(i)[:, :2]
        if len(P) > 1 and np.allclose(P[0], P[-1], atol=1e-9):
            P = P[:-1]
        if len(P) < 3:
            raise LeftOut("shape without an area")
        return P

    def profile(self, i, level: int = 0) -> list:
        """The outline (shapely polygons, metres) of a profile."""
        import shapely
        from shapely import affinity

        s, kind = self.s, self.s.kind(i) if isinstance(i, Ref) else ""
        if level > 8:
            raise LeftOut("profile inside profiles")
        if kind == "IFCARBITRARYCLOSEDPROFILEDEF":
            return _polygons(shapely.Polygon(self._ring(s.get(i, 2))))
        if kind == "IFCARBITRARYPROFILEDEFWITHVOIDS":
            holes = [shapely.Polygon(self._ring(h)).buffer(0) for h in s.refs(i, 3)]
            return _polygons(shapely.Polygon(self._ring(s.get(i, 2))).buffer(0).difference(shapely.union_all(holes)))
        if kind == "IFCCENTERLINEPROFILEDEF":
            line = shapely.LineString(self.curve(s.get(i, 2))[:, :2])
            return _polygons(line.buffer(self._size(i, 3) / 2, cap_style="flat", join_style="mitre"))
        if kind in ("IFCDERIVEDPROFILEDEF", "IFCMIRROREDPROFILEDEF"):
            m = self.operator(s.get(i, 3)) if kind == "IFCDERIVEDPROFILEDEF" else np.diag([-1.0, 1, 1, 1])
            t = [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[0, 3], m[1, 3]]
            return [affinity.affine_transform(p, t) for p in self.profile(s.get(i, 2), level + 1)]
        if kind == "IFCCOMPOSITEPROFILEDEF":
            return [p for q in s.refs(i, 2) for p in self.profile(q, level + 1)]
        g = self._named_profile(i, kind)
        if isinstance(s.get(i, 2), Ref):
            m = self.axes(s.get(i, 2))
            g = affinity.affine_transform(g, [m[0, 0], m[0, 1], m[1, 0], m[1, 1], m[0, 3], m[1, 3]])
        return _polygons(g)

    def _size(self, i, k, default=None, zero: bool = False) -> float:
        v = self.s.get(i, k)
        if not isinstance(v, (int, float)):
            if default is None:
                raise LeftOut("shape without a size")
            return default
        v = float(v) * self.metre
        if not (0 <= v if zero else 0 < v) or not v < 1e6:
            raise LeftOut("shape without a size")
        return v

    def _named_profile(self, i, kind):
        """A profile given by its sizes (steel and concrete sections), round its middle."""
        import shapely
        from shapely import affinity

        box = shapely.box

        def size(k, default=None):
            return self._size(i, k, default, zero=True)

        if kind in ("IFCRECTANGLEPROFILEDEF", "IFCROUNDEDRECTANGLEPROFILEDEF", "IFCRECTANGLEHOLLOWPROFILEDEF"):
            x, y = size(3) / 2, size(4) / 2
            g = box(-x, -y, x, y)
            if kind == "IFCROUNDEDRECTANGLEPROFILEDEF":
                r = min(size(5, 0.0), x * 0.999, y * 0.999)
                return box(-x + r, -y + r, x - r, y - r).buffer(r, quad_segs=4) if r > 0 else g
            if kind == "IFCRECTANGLEHOLLOWPROFILEDEF":
                w = size(5)
                return g.difference(box(-x + w, -y + w, x - w, y - w)) if 0 < w < min(x, y) else g
            return g
        if kind in ("IFCCIRCLEPROFILEDEF", "IFCCIRCLEHOLLOWPROFILEDEF"):
            r = size(3)
            g = shapely.Polygon(_circle(r))
            if kind == "IFCCIRCLEHOLLOWPROFILEDEF" and 0 < size(4) < r:
                g = g.difference(shapely.Polygon(_circle(r - size(4))))
            return g
        if kind == "IFCELLIPSEPROFILEDEF":
            return shapely.Polygon(_circle(size(3), size(4)))
        if kind in ("IFCISHAPEPROFILEDEF", "IFCASYMMETRICISHAPEPROFILEDEF"):
            b, d, w, f = size(3) / 2, size(4) / 2, size(5) / 2, size(6)
            b2, f2 = (size(8) / 2, size(9, f)) if kind != "IFCISHAPEPROFILEDEF" else (b, f)
            return shapely.union_all([box(-b, -d, b, -d + f), box(-w, -d, w, d), box(-b2, d - f2, b2, d)])
        if kind == "IFCLSHAPEPROFILEDEF":
            d = size(3)
            b, t = size(4, d), size(5)
            return affinity.translate(shapely.union_all([box(0, 0, b, t), box(0, 0, t, d)]), -b / 2, -d / 2)
        if kind == "IFCTSHAPEPROFILEDEF":
            d, b, w, f = size(3) / 2, size(4) / 2, size(5) / 2, size(6)
            return shapely.union_all([box(-b, d - f, b, d), box(-w, -d, w, d)])
        if kind in ("IFCUSHAPEPROFILEDEF", "IFCCSHAPEPROFILEDEF"):
            d, b, w = size(3) / 2, size(4), size(5)
            f = size(6) if kind == "IFCUSHAPEPROFILEDEF" else w
            parts = [box(0, -d, w, d), box(0, -d, b, -d + f), box(0, d - f, b, d)]
            if kind == "IFCCSHAPEPROFILEDEF":
                parts += [box(b - w, -d, b, -d + size(6)), box(b - w, d - size(6), b, d)]
            return affinity.translate(shapely.union_all(parts), -b / 2, 0)
        if kind == "IFCZSHAPEPROFILEDEF":
            d, b, w, f = size(3) / 2, size(4), size(5) / 2, size(6)
            return shapely.union_all([box(-w, -d, w, d), box(-w, -d, b - w, -d + f), box(-b + w, d - f, w, d)])
        if kind == "IFCTRAPEZIUMPROFILEDEF":
            x, t, y = size(3), size(4), size(5) / 2
            o = float(self.s.get(i, 6, 0) or 0) * self.metre
            return shapely.Polygon([(-x / 2, -y), (x / 2, -y), (-x / 2 + o + t, y), (-x / 2 + o, y)])
        raise LeftOut("profile of a rare kind")

    # ------------------------------------------------------------------ shapes
    def shape(self, i, level: int = 0) -> list:
        """The meshes of a shape: [(V, F, colour or None)], in metres."""
        if not isinstance(i, Ref) or i not in self.s:
            raise LeftOut("shape that is missing from the file")
        got = self._shapes.get(i)
        if got is not None:
            return got
        if i in self._busy or level > MAX_LEVEL:
            raise LeftOut("shape that holds itself")
        if time.monotonic() > self.until:
            raise LeftOut("shape (reading took too long)")
        self._busy.add(i)
        try:
            rows = self._shape(i, level)
        except DAMAGE as e:
            raise LeftOut("damaged shape") from e
        finally:
            self._busy.discard(i)
        rgb = self.styles.get(i)
        got = []
        for V, F, c in rows:
            F = np.asarray(F, np.int64).reshape(-1, 3)
            if len(F) and np.all(np.isfinite(V)):
                got.append((V, F, rgb if rgb is not None else c))
                self.triangles += len(F)
        if self.triangles > MAX_TRIANGLES:
            raise LeftOut("shape (more triangles than can be shown)")
        self._shapes[i] = got
        return got

    def _shape(self, i, level: int) -> list:
        s, kind = self.s, self.s.kind(i)
        if kind in ("IFCEXTRUDEDAREASOLID", "IFCEXTRUDEDAREASOLIDTAPERED"):
            m, d, h = self.axes(s.get(i, 1)), unit(self.direction(s.get(i, 2)), (0, 0, 1)), self._size(i, 3)
            polys = self.profile(s.get(i, 0))
            top = self.profile(s.get(i, 4)) if kind.endswith("TAPERED") else None
            if top is not None and len(top) != len(polys):
                raise LeftOut("tapered shape")
            if abs(d[2]) < 1e-6:
                raise LeftOut("shape without an area")
            V, F = prism(polys, h * d[2], top)
            V[:, :2] += V[:, 2:] / d[2] * d[:2]  # a slanted direction
            return [(moved(m, V), F, None)]
        if kind == "IFCREVOLVEDAREASOLID":
            return [(*self._revolved(i), None)]
        if kind in ("IFCSWEPTDISKSOLID", "IFCSWEPTDISKSOLIDPOLYGONAL"):
            return [(*tube(self.curve(s.get(i, 0)), self._size(i, 1)), None)]
        if kind in ("IFCFACETEDBREP", "IFCFACETEDBREPWITHVOIDS", "IFCADVANCEDBREP"):
            return [(*self._faces(s.get(s.get(i, 0), 0, [])), None)]
        if kind in ("IFCSHELLBASEDSURFACEMODEL", "IFCFACEBASEDSURFACEMODEL"):
            return [(*self._faces(s.get(shell, 0, [])), None) for shell in s.get(i, 0, [])]
        if kind in ("IFCCLOSEDSHELL", "IFCOPENSHELL", "IFCCONNECTEDFACESET"):
            return [(*self._faces(s.get(i, 0, [])), None)]
        if kind in ("IFCTRIANGULATEDFACESET", "IFCTRIANGULATEDIRREGULARNETWORK"):
            V = s.numbers(s.get(i, 0), 0, 3) * self.metre
            F = s.numbers(i, 3, 3).astype(np.int64) - 1
            pn = s.argument(i, 4)
            if pn.startswith("(") and not pn[1:].lstrip().startswith("("):  # (older files have normals there)
                pn = s.numbers(i, 4, 1).astype(np.int64).ravel() - 1
                F = np.where((F >= 0) & (F < len(pn)), pn[np.clip(F, 0, len(pn) - 1)], -1)
            F = F[np.all((F >= 0) & (F < len(V)), axis=1)]
            return self._by_colour(i, V, F, np.arange(len(F)))
        if kind == "IFCPOLYGONALFACESET":
            return self._polygonal(i)
        if kind == "IFCMAPPEDITEM":
            source = s.get(i, 0)
            m = self.operator(s.get(i, 1)) @ np.linalg.inv(self.axes(s.get(source, 0)))
            return [(moved(m, V), turned(F, m), c) for V, F, c in self.items(s.get(s.get(source, 1), 3, []), level + 1)]
        if kind in CUTS:
            return self._boolean(i, level)
        if kind == "IFCCSGSOLID":
            return self.shape(s.get(i, 0), level + 1)
        if kind in ("IFCBLOCK", "IFCRECTANGULARPYRAMID", "IFCRIGHTCIRCULARCYLINDER", "IFCRIGHTCIRCULARCONE",
                    "IFCSPHERE"):
            return [(*self._primitive(i, kind), None)]
        raise LeftOut("shape of a rare kind")

    def _primitive(self, i, kind) -> tuple:
        import shapely

        m = self.axes(self.s.get(i, 0))

        def size(k):
            return self._size(i, k)

        if kind == "IFCBLOCK":
            V, F = prism([shapely.box(0, 0, size(1), size(2))], size(3))
        elif kind == "IFCRIGHTCIRCULARCYLINDER":
            V, F = prism([shapely.Polygon(_circle(size(2)))], size(1))
        elif kind == "IFCSPHERE":
            r, k = size(1), ROUND // 2
            t = np.pi * np.arange(k + 1) / k
            V = np.vstack([np.column_stack([_circle(r * math.sin(a)), np.full(ROUND, -r * math.cos(a))]) for a in t])
            a = np.arange(ROUND)
            b = np.roll(a, -1)
            F = np.vstack([x + j * ROUND for j in range(k) for x in (
                np.column_stack([a, b, b + ROUND]), np.column_stack([a, b + ROUND, a + ROUND]))])
        else:
            flat = kind == "IFCRECTANGULARPYRAMID"
            base = np.array([(0, 0), (size(1), 0), (size(1), size(2)), (0, size(2))], float) if flat \
                else _circle(size(2))
            n = len(base)
            V = np.vstack([np.column_stack([base, np.zeros(n)]), [*base.mean(axis=0), size(3 if flat else 1)]])
            a = np.arange(n)
            F = np.vstack([pm.cut(V[:n])[:, ::-1], np.column_stack([a, np.roll(a, -1), np.full(n, n)])])
        return moved(m, V), F

    def _revolved(self, i) -> tuple:
        from .csg import mesh_volume

        s = self.s
        m, axis = self.axes(s.get(i, 1)), s.get(i, 2)
        o, d = self.point(s.get(axis, 0)), unit(self.direction(s.get(axis, 1)), (0, 0, 1))
        angle = min(abs(float(s.get(i, 3, 0))) * self.angle, 2 * math.pi)
        if angle < 1e-6:
            raise LeftOut("shape without a size")
        whole = angle > 2 * math.pi - 1e-6
        n = max(2, int(math.ceil(2 * ROUND * angle / (2 * math.pi)))) + (0 if whole else 1)
        V, F, at = [], [], 0
        for p in self.profile(s.get(i, 0)):
            rings = _rings(p)
            P = np.vstack(rings)
            P = np.column_stack([P, np.zeros(len(P))])
            k = len(P)
            q = P - o
            for t in np.linspace(0, angle, n, endpoint=not whole):
                V.append(o + q * math.cos(t) + np.cross(d, q) * math.sin(t) + np.outer(q @ d, d) * (1 - math.cos(t)))
            start = 0
            for r in rings:
                a = np.arange(len(r)) + start
                b = np.roll(a, -1)
                for j in range(n if whole else n - 1):
                    u, v = j * k + at, (j + 1) % n * k + at
                    F += [np.column_stack([a + u, b + u, b + v]), np.column_stack([a + u, b + v, a + v])]
                start += len(r)
            if not whole:
                cap = pm.cut(P, [len(r) for r in rings])
                F += [cap[:, ::-1] + at, cap + at + (n - 1) * k]
            at += n * k
        V, F = np.vstack(V), np.vstack(F).astype(np.int64)
        return moved(m, V), F if mesh_volume(V, F) >= 0 else F[:, ::-1]

    def _faces(self, faces) -> tuple:
        """One mesh of the flat faces of a shell."""
        s = self.s
        V, number, flat, counts, odd = [], {}, [], [], []

        def vertex(p):
            got = number.get(p)
            if got is None:
                got = number[p] = len(V)
                V.append(self.point(p))
            return got

        for f in faces if isinstance(faces, list) else []:
            if s.kind(f) in ("IFCFACESURFACE", "IFCADVANCEDFACE") and s.kind(s.get(f, 1)) != "IFCPLANE":
                self.left["curved face"] += 1
                continue
            loops = []
            for b in s.refs(f, 0):
                ring = self._loop(s.get(b, 0), vertex)
                if len(ring) >= 3:
                    ring = ring if s.get(b, 1) != "F" else ring[::-1]
                    loops.insert(0 if s.kind(b) == "IFCFACEOUTERBOUND" else len(loops), ring)
            if len(loops) == 1:
                flat += loops[0]
                counts.append(len(loops[0]))
            elif loops:
                odd.append(loops)
        if not V:
            raise LeftOut("shape without faces")
        P, F = np.array(V), []
        if counts:
            c = np.array(flat, np.int64)
            F.append(c[pm.cut_many(P, c, counts)[0]])
        for loops in odd:  # the biggest ring is the outline, whatever the file calls it
            loops.sort(key=lambda r: -float(np.linalg.norm(pm.newell(P[r]))))
            c = np.array([k for r in loops for k in r], np.int64)
            F.append(c[pm.cut(P[c], [len(r) for r in loops])])
        return P, np.vstack(F) if F else np.zeros((0, 3), np.int64)

    def _loop(self, i, vertex) -> list:
        s, kind = self.s, self.s.kind(i) if isinstance(i, Ref) else ""
        ring = []
        if kind == "IFCPOLYLOOP":
            ring = [vertex(p) for p in s.get(i, 0, [])]
        elif kind == "IFCEDGELOOP":
            for e in s.get(i, 0, []):
                edge, same = s.get(e, 2), s.get(e, 3) != "F"
                if s.kind(s.get(edge, 2)) not in ("IFCLINE", "IFCPOLYLINE"):
                    self.left["curved edge (drawn straight)"] += 1
                ring.append(vertex(s.get(s.get(edge, 0 if same else 1), 0)))
        return [k for j, k in enumerate(ring) if k != ring[j - 1]] if len(ring) > 1 else ring

    def _polygonal(self, i) -> list:
        s = self.s
        V = s.numbers(s.get(i, 0), 0, 3) * self.metre
        pn = s.numbers(i, 3, 1).astype(np.int64).ravel() - 1

        def ring(r):
            k = np.array([x for x in r if isinstance(x, int)], np.int64) - 1
            if len(pn) and len(k) and k.min() >= 0 and k.max() < len(pn):
                k = pn[k]
            return k if np.all((k >= 0) & (k < len(V))) else k[:0]

        F, own = [], []
        for n, f in enumerate(s.get(i, 2, []) or []):
            loops = [ring(s.get(f, 0, []))]
            if len(loops[0]) < 3:
                continue
            if s.kind(f) == "IFCINDEXEDPOLYGONALFACEWITHVOIDS":
                loops += [r for r in (ring(h) for h in s.refs(f, 1)) if len(r) >= 3]
            c = np.concatenate(loops)
            got = c[pm.cut(V[c], [len(r) for r in loops])]
            F.append(got)
            own.append(np.full(len(got), n))
        if not F:
            raise LeftOut("shape without faces")
        return self._by_colour(i, V, np.vstack(F), np.concatenate(own))

    def _by_colour(self, i, V, F, own) -> list:
        """The mesh split by an IfcIndexedColourMap, when the face set has one. *own*: the face of each triangle."""
        if self._colour_maps is None:
            self._colour_maps = {self.s.get(Ref(m), 0): Ref(m) for m in self.s.of("IFCINDEXEDCOLOURMAP")}
        m = self._colour_maps.get(i)
        if m is None or not len(F):
            return [(V, F, None)]
        rgb = np.clip(np.round(self.s.numbers(self.s.get(m, 2), 0, 3) * 255), 0, 255).astype(int)
        index = self.s.numbers(m, 3, 1).astype(np.int64).ravel() - 1
        if not len(rgb) or not len(index) or own.max() >= len(index) or index.min() < 0 or index.max() >= len(rgb):
            return [(V, F, None)]
        which = index[own]
        out = []
        for k in np.unique(which):
            used, inv = np.unique(F[which == k], return_inverse=True)
            out.append((V[used], inv.reshape(-1, 3), tuple(int(c) for c in rgb[k])))
        return out

    # ------------------------------------------------------------------ cuts
    def _boolean(self, i, level: int) -> list:
        s = self.s
        chain, seen, at = [], set(), i  # cuts of cuts of cuts: worked through without going deeper each time
        while s.kind(at) in CUTS and at not in seen and len(chain) < 5000:
            seen.add(at)
            chain.append((s.get(at, 0, "DIFFERENCE"), s.get(at, 2), self.styles.get(at)))
            at = s.get(at, 1)
        if at in seen:
            raise LeftOut("shape that holds itself")
        rows = self.shape(at, level + 1)
        for op, b, rgb in reversed(chain):
            rows = self._cut(rows, op, b, level)
            if rgb is not None:
                rows = [(V, F, rgb) for V, F, _c in rows]
        return rows

    def _cut(self, rows, op, b, level: int) -> list:
        if not rows:
            return rows
        try:
            if isinstance(b, Ref) and self.s.kind(b) in HALF_SPACES:
                got = self._half_space(b, np.vstack([V for V, _F, _c in rows]))
                cutters = [got] if got is not None else []
            else:
                cutters = [(V, F) for V, F, _c in self.shape(b, level + 1)]
        except LeftOut as e:
            self.left[f"cut by a {e}"] += 1
            return rows
        name = {"UNION": "union", "INTERSECTION": "intersect"}.get(str(op), "subtract")
        return self.combined(name, rows, cutters)

    def _half_space(self, b, V):
        """The part of space a half space fills, as a block round the points *V* (None: nothing near them)."""
        import shapely

        from .csg import csg

        s = self.s
        plane = s.get(b, 0)
        if s.kind(plane) != "IFCPLANE":
            raise LeftOut("curved surface")
        m = self.axes(s.get(plane, 0))
        lo, hi = V.min(axis=0), V.max(axis=0)
        mid, r = (lo + hi) / 2, float(np.linalg.norm(hi - lo)) / 2 + 0.01
        at = moved(np.linalg.inv(m), mid[None])[0]
        inward = -1.0 if s.get(b, 1) != "F" else 1.0  # agreement: filled on the side the plane looks away from
        block = shapely.box(at[0] - 2 * r, at[1] - 2 * r, at[0] + 2 * r, at[1] + 2 * r)
        bv, bf = prism([block], inward * (abs(at[2]) + 2 * r))
        bv = moved(m, bv)
        if s.kind(b) != "IFCPOLYGONALBOUNDEDHALFSPACE":
            return bv, bf
        p = self.axes(s.get(b, 2))
        z = moved(np.linalg.inv(p), mid[None])[0][2]
        pv, pf = prism(_polygons(shapely.Polygon(self._ring(s.get(b, 3)))), 4 * r)
        pv = moved(p, pv + (0, 0, z - 2 * r))
        V2, F2, _uv, _t = csg("intersect", (pv, pf, None, np.zeros(len(pf), np.int64)),
                              (bv, bf, None, np.zeros(len(bf), np.int64)))
        return (V2, F2) if len(F2) else None

    def combined(self, op: str, rows, cutters) -> list:
        """The meshes *rows* [(V, F, colour)] cut by (joined with) the closed meshes *cutters* [(V, F)]."""
        from .csg import TooBig, csg

        for cv, cf in cutters:
            if not len(cf):
                continue
            clo, chi = cv.min(axis=0), cv.max(axis=0)
            out = []
            for V, F, c in rows:
                apart = np.any(V.min(axis=0) > chi + 1e-9) or np.any(V.max(axis=0) < clo - 1e-9)
                if apart and op == "subtract":
                    out.append((V, F, c))
                    continue
                if len(F) + len(cf) > CUT_LIMIT or time.monotonic() > self.until:
                    self.left["cut in a very detailed shape"] += 1
                    out.append((V, F, c))
                    continue
                try:
                    V2, F2, _uv, _t = csg(op, (V, F, None, np.zeros(len(F), np.int64)),
                                          (cv, cf, None, np.zeros(len(cf), np.int64)))
                except (TooBig, RecursionError):
                    self.left["cut in a very detailed shape"] += 1
                    V2, F2 = V, F
                if len(F2):
                    out.append((V2, F2, c))
            rows = out
        return rows

    def items(self, items, level: int = 0) -> list:
        """The meshes of a representation's items; what can't be read is counted."""
        out = []
        for it in items if isinstance(items, list) else []:
            try:
                out += self.shape(it, level)
            except LeftOut as e:
                kind = self.s.kind(it) if isinstance(it, Ref) else ""
                if kind in SOLID_KINDS or "BREP" in kind or "SOLID" in kind or "SURFACE" in kind:
                    self.left[str(e)] += 1
        return out
