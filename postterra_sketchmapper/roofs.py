"""Roofs as pieces of their own: a building's roof sits on its walls like a lid, so it can be picked, changed, swapped
or taken off without touching the walls (their colours, textures, doors, windows and cuts stay).

A roof piece is its settings (RoofSpec), the closed Solid they make and the walls' top it was made on (the outline F
and its height, the eaves). Types (gable, hip, ...) are rebuilt from their settings whenever the walls change; a roof
edited by hand is a "custom" piece and keeps its shape. No Qt here."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field, replace

import numpy as np
import shapely
from shapely.geometry import Point, Polygon
from shapely.geometry.polygon import orient

from .outlines import ROOF, WALL
from .solid import FaceError, Solid, _polygons

KINDS = ("flat", "shed", "gable", "hip", "pyramid", "mansard", "gambrel", "butterfly", "sawtooth")
LABELS = {"flat": "Flat", "shed": "Shed", "gable": "Gable", "hip": "Hip", "pyramid": "Pyramid", "mansard": "Mansard",
          "gambrel": "Gambrel", "butterfly": "Butterfly", "sawtooth": "Saw-tooth", "spire": "Spire", "drawn": "Drawn",
          "custom": "Hand-made"}
DEFAULT_PITCH = {"shed": 10.0, "gable": 30.0, "hip": 25.0, "pyramid": 30.0, "mansard": 20.0, "gambrel": 25.0,
                 "butterfly": 10.0, "sawtooth": 25.0}
LOWER_PITCH = {"mansard": 70.0, "gambrel": 60.0}  # the steep lower slopes; `pitch` is the low slope on top
THICKNESS = 0.2
OVERHANG = 0.4
FLAT_OVERHANG = 0.3
PARAPET_THICK = 0.2
RIDGE_SNAP = 0.3
RIDGED = ("gable", "hip", "pyramid", "mansard", "gambrel", "butterfly")  # kinds whose ridge (or valley) can move across


@dataclass(frozen=True)
class RoofSpec:
    """A roof's settings. `rise` is what is kept (the ridge's height over the eaves; a shed's rise across it; how high
    a butterfly's sides rise over its valley; mansard / gambrel: the whole height); `pitch` is how it is typed and
    shown, and a built piece keeps only the rise. None means the default."""
    kind: str
    pitch: float | None = None
    rise: float | None = None
    shift: float = 0.0
    turn: bool = False
    overhang: float | None = None
    thickness: float = THICKNESS
    spacing: float = 5.0
    parapet: float = 0.0
    ridge: tuple = ()
    extra: dict = field(default_factory=dict)
    from_kind: str = ""

    def to_dict(self) -> dict:
        d = asdict(self)
        d["ridge"] = [list(map(float, p)) for p in self.ridge]
        d["extra"] = dict(self.extra)
        return d

    @classmethod
    def from_dict(cls, d) -> "RoofSpec":
        d = dict(d)
        d["ridge"] = tuple(tuple(float(v) for v in p) for p in d.get("ridge") or ())
        d["extra"] = dict(d.get("extra") or {})
        known = cls.__dataclass_fields__
        return cls(**{k: v for k, v in d.items() if k in known})


@dataclass(frozen=True)
class RoofPiece:
    """A roof: its resolved settings, its closed Solid and the walls' top it was built on (outline F, eave z)."""
    spec: RoofSpec
    solid: Solid
    outline: Polygon
    eave: float

    @property
    def parametric(self) -> bool:
        """Made from its settings (it can be rebuilt); False for a roof edited by hand."""
        return self.spec.kind != "custom"

    def kinds(self) -> np.ndarray:
        """WALL or ROOF for each face of the solid (gable triangles and parapets look like the walls)."""
        key = f"roof_kinds:{hash(self.outline.wkb)}:{self.spec.thickness}"
        return self.solid.kept(key, lambda: face_kinds(self.solid, self.outline, self.spec.thickness))

    def top(self) -> float:
        return float(self.solid.vertices[:, 2].max())

    def axes(self):
        """(centre, along, across, half length, half width): the walls' turned rectangle, the ridge running along."""
        return _axes(self.outline, self.spec.turn)

    def ridge_line(self):
        """The ridge (or a butterfly's valley, a shed's high edge) on top of the roof as (k, 3) points; None for
        roofs with no ridge."""
        return _ridge_line(self.spec, self.outline, self.eave)

    def pitch_deg(self):
        """The slope in degrees (mansard / gambrel: the low slope on top); None for roofs with no one pitch."""
        return _pitch_of(self.spec, self.outline)

    def fits(self, outline: Polygon, eave: float) -> bool:
        """Built on these walls (the same top outline and eaves, within 1 mm)."""
        if abs(float(eave) - self.eave) > 1e-3 or outline is None or outline.is_empty:
            return False
        return shapely.hausdorff_distance(self.outline, outline) <= 1e-3

    def transformed(self, a) -> "RoofPiece":
        """Moved / turned with the building by the 4x4 matrix *a*."""
        a = np.asarray(a, float)
        outline = shapely.transform(self.outline, lambda xy: xy @ a[:2, :2].T + a[:2, 3])
        eave = float(a[2, 2] * self.eave + a[2, 3])
        ridge = tuple(tuple(float(v) for v in (a[:3, :3] @ np.asarray(p, float) + a[:3, 3])) for p in self.spec.ridge)
        return RoofPiece(replace(self.spec, ridge=ridge), self.solid.transformed(a), orient(outline, 1.0), eave)

    def moved_z(self, dz: float) -> "RoofPiece":
        a = np.eye(4)
        a[2, 3] = float(dz)
        return self.transformed(a)

    def with_solid(self, solid: Solid) -> "RoofPiece":
        """The roof edited by hand into *solid*: a custom piece that remembers what it was made as."""
        if solid.zones is None and self.solid.zones:
            solid = solid.with_zones(self.solid.zones)
        was = self.spec.from_kind if self.spec.kind == "custom" else self.spec.kind
        return RoofPiece(replace(self.spec, kind="custom", from_kind=was), solid, self.outline, self.eave)

    def to_dict(self) -> dict:
        return {"spec": self.spec.to_dict(), "solid": self.solid.to_dict(),
                "fit": [shapely.to_wkt(self.outline, rounding_precision=-1), float(self.eave)]}

    @classmethod
    def from_dict(cls, d) -> "RoofPiece":
        wkt, eave = d["fit"]
        return cls(RoofSpec.from_dict(d["spec"]), Solid.from_dict(d["solid"]), shapely.from_wkt(wkt), float(eave))


# =========================================================================== the walls' top
def walls_top(walls: Solid | None, polygon: Polygon, roof_z: float) -> tuple:
    """(F, eave): the outline of the walls' top and its height: the walls' up-facing faces at their top height
    (within 1 cm); a plain block (no solid), or a solid with no flat top, gives its polygon at *roof_z*."""
    if walls is None:
        return orient(polygon, 1.0), float(roof_z)
    normals = walls.normals()
    up = [f for f in range(len(walls.faces)) if normals[f][2] > 0.999]
    if not up:
        return orient(polygon, 1.0), float(roof_z)
    zs = {f: float(walls.vertices[walls.faces[f][0], 2].mean()) for f in up}
    top = max(zs.values())
    parts = [Polygon(walls.vertices[walls.faces[f][0], :2], [walls.vertices[h, :2] for h in walls.faces[f][1:]])
             for f in up if zs[f] > top - 0.01]
    polys = _polygons(shapely.union_all([p.buffer(0) for p in parts]), 1e-6)
    if not polys:
        return orient(polygon, 1.0), float(roof_z)
    return orient(max(polys, key=lambda p: p.area).simplify(1e-6), 1.0), top


# =========================================================================== building a piece
def build(spec: RoofSpec, outline: Polygon, eave: float) -> RoofPiece:
    """The roof piece *spec* makes on walls whose top is *outline* at *eave* (raises FaceError, with a sentence the
    user can read, when it can't be made there)."""
    F = orient(outline, 1.0)
    eave = float(eave)
    if F.is_empty or F.area < 1e-4:
        raise FaceError("The walls have no top to put a roof on.")
    kind = spec.kind
    if kind == "custom":
        raise FaceError("Hand-made roof · pick a type to start again from settings (your hand edits will go)")
    if kind == "spire":
        return _spire(spec, F, eave)
    if kind not in KINDS and kind != "drawn":
        raise FaceError(f"There is no {kind} roof.")
    parapet = max(0.0, float(spec.parapet)) if kind == "flat" else 0.0
    if parapet > 0:
        over = 0.0
    elif spec.overhang is None:
        over = FLAT_OVERHANG if kind == "flat" else OVERHANG
    else:
        over = max(0.0, float(spec.overhang))
    thick = float(spec.thickness)
    if thick <= 0:
        raise FaceError("A roof needs some thickness.")
    O = F if over <= 0 else orient(F.buffer(over, join_style="mitre", mitre_limit=3.0), 1.0)
    if kind == "flat":
        resolved = replace(spec, pitch=None, rise=None, overhang=over, parapet=parapet)
        solid = _flat(F, O, eave, thick, parapet, spec.extra.get("ring", PARAPET_THICK))
        return RoofPiece(resolved, solid, F, eave)
    if kind == "drawn":
        raise FaceError("Draw the ridge inside the walls, without crossing itself.")
    rise = _rise_of(spec, F)
    resolved = replace(spec, pitch=None, rise=rise, overhang=over)
    if kind in LOWER_PITCH:
        resolved = replace(resolved, extra={**spec.extra, "lower": float(spec.extra.get("lower", LOWER_PITCH[kind]))})
    facets = _type_facets(resolved, F, eave, over + 1.0)
    return RoofPiece(resolved, _layered(F, O, eave, thick, facets), F, eave)


def _axes(F: Polygon, turn: bool):
    from .designs import _rectangle_axes

    c, a, b, L, Wd = _rectangle_axes(F)
    if turn:
        a, b, L, Wd = b, a, Wd, L
    return c, a, b, L, Wd


def _lower_run(Wd: float) -> float:
    """How far in a mansard / gambrel's steep lower slopes reach."""
    return min(1.2, 0.35 * Wd)


def _run(kind: str, Wd: float, spacing: float) -> float:
    """The run the pitch is measured over: rise = tan(pitch) x run."""
    if kind == "shed":
        return 2 * Wd
    if kind == "sawtooth":
        return 2 * Wd / _bays(Wd, spacing)
    return Wd


def _bays(Wd: float, spacing: float) -> int:
    return max(1, int(round(2 * Wd / max(0.5, float(spacing)))))


def _rise_of(spec: RoofSpec, F: Polygon) -> float:
    """The rise from the spec: its rise if it has one, else from its pitch (or the kind's default pitch)."""
    _c, _a, _b, _L, Wd = _axes(F, spec.turn)
    if spec.rise is not None:
        rise = float(spec.rise)
        if spec.kind in LOWER_PITCH:
            d = _lower_run(Wd)
            lower = math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[spec.kind])))
            if rise - d * lower <= 1e-3:
                raise FaceError("That ridge is too low for this roof's steep lower slopes.")
        elif rise <= 1e-3:
            raise FaceError("A sloping roof needs its ridge above the eaves: pick Flat for a flat roof.")
        return rise
    pitch = float(spec.pitch if spec.pitch is not None else DEFAULT_PITCH[spec.kind])
    if not 0.0 < pitch < 89.0:
        raise FaceError("The pitch has to be between 0° and 89°.")
    t = math.tan(math.radians(pitch))
    if spec.kind in LOWER_PITCH:
        d = _lower_run(Wd)
        lower = math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[spec.kind])))
        return d * lower + (Wd - d) * t
    return t * _run(spec.kind, Wd, spec.spacing)


def _pitch_of(spec: RoofSpec, F: Polygon):
    if spec.kind not in KINDS or spec.kind == "flat" or spec.rise is None:
        return None
    _c, _a, _b, _L, Wd = _axes(F, spec.turn)
    if spec.kind in LOWER_PITCH:
        d = _lower_run(Wd)
        lower = math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[spec.kind])))
        return math.degrees(math.atan((spec.rise - d * lower) / (Wd - d)))
    return math.degrees(math.atan(spec.rise / _run(spec.kind, Wd, spec.spacing)))


def _ext(frm, to, far):
    """A point *far* beyond *to* on the line from *frm* through *to* (a hip line carried out past the walls)."""
    d = np.subtract(to, frm)
    n = float(np.hypot(*d))
    return tuple(np.add(to, d / n * far)) if n > 1e-9 else tuple(to)


def _poly(pts):
    out = []
    for p in pts:
        if not out or np.hypot(p[0] - out[-1][0], p[1] - out[-1][1]) > 1e-9:
            out.append(p)
    if len(out) > 1 and np.hypot(out[0][0] - out[-1][0], out[0][1] - out[-1][1]) <= 1e-9:
        out.pop()
    return out


def _type_facets(spec: RoofSpec, F: Polygon, eave: float, grow: float) -> list:
    """[(2D polygon, (a, b, c))]: the underside planes of a roof type, each through the wall line at the eaves,
    reaching *grow* past the walls (clipped later)."""
    from .designs import _plane_through

    c, a, b, L, Wd = _axes(F, spec.turn)
    kind, rise, s = spec.kind, float(spec.rise), float(spec.shift) if spec.kind in RIDGED else 0.0
    L2, W2 = L + grow, Wd + grow
    far = 4.0 * (grow + L + Wd)

    def P(*pts):
        return Polygon([tuple(c + x * a + y * b) for x, y in _poly(pts)])

    def pl(pt, inward, slope, z0):
        return _plane_through(c + pt[0] * a + pt[1] * b, inward[0] * a + inward[1] * b, slope, z0)

    def hip(Lh, Wh, z0, up, s, outer):
        """A hip over the rectangle +-Lh x +-Wh from *z0* rising *up* to a ridge across at *s*; *outer*: its pieces
        reach out past the rectangle (else they stop at it)."""
        r = max(0.0, Lh - Wh)
        R1, R2 = (-r, s), (r, s)
        NE, NW, SE, SW = (Lh, Wh), (-Lh, Wh), (Lh, -Wh), (-Lh, -Wh)
        o = (lambda R, C: _ext(R, C, far)) if outer else (lambda R, C: C)
        se = up / (Lh - r)
        return [(P(o(R1, NW), R1, R2, o(R2, NE)), pl((0, Wh), (0, -1), up / (Wh - s), z0)),
                (P(o(R2, SE), R2, R1, o(R1, SW)), pl((0, -Wh), (0, 1), up / (Wh + s), z0)),
                (P(o(R2, NE), R2, o(R2, SE)), pl((Lh, 0), (-1, 0), se, z0)),
                (P(o(R1, SW), R1, o(R1, NW)), pl((-Lh, 0), (1, 0), se, z0))]

    def gable(Wh, y_out, z0, up, s):
        """Two slopes from the lines y = +-Wh at *z0* up *up* to a ridge at *s*; pieces reach out to +-y_out."""
        return [(P((-L2, s), (L2, s), (L2, y_out), (-L2, y_out)), pl((0, Wh), (0, -1), up / (Wh - s), z0)),
                (P((-L2, -y_out), (L2, -y_out), (L2, s), (-L2, s)), pl((0, -Wh), (0, 1), up / (Wh + s), z0))]

    if kind in RIDGED:
        room = Wd - (_lower_run(Wd) if kind in LOWER_PITCH else 0.0)
        if abs(s) >= room - 0.1:
            raise FaceError("The ridge can't go past the walls.")
    if kind == "shed":
        return [(P((-L2, -W2), (L2, -W2), (L2, W2), (-L2, W2)), pl((0, -Wd), (0, 1), rise / (2 * Wd), eave))]
    if kind == "gable":
        return gable(Wd, W2, eave, rise, s)
    if kind == "hip":
        return hip(L, Wd, eave, rise, s, True)
    if kind == "pyramid":
        A = (0.0, s)
        NE, NW, SE, SW = (L, Wd), (-L, Wd), (L, -Wd), (-L, -Wd)
        e = lambda C: _ext(A, C, far)  # noqa: E731
        return [(P(e(NW), A, e(NE)), pl((0, Wd), (0, -1), rise / (Wd - s), eave)),
                (P(e(SE), A, e(SW)), pl((0, -Wd), (0, 1), rise / (Wd + s), eave)),
                (P(e(NE), A, e(SE)), pl((L, 0), (-1, 0), rise / L, eave)),
                (P(e(SW), A, e(NW)), pl((-L, 0), (1, 0), rise / L, eave))]
    if kind in LOWER_PITCH:
        d = _lower_run(Wd)
        tl = math.tan(math.radians(spec.extra["lower"]))
        eave2, up = eave + tl * d, rise - tl * d
        Li, Wi = L - d, Wd - d
        if kind == "gambrel":
            return [(P((-L2, Wi), (L2, Wi), (L2, W2), (-L2, W2)), pl((0, Wd), (0, -1), tl, eave)),
                    (P((-L2, -W2), (L2, -W2), (L2, -Wi), (-L2, -Wi)), pl((0, -Wd), (0, 1), tl, eave))] + \
                gable(Wi, Wi, eave2, up, s)
        BNE, BNW, BSE, BSW = (Li, Wi), (-Li, Wi), (Li, -Wi), (-Li, -Wi)
        NE, NW, SE, SW = (L, Wd), (-L, Wd), (L, -Wd), (-L, -Wd)
        e = lambda B, C: _ext(B, C, far)  # noqa: E731
        lower = [(P(e(BNW, NW), BNW, BNE, e(BNE, NE)), pl((0, Wd), (0, -1), tl, eave)),
                 (P(e(BSE, SE), BSE, BSW, e(BSW, SW)), pl((0, -Wd), (0, 1), tl, eave)),
                 (P(e(BNE, NE), BNE, BSE, e(BSE, SE)), pl((L, 0), (-1, 0), tl, eave)),
                 (P(e(BSW, SW), BSW, BNW, e(BNW, NW)), pl((-L, 0), (1, 0), tl, eave))]
        return lower + hip(Li, Wi, eave2, up, s, False)
    if kind == "butterfly":  # sides rise from a valley at the eaves
        return [(P((-L2, s), (L2, s), (L2, W2), (-L2, W2)), pl((0, s), (0, 1), rise / (Wd - s), eave)),
                (P((-L2, -W2), (L2, -W2), (L2, s), (-L2, s)), pl((0, s), (0, -1), rise / (Wd + s), eave))]
    if kind == "sawtooth":  # bays across, each rising to a step (where the glass goes)
        n = _bays(Wd, spec.spacing)
        bay = 2 * Wd / n
        ys = [-Wd + bay * k for k in range(n + 1)]
        out = []
        for k in range(n):
            y0 = -W2 if k == 0 else ys[k]
            y1 = W2 if k == n - 1 else ys[k + 1]
            out.append((P((-L2, y0), (L2, y0), (L2, y1), (-L2, y1)), pl((0, ys[k]), (0, 1), rise / bay, eave)))
        return out
    raise FaceError(f"There is no {kind} roof.")


def _layered(F: Polygon, O: Polygon, eave: float, thick: float, facets) -> Solid:
    """The roof slab over O: its underside on the *facets*' planes, sitting on the walls' top F at the eaves; the
    top is the underside raised by the slab's *thick*ness measured square to each slope."""
    top, bottom = [], [(F, (0.0, 0.0, eave))]
    strip = O.difference(F) if O is not F else None
    for p, (a, b, cc) in facets:
        part = p.intersection(O)
        if part.area > 1e-8:
            top.append((part, (a, b, cc + thick * math.sqrt(1.0 + a * a + b * b))))
        if strip is not None and not strip.is_empty:
            under = p.intersection(strip)
            if under.area > 1e-8:
                bottom.append((under, (a, b, cc)))
    return Solid.from_layers(O, top, bottom)


def _flat(F: Polygon, O: Polygon, eave: float, thick: float, parapet: float, ring_w: float) -> Solid:
    if parapet <= 0:
        return Solid.from_layers(O, [(O, (0.0, 0.0, eave + thick))], [(O, (0.0, 0.0, eave))])
    inner = F.buffer(-ring_w, join_style="mitre", mitre_limit=3.0)
    if inner.is_empty or inner.area < 1e-4:
        raise FaceError("The building is too small for a parapet that thick.")
    ring = F.difference(inner)
    return Solid.from_layers(F, [(ring, (0.0, 0.0, eave + thick + parapet)), (inner, (0.0, 0.0, eave + thick))],
                             [(F, (0.0, 0.0, eave))])


def _spire(spec: RoofSpec, F: Polygon, eave: float) -> RoofPiece:
    from .design_gothic import spire_roof_facets

    vals = {"sides": 8, "height": 10.0, **spec.extra}
    try:
        solid = Solid.from_facets(F, eave, spire_roof_facets(F, vals, eave))
    except ValueError as e:
        raise FaceError(str(e)) from e
    if not solid.is_closed():
        raise FaceError("That spire roof didn't come out whole on this building: try another number of sides.")
    resolved = replace(spec, pitch=None, rise=float(vals["height"]), overhang=0.0, extra=vals)
    return RoofPiece(resolved, solid, F, eave)


def _ridge_line(spec: RoofSpec, F: Polygon, eave: float):
    kind = spec.kind
    if kind not in RIDGED and kind != "shed" or spec.rise is None:
        return None
    c, a, b, L, Wd = _axes(F, spec.turn)
    s, rise, t = float(spec.shift), float(spec.rise), float(spec.thickness)

    def at(pts, z, slopes):
        z = z + t * math.sqrt(1.0 + max(slopes) ** 2)
        return np.array([(*(c + x * a + y * b), z) for x, y in pts])

    if kind == "shed":
        return at([(-L, Wd), (L, Wd)], eave + rise, [rise / (2 * Wd)])
    if kind == "butterfly":
        return at([(-L, s), (L, s)], eave, [rise / (Wd - s), rise / (Wd + s)])
    if kind == "pyramid":
        return at([(0.0, s)], eave + rise, [rise / (Wd - s), rise / (Wd + s), rise / L])
    if kind == "gable":
        return at([(-L, s), (L, s)], eave + rise, [rise / (Wd - s), rise / (Wd + s)])
    if kind == "gambrel":
        d = _lower_run(Wd)
        up = rise - math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[kind]))) * d
        return at([(-L, s), (L, s)], eave + rise, [up / (Wd - d - s), up / (Wd - d + s)])
    Lh, Wh, up = L, Wd, rise
    if kind == "mansard":
        d = _lower_run(Wd)
        Lh, Wh, up = L - d, Wd - d, rise - math.tan(math.radians(spec.extra.get("lower", LOWER_PITCH[kind]))) * d
    r = max(0.0, Lh - Wh)
    return at([(-r, s), (r, s)], eave + rise, [up / (Wh - s), up / (Wh + s), up / (Lh - r)])


# =========================================================================== face kinds
def face_kinds(solid: Solid, outline: Polygon, thickness: float) -> np.ndarray:
    """ROOF for each face of a roof piece, except vertical faces that stand on the walls' top outline (a gable
    triangle, a parapet's outer face) or are taller than max(0.5 m, 2 x thickness): those are WALL, so they take the
    walls' colour and texture."""
    out = np.full(len(solid.faces), ROOF, dtype=np.int8)
    edge = outline.boundary
    tall = max(0.5, 2.0 * float(thickness))
    normals = solid.normals()
    for f, face in enumerate(solid.faces):
        if abs(normals[f][2]) > 0.01:
            continue
        pts = solid.vertices[face[0]]
        if float(pts[:, 2].max() - pts[:, 2].min()) > tall:
            out[f] = WALL
        elif all(edge.distance(Point(x, y)) < 0.01 for x, y in pts[:, :2]):
            out[f] = WALL
    return out
