"""IFC4 files (.ifc) for BIM programs, written here (no ifcopenshell, no Qt).

What is in the file: the project, its site (with its place on Earth when the design has one), one building, a storey
for each level of the design (one "Ground floor" when it has none), and in the storeys every building and placed model
of the design as an element of its own type with its real shape, colours and quantities.

* A plain block, holes and all, is an extruded outline (IfcExtrudedAreaSolid), which BIM programs can edit. One solid
  has one colour, the walls'. With *keep_colours* plain blocks are meshes too, walls and roof in their own colours.
* Anything else is a mesh (IfcTriangulatedFaceSet), one for each colour. Pictures become their average colour.
* The element type is the user's (``project.ifc_types``: {("building", id) or ("model", id): "IfcWall"}), else a
  guess from its name and proportions, else IfcBuildingElementProxy ("something of a building").
* Quantities: height, footprint, surface, and the volume only when the shape has no gaps.
* Rooms are spaces (IfcSpace); their walls and floors are walls and slabs.

The GUIDs come from ``project.ifc_seed``, so exporting the same design again gives its things the same GUIDs.
Coordinates are the design's own metres; the map conversion says where they are on Earth.
"""
from __future__ import annotations

import math
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from shapely.geometry import MultiPoint
from shapely.geometry.polygon import orient

from . import __version__
from . import export_nodes as en

PROXY = "IfcBuildingElementProxy"
# what the user picks from: class -> its name in the list
TYPES = {
    "IfcWall": "Wall",
    "IfcSlab": "Slab or floor",
    "IfcRoof": "Roof",
    "IfcColumn": "Column",
    "IfcBeam": "Beam",
    "IfcDoor": "Door",
    "IfcWindow": "Window",
    "IfcCurtainWall": "Curtain wall",
    "IfcStair": "Stair",
    "IfcRamp": "Ramp",
    "IfcRailing": "Railing",
    "IfcFooting": "Footing",
    "IfcPile": "Pile",
    "IfcCovering": "Covering (ceiling, cladding)",
    "IfcPlate": "Plate or panel",
    "IfcMember": "Member (brace, strut)",
    "IfcFurniture": "Furniture",
    "IfcGeographicElement": "Ground, tree or other outdoor thing",
    "IfcSpace": "Space or room",
    PROXY: "Other building element",
}
# what comes after the eight attributes every element has
_TAIL = {
    "IfcDoor": "{h},{w},.DOOR.,.NOTDEFINED.,$",
    "IfcWindow": "{h},{w},.WINDOW.,.NOTDEFINED.,$",
    "IfcPile": ".NOTDEFINED.,$",
}
# the standard quantity names each class has for (height, footprint, surface, volume); "" where it has none
_QTO = {
    "IfcWall": ("Qto_WallBaseQuantities", "Height", "GrossFootprintArea", "", "NetVolume"),
    "IfcSlab": ("Qto_SlabBaseQuantities", "Depth", "NetArea", "", "NetVolume"),
    "IfcColumn": ("Qto_ColumnBaseQuantities", "Length", "CrossSectionArea", "NetSurfaceArea", "NetVolume"),
    "IfcBeam": ("Qto_BeamBaseQuantities", "", "", "NetSurfaceArea", "NetVolume"),
    "IfcFooting": ("Qto_FootingBaseQuantities", "Height", "", "GrossSurfaceArea", "NetVolume"),
    "IfcRoof": ("Qto_RoofBaseQuantities", "", "ProjectedArea", "", ""),
    "IfcDoor": ("Qto_DoorBaseQuantities", "Height", "", "", ""),
    "IfcWindow": ("Qto_WindowBaseQuantities", "Height", "", "", ""),
    "IfcSpace": ("Qto_SpaceBaseQuantities", "Height", "NetFloorArea", "", "NetVolume"),
    PROXY: ("Qto_BuildingElementProxyQuantities", "", "", "NetSurfaceArea", "NetVolume"),
}
_WORDS = (("curtain wall", "IfcCurtainWall"), ("wall", "IfcWall"), ("slab", "IfcSlab"), ("roof", "IfcRoof"),
          ("column", "IfcColumn"), ("pillar", "IfcColumn"), ("beam", "IfcBeam"), ("door", "IfcDoor"),
          ("window", "IfcWindow"), ("stair", "IfcStair"), ("stairs", "IfcStair"), ("staircase", "IfcStair"),
          ("ramp", "IfcRamp"), ("railing", "IfcRailing"), ("handrail", "IfcRailing"), ("footing", "IfcFooting"),
          ("foundation", "IfcFooting"), ("pile", "IfcPile"), ("ceiling", "IfcCovering"), ("tree", "IfcGeographicElement"),
          ("trees", "IfcGeographicElement"), ("chair", "IfcFurniture"), ("table", "IfcFurniture"),
          ("sofa", "IfcFurniture"), ("bed", "IfcFurniture"), ("cabinet", "IfcFurniture"))


# =========================================================================== types
def set_types(project, keys, ifc_type: str | None) -> int:
    """Give the things in *keys* (("building", id), ("model", id)) the element type *ifc_type*; None: back to the
    guess. Returns how many changed."""
    if ifc_type is not None and ifc_type not in TYPES:
        raise ValueError(f"{ifc_type} is not an element type this can write.")
    types = dict(getattr(project, "ifc_types", None) or {})
    before = dict(types)
    for key in keys:
        key = (str(key[0]), int(key[1]))
        if ifc_type is None:
            types.pop(key, None)
        else:
            types[key] = ifc_type
    project.ifc_types = types
    return sum(before.get(k) != types.get(k) for k in set(before) | set(types))


def types_to_doc(types) -> list:
    """project.ifc_types for a project file."""
    return [[k[0], int(k[1]), v] for k, v in sorted((types or {}).items())]


def types_from_doc(rows) -> dict:
    out = {}
    for row in rows if isinstance(rows, list) else []:
        try:
            kind, i, t = row
            if kind in ("building", "model") and t in TYPES:
                out[kind, int(i)] = t
        except (TypeError, ValueError):
            continue
    return out


def _type_of_words(text: str) -> str | None:
    """The type a name ends in: "Front door 2" is a door, "Wall Street 9" is not a wall."""
    words = re.sub(r"[\W\d_]+", " ", str(text).lower()).strip()
    return next((t for w, t in _WORDS if words == w or words.endswith(" " + w)), None)


def guess_type(key, item, name: str = "", hint: str = "") -> str:
    """The element type a thing gets when the user has not chosen one."""
    if hint:
        return {"wall": "IfcWall", "slab": "IfcSlab"}.get(hint, PROXY)
    if key[0] == "model" and item is not None:
        source = str(getattr(item, "source", "") or "")
        if source.startswith(("sandbox:", "auto:terrain", "auto:trees", "map-photo:")):
            return "IfcGeographicElement"
        if source.startswith("design:"):  # design:door_panel, design:window_grid ...
            first = source[7:].split("_")[0]
            got = next((t for w, t in _WORDS if first == w), None)
            if got:
                return got
        return _type_of_words(name) or PROXY
    if key[0] == "building" and item is not None:
        got = _type_of_words(name) if getattr(item, "name", "") else None
        if got:
            return got
        if getattr(item, "solid", None) is None and getattr(item, "roof", None) is None:
            wide, long_ = _plan_size(np.asarray(item.polygon.exterior.coords)[:, :2])
            h = float(item.height)
            if h <= 0.6 and wide >= 1.0:
                return "IfcSlab"
            if long_ <= 1.0 and h >= 2.0 and h >= 3 * long_:
                return "IfcColumn"
            if wide <= 0.5 and long_ >= 3 * wide and h >= 1.5:
                return "IfcWall"
    return PROXY


def type_of(project, key, item=None, name: str = "", hint: str = "") -> str:
    """The user's type for this thing, else the guess."""
    chosen = (getattr(project, "ifc_types", None) or {}).get((key[0], key[1]))
    return chosen if chosen in TYPES else guess_type(key, item, name, hint)


def _plan_size(xy) -> tuple:
    """(narrow, long) sides in metres of the smallest turned box round points *xy*."""
    box = MultiPoint(np.asarray(xy, float)).minimum_rotated_rectangle
    if box.geom_type != "Polygon":
        return 0.0, float(getattr(box, "length", 0.0))
    c = np.asarray(box.exterior.coords)
    a, b = float(np.linalg.norm(c[1] - c[0])), float(np.linalg.norm(c[2] - c[1]))
    return min(a, b), max(a, b)


# =========================================================================== STEP text
def text(s) -> str:
    """A STEP string: quotes doubled, anything that is not plain ASCII as \\X2\\ or \\X4\\ codes."""
    out, wide, huge = [], [], []

    def flush():
        if wide:
            out.append("\\X2\\" + "".join(wide) + "\\X0\\")
            wide.clear()
        if huge:
            out.append("\\X4\\" + "".join(huge) + "\\X0\\")
            huge.clear()

    for ch in str(s):
        c = ord(ch)
        if 0xD800 <= c <= 0xDFFF:
            c = 0xFFFD  # half a character: shown as unknown
        if 32 <= c < 127:
            flush()
            out.append("''" if ch == "'" else "\\\\" if ch == "\\" else ch)
        elif c > 0xFFFF:
            if wide:
                flush()
            huge.append(f"{c:08X}")
        else:
            if huge:
                flush()
            wide.append(f"{c:04X}")
    flush()
    return "'" + "".join(out) + "'"


def _opt(s) -> str:
    return text(s) if str(s or "").strip() else "$"


def real(x) -> str:
    """A STEP real: always with a point, micrometres kept."""
    x = float(x)
    if not math.isfinite(x):
        raise ValueError("A coordinate of the design is not a number.")
    s = f"{x:.6f}".rstrip("0")
    return "0." if s in ("-0.", "0.") else s


_B64 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"


def guid(u: uuid.UUID) -> str:
    """The 22 characters IFC writes a 128-bit id as."""
    n, out = u.int, []
    for _ in range(22):
        out.append(_B64[n & 63])
        n >>= 6
    return "".join(reversed(out))


class _Step:
    """The numbered lines of the file's data part."""

    def __init__(self, seed: uuid.UUID):
        self.lines: list = []
        self.seed = seed
        self._same: dict = {}
        self.owner = "$"

    def add(self, kind: str, args: str) -> str:
        self.lines.append(f"#{len(self.lines) + 1}={kind.upper()}({args});")
        return f"#{len(self.lines)}"

    def once(self, kind: str, args: str) -> str:
        """add, or the line that says just this already."""
        key = (kind, args)
        if key not in self._same:
            self._same[key] = self.add(kind, args)
        return self._same[key]

    def root(self, kind: str, what: str, rest: str) -> str:
        """An entity with a GUID; *what* names it within the design, so the GUID is the same the next time."""
        return self.add(kind, f"'{guid(uuid.uuid5(self.seed, what))}',{self.owner},{rest}")

    def point(self, p) -> str:
        return self.once("IfcCartesianPoint", "(" + ",".join(real(c) for c in p) + ")")

    def direction(self, d) -> str:
        return self.once("IfcDirection", "(" + ",".join(real(c) for c in d) + ")")

    def axes(self, p=(0.0, 0.0, 0.0)) -> str:
        return self.once("IfcAxis2Placement3D", f"{self.point(p)},$,$")

    def placement(self, parent: str, p) -> str:
        return self.add("IfcLocalPlacement", f"{parent},{self.axes(p)}")


def _refs(ids) -> str:
    return "(" + ",".join(ids) + ")"


def _angle(deg: float) -> str:
    """IfcCompoundPlaneAngleMeasure: degrees, minutes, seconds, millionths of a second, all with the same sign."""
    sign = -1 if deg < 0 else 1
    n = int(round(abs(float(deg)) * 3600 * 1_000_000))
    n, micro = divmod(n, 1_000_000)
    n, s = divmod(n, 60)
    d, m = divmod(n, 60)
    return "(" + ",".join(str(sign * v) for v in (d, m, s, micro)) + ")"


# =========================================================================== the file
def _seed(project) -> uuid.UUID:
    try:
        return uuid.UUID(str(getattr(project, "ifc_seed", "") or ""))
    except ValueError:
        project.ifc_seed = str(uuid.uuid4())
        return uuid.UUID(project.ifc_seed)


def _uncut(b, node) -> bool:
    """Whether *node* has just the building's own faces: no doors or windows cut in by components."""
    from .outlines import _building_block

    return sum(len(p.faces) for p in node.pieces) == len(en.clean(*_building_block(b)[:2])[1])


def _plain_block(b, node) -> bool:
    """Whether building *b* is just its outline pulled up."""
    return (b is not None and b.solid is None and getattr(b, "roof", None) is None and b.polygon.is_valid
            and float(b.height) > 0 and _uncut(b, node))


class _Writer:
    def __init__(self, project, keep_colours: bool = False):
        self.project, self.keep_colours = project, keep_colours
        self.s = _Step(_seed(project))
        self.counts: dict = {}
        self.contents: dict = {}  # storey index -> element lines
        self.spaces: dict = {}
        self.by_material: dict = {}

    # ---------------------------------------------------------------- the frame: units, place, storeys
    def frame(self) -> None:
        s, prj = self.s, self.project
        person = s.add("IfcPerson", "'user',$,$,$,$,$,$,$")
        org = s.add("IfcOrganization", "$,'PostTerra',$,$,$")
        who = s.add("IfcPersonAndOrganization", f"{person},{org},$")
        app = s.add("IfcApplication", f"{org},{text(__version__)},'PostTerra SketchMapper','PostTerraSketchMapper'")
        s.owner = s.add("IfcOwnerHistory", f"{who},{app},$,.NOCHANGE.,$,$,$,"
                                           f"{int(datetime.now(timezone.utc).timestamp())}")
        units = [s.add("IfcSIUnit", f"*,.{kind}.,$,.{name}.") for kind, name in (
            ("LENGTHUNIT", "METRE"), ("AREAUNIT", "SQUARE_METRE"), ("VOLUMEUNIT", "CUBIC_METRE"),
            ("PLANEANGLEUNIT", "RADIAN"))]
        unit_set = s.add("IfcUnitAssignment", _refs(units))
        place = self._place()
        north = s.direction(place["north"]) if place else "$"
        ctx = s.add("IfcGeometricRepresentationContext", f"$,'Model',3,1.E-5,{s.axes()},{north}")
        self.body = s.add("IfcGeometricRepresentationSubContext", f"'Body','Model',*,*,*,*,{ctx},$,.MODEL_VIEW.,$")
        title = prj.title or prj.display_title or "Design"
        proj = s.root("IfcProject", "project", f"{text(title)},{_opt(prj.description)},$,$,$,({ctx}),{unit_set}")
        if place:
            crs = s.add("IfcProjectedCRS", f"{text(place['crs'])},{_opt(place['crs_name'])},$,$,$,$,{units[0]}")
            s.add("IfcMapConversion", f"{ctx},{crs},{real(place['e'])},{real(place['n'])},{real(place['h'])},"
                                      f"{real(place['x'][0])},{real(place['x'][1])},{place['scale']:.9f}")
        lat = _angle(place["lat"]) if place else "$"
        lon = _angle(place["lon"]) if place else "$"
        note = ""
        if not place and any(abs(float(v)) > 1e-9 for v in prj.offset):
            note = "The design's 0,0,0 is at {:.3f}, {:.3f}, {:.3f} of the file it came from".format(*prj.offset)
        self.site_at = s.placement("$", (0, 0, 0))
        site = s.root("IfcSite", "site", f"'Site',{_opt(note)},$,{self.site_at},$,$,.ELEMENT.,{lat},{lon},"
                                         f"{real(place['h']) if place else '$'},$,$")
        at = s.placement(self.site_at, (0, 0, 0))
        building = s.root("IfcBuilding", "building", f"{text(title)},$,$,{at},$,$,.ELEMENT.,$,$,$")
        s.root("IfcRelAggregates", "project-site", f"$,$,{proj},({site})")
        s.root("IfcRelAggregates", "site-building", f"$,$,{site},({building})")
        self.storeys = []  # (line, placement, elevation, Storey or None)
        levels = [(st.name, float(st.elevation), st) for st in
                  sorted(prj.storeys, key=lambda st: (float(st.elevation), st.id))]
        if not levels:
            levels = [("Ground floor", float(prj.base_ground_z()) if prj.buildings else 0.0, None)]
        for i, (name, z, st) in enumerate(levels):
            at_st = s.placement(at, (0, 0, z))
            line = s.root("IfcBuildingStorey", f"storey {st.id if st is not None else 'ground'}",
                          f"{text(name)},$,$,{at_st},$,$,.ELEMENT.,{real(z)}")
            self.storeys.append((line, at_st, z, st))
        s.root("IfcRelAggregates", "building-storeys", f"$,$,{building},{_refs([x[0] for x in self.storeys])}")

    def _place(self) -> dict | None:
        """Where the design's 0,0,0 is on Earth and which way its axes point, or None."""
        if not self.project.location.is_set:
            return None
        f = self.project.geo_frame()
        o, x = f.projected([[0, 0, 0], [100, 0, 0]])
        lon, lat, h = f.lonlat([[0, 0, 0]])[0]
        if not np.isfinite([*o, *x, lon, lat, h]).all():
            raise ValueError("The design's location doesn't fit its map system: check Location on Earth.")
        d = (x - o)[:2]
        size = float(np.hypot(*d))
        az = math.radians(f.north_azimuth((0.0, 0.0)))  # the drawing's +Y, clockwise from true north
        return {"e": o[0], "n": o[1], "h": h, "x": d / size, "scale": size / 100.0, "lat": lat, "lon": lon,
                "crs": f"EPSG:{f.epsg}", "crs_name": f.crs.name, "north": (-math.sin(az), math.cos(az))}

    def _storey_of(self, node, zmin: float) -> int:
        sid = getattr(node.item, "storey_id", None) if node.key[0] == "building" else None
        if sid is not None:
            for i, st in enumerate(self.storeys):
                if st[3] is not None and st[3].id == sid:
                    return i
        return max((i for i, st in enumerate(self.storeys) if st[2] <= zmin + 0.25), default=0)

    # ---------------------------------------------------------------- looks
    def style(self, rgb, opacity: float, item: str) -> None:
        s = self.s
        colour = s.once("IfcColourRgb", "$," + ",".join(f"{c / 255.0:.6f}" for c in rgb))
        look = s.once("IfcSurfaceStyleRendering", f"{colour},{1.0 - opacity:.4f},$,$,$,$,$,$,.NOTDEFINED.")
        name = "Colour {:02X}{:02X}{:02X}".format(*rgb)
        surf = s.once("IfcSurfaceStyle", f"{text(name)},.BOTH.,({look})")
        s.add("IfcStyledItem", f"{item},({surf}),$")

    @staticmethod
    def _look(piece) -> tuple:
        """(rgb, opacity) of a piece: a picture's average colour, as the other formats without pictures have it."""
        from .export import SceneObject, base_rgba

        o = SceneObject("", piece.vertices, piece.faces, piece.uv, piece.image, piece.color, piece.opacity)
        r, g, b, _a = base_rgba(o)
        return (r, g, b), round(piece.opacity, 3)

    # ---------------------------------------------------------------- shapes
    def _loop(self, ring, origin) -> str:
        pts = [self.s.point((x - origin[0], y - origin[1])) for x, y in np.asarray(ring.coords)[:-1, :2]]
        return self.s.add("IfcPolyline", _refs(pts + pts[:1]))

    def extruded(self, polygon, height: float, origin) -> str:
        """*polygon*, holes and all, pulled up *height* metres from the element's own zero."""
        s = self.s
        poly = orient(polygon, 1.0)
        outer = self._loop(poly.exterior, origin)
        if poly.interiors:
            holes = _refs([self._loop(r, origin) for r in poly.interiors])
            profile = s.add("IfcArbitraryProfileDefWithVoids", f".AREA.,$,{outer},{holes}")
        else:
            profile = s.add("IfcArbitraryClosedProfileDef", f".AREA.,$,{outer}")
        return s.add("IfcExtrudedAreaSolid", f"{profile},{s.axes()},{s.direction((0, 0, 1))},{real(height)}")

    def meshes(self, node, origin, closed: bool) -> list:
        """One IfcTriangulatedFaceSet for each colour of *node*."""
        looks: dict = {}
        for p in node.pieces:
            looks.setdefault(self._look(p), []).append(p)
        out = []
        for (rgb, opacity), pieces in looks.items():
            V, F = en.welded(*en.Node(node.key, "", pieces).mesh())
            if not len(F):
                continue
            V = V - origin
            points = self.s.add("IfcCartesianPointList3D", "((" + "),(".join(
                ",".join(map(real, p)) for p in V.tolist()) + "))")
            index = "((" + "),(".join(f"{a},{b},{c}" for a, b, c in (F + 1).tolist()) + "))"
            whole = ".T." if closed and len(looks) == 1 else ".F."
            item = self.s.add("IfcTriangulatedFaceSet", f"{points},$,{whole},{index},$")
            self.style(rgb, opacity, item)
            out.append(item)
        return out

    # ---------------------------------------------------------------- elements
    def node(self, node) -> None:
        V, F = node.mesh()
        if not len(F):
            return
        b = node.item if node.key[0] == "building" else None
        lo, hi = V.min(axis=0), V.max(axis=0)
        kind = type_of(self.project, node.key, node.item, node.name, node.hint)
        plain = _plain_block(b, node)
        W, G = en.welded(V, F)
        closed = en.is_closed(G)
        vol = abs(en.volume(W, G)) if closed else None
        if plain:
            vol = float(b.polygon.area * b.height)
        elif vol is None and b is not None:  # its faces meet part way along each other's sides: ask the solid
            from .roofs import whole

            if whole(b).is_closed() and _uncut(b, node):
                vol = abs(whole(b).volume())
        narrow, long_ = _plan_size(V[:, :2])
        foot = float(b.polygon.area) if b is not None else None
        if node.key[0] == "room":
            foot = vol / float(hi[2] - lo[2]) if vol and hi[2] > lo[2] else None
        origin = np.array([round((lo[0] + hi[0]) / 2, 3), round((lo[1] + hi[1]) / 2, 3), lo[2]])
        if plain and not self.keep_colours:
            origin[2] = float(b.base_z)
            item = self.extruded(b.polygon, float(b.height), origin)
            wall = next((p for p in node.pieces if p.name.startswith("walls")), node.pieces[0])
            self.style(*self._look(wall), item)
            shapes, rep = [item], "SweptSolid"
        else:
            shapes, rep = self.meshes(node, origin, closed), "Tessellation"
        if not shapes:
            return
        sizes = {"height": float(hi[2] - lo[2]), "foot": foot, "surface": en.area(V, F), "volume": vol,
                 "narrow": narrow, "long": long_}
        layer = getattr(node.item, "layer", "") if node.key[0] in ("building", "model") else ""
        line = self.element(kind, f"{node.key[0]} {node.key[1]}", node.name, origin, shapes, rep,
                            self._storey_of(node, float(lo[2])), sizes, layer)
        if b is not None and kind != "IfcSpace":
            over = self.project.building_textures.get(b.id, {}).get("walls") or self.project.textures.get("walls")
            name = (getattr(over, "name", "") or "Picture") if over is not None else "Plain colour"
            self.by_material.setdefault(name, []).append(line)

    def element(self, kind, what, name, origin, shapes, rep, storey, sizes, layer="") -> str:
        s = self.s
        shape = s.add("IfcShapeRepresentation", f"{self.body},'Body','{rep}',{_refs(shapes)}")
        product = s.add("IfcProductDefinitionShape", f"$,$,({shape})")
        _line, at_storey, z, _st = self.storeys[storey]
        at = s.placement(at_storey, (origin[0], origin[1], origin[2] - z))
        h, w = real(max(sizes["height"], 1e-6)), real(max(sizes["long"], 1e-6))
        head = f"{text(name)},$,$,{at},{product}"
        if kind == "IfcSpace":
            line = s.root(kind, what, f"{head},{text(name)},.ELEMENT.,.SPACE.,$")
            self.spaces.setdefault(storey, []).append(line)
        else:
            tail = _TAIL.get(kind, ".TERRAIN." if kind == "IfcGeographicElement" and "terrain" in name.lower()
                             else ".NOTDEFINED.").format(h=h, w=w)
            line = s.root(kind, what, f"{head},{text(what)},{tail}")
            self.contents.setdefault(storey, []).append(line)
        self.counts[kind] = self.counts.get(kind, 0) + 1
        self._quantities(kind, what, line, sizes, layer)
        return line

    def _quantities(self, kind, what, line, sizes, layer) -> None:
        s = self.s

        def quantity(q, name, value):
            return s.add(f"IfcQuantity{q}", f"{text(name)},$,$,{real(value)},$")

        rows = [("Length", "height"), ("Area", "foot"), ("Area", "surface"), ("Volume", "volume")]
        qto, *names = _QTO.get(kind, ("", "", "", "", ""))
        standard = [quantity(q, n, sizes[k]) for n, (q, k) in zip(names, rows) if n and sizes[k] is not None]
        if kind == "IfcWall":
            standard += [quantity("Length", "Length", sizes["long"]), quantity("Length", "Width", sizes["narrow"])]
        elif kind in ("IfcDoor", "IfcWindow"):
            standard.append(quantity("Length", "Width", sizes["long"]))
        elif kind == "IfcBeam":
            standard.append(quantity("Length", "Length", sizes["long"]))
        own = [quantity(q, n, sizes[k]) for n, (q, k) in
               zip(("Height", "FootprintArea", "SurfaceArea", "Volume"), rows) if sizes[k] is not None]
        for name, got in ((qto, standard), ("PostTerra_Quantities", own)):
            if name and got:
                q = s.root("IfcElementQuantity", f"{what} {name}", f"{text(name)},$,$,{_refs(got)}")
                s.root("IfcRelDefinesByProperties", f"{what} has {name}", f"$,$,({line}),{q}")
        if layer:
            tag = s.add("IfcPropertySingleValue", f"'Tag',$,IFCLABEL({text(layer)}),$")
            p = s.root("IfcPropertySet", f"{what} properties", f"'PostTerra_Element',$,({tag})")
            s.root("IfcRelDefinesByProperties", f"{what} has properties", f"$,$,({line}),{p}")

    def rooms(self) -> None:
        """Each room as a space: its inside, from floor to ceiling."""
        from shapely.geometry import Polygon

        hidden = {lay.name for lay in self.project.layers if not lay.visible}
        for r in getattr(self.project, "rooms", None) or []:
            poly = Polygon(r.to_world(r.inside()))
            st = next((x[3] for x in self.storeys if x[3] is not None
                       and abs(x[2] - float(r.base_z)) <= 0.25), None)
            if r.layer in hidden or (st is not None and not st.visible) or not poly.is_valid or poly.area <= 0:
                continue
            c = poly.centroid
            origin = np.array([round(c.x, 3), round(c.y, 3), float(r.base_z)])
            narrow, long_ = _plan_size(np.asarray(poly.exterior.coords)[:, :2])
            h = float(r.height)
            sizes = {"height": h, "foot": poly.area, "surface": 2 * poly.area + poly.length * h,
                     "volume": poly.area * h, "narrow": narrow, "long": long_}
            item = self.extruded(poly, h, origin)
            storey = max((i for i, x in enumerate(self.storeys) if x[2] <= float(r.base_z) + 0.25), default=0)
            self.element("IfcSpace", f"space {r.id}", r.name or f"Room {r.id}", origin, [item], "SweptSolid", storey,
                         sizes)

    def finish(self) -> None:
        s = self.s
        for i, lines in sorted(self.contents.items()):
            s.root("IfcRelContainedInSpatialStructure", f"in storey {i}", f"$,$,{_refs(lines)},{self.storeys[i][0]}")
        for i, lines in sorted(self.spaces.items()):
            s.root("IfcRelAggregates", f"spaces of storey {i}", f"$,$,{self.storeys[i][0]},{_refs(lines)}")
        for name, lines in sorted(self.by_material.items()):
            m = s.add("IfcMaterial", f"{text(name)},$,$")
            s.root("IfcRelAssociatesMaterial", f"material {name}", f"$,$,{_refs(lines)},{m}")


def export_ifc(project, path, keep_colours: bool = False) -> dict:
    """Write the design as an IFC4 file. Returns {element class: how many}. *keep_colours*: plain blocks as meshes,
    with the roof in its own colour."""
    nodes = en.scene_nodes(project, stickers=False)
    if not nodes:
        raise ValueError("There is nothing to export yet: draw a building or place a model first.")
    w = _Writer(project, keep_colours)
    w.frame()
    for n in nodes:
        w.node(n)
    w.rooms()
    if not w.counts:
        raise ValueError("Nothing in the design has a shape that can be exported.")
    w.finish()
    path = Path(path)
    now = datetime.now().replace(microsecond=0).isoformat()
    head = ["ISO-10303-21;", "HEADER;", "FILE_DESCRIPTION(('ViewDefinition [DesignTransferView_V1.0]'),'2;1');",
            f"FILE_NAME({text(path.name)},'{now}',(''),(''),'PostTerra SketchMapper {__version__}',"
            "'PostTerra SketchMapper','');", "FILE_SCHEMA(('IFC4'));", "ENDSEC;", "DATA;"]
    en.write_whole(path, ("\n".join(head + w.s.lines + ["ENDSEC;", "END-ISO-10303-21;"]) + "\n").encode("ascii"))
    return dict(w.counts)
