"""Google Earth files (KMZ / KML) brought into the design, at their place on the map.

* **3D models** (``<Model>`` placemarks: a COLLADA file with a longitude / latitude, a height, a heading and a scale,
  as SketchUp, Google Earth, ArcGIS, CityEngine and this app write them) come in as models, standing where the file
  says and turned to its heading.
* **Outlines** (``<Polygon>`` placemarks, with their holes) become buildings, as tall as the file's extruded height,
  else the height asked for. When the file has 3D models its outlines are left out: they are usually the same
  buildings (this app's own KMZ has both).
* **A placemark pin** (``<Point>``) with nothing else in the file says where the design is.

A design with no place yet takes the file's place. In a design already on the map the file's things go to their spots
in it, and a pin never moves it by itself: the window shows the new place to confirm (``Project.location_offer``).
"""
from __future__ import annotations

import math
import re
import shutil
import tempfile
import urllib.parse
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath
from xml.etree import ElementTree as ET

import numpy as np

KMZ_EXTS = (".kmz", ".kml")
KMZ_FILTER = "Google Earth (*.kmz *.kml)"


@dataclass
class KmlModel:
    name: str
    href: str  # the COLLADA file, relative to the KML
    lon: float
    lat: float
    alt: float = 0.0
    mode: str = "clampToGround"
    heading: float = 0.0  # degrees clockwise from north that the model's +Y points
    tilt: float = 0.0
    roll: float = 0.0
    scale: tuple = (1.0, 1.0, 1.0)
    aliases: dict = field(default_factory=dict)  # a picture the COLLADA file asks for -> the file in the KMZ


@dataclass
class KmlShape:
    name: str
    rings: list  # (n, 3) longitude, latitude, altitude: the outline, then its holes
    mode: str = "clampToGround"
    extrude: bool = False


@dataclass
class KmlPin:
    name: str
    lon: float
    lat: float
    alt: float = 0.0
    mode: str = "clampToGround"


@dataclass
class KmlFile:
    path: Path
    document: str  # the .kml read (in a KMZ, its name there)
    title: str = ""
    models: list = field(default_factory=list)
    shapes: list = field(default_factory=list)
    pins: list = field(default_factory=list)
    left_out: dict = field(default_factory=dict)  # what isn't brought in -> how many

    @property
    def empty(self) -> bool:
        return not (self.models or self.shapes or self.pins)

    def skip(self, what: str, n: int = 1):
        self.left_out[what] = self.left_out.get(what, 0) + n


@dataclass
class KmzResult:
    models: list  # ModelObjects added
    buildings: list  # Buildings added
    notes: list  # sentences: what was left out, or placed differently


# ---------------------------------------------------------------- reading the KML
def _tag(el) -> str:
    return el.tag.rsplit("}", 1)[-1] if isinstance(el.tag, str) else ""


def _kid(el, name):
    if el is None:
        return None
    return next((c for c in el if _tag(c) == name), None)


def _kids(el, name) -> list:
    return [] if el is None else [c for c in el if _tag(c) == name]


def _text(el, name, default: str = "") -> str:
    c = _kid(el, name)
    return c.text.strip() if c is not None and c.text else default


def _num(el, name, default: float = 0.0) -> float:
    try:
        v = float(_text(el, name, ""))
    except ValueError:
        return default
    return v if math.isfinite(v) else default


_MODES = {"relativetoground": "relativeToGround", "absolute": "absolute", "clamptoground": "clampToGround",
          "relativetoseafloor": "relativeToGround", "clamptoseafloor": "clampToGround"}


def _mode(el) -> str:
    """altitudeMode (or gx:altitudeMode) of a geometry; KML's default is clampToGround."""
    for c in el:
        if _tag(c) == "altitudeMode" and c.text:
            return _MODES.get(c.text.strip().lower(), "clampToGround")
    return "clampToGround"


def _coords(text: str) -> np.ndarray:
    """KML coordinates ("lon,lat[,alt] lon,lat[,alt] …") as an (n, 3) array; bad tuples are dropped."""
    pts = []
    for tok in re.sub(r"\s*,\s*", ",", text or "").split():
        try:
            p = [float(v) for v in tok.split(",")[:3]]
        except ValueError:
            continue
        if len(p) >= 2 and all(math.isfinite(v) for v in p) and -180 <= p[0] <= 180 and -90 <= p[1] <= 90:
            pts.append(p + [0.0] * (3 - len(p)))
    return np.array(pts, float).reshape(-1, 3)


def _geometry(g, name: str, kf: KmlFile):
    t = _tag(g)
    if t == "MultiGeometry":
        for c in g:
            _geometry(c, name, kf)
    elif t == "Polygon":
        ring = _kid(_kid(g, "outerBoundaryIs"), "LinearRing")
        outer = _coords(_text(ring, "coordinates"))
        if len(outer) < 3:
            kf.skip("broken outlines")
            return
        holes = [h for ib in _kids(g, "innerBoundaryIs") for lr in _kids(ib, "LinearRing")
                 if len(h := _coords(_text(lr, "coordinates"))) >= 3]
        kf.shapes.append(KmlShape(name, [outer] + holes, _mode(g), _text(g, "extrude").lower() in ("1", "true")))
    elif t == "Model":
        loc, ori, sc = _kid(g, "Location"), _kid(g, "Orientation"), _kid(g, "Scale")
        link = _kid(g, "Link")
        if link is None:
            link = _kid(g, "Url")  # KML 2.0
        href = _text(link, "href")
        lon, lat = _num(loc, "longitude", math.nan), _num(loc, "latitude", math.nan)
        if not href or not (-180 <= lon <= 180 and -90 <= lat <= 90):
            kf.skip("3D models with no file or place")
            return
        aliases = {}
        for a in _kids(_kid(g, "ResourceMap"), "Alias"):
            target, source = _text(a, "targetHref"), _text(a, "sourceHref")
            if target and source:
                aliases[target] = source
        scale = tuple((v if v != 0 else 1.0) for v in (_num(sc, k, 1.0) for k in "xyz"))
        kf.models.append(KmlModel(name, href, lon, lat, _num(loc, "altitude"), _mode(g), _num(ori, "heading"),
                                  _num(ori, "tilt"), _num(ori, "roll"), scale, aliases))
    elif t == "Point":
        p = _coords(_text(g, "coordinates"))
        if len(p):
            kf.pins.append(KmlPin(name, float(p[0, 0]), float(p[0, 1]), float(p[0, 2]), _mode(g)))
    elif t in ("LineString", "LinearRing", "Track", "MultiTrack"):
        kf.skip("lines")


def _walk(el, kf: KmlFile):
    for c in el:
        t = _tag(c)
        if t in ("Document", "Folder"):
            _walk(c, kf)
        elif t == "Placemark":
            name = _text(c, "name") or f"Placemark {len(kf.models) + len(kf.shapes) + len(kf.pins) + 1}"
            for g in c:
                _geometry(g, name, kf)
        elif t == "NetworkLink":
            kf.skip("network links (files on the web)")
        elif t in ("GroundOverlay", "ScreenOverlay", "PhotoOverlay"):
            kf.skip("pictures laid on the map")


def read_kml(path) -> KmlFile:
    """What a KMZ (a zip with a .kml in it) or a KML file holds. Raises ValueError with a sentence for the user."""
    path = Path(path)
    try:
        if zipfile.is_zipfile(path):
            with zipfile.ZipFile(path) as z:
                names = [n for n in z.namelist() if n.lower().endswith(".kml")]
                if not names:
                    raise ValueError(f"{path.name} has no KML document in it (a KMZ is a zip with a .kml inside).")
                top = [n for n in names if "/" not in n]
                document = "doc.kml" if "doc.kml" in names else (top or names)[0]  # as Google Earth picks it
                data = z.read(document)
        else:
            document, data = path.name, path.read_bytes()
    except (OSError, zipfile.BadZipFile) as e:
        raise ValueError(f"Could not read {path.name}: {e}") from e
    try:
        root = ET.fromstring(data)
    except ET.ParseError as e:
        raise ValueError(f"{path.name} is not a readable KML file ({e}).") from e
    if _tag(root) not in ("kml", "Document", "Folder", "Placemark"):
        raise ValueError(f"{path.name} is not a KML file.")
    kf = KmlFile(path=path, document=document)
    doc = root if _tag(root) == "Document" else _kid(root, "Document")
    kf.title = _text(doc, "name")
    _walk(_wrap(root), kf)
    return kf


def _wrap(root):
    """The root as a parent to walk: a lone Placemark / Document / Folder at the top is walked too."""
    if _tag(root) == "kml":
        return root
    holder = ET.Element("kml")
    holder.append(root)
    return holder


# ---------------------------------------------------------------- the models' files
def _unpack(kf: KmlFile, folder: Path):
    """(the folder the KML's links start from, the folder they must stay in, packed?). A KMZ is unpacked into
    *folder* (ZipFile.extract keeps every name inside it)."""
    if not zipfile.is_zipfile(kf.path):
        return kf.path.parent, kf.path.parent, False
    with zipfile.ZipFile(kf.path) as z:
        for info in z.infolist():
            if not info.is_dir() and not info.filename.lower().endswith(".kml"):
                z.extract(info, folder)
    return folder.joinpath(*PurePosixPath(kf.document).parent.parts), folder, True


def _inside(p: Path, root: Path) -> bool:
    try:
        p.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def _model_file(km: KmlModel, base: Path, root: Path, packed: bool) -> Path | None:
    href = km.href.strip()
    if re.match(r"^[a-z][a-z0-9+.-]+://", href, re.I):
        if not href.lower().startswith("file:"):
            return None  # on the web: not fetched
        href = urllib.parse.urlparse(href).path.lstrip("/")
        p = Path(urllib.parse.unquote(href))
    else:
        p = base / urllib.parse.unquote(href)
    if packed and not _inside(p, root):
        return None
    if not p.is_file():
        return None
    if packed:  # pictures the COLLADA file names differently from the files in the KMZ
        for target, source in km.aliases.items():
            dst, src = p.parent / urllib.parse.unquote(target), base / urllib.parse.unquote(source)
            if not dst.exists() and src.is_file() and _inside(dst, root) and _inside(src, root):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(src, dst)
    return p


def _model_parts(data, km: KmlModel, unit: float):
    """The model's parts in metres around the KML origin (Z up), with KML's scale; (parts, base centre)."""
    from .loaders import MeshPart

    s = np.array(km.scale, float) * unit
    off = np.asarray(data.offset, float)
    flip = float(np.prod(np.sign(s))) < 0  # a mirroring scale turns the faces inside out
    parts = [MeshPart(vertices=(np.asarray(p.vertices, float) + off) * s,
                      faces=np.asarray(p.faces, np.int64)[:, ::-1] if flip else np.asarray(p.faces, np.int64),
                      uv=p.uv, image=p.image, color=p.color, name=p.name or f"part{i}")
             for i, p in enumerate(data.parts) if len(p.faces)]
    allv = np.vstack([p.vertices for p in parts])
    lo, hi = allv.min(axis=0), allv.max(axis=0)
    base = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    for p in parts:
        p.vertices = p.vertices - base
    return parts, base


# ---------------------------------------------------------------- bringing it in
def _middle(prj) -> np.ndarray:
    """The middle of the design (x, y), or 0, 0 when there is nothing."""
    b = prj.scene_bounds()
    if b is not None:
        return (b[0][:2] + b[1][:2]) / 2.0
    xy = _data_xy(prj.data)
    return np.zeros(2) if xy is None else (xy.min(axis=0) + xy.max(axis=0)) / 2.0


def _data_xy(data):
    if data is None:
        return None
    pts = getattr(data, "points", None)
    if pts is None and hasattr(data, "combined"):
        pts = data.combined()[0]
    if pts is None or not len(pts):
        return None
    return np.asarray(pts[:: max(1, len(pts) // 200_000), :2], float)


def _bounds_xy(prj):
    b = prj.scene_bounds()
    xy = _data_xy(prj.data)
    los, his = [], []
    if b is not None:
        los.append(b[0][:2])
        his.append(b[1][:2])
    if xy is not None:
        los.append(xy.min(axis=0))
        his.append(xy.max(axis=0))
    return (np.min(los, axis=0), np.max(his, axis=0)) if los else None


def _footprint_en(loaded, shapes, lat0, lon0) -> np.ndarray:
    """East / north metres from (lat0, lon0) of the corners of everything the file brings, for room beside the
    design."""
    import pyproj

    aeqd = pyproj.Proj(proj="aeqd", lat_0=lat0, lon_0=lon0, datum="WGS84")
    from .geo import turn_xy

    pts = []
    for km, (parts, base) in loaded:
        e0, n0 = aeqd(km.lon, km.lat)
        v = np.vstack([p.vertices for p in parts]) + base
        for x in (v[:, 0].min(), v[:, 0].max()):
            for y in (v[:, 1].min(), v[:, 1].max()):
                e, n = turn_xy(x, y, km.heading)
                pts.append((e0 + e, n0 + n))
    for sh in shapes:
        e, n = aeqd(sh.rings[0][:, 0], sh.rings[0][:, 1])
        pts += list(zip(np.asarray(e), np.asarray(n)))
    return np.array(pts, float).reshape(-1, 2)


def _height(prj, mode: str, alt: float, x: float, y: float, z0: float) -> float:
    """The drawing's z of a KML height. *z0*: height above sea level of the drawing's z = 0."""
    if mode == "absolute":
        return alt - z0
    g = prj.ground_z((x, y))
    return g + alt if mode == "relativeToGround" else g


_ONE = {"lines": "line", "network links (files on the web)": "network link (a file on the web)",
        "pictures laid on the map": "picture laid on the map", "broken outlines": "broken outline",
        "3D models with no file or place": "3D model with no file or place"}


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def import_kmz(prj, path, height: float = 6.0) -> KmzResult:
    """Bring a KMZ / KML file into *prj* (one undo step when something is added). See the module's notes."""
    from shapely.geometry import Polygon
    from shapely.geometry.polygon import orient

    from .geo import GeoFrame, unturn_xy
    from .geodetect import _km, _put_at, location_putting
    from .loaders import PointCloud, declared_unit_scale, load_mesh
    from .outlines import Building
    from .project import MODEL_GAP, ModelObject, _translation

    path = Path(path)
    name = path.name
    if not path.is_file():
        raise ValueError(f"{name} was not found.")
    try:
        h0 = float(height)
    except (TypeError, ValueError):
        h0 = math.nan
    if not (math.isfinite(h0) and h0 > 0):
        raise ValueError("The height must be more than 0.")
    kf = read_kml(path)
    notes = []

    # 1. the models' surfaces (nothing in the design changes yet)
    loaded, unread = [], []
    if kf.models:
        with tempfile.TemporaryDirectory(prefix="pt_kmz_", ignore_cleanup_errors=True) as tmp:
            base_dir, root, packed = _unpack(kf, Path(tmp))
            for km in kf.models:
                f = _model_file(km, base_dir, root, packed)
                if f is None:
                    unread.append(f"{km.name} (its file {km.href} isn't in the KMZ)")
                    continue
                try:
                    data = load_mesh(f)  # COLLADA says which way is up; pictures are read into memory
                except Exception as e:
                    unread.append(f"{km.name} ({e})")
                    continue
                if isinstance(data, PointCloud) or not any(len(p.faces) for p in data.parts):
                    unread.append(f"{km.name} (no surfaces)")
                    continue
                loaded.append((km, _model_parts(data, km, declared_unit_scale(f) or 1.0)))
    if unread:
        notes.append(f"{_plural(len(unread), '3D model')} couldn't be read: {'; '.join(unread[:5])}")
    shapes = kf.shapes if not loaded else []
    if loaded and kf.shapes:
        notes.append(f"{_plural(len(kf.shapes), 'outline')} left out: the file's 3D models show the same buildings")
    if any(km.tilt or km.roll for km, _ in loaded):
        notes.append("Tilt and roll in the file were left out: the models stand upright")
    for what, n in kf.left_out.items():
        notes.append(f"Left out: {n:,} {_ONE.get(what, what) if n == 1 else what}")
    if not loaded and not shapes and not kf.pins:
        raise ValueError(f"{name} has no 3D models, outlines or placemarks to bring in"
                         + (f" ({'; '.join(notes)})" if notes else "") + ".")

    if not loaded and not shapes:  # 2a. a pin: where the design is
        pin = kf.pins[0]
        if len(kf.pins) > 1:
            notes.append(f"{len(kf.pins):,} placemarks in the file: the first, '{pin.name}', was used")
        mid = _middle(prj)
        loc = prj.location
        if not loc.is_set:
            prj.location = location_putting(mid, pin.lon, pin.lat, 0.0, pin.alt if pin.mode == "absolute" else 0.0)
            prj.location_note = (f"Placed on the map at the placemark '{pin.name}' from {name}: "
                                 f"{prj.location.describe()}")
        elif loc.epsg is None:  # never moved silently: the window shows it to confirm
            prj.location_offer = {"what": name, "pin": pin.name,
                                  "location": location_putting(mid, pin.lon, pin.lat, loc.north, loc.elevation)}
        else:
            lon, lat, _h = GeoFrame(loc, prj.offset).lonlat([[mid[0], mid[1], 0.0]])[0]
            prj.location_note = (f"The design is placed by its coordinate system ({loc.describe()}), so it stays: "
                                 f"the placemark '{pin.name}' in {name} is {_km(lat, lon, pin.lat, pin.lon):.1f} km "
                                 "from it")
        return KmzResult([], [], notes)

    # 2b. models and outlines
    prj.checkpoint()
    placed_before = prj.location.is_set
    if not placed_before:  # the design takes the file's place
        if loaded:
            km = loaded[0][0]
            lon0, lat0, north = km.lon, km.lat, km.heading
            elevation = km.alt if km.mode == "absolute" else 0.0
        else:
            outer = np.vstack([sh.rings[0] for sh in shapes])
            lon0, lat0 = (outer[:, :2].min(axis=0) + outer[:, :2].max(axis=0)) / 2.0
            north, elevation = 0.0, 0.0
        anchor = np.zeros(2)  # where the file's place goes in the drawing: the origin, or beside what is there
        have = _bounds_xy(prj)
        if have is not None:
            en = _footprint_en(loaded, shapes, lat0, lon0)
            x, y = unturn_xy(en[:, 0], en[:, 1], north)
            lo, hi = have
            anchor = np.array([hi[0] + MODEL_GAP - float(np.min(x)),
                               (lo[1] + hi[1]) / 2.0 - (float(np.min(y)) + float(np.max(y))) / 2.0])
        prj.location = location_putting(anchor, lon0, lat0, north, elevation)
    frame = GeoFrame(prj.location, prj.offset, prj.ground_z())
    z0 = float(frame.lonlat([[0.0, 0.0, 0.0]])[0][2])

    models, far = [], []
    for km, (parts, base) in loaded:
        m = ModelObject(id=prj._next_model_id(), name=prj._unique_model_name(km.name or Path(km.href).stem),
                        parts=parts, matrix=np.eye(4), layer=prj.current_layer, source=str(path.resolve()))
        x, y = (float(v) for v in frame.local_xy(km.lon, km.lat))
        z = _height(prj, km.mode, km.alt, x, y, z0) if math.isfinite(x) and math.isfinite(y) else 0.0
        if not _put_at(prj, m, km.lon, km.lat, km.heading, z, anchor=-base):
            sb = prj.scene_bounds()  # too far from the design to be the same site: beside it, as usual
            size = np.vstack([p.vertices for p in parts])
            w = float(size[:, 0].max() - size[:, 0].min())
            m.matrix = _translation(0.0, 0.0, 0.0) if sb is None else \
                _translation(float(sb[1][0]) + MODEL_GAP + w / 2, float(sb[0][1] + sb[1][1]) / 2, 0.0)
            far.append(km.name)
        prj.models.append(m)
        models.append(m)
    if far:
        notes.append(f"More than 20 km from the design, so put beside it: {', '.join(far[:5])}")

    buildings, flat = [], 0
    next_id = max((b.id for b in prj.buildings), default=0) + 1
    for sh in shapes:
        rings = []
        for r in sh.rings:
            x, y = frame.local_xy(r[:, 0], r[:, 1])
            rings.append(np.column_stack([np.asarray(x, float), np.asarray(y, float)]))
        if not np.all(np.isfinite(rings[0])):
            continue
        try:
            poly = Polygon(rings[0], [h for h in rings[1:] if np.all(np.isfinite(h))])
            if not poly.is_valid:
                poly = poly.buffer(0)
        except Exception:
            continue
        for p in (list(poly.geoms) if poly.geom_type == "MultiPolygon" else [poly]):
            if p.is_empty or p.area < 0.5:
                continue
            c = p.representative_point()
            base_z = prj.ground_z((c.x, c.y))
            top = None
            if sh.extrude and sh.mode != "clampToGround":
                a = float(np.max(sh.rings[0][:, 2]))
                top = a - z0 if sh.mode == "absolute" else base_z + a
                if top <= base_z + 0.05:
                    top = None
            if top is None:
                top, flat = base_z + h0, flat + 1
            buildings.append(Building(polygon=orient(p, 1.0), base_z=base_z, roof_z=top, id=next_id,
                                      name=sh.name, layer=prj.current_layer))
            next_id += 1
    if buildings:
        prj.buildings.extend(buildings)
        prj._rebuild()
    if flat:
        notes.append(f"{_plural(flat, 'outline')} had no height in the file: made {h0:g} m tall")

    what = ", ".join(t for t in (_plural(len(models) - len(far), "3D model") if len(models) > len(far) else "",
                                 _plural(len(buildings), "building") if buildings else "") if t)
    if not placed_before:
        prj.location_note = f"Placed on the map from {name}: {prj.location.describe()}"
    elif what:
        prj.location_note = f"From {name}: {what} placed where the file says on the map"
    return KmzResult(models, buildings, notes)
