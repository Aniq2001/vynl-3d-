"""Where an opened or imported file is on Earth, found from the file itself (no typing).

**Sure** (the place is kept by itself, and the window says what was found):

* the coordinate system a LAS/LAZ file names (loaders.py);
* a ``.prj`` / ``.wkt`` file beside the file (Esri or OGC WKT, as ArcGIS, Agisoft Metashape, Pix4D and PostTerra
  CloudMapper write it);
* ``metadata.xml`` from Bentley ContextCapture / iTwin Capture in the file's folder or a folder above. Its SRS and
  SRSOrigin (the file's coordinates are added to it) can also be ``ENU:lat,lon``;
* ``<name>_offset.xyz`` (Pix4D): a shift to add to the file's coordinates;
* SketchUp's Add Location (skp_native.geo_location).

**A guess** (shown on the map for the user to confirm): real-world coordinates with no system named. Every EPSG system
pyproj knows near a *hint* place (where the user worked before) is tried. Those that put the file within a few hundred
kilometres of the hint are offered, nearest first, with WGS 84 / UTM ahead of the others.

An imported model with its own place goes to its real spot in a scene that is already on Earth, or lined up with a scan
when both have real-world coordinates.
"""
from __future__ import annotations

import json
import math
import re
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geo import GeoFrame, Location, LocationError, check_epsg

REAL = 1.0  # an offset bigger than this (metres) means real-world coordinates (loaders shift big ones near 0, 0)
SAME_SCENE_KM = 20.0  # a model whose own coordinates put it further than this from the scene is not moved there
EARTH_RADII = (6.30e6, 6.42e6)  # metres from the Earth's centre of anything on the ground (EPSG:4978 coordinates)
ELLIPSOID_NOTE = "heights above the WGS 84 ellipsoid, not sea level"


@dataclass
class FileGeo:
    """What a file says about its place."""

    epsg: int | None = None  # the coordinate system of the file's coordinates
    origin: np.ndarray = field(default_factory=lambda: np.zeros(3))  # added to the file's coordinates
    lat: float | None = None  # or: the file's (0, 0) is here, x east, y north (ENU)
    lon: float | None = None
    elevation: float | None = None  # height above sea level of the file's z = 0, when known
    how: str = ""  # where it was found, for the note

    @property
    def placed(self) -> bool:
        return self.epsg is not None or self.lat is not None


def has_real_coordinates(offset) -> bool:
    return bool(np.any(np.abs(np.asarray(offset, float)[:2]) > REAL))


# ---------------------------------------------------------------- reading what files say
def epsg_from_text(text: str) -> int | None:
    """The EPSG code of a projected system in metres from "EPSG:32649", "32649+5773", Esri / OGC WKT or PROJJSON;
    None when it names none (or one in degrees or feet)."""
    t = (text or "").strip().lstrip("﻿")
    if not t:
        return None
    m = re.fullmatch(r"(?:EPSG\s*:\s*)?(\d{4,6})(?:\s*\+\s*\d+)?", t, re.I)
    try:
        if m:
            return check_epsg(int(m.group(1)))
        import pyproj

        crs = pyproj.CRS.from_user_input(t)
        if crs.is_compound:  # horizontal + vertical: keep the horizontal part
            crs = next((c for c in crs.sub_crs_list if c.is_projected), crs)
        code = crs.to_epsg(min_confidence=70) if crs.is_projected else None
        return check_epsg(code) if code else None
    except (LocationError, ValueError, TypeError, ImportError):
        return None
    except Exception:  # pyproj.exceptions.CRSError and friends: not a system
        return None


def _read_small(path: Path, most: int = 1_000_000) -> str | None:
    try:
        if path.is_file() and path.stat().st_size <= most:
            return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        pass
    return None


def _numbers(text: str) -> list[float]:
    return [float(v) for v in re.findall(r"[-+]?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?", text or "")]


def _context_capture(folder: Path) -> FileGeo | None:
    """ContextCapture's metadata.xml: <SRS>EPSG:32649</SRS> (or ENU:lat,lon or WKT), <SRSOrigin>x,y,z</SRSOrigin>."""
    text = _read_small(folder / "metadata.xml")
    if not text or "<SRS>" not in text:
        return None
    srs = re.search(r"<SRS>(.*?)</SRS>", text, re.S)
    origin = re.search(r"<SRSOrigin>(.*?)</SRSOrigin>", text, re.S)
    g = FileGeo(how=f"{folder.name}/metadata.xml" if folder.name else "metadata.xml")
    nums = _numbers(origin.group(1)) if origin else []
    if len(nums) >= 2:
        g.origin = np.array((nums + [0.0])[:3], float)
    value = srs.group(1).strip() if srs else ""
    enu = re.fullmatch(r"ENU\s*:\s*([-+]?\d+(?:\.\d+)?)\s*,\s*([-+]?\d+(?:\.\d+)?)", value, re.I)
    if enu:
        g.lat, g.lon = float(enu.group(1)), float(enu.group(2))
    else:
        g.epsg = epsg_from_text(value)
    return g if g.placed else None


def file_geo(path) -> FileGeo | None:
    """What the files beside *path* say about its place (None when nothing does)."""
    p = Path(path)
    g = FileGeo()
    for side in (p.with_suffix(".prj"), p.with_name(p.name + ".prj"), p.with_suffix(".wkt")):
        code = epsg_from_text(_read_small(side) or "")
        if code:
            g.epsg, g.how = code, f"{side.name} beside it"
            break
    for side in (p.with_name(p.stem + "_offset.xyz"), p.with_name(p.stem + ".offset.xyz"),
                 p.with_name(p.stem + "_offset.txt")):
        nums = _numbers(_read_small(side) or "")
        if len(nums) >= 2:
            g.origin = np.array((nums + [0.0])[:3], float)
            g.how = (g.how + " and " if g.how else "") + f"{side.name} (a shift)"
            break
    if not g.placed:
        for folder in list(p.parents)[:3]:
            cc = _context_capture(folder)
            if cc is not None:
                if np.any(g.origin):  # a shift file beside it adds to ContextCapture's origin
                    cc.origin = cc.origin + g.origin
                return cc
    return g if g.placed else None


def says_z_up(path) -> bool:
    """Georeferenced mesh exports (a .prj, an offset file or ContextCapture metadata beside them) are Z up."""
    return Path(path).suffix.lower() in (".obj", ".ply", ".stl", ".off") and file_geo(path) is not None


# ---------------------------------------------------------------- glTF in Earth-centred coordinates (3D Tiles)
def gltf_json(path) -> dict | None:
    """The JSON of a .gltf file, or of a .glb (binary glTF 1 or 2), without its buffers; None when unreadable."""
    path = Path(path)
    try:
        if path.suffix.lower() == ".gltf":
            if path.stat().st_size > 512 * 2 ** 20:
                return None
            return json.loads(path.read_text(encoding="utf-8", errors="replace"))
        with open(path, "rb") as fh:
            head = fh.read(20)
            if len(head) < 20 or head[:4] != b"glTF":
                return None
            version = struct.unpack("<I", head[4:8])[0]
            size, kind = struct.unpack("<II", head[12:20])  # glTF 2: JSON chunk; glTF 1: content length, format 0
            if (version == 2 and kind != 0x4E4F534A) or (version == 1 and kind != 0) or size > 256 * 2 ** 20:
                return None
            return json.loads(fh.read(size).decode("utf-8", errors="replace"))
    except (OSError, ValueError, struct.error):
        return None


def _rtc(doc) -> np.ndarray | None:
    ext = doc.get("extensions") if isinstance(doc, dict) else None
    rtc = ext.get("CESIUM_RTC") if isinstance(ext, dict) else None
    c = rtc.get("center") if isinstance(rtc, dict) else None
    try:
        c = np.asarray(c, float).reshape(3)
    except (TypeError, ValueError):
        return None
    return c if np.all(np.isfinite(c)) else None


def rtc_centre(path) -> np.ndarray | None:
    """The CESIUM_RTC centre of a glTF file: the Earth-centred point (EPSG:4978, metres) its positions are from."""
    if Path(path).suffix.lower() not in (".gltf", ".glb"):
        return None
    return _rtc(gltf_json(path))


def _on_the_ground(p) -> bool:
    return EARTH_RADII[0] <= float(np.linalg.norm(np.asarray(p, float)[:3])) <= EARTH_RADII[1]


def _enu_rotation(lat: float, lon: float) -> np.ndarray:
    """Rows: east, north and up (the ellipsoid's normal) at (lat, lon), in Earth-centred axes."""
    la, lo = math.radians(lat), math.radians(lon)
    return np.array([[-math.sin(lo), math.cos(lo), 0.0],
                     [-math.sin(la) * math.cos(lo), -math.sin(la) * math.sin(lo), math.cos(la)],
                     [math.cos(la) * math.cos(lo), math.cos(la) * math.sin(lo), math.sin(la)]])


def to_local_enu(path, parts) -> dict | None:
    """For a glTF in Earth-centred coordinates, loaded Y up -> Z up as Cesium does (the CESIUM_RTC centre added, or
    positions that are EPSG:4978 themselves): turn the parts' vertices, in place, into east / north / up metres
    around the middle of the model, and say where that middle is: {lat, lon, h (above the ellipsoid), how}.
    None (and nothing changed) for any other model."""
    import pyproj

    c = rtc_centre(path)
    how = "its CESIUM_RTC centre" if c is not None else "its Earth-centred coordinates"
    c = np.zeros(3) if c is None else c
    pts = [np.asarray(p.vertices, float) for p in parts if len(p.vertices)]
    if not pts:
        return None
    lo = np.min([v.min(axis=0) for v in pts], axis=0)
    hi = np.max([v.max(axis=0) for v in pts], axis=0)
    mid = c + (lo + hi) / 2.0
    if not _on_the_ground(mid) or float(np.linalg.norm(hi - lo)) > 200_000.0:
        return None  # not on the Earth's surface, or no single site
    lon, lat, h = pyproj.Transformer.from_crs(4978, 4979, always_xy=True).transform(*mid)
    if not (math.isfinite(lat) and math.isfinite(lon) and -1000.0 <= h <= 10000.0):
        return None
    turn = _enu_rotation(lat, lon)
    for p in parts:
        p.vertices = (np.asarray(p.vertices, float) + (c - mid)) @ turn.T
    return {"lat": float(lat), "lon": float(lon), "h": float(h), "how": how}


# ---------------------------------------------------------------- guessing the system from the numbers
@dataclass
class Guess:
    epsg: int
    name: str
    lat: float
    lon: float
    km: float  # from the hint place

    def describe(self) -> str:
        return f"EPSG:{self.epsg} · {self.name}"


def _km(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


_transformers: dict = {}


def _to_wgs84(code: int):
    tr = _transformers.get(code)
    if tr is None:
        import pyproj

        tr = _transformers[code] = pyproj.Transformer.from_crs(f"EPSG:{code}", 4326, always_xy=True)
    return tr


def guess_systems(x: float, y: float, near, radius_km: float = 300.0, most: int = 12) -> list[Guess]:
    """Systems that put the real-world point (x, y) within *radius_km* of *near* (lat, lon), best first.

    Every projected EPSG system used around *near* is tried. A system counts only when the point lands inside its own
    area of use. WGS 84 / UTM comes first among systems that put it about as near; then the nearest landing."""
    try:
        import pyproj
        from pyproj.aoi import AreaOfInterest
        from pyproj.database import query_crs_info
        from pyproj.enums import PJType
    except ImportError:
        return []
    lat0, lon0 = float(near[0]), float(near[1])
    d = min(radius_km / 111.0 + 0.5, 30.0)
    box = AreaOfInterest(max(lon0 - d, -180.0), max(lat0 - d, -90.0), min(lon0 + d, 180.0), min(lat0 + d, 90.0))
    found = []
    for info in query_crs_info(auth_name="EPSG", pj_types=PJType.PROJECTED_CRS, area_of_interest=box,
                               contains=False):
        a = info.area_of_use
        if info.deprecated or a is None or (a.east - a.west) * (a.north - a.south) > 5000:  # world-wide: no help
            continue
        try:
            lon, lat = _to_wgs84(int(info.code)).transform(float(x), float(y))
        except Exception:
            continue
        if not (math.isfinite(lat) and math.isfinite(lon)):
            continue
        if not (a.west - 0.05 <= lon <= a.east + 0.05 and a.south - 0.05 <= lat <= a.north + 0.05):
            continue
        km = _km(lat0, lon0, lat, lon)
        if km <= radius_km:
            found.append((int(info.code), info.name, lat, lon, km))
    out = []
    for code, name, lat, lon, km in found:
        try:
            crs = pyproj.CRS.from_epsg(code)
            unit = crs.axis_info[0].unit_name if crs.axis_info else ""
        except Exception:
            continue
        if "metre" in unit or "meter" in unit:
            out.append(Guess(code, name, lat, lon, km))
    out.sort(key=lambda g: g.km + (0.0 if 32601 <= g.epsg <= 32760 else 25.0))
    return out[:most]


def hint_place(settings=None):
    """Where the user last worked on the map (lat, lon), or None."""
    if settings is None:
        try:
            from .ui import store

            settings = store.settings()
        except Exception:
            return None
    for key in ("map/last_place", "map/view"):
        nums = _numbers(str(settings.value(key, "") or ""))
        if len(nums) >= 2 and -85 <= nums[0] <= 85 and -180 <= nums[1] <= 180:
            if key == "map/view" and (len(nums) < 3 or nums[2] < 6 or (nums[0] == 20 and nums[1] == 0)):
                continue  # the world view: no help
            return nums[0], nums[1]
    return None


# ---------------------------------------------------------------- placing what was opened or imported
def _enu_lonlat(lat, lon, east, north):
    """Longitude / latitude of a point *east* / *north* metres from (lat, lon)."""
    try:
        import pyproj

        return pyproj.Proj(proj="aeqd", lat_0=lat, lon_0=lon, datum="WGS84")(east, north, inverse=True)
    except ImportError:
        return (lon + math.degrees(east / (6378137.0 * math.cos(math.radians(lat)))),
                lat + math.degrees(north / 6378137.0))


def place_opened(prj, path, data) -> None:
    """After a scan or mesh is opened as the project's data: keep its place when the file says it, else leave a guess
    for the window to show. Sets ``prj.location_note`` / ``prj.location_guess``."""
    name = Path(path).name
    if prj.location.is_set:  # the LAS file named its system
        prj.location_note = f"Placed on the map from {name}: {prj.location.describe()}"
        return
    earth = getattr(data, "earth", None)
    if earth:  # a glTF in Earth-centred coordinates, already turned to stand up around its (0, 0, 0)
        at = -np.asarray(prj.offset, float)  # the file's (0, 0, 0) in the drawing
        loc = location_putting(at[:2], earth["lon"], earth["lat"])
        prj.location = Location(lat=loc.lat, lon=loc.lon,
                                elevation=round(earth["h"] - float(at[2]) + prj.ground_z(), 3))
        prj.earth_dz = 0.0
        prj.location_note = (f"Placed on the map from {name} ({earth['how']}): {prj.location.describe()} "
                             f"({ELLIPSOID_NOTE})")
        return
    g = file_geo(path)
    if g is not None and g.epsg is not None:
        prj.offset = np.asarray(prj.offset, float) + g.origin
        prj.location = Location(epsg=g.epsg)
        prj.location_note = f"Placed on the map from {g.how}: {prj.location.describe()}"
    elif g is not None:  # ENU: the drawing's origin is at offset + origin metres from (lat, lon)
        e, n = (np.asarray(prj.offset, float) + g.origin)[:2]
        lon, lat = _enu_lonlat(g.lat, g.lon, e, n)
        prj.location = Location(lat=float(lat), lon=float(lon))
        prj.location_note = f"Placed on the map from {g.how}: {prj.location.describe()}"
    elif has_real_coordinates(prj.offset):
        prj.location_guess = {"what": name}


def place_drawing(prj, path) -> None:
    """After an AutoCAD drawing is imported into an empty scene in its real-world coordinates."""
    if prj.location.is_set or not has_real_coordinates(prj.offset):
        return
    g = file_geo(path)
    if g is not None and g.epsg is not None:
        prj.offset = np.asarray(prj.offset, float) + g.origin
        prj.location = Location(epsg=g.epsg)
        prj.location_note = f"Placed on the map from {g.how}: {prj.location.describe()}"
    else:
        prj.location_guess = {"what": Path(path).name}


def _rotation_z(angle_deg: float) -> np.ndarray:
    t = math.radians(angle_deg)
    m = np.eye(4)
    m[0, 0], m[0, 1], m[1, 0], m[1, 1] = math.cos(t), -math.sin(t), math.sin(t), math.cos(t)
    return m


def _put_at(prj, model, lon, lat, y_azimuth, z=None, anchor=None) -> bool:
    """Move *model* to longitude / latitude in the placed scene, turned so its +Y points *y_azimuth* degrees clockwise
    from true north. The point that goes there is *anchor* (in the model's own coordinates; default its base centre),
    at height *z* when given. False when that is far from everything else."""
    import pyproj

    frame = GeoFrame(prj.location, prj.offset)
    x, y = (float(v) for v in frame.local_xy(lon, lat))
    lon2, lat2, _back = pyproj.Geod(ellps="WGS84").fwd(lon, lat, y_azimuth, 100.0)
    x2, y2 = (float(v) for v in frame.local_xy(lon2, lat2))
    if not (math.isfinite(x) and math.isfinite(y)):
        return False
    bounds = prj.scene_bounds()
    if bounds is not None and others(prj, model):
        mid = (bounds[0][:2] + bounds[1][:2]) / 2.0
        if math.hypot(x - mid[0], y - mid[1]) > SAME_SCENE_KM * 1000.0:
            return False
    turn = math.degrees(math.atan2(-(x2 - x), y2 - y))  # model +Y -> (x2 - x, y2 - y)
    m = _rotation_z(turn)
    a = m[:3, :3] @ (np.zeros(3) if anchor is None else np.asarray(anchor, float))
    m[:3, 3] = [x - a[0], y - a[1], float(model.matrix[2, 3]) if z is None else z - a[2]]
    model.matrix = m
    return True


def location_putting(xy, lon, lat, north: float = 0.0, elevation: float = 0.0) -> Location:
    """The latitude / longitude Location that puts the drawing's point *xy* at *lon*, *lat*, the drawing's +Y
    pointing *north* degrees clockwise from true north."""
    from .geo import norm_north, turn_xy

    north = norm_north(north)
    e, n = turn_xy(float(xy[0]), float(xy[1]), north)
    olon, olat = _enu_lonlat(lat, lon, -e, -n)
    loc = Location(lat=float(olat), lon=float(olon), elevation=float(elevation), north=north)
    try:  # one more step: the map around the origin differs a little from the one around the point
        x, y = (float(v) for v in GeoFrame(loc).local_xy(lon, lat))
        de, dn = turn_xy(float(xy[0]) - x, float(xy[1]) - y, north)
        olon, olat = _enu_lonlat(olat, olon, -de, -dn)
        loc = Location(lat=float(olat), lon=float(olon), elevation=float(elevation), north=north)
    except (LocationError, ValueError):
        pass
    return loc


def others(prj, model) -> bool:
    return any(m is not model for m in prj.models) or bool(prj.buildings) or prj.data is not None


def _place_earth_model(prj, model, name: str, earth: dict, anchor) -> None:
    """A model from an Earth-centred glTF (standing up already; *anchor* is where its file's (0, 0, 0) is, in the
    model's own coordinates): to its place in a design on the map, or the design takes its place."""
    lon, lat, h = earth["lon"], earth["lat"], earth["h"]
    anchor = np.asarray(anchor, float)
    if not prj.location.is_set:
        at = model._to_world(anchor)  # where it was put as usual: the origin, or beside the design
        loc = location_putting(at[:2], lon, lat)
        prj.location = Location(lat=loc.lat, lon=loc.lon, elevation=round(h - float(at[2]) + prj.ground_z(), 3))
        prj.earth_dz = 0.0
        prj.location_note = (f"Placed on the map from {name} ({earth['how']}): {prj.location.describe()} "
                             f"({ELLIPSOID_NOTE})")
        return
    try:
        frame = GeoFrame(prj.location, prj.offset, prj.ground_z())
        x, y = (float(v) for v in frame.local_xy(lon, lat))
        z0 = float(frame.lonlat([[0.0, 0.0, 0.0]])[0][2])  # height of the drawing's z = 0
    except (LocationError, ValueError, RuntimeError):
        return
    if not (math.isfinite(x) and math.isfinite(y)):
        return
    by_height = h - z0
    lowest = min(float(np.min(p.vertices[:, 2])) for p in model.parts)
    on_ground = prj.ground_z((x, y)) + float(anchor[2]) - lowest
    # the file's heights are above the ellipsoid, the design's above sea level: the first such model stands on the
    # design's ground, and the others (tiles of one export) keep the same shift, so they meet
    first = prj.earth_dz is None
    z = on_ground if first else by_height + prj.earth_dz
    if not _put_at(prj, model, lon, lat, 0.0, z, anchor=anchor):
        prj.location_note = f"{name} is more than {SAME_SCENE_KM:g} km from the design, so it was put beside it"
        return
    prj.location_note = f"{name} went to its place on the map ({earth['how']})"
    if first:
        prj.earth_dz = on_ground - by_height
        if abs(prj.earth_dz) > 1.0:
            prj.location_note += f"; it stands on the design's ground (the file has {ELLIPSOID_NOTE})"


def place_imported(prj, path, model, data, scale: float, base) -> None:
    """After a model is imported (placed as usual): use what the file says about its place.

    * The scene is on Earth and the file knows its system: the model goes to its real spot, turned to match.
    * The scene has real-world coordinates (a scan) and so does the file, no system named: the model goes where its
      coordinates say, lined up with the scan.
    * The scene has no real place yet: the file's real coordinates become the scene's, with the place when the
      file says it (else a guess for the window to show)."""
    from . import skp_native

    path = Path(path)
    name = path.name
    off = np.asarray(getattr(data, "offset", np.zeros(3)), float)
    base = np.asarray(base, float)
    earth = getattr(data, "earth", None)
    if earth:
        if abs(scale - 1.0) <= 1e-9:  # in other units the file's metres aren't metres on the ground
            _place_earth_model(prj, model, name, earth, -(off + base))
        return
    g = file_geo(path) if path.suffix.lower() != ".skp" else None
    if g is not None and g.epsg is not None and not has_real_coordinates(off + g.origin):
        g = None  # a system named for coordinates near 0, 0: they can't be in it
    sketchup = None
    if path.suffix.lower() == ".skp" and skp_native.can_read(path):
        sketchup = skp_native.geo_location(path)
    if abs(scale - 1.0) > 1e-9 and sketchup is None:
        return  # in other units the file's coordinates aren't metres on the ground
    file_origin = off + (g.origin if g is not None else 0.0)
    real_base = base / scale + file_origin if sketchup is None else None  # file coordinates of the base centre
    loc = prj.location

    if sketchup is not None:  # SketchUp: the file's (0, 0) is at a latitude / longitude, Y north
        if loc.is_set:
            east, north = (base / scale + off)[:2]  # the base centre, metres from SketchUp's origin
            lon, lat = _enu_lonlat(sketchup["lat"], sketchup["lon"], east, north)
            if _put_at(prj, model, lon, lat, 0.0):
                prj.location_note = f"{name} went to its place on the map (SketchUp's location)"
            return
        x, y, z = (float(v) for v in model._to_world(-off * scale - base))  # SketchUp's origin, in the scene
        lon, lat = _enu_lonlat(sketchup["lat"], sketchup["lon"], -x, -y)
        ground = 0.0 if sketchup["elevation"] is None else sketchup["elevation"] - z + prj.ground_z()
        prj.location = Location(lat=float(lat), lon=float(lon), elevation=round(ground, 2))
        prj.location_note = f"Placed on the map from {name} (SketchUp's location): {prj.location.describe()}"
        return

    if g is not None and loc.is_set:  # the scene is on Earth: the model goes to its real spot
        try:
            if g.epsg is not None:
                tr = _to_wgs84(g.epsg)
                lon, lat = tr.transform(real_base[0], real_base[1])
                lon2, lat2 = tr.transform(real_base[0], real_base[1] + 100.0)
                import pyproj

                y_az = pyproj.Geod(ellps="WGS84").inv(lon, lat, lon2, lat2)[0]
            else:
                lon, lat = _enu_lonlat(g.lat, g.lon, real_base[0], real_base[1])
                y_az = 0.0
            z = None
            if loc.epsg is not None and loc.epsg == g.epsg:
                z = float(real_base[2] - prj.offset[2])
            if _put_at(prj, model, lon, lat, y_az, z):
                prj.location_note = f"{name} went to its place on the map ({g.how})"
        except Exception:
            pass
        return

    real_scene = has_real_coordinates(prj.offset)
    if not has_real_coordinates(file_origin) and g is None:
        return  # an ordinary model near 0, 0
    if real_scene:  # the scan's coordinates: the model's own ones are taken to be the same kind
        pos = real_base - np.asarray(prj.offset, float)  # same coordinates as the scan
        if np.hypot(pos[0], pos[1]) <= SAME_SCENE_KM * 1000.0:
            model.matrix = np.array(model.matrix, float)
            model.matrix[:3, 3] = pos
            prj.location_note = f"{name} went where its own coordinates say, lined up with the scan"
            if g is not None and g.epsg is not None and not loc.is_set:
                prj.location = Location(epsg=g.epsg)
                prj.location_note += f"; placed on the map from {g.how}: {prj.location.describe()}"
        return
    if loc.is_set:
        return
    # the scene has no place yet: it takes the model's real-world coordinates
    prj.offset = real_base - np.asarray(model.matrix, float)[:3, 3]
    if g is not None and g.epsg is not None:
        prj.location = Location(epsg=g.epsg)
        prj.location_note = f"Placed on the map from {g.how}: {prj.location.describe()}"
    elif g is not None:
        e, n = prj.offset[:2]
        lon, lat = _enu_lonlat(g.lat, g.lon, e, n)
        prj.location = Location(lat=float(lat), lon=float(lon))
        prj.location_note = f"Placed on the map from {g.how}: {prj.location.describe()}"
    else:
        prj.location_guess = {"what": name}


# ---------------------------------------------------------------- names to look for on the map
_FILE_KINDS = re.compile(r"\.(gdb|glb|gltf|obj|fbx|dae|skp|kmz|kml|las|laz|e57|ply|stl|3ds|zip|slpk|3dm|dxf|dwg|ifc|"
                         r"usdz?|bin|pts|xyz)$", re.I)
# words in file and model names that say nothing about the place
_NOISE = set("""model models final export exported copy new old test testing sample demo with without and the of for
mesh meshes textured texture textures tex lod part parts piece pieces object objects one two scene untitled design
drawing postterra cloudmapper sketchmapper arcgis pro esri google earth multipatch layer layers data scan scans drone
uav lidar las laz lass point points cloud clouds manual auto combined merged clean cleaned ver version rev draft full
high low res hd project projects file files output result results img image images photo photos glb gltf obj fbx
dae skp kmz kml gdb zip slpk e57 ply stl city""".split())
# words that name a kind of place, not one place: a name of only these finds nothing worth having
_GENERIC = set("""building buildings bangunan house houses home block blocks tower towers site area town office shop
shops shophouse shoplot lot lots road roads street streets jalan lorong floor roof wall walls unit units room hall
church school college bank hotel mall flat flats apartment apartments sdn bhd company box cube""".split())


def _name_words(text: str) -> list[str]:
    t = _FILE_KINDS.sub("", Path(str(text)).name if ("/" in str(text) or "\\" in str(text)) else str(text))
    t = re.sub(r"(?<=[A-Z])w(?=LAS)", " with ", t)  # "...ASSOCIATEwLAS"
    t = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z]{2})", " ", t)  # StPeterChurch, withLAS
    t = re.sub(r"(?<=[A-Za-z])(?=\d)|(?<=\d)(?=[A-Za-z])", " ", t)  # object5, V2
    words = [w for w in re.split(r"[^A-Za-z0-9À-￿]+", t) if w]
    words = [w for w in words if len(w) >= 2 and not w.isdigit() and w.lower() not in _NOISE
             and not re.fullmatch(r"(?i)v\d+|lod\d+|\d+(st|nd|rd|th)?", w)]
    letters = "".join(words)
    if letters.isupper() or letters.islower():  # SHOUTED or all small: Title Case to read (HSBC, SK stay)
        words = [w if (w.isupper() and (len(w) <= 2 or not re.search(r"[AEIOU]", w))) else w.capitalize()
                 for w in words]
    return words[:6]


def place_names(*texts, most: int = 4) -> list[str]:
    """Names to look for on the map, from a model's name, its file's name and folder, best first.

    "101_Segi_College_With_LAS.gdb" gives "Segi College" then "Segi"; "postterra_city_jalan_rumbia_3d_one_object5"
    gives "Jalan Rumbia"; "StPeterChurch_ModelV2" gives "St Peter Church". Words that say nothing about a place (file
    kinds, "model", "final", numbers, versions) are left out, and a name of only general words ("building part 2",
    "Flat") gives nothing. After each name come shorter forms, for when the whole name isn't on the map."""
    out: list[str] = []
    seen = set()
    for text in texts:
        words = _name_words(text or "")
        if not any(w.lower() not in _GENERIC for w in words):
            continue
        tries = [words]
        if len(words) > 1 and any(w.lower() not in _GENERIC for w in words[1:]):
            tries.append(words[1:])  # "City Jalan Rumbia" -> "Jalan Rumbia", "Flat Bintulu" -> "Bintulu"
        tries.append([w for w in words if w.lower() not in _GENERIC])  # "Segi College" -> "Segi"
        for t in tries:
            name = " ".join(t)
            if name and name.lower() not in seen:
                seen.add(name.lower())
                out.append(name)
    return out[:most]
