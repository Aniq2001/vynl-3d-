"""Where the design is on Earth, for the map formats (KMZ, File Geodatabase, Scene Layer Package).

A design is placed in one of two ways:

* **Coordinate system** (``epsg``): its real-world coordinates (local + the project's offset, as in a scan) are in
  this projected system, e.g. a UTM zone. A LAS file that says its system sets this by itself.
* **Latitude / longitude** (``lat``, ``lon``): the drawing's origin (0, 0) is at this place, +X points east and +Y
  north, and the ground is ``elevation`` metres above sea level.

Needs pyproj (``pip install pyproj``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


class LocationError(ValueError):
    """The design has no usable place on Earth (yet)."""


@dataclass
class Location:
    epsg: int | None = None
    lat: float | None = None
    lon: float | None = None
    elevation: float = 0.0

    @property
    def is_set(self) -> bool:
        return self.epsg is not None or (self.lat is not None and self.lon is not None)

    def describe(self) -> str:
        if self.epsg is not None:
            try:
                name = _crs(self.epsg).name
            except Exception:
                name = "unknown system"
            return f"EPSG:{self.epsg} ({name})"
        if self.lat is not None and self.lon is not None:
            return f"{self.lat:.6f}, {self.lon:.6f} · ground {self.elevation:g} m above sea level"
        return "not set"

    def to_dict(self) -> dict | None:
        if not self.is_set:
            return None
        if self.epsg is not None:
            return {"epsg": int(self.epsg)}
        return {"lat": float(self.lat), "lon": float(self.lon), "elevation": float(self.elevation)}

    @classmethod
    def from_dict(cls, d) -> "Location":
        if not d:
            return cls()
        if d.get("epsg") is not None:
            return cls(epsg=int(d["epsg"]))
        return cls(lat=float(d["lat"]), lon=float(d["lon"]), elevation=float(d.get("elevation", 0.0)))


def _pyproj():
    try:
        import pyproj
    except ImportError as e:  # pragma: no cover - depends on the install
        raise LocationError("Map formats need the pyproj package: run  pip install pyproj") from e
    return pyproj


def _crs(epsg: int):
    return _pyproj().CRS.from_epsg(int(epsg))


def check_epsg(epsg) -> int:
    """The EPSG code as an int, if it names a projected system in metres (else a clear error)."""
    try:
        code = int(str(epsg).upper().replace("EPSG:", "").strip())
    except ValueError:
        raise LocationError(f"{epsg!r} is not an EPSG code (a number such as 32633).") from None
    try:
        crs = _crs(code)
    except LocationError:
        raise
    except Exception:
        raise LocationError(f"EPSG:{code} is not a known coordinate system.") from None
    if not crs.is_projected:
        raise LocationError(f"EPSG:{code} ({crs.name}) uses degrees. Pick a projected system in metres (for "
                            "example the UTM zone), or place the design by latitude and longitude instead.")
    unit = crs.axis_info[0].unit_name if crs.axis_info else "metre"
    if "metre" not in unit and "meter" not in unit:
        raise LocationError(f"EPSG:{code} ({crs.name}) is in {unit}; only systems in metres are supported.")
    return code


def check_lat_lon(lat, lon) -> tuple[float, float]:
    lat, lon = float(lat), float(lon)
    if not (-85.0 <= lat <= 85.0) or not (-180.0 <= lon <= 180.0):
        raise LocationError("Latitude must be between -85 and 85, longitude between -180 and 180.")
    return lat, lon


def utm_epsg(lat: float, lon: float) -> int:
    zone = int((lon + 180.0) // 6.0) % 60 + 1
    return (32600 if lat >= 0 else 32700) + zone


def epsg_of_las_header(header) -> int | None:
    """The EPSG code a LAS/LAZ header gives for its coordinates (None when it gives none, or pyproj is missing)."""
    try:
        crs = header.parse_crs()
    except Exception:
        return None
    if crs is None:
        return None
    try:
        if crs.is_compound:  # horizontal + vertical: keep the horizontal part
            crs = next((c for c in crs.sub_crs_list if c.is_projected), crs)
        code = crs.to_epsg()
        return int(code) if code and crs.is_projected else None
    except Exception:
        return None


class GeoFrame:
    """Turns the design's local coordinates (metres, Z up) into real-world ones."""

    def __init__(self, location: Location, offset=(0.0, 0.0, 0.0), ground_z: float = 0.0):
        if location is None or not location.is_set:
            raise LocationError("Set where the design is first (Export → Location…).")
        pyproj = _pyproj()
        self.location = location
        self.offset = np.asarray(offset, float)
        self.ground_z = float(ground_z)
        wgs84 = pyproj.CRS.from_epsg(4326)
        if location.epsg is not None:
            self.crs = pyproj.CRS.from_epsg(check_epsg(location.epsg))
            self.epsg = int(location.epsg)
            self._src = self.crs
            self._shift = self.offset  # local + offset = coordinates in that system
            self._z_shift = float(self.offset[2])
        else:
            lat, lon = check_lat_lon(location.lat, location.lon)
            self._src = pyproj.CRS.from_proj4(f"+proj=aeqd +lat_0={lat} +lon_0={lon} +x_0=0 +y_0=0 "
                                              "+datum=WGS84 +units=m +no_defs")
            self._shift = np.zeros(3)
            self._z_shift = float(location.elevation) - self.ground_z  # the ground sits at the given elevation
            self.epsg = utm_epsg(lat, lon)
            self.crs = pyproj.CRS.from_epsg(self.epsg)
        self._to_wgs84 = pyproj.Transformer.from_crs(self._src, wgs84, always_xy=True)
        self._to_projected = (None if self._src == self.crs
                              else pyproj.Transformer.from_crs(self._src, self.crs, always_xy=True))

    def projected(self, xyz) -> np.ndarray:
        """(N, 3) coordinates in ``self.crs`` (metres), heights above sea level."""
        p = np.atleast_2d(np.asarray(xyz, float))
        x, y = p[:, 0] + self._shift[0], p[:, 1] + self._shift[1]
        if self._to_projected is not None:
            x, y = self._to_projected.transform(x, y)
        return np.column_stack([x, y, p[:, 2] + self._z_shift])

    def lonlat(self, xyz) -> np.ndarray:
        """(N, 3): longitude, latitude (degrees, WGS84) and height above sea level (metres)."""
        p = np.atleast_2d(np.asarray(xyz, float))
        lon, lat = self._to_wgs84.transform(p[:, 0] + self._shift[0], p[:, 1] + self._shift[1])
        return np.column_stack([lon, lat, p[:, 2] + self._z_shift])

    def north_azimuth(self, xy) -> float:
        """Which way the drawing's +Y points, in degrees clockwise from true north, near *xy*."""
        x, y = float(xy[0]), float(xy[1])
        a, b = self.lonlat([[x, y, 0.0], [x, y + 100.0, 0.0]])
        lat0 = math.radians(a[1])
        d_east = math.radians(b[0] - a[0]) * math.cos(lat0)
        d_north = math.radians(b[1] - a[1])
        return math.degrees(math.atan2(d_east, d_north))
