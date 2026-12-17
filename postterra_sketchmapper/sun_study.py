"""Sun study: the design's shadows at chosen clock times on chosen days, laid out on one page.

* :func:`sun_at`: where the sun stands for a place (latitude, longitude), a day and the time on the wall clock in a time
  zone (NOAA's solar position formulas). The Sun panel's slider is solar time instead (12:00 = the sun at its highest);
  a study is about what people will see on their watch.
* :class:`StudyCamera` and :class:`StudyRenderer`: the pictures, drawn off the screen in plotters of their own. The
  shadows are worked out here: the depth picture from the sun tells for every pixel whether something stands between it
  and the sun, so roofs, walls, the ground and models of any shape throw and catch shadows. (VTK's own shadow pass left
  parts of the ground dark and walls striped.)
* :func:`lay_out` and :func:`save_page`: the page, as a PNG or PDF.

No Qt here.
"""
from __future__ import annotations

import datetime as _dt
import math
import threading
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .geo import unturn_xy

SEASONS = ("March equinox", "June solstice", "September equinox", "December solstice")
MAX_PICTURES = 96
SUN_MAP = 2048  # pixels each way of the depth picture from the sun
SIDES = ("north", "north-east", "east", "south-east", "south", "south-west", "west", "north-west")


class StudyError(ValueError):
    """The study cannot be made; the text says why."""


# ------------------------------------------------------------------ the sun
def _solar_terms(when_utc: _dt.datetime) -> tuple[float, float]:
    """(declination in degrees, equation of time in minutes) at a moment (NOAA)."""
    day = (when_utc - _dt.datetime(2000, 1, 1, 12)).total_seconds() / 86400.0
    t = day / 36525.0
    lon0 = (280.46646 + t * (36000.76983 + t * 0.0003032)) % 360.0
    anomaly = math.radians(357.52911 + t * (35999.05029 - 0.0001537 * t))
    ecc = 0.016708634 - t * (0.000042037 + 0.0000001267 * t)
    centre = (math.sin(anomaly) * (1.914602 - t * (0.004817 + 0.000014 * t))
              + math.sin(2 * anomaly) * (0.019993 - 0.000101 * t) + math.sin(3 * anomaly) * 0.000289)
    node = math.radians(125.04 - 1934.136 * t)
    apparent = math.radians(lon0 + centre - 0.00569 - 0.00478 * math.sin(node))
    tilt = math.radians(23.0 + (26.0 + (21.448 - t * (46.815 + t * (0.00059 - t * 0.001813))) / 60.0) / 60.0
                        + 0.00256 * math.cos(node))
    decl = math.asin(math.sin(tilt) * math.sin(apparent))
    y = math.tan(tilt / 2.0) ** 2
    l0 = math.radians(lon0)
    eot = 4.0 * math.degrees(y * math.sin(2 * l0) - 2 * ecc * math.sin(anomaly)
                             + 4 * ecc * y * math.sin(anomaly) * math.cos(2 * l0)
                             - 0.5 * y * y * math.sin(4 * l0) - 1.25 * ecc * ecc * math.sin(2 * anomaly))
    return math.degrees(decl), eot


def solar_time(lon: float, day: _dt.date, clock: float, zone: float) -> float:
    """The sun's own time (12 = at its highest) when the clock shows *clock* hours in time zone UTC+*zone*."""
    utc = _dt.datetime(day.year, day.month, day.day) + _dt.timedelta(hours=float(clock) - float(zone))
    return (float(clock) - float(zone) + float(lon) / 15.0 + _solar_terms(utc)[1] / 60.0) % 24.0


def sun_at(lat: float, lon: float, day: _dt.date, clock: float, zone: float) -> tuple[float, float]:
    """(height above the horizon, direction clockwise from true north), both in degrees."""
    utc = _dt.datetime(day.year, day.month, day.day) + _dt.timedelta(hours=float(clock) - float(zone))
    decl = math.radians(_solar_terms(utc)[0])
    phi = math.radians(float(lat))
    hour = math.radians(15.0 * (solar_time(lon, day, clock, zone) - 12.0))
    sin_el = math.sin(phi) * math.sin(decl) + math.cos(phi) * math.cos(decl) * math.cos(hour)
    el = math.asin(max(-1.0, min(1.0, sin_el)))
    az = math.atan2(-math.cos(decl) * math.sin(hour),
                    math.sin(decl) * math.cos(phi) - math.cos(decl) * math.cos(hour) * math.sin(phi))
    return math.degrees(el), math.degrees(az) % 360.0


def sun_vector(elevation: float, azimuth: float, north: float = 0.0) -> np.ndarray:
    """The direction to the sun in the drawing, whose +Y points *north* degrees clockwise from true north."""
    el, az = math.radians(elevation), math.radians(azimuth)
    x, y = unturn_xy(math.cos(el) * math.sin(az), math.cos(el) * math.cos(az), north)
    return np.array([x, y, math.sin(el)], float)


def sun_turned(prj, vec):
    """The direction to the sun (north = +Y) in a drawing that is turned on the map: by the Turn of its Location, or as
    its real-world coordinates lie."""
    loc = getattr(prj, "location", None)
    if loc is None or not loc.is_set:
        own = (getattr(prj, "panel_data", None) or {}).get("north")  # aimed with the North tool
        if not own:
            return vec
        x, y = unturn_xy(float(vec[0]), float(vec[1]), float(own))
        return np.array([x, y, float(vec[2])], float)
    try:
        north = float(prj.geo_frame().north_azimuth([0.0, 0.0]))
    except Exception:  # noqa: BLE001 - a place that cannot be worked out: as before
        return vec
    if not np.isfinite(north):
        return vec
    x, y = unturn_xy(float(vec[0]), float(vec[1]), north)
    return np.array([x, y, float(vec[2])], float)


def season_day(year: int, season: str) -> _dt.date:
    """The day of a solstice or equinox in *year*."""
    month, sign = {"March equinox": (3, 0), "June solstice": (6, 1), "September equinox": (9, 0),
                   "December solstice": (12, -1)}[season]
    days = [_dt.date(year, month, d) for d in range(18, 26)]

    def far(day):
        decl = _solar_terms(_dt.datetime(day.year, day.month, day.day, 12))[0]
        return -sign * decl if sign else abs(decl)

    return min(days, key=far)


def guess_zone(lat: float, lon: float, day: _dt.date, here: float | None = None) -> float:
    """A time zone for a place, as hours from UTC: this computer's own (*here*) when the place can be in it, else the
    one its longitude gives. (Malaysia, Singapore and Brunei keep UTC+8, an hour ahead of their longitude.)"""
    if 0.5 <= lat <= 7.6 and 99.3 <= lon <= 119.5:
        return 8.0
    by_lon = lon / 15.0
    if here is not None and abs(here - by_lon) <= 1.6:
        return float(here)
    return float(max(-12, min(14, round(by_lon))))


def zone_text(zone: float) -> str:
    minutes = int(round(abs(zone) * 60))
    return f"UTC{'-' if zone < 0 else '+'}{minutes // 60}" + (f":{minutes % 60:02d}" if minutes % 60 else "")


def clock_text(clock: float) -> str:
    minutes = int(round(clock * 60)) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def hours_between(first: float, last: float, step: float) -> list[float]:
    """Clock times from *first* to *last* (both counted), *step* hours apart."""
    first, last, step = float(first), float(last), float(step)
    if not step > 0:
        raise StudyError("The time between two pictures must be more than 0.")
    if last < first:
        raise StudyError("The last time is before the first one.")
    if not (0.0 <= first < 24.0 and last < 24.0):
        raise StudyError("Times go from 00:00 to 23:59.")
    return [first + i * step for i in range(int((last - first) / step + 1e-6) + 1)]


# ------------------------------------------------------------------ the pictures to make
@dataclass
class Study:
    """What to make: the place, the days (with a name or "") and the clock times."""

    lat: float
    lon: float
    zone: float
    north: float = 0.0
    days: list = field(default_factory=list)  # (date, name)
    hours: list = field(default_factory=list)
    title: str = ""
    place: str = ""

    def check(self) -> "Study":
        if not (-90 <= self.lat <= 90 and -180 <= self.lon <= 180):
            raise StudyError("Latitude goes from -90 to 90 and longitude from -180 to 180.")
        if not self.days:
            raise StudyError("Pick at least one day.")
        if not self.hours:
            raise StudyError("Pick at least one time.")
        if len(self.days) * len(self.hours) > MAX_PICTURES:
            raise StudyError(f"That is {len(self.days) * len(self.hours)} pictures; a page holds at most "
                             f"{MAX_PICTURES}. Use fewer days or a longer time between them.")
        return self

    def shots(self) -> list[dict]:
        out = []
        for day, name in self.days:
            for clock in self.hours:
                el, az = sun_at(self.lat, self.lon, day, clock, self.zone)
                out.append({"day": day, "name": name, "clock": clock, "elevation": el, "azimuth": az,
                            "sun": sun_vector(el, az, self.north) if el > 0 else None})
        return out


@dataclass
class StudyCamera:
    """Where the pictures are taken from. :meth:`above`: straight down with true north up."""

    position: tuple
    focal: tuple
    up: tuple
    angle: float = 30.0
    parallel: bool = False
    scale: float = 1.0

    @classmethod
    def above(cls, bounds, north: float = 0.0, aspect: float = 1.5) -> "StudyCamera":
        lo, hi = np.asarray(bounds, float).reshape(3, 2).T
        c = (lo + hi) / 2.0
        up = unturn_xy(0.0, 1.0, north)
        across = unturn_xy(1.0, 0.0, north)
        half = (hi - lo)[:2] / 2.0
        tall = abs(up[0]) * half[0] + abs(up[1]) * half[1]
        wide = abs(across[0]) * half[0] + abs(across[1]) * half[1]
        room = 1.25 * max(tall, wide / aspect, 1.0) + 0.5 * float(hi[2] - lo[2])
        return cls((c[0], c[1], hi[2] + 10.0 * room), tuple(c), (float(up[0]), float(up[1]), 0.0), 30.0, True, room)

    def put(self, cam) -> None:
        cam.SetPosition(*self.position)
        cam.SetFocalPoint(*self.focal)
        cam.SetViewUp(*self.up)
        cam.SetViewAngle(self.angle)
        cam.SetParallelProjection(bool(self.parallel))
        cam.SetParallelScale(self.scale)


def _matrix(renderer) -> np.ndarray:
    """World -> the renderer's picture (x, y and depth each -1 to 1)."""
    m = renderer.GetActiveCamera().GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), -1.0, 1.0)
    return np.array([[m.GetElement(i, j) for j in range(4)] for i in range(4)])


# A pixel's depth (0 near to 1 far) written as a colour, 8 bits in each of red, green and blue: the same 24 bits with
# every graphics driver, read back the same way as any picture.
_DEPTH_AS_COLOUR = """//VTK::Light::Impl
  vec3 depthCode = fract(min(gl_FragCoord.z, 0.9999999) * vec3(1.0, 255.0, 65025.0));
  depthCode -= depthCode.yzz * vec3(1.0 / 255.0, 1.0 / 255.0, 0.0);
  gl_FragData[0] = vec4(depthCode, 1.0);
"""


def _depth_actor(plotter, mesh):
    actor = plotter.add_mesh(mesh, color="white", lighting=False, reset_camera=False)
    actor.GetShaderProperty().AddFragmentShaderReplacement("//VTK::Light::Impl", True, _DEPTH_AS_COLOUR, False)
    return actor


def _depths(rgb) -> np.ndarray:
    """(H, W) depths from the picture of a plotter that shows only :func:`_depth_actor` surfaces on white; infinite:
    nothing there."""
    z = rgb[..., 0] / 255.0 + rgb[..., 1] / (255.0 * 255.0) + rgb[..., 2] / (255.0 * 65025.0)
    z[(rgb[..., 0] == 255) & (rgb[..., 1] == 255) & (rgb[..., 2] == 255)] = np.inf
    return z


def _pixels(plotter) -> np.ndarray:
    """The plotter's colours (H, W, 3) as bytes, the first row at the bottom."""
    from vtkmodules.util.numpy_support import vtk_to_numpy
    from vtkmodules.vtkRenderingCore import vtkWindowToImageFilter

    grab = vtkWindowToImageFilter()
    grab.SetInput(plotter.render_window)
    grab.SetInputBufferTypeToRGB()
    grab.ReadFrontBufferOff()
    grab.ShouldRerenderOff()
    grab.Update()
    out = grab.GetOutput()
    w, h, _ = out.GetDimensions()
    return vtk_to_numpy(out.GetPointData().GetScalars()).reshape(h, w, -1)[..., :3].copy()


class StudyRenderer:
    """Draws *objects* (export.SceneObject-like: vertices, faces, uv, image, color, opacity) with the sun anywhere.
    One picture at a time, so the caller can let the window breathe in between. Call :meth:`close` at the end."""

    OVER = 2  # drawn this many times bigger and made smaller: smooth edges

    def __init__(self, objects, ground_z: float, camera: StudyCamera | None = None, size=(640, 420),
                 north: float = 0.0):
        import pyvista as pv

        objects = [o for o in objects if len(o.faces) and len(o.vertices)]
        if not objects:
            raise StudyError("There is nothing to cast a shadow yet: draw a building or place a model first.")
        self.size = (int(size[0]), int(size[1]))
        lo = np.min([np.min(o.vertices, axis=0) for o in objects], axis=0)
        hi = np.max([np.max(o.vertices, axis=0) for o in objects], axis=0)
        if not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
            raise StudyError("The design holds a shape with broken coordinates; delete it and try again.")
        self.lo, self.hi = lo.astype(float), hi.astype(float)
        self.ground_z = float(min(ground_z, lo[2]))
        self.camera = camera or StudyCamera.above(np.column_stack([self.lo, self.hi]).ravel(), north,
                                                  self.size[0] / self.size[1])
        self._plain = {}  # what every picture shares: the view without the sun, and where its pixels are
        self._once = threading.Lock()
        self._view = pv.Plotter(off_screen=True, window_size=(self.size[0] * self.OVER, self.size[1] * self.OVER),
                                lighting="none")
        self._sun = pv.Plotter(off_screen=True, window_size=(SUN_MAP, SUN_MAP), lighting="none")
        for p in (self._view, self._sun):
            p.render_window.SetMultiSamples(0)  # a depth between two depths is neither
        self._sun.set_background("white")
        try:
            self._fill(pv, objects)
        except Exception:
            self.close()
            raise

    def _fill(self, pv, objects):
        plain, pictures = [], {}
        for o in objects:
            v, f = np.asarray(o.vertices, float), np.asarray(o.faces, np.int64)
            if o.image is not None and o.uv is not None:
                pictures.setdefault(id(o.image), []).append((v, f, np.asarray(o.uv, np.float32), o))
            else:
                plain.append((v, f, o))
        surfaces = []
        if plain:
            n = np.cumsum([0] + [len(v) for v, _f, _o in plain])
            mesh = pv.PolyData.from_regular_faces(np.vstack([v for v, _f, _o in plain]),
                                                  np.vstack([f + n[i] for i, (_v, f, _o) in enumerate(plain)]))
            mesh.cell_data["rgb"] = np.vstack([np.tile(np.array(o.color if o.color is not None else (200, 200, 200),
                                                                np.uint8)[:3], (len(f), 1)) for _v, f, o in plain])
            surfaces.append((mesh, dict(scalars="rgb", rgb=True)))
        for parts in pictures.values():
            n = np.cumsum([0] + [len(p[0]) for p in parts])
            mesh = pv.PolyData.from_regular_faces(np.vstack([p[0] for p in parts]),
                                                  np.vstack([p[1] + n[i] for i, p in enumerate(parts)]))
            mesh.active_texture_coordinates = np.vstack([p[2] for p in parts])
            img = np.asarray(parts[0][3].image)
            step = max(1, int(math.ceil(max(img.shape[:2]) / 2048)))
            tex = pv.Texture(np.ascontiguousarray(img[::step, ::step]))
            tex.repeat = True
            surfaces.append((mesh, dict(texture=tex, color="white", opacity=float(parts[0][3].opacity or 1.0))))
        light = dict(ambient=0.3, diffuse=0.7, specular=0.0, reset_camera=False, smooth_shading=False)
        self._seen = [self._view.add_mesh(mesh, **look, **light) for mesh, look in surfaces]
        self._measured = [_depth_actor(self._view, mesh) for mesh, _look in surfaces]
        for mesh, _look in surfaces:
            _depth_actor(self._sun, mesh)
        # the ground: wide enough for the view's horizon, only looked at (it throws no shadow)
        mid, far = (self.lo + self.hi) / 2, float(np.linalg.norm(self.hi - self.lo))
        self._ground_half = max(30.0, 8.0 * far)
        ground = pv.Plane(center=(mid[0], mid[1], self.ground_z - 0.01), i_size=2 * self._ground_half,
                          j_size=2 * self._ground_half)
        self._seen.append(self._view.add_mesh(ground, color="#dde3d6", **light))
        self._measured.append(_depth_actor(self._view, ground))
        sky = pv.Light(light_type="scene light", intensity=0.3)
        sky.position, sky.focal_point = (mid[0], mid[1], mid[2] + 100.0), tuple(mid)
        self._view.add_light(sky)
        self._view.add_light(pv.Light(light_type="headlight", intensity=0.15))
        self._light = pv.Light(light_type="scene light", intensity=0.62, color="#fff6e6")
        self._view.add_light(self._light)
        self.camera.put(self._view.camera)
        self._view.renderer.ResetCameraClippingRange()

    def close(self) -> None:
        for p in (getattr(self, "_view", None), getattr(self, "_sun", None)):
            if p is not None:
                try:
                    p.close()
                except Exception:  # noqa: BLE001
                    pass

    # ---- one picture
    def _shot(self, sun) -> np.ndarray:
        if sun is None:
            self._light.switch_off()
        else:
            mid = (self.lo + self.hi) / 2
            self._light.position, self._light.focal_point = tuple(mid + np.asarray(sun) * 1000.0), tuple(mid)
            self._light.switch_on()
        self._show(measured=False)
        self._view.render_window.Render()
        return _pixels(self._view)

    def _show(self, measured: bool) -> None:
        """The design as it looks, or its depths as colours."""
        for actors, on in ((self._seen, not measured), (self._measured, measured)):
            for a in actors:
                a.SetVisibility(on)
        if measured:
            self._view.set_background("white")
        else:
            self._view.set_background("#eaf1f7", top="#cfe0ee")

    def _prepare_places(self):
        self._show(measured=True)
        self._view.render_window.Render()
        return _pixels(self._view), np.linalg.inv(_matrix(self._view.renderer))

    def _places(self):
        """(which pixels of the view show something and not the sky, where those are in the design (N, 3))."""
        with self._once:
            if "places" not in self._plain:
                rgb, back = self._plain.pop("measured")
                z = _depths(rgb)
                h, w = z.shape
                seen = np.isfinite(z)
                rows, cols = np.nonzero(seen)
                p = np.column_stack([(cols + 0.5) / w * 2 - 1, (rows + 0.5) / h * 2 - 1, z[rows, cols] * 2 - 1,
                                     np.ones(len(rows))]) @ back.T
                self._plain["places"] = (seen, p[:, :3] / p[:, 3:4])
            return self._plain["places"]

    def _depth_from_sun(self, sun):
        """The sun's own picture: (its depths as colours, world -> that picture, how far it reaches)."""
        sun = np.asarray(sun, float)
        mid = (self.lo + self.hi) / 2
        reach = float(np.linalg.norm(self.hi - self.lo)) / 2 + 0.5
        cam = self._sun.camera
        cam.SetParallelProjection(True)
        cam.SetFocalPoint(*mid)
        cam.SetPosition(*(mid + sun * reach * 3))
        cam.SetViewUp(*((0.0, 1.0, 0.0) if abs(sun[2]) > 0.95 else (0.0, 0.0, 1.0)))
        cam.SetParallelScale(reach)
        cam.SetClippingRange(reach * 1.5, reach * 4.5)
        self._sun.render_window.Render()
        return _pixels(self._sun), _matrix(self._sun.renderer), reach

    def _shadow(self, rgb, m, reach) -> np.ndarray:
        """(H, W) 0 to 1: how much of each pixel's sunlight is kept out."""
        seen, places = self._places()
        far = _depths(rgb)
        n = far.shape[0]
        # a point is in the shade when it is farther than everything the sun sees round it (3 x 3): a slanted wall or
        # the ground never shades itself that way, however low the sun
        for axis in (0, 1):
            a = np.moveaxis(far.copy(), axis, 0)
            b = np.moveaxis(far, axis, 0)
            np.maximum(b[1:], a[:-1], out=b[1:])
            np.maximum(b[:-1], a[1:], out=b[:-1])
        p = places @ m[:3, :3].T + m[:3, 3]
        depth = (p[:, 2] + 1) / 2 - 0.01 / (3.0 * reach) - 1e-6  # 1 cm nearer the sun than it is
        x, y = (p[:, 0] + 1) / 2 * n - 0.5, (p[:, 1] + 1) / 2 * n - 0.5
        shade = np.zeros(len(p), np.float32)
        for dx, dy in ((-0.25, -0.25), (0.25, -0.25), (-0.25, 0.25), (0.25, 0.25)):
            ix, iy = np.rint(x + dx).astype(np.int64), np.rint(y + dy).astype(np.int64)
            ok = (ix >= 0) & (iy >= 0) & (ix < n) & (iy < n)
            shade[ok] += depth[ok] > far[iy[ok], ix[ok]]
        out = np.zeros(seen.shape, np.float32)
        out[seen] = shade / 4.0
        return out

    def prepare(self, sun):
        """The part that draws, for the picture with the sun in direction *sun* (None: after sunset): call it on the
        thread that made this. Returns a function that works out the picture, which may run on another thread."""
        if "dark" not in self._plain:
            self._plain["dark"] = self._shot(None)
            self._plain["measured"] = self._prepare_places()
        dark = self._plain["dark"].astype(np.float32)
        if sun is None:
            return lambda: self._smaller(dark * np.array([0.42, 0.46, 0.60], np.float32))
        lit, seen_by_sun = self._shot(sun), self._depth_from_sun(sun)

        def work():
            keep = 1.0 - self._shadow(*seen_by_sun)[..., None]
            return self._smaller(dark + (lit.astype(np.float32) - dark) * keep)

        return work

    def picture(self, sun) -> np.ndarray:
        """(H, W, 3) bytes: the design with the sun in direction *sun*, or after sunset (None)."""
        return self.prepare(sun)()

    def _smaller(self, img) -> np.ndarray:
        img = np.clip(img, 0, 255)[::-1]
        k = self.OVER
        h, w = img.shape[0] // k * k, img.shape[1] // k * k
        small = img[:h, :w].reshape(h // k, k, w // k, k, 3).mean(axis=(1, 3))
        return np.rint(small).astype(np.uint8)

    def north_on_picture(self, north: float) -> tuple[float, float] | None:
        """Which way true north points on the pictures (x right, y up; length 1); None when it points into them."""
        e, n = unturn_xy(0.0, 1.0, north)
        mid = (self.lo + self.hi) / 2
        step = max(1.0, float(np.linalg.norm(self.hi - self.lo)) * 0.1)
        m = _matrix(self._view.renderer)
        a, b = (m @ np.array([*q, 1.0]) for q in (mid, mid + np.array([e, n, 0.0]) * step))
        if a[3] <= 0 or b[3] <= 0:
            return None
        d = (b[:2] / b[3] - a[:2] / a[3]) * np.array([self.size[0] / self.size[1], 1.0])
        length = float(np.hypot(*d))
        return None if length < 1e-6 else (float(d[0] / length), float(d[1] / length))


# ------------------------------------------------------------------ the page
def _day_text(day: _dt.date, name: str) -> str:
    text = f"{day.day} {day.strftime('%B')} {day.year}"
    return f"{text} · {name}" if name else text


def lay_out(study: Study, shots: list[dict], pictures: list[np.ndarray], north_arrow=None):
    """The page as a PIL picture: a row for each day (one day: as many rows as look best), each picture with its clock
    time and where the sun is."""
    from PIL import Image, ImageDraw

    from .view_mark import label_font

    if not pictures or len(pictures) != len(shots):
        raise StudyError("There are no pictures to lay out.")
    ph, pw = pictures[0].shape[:2]
    if len(study.days) == 1:
        n = len(pictures)
        cols = min(range(1, n + 1), key=lambda c: (abs(math.log((c * pw) / (math.ceil(n / c) * ph * 1.15) / 1.414)), c))
    else:
        cols = len(study.hours)
    rows = math.ceil(len(pictures) / cols)
    unit = max(10, round(pw / 24))
    gap, head, cap, day_h = unit, unit * 5, round(unit * 2.6), unit * 2 if len(study.days) > 1 else 0
    page = Image.new("RGB", (gap + cols * (pw + gap), head + rows * (day_h + ph + cap + gap) + unit * 2), "white")
    d = ImageDraw.Draw(page)
    ink, soft = (28, 32, 38), (104, 112, 122)

    def write(x, y, text, px, colour=ink, anchor="la"):
        d.text((x, y), text, font=label_font(max(8, int(px)), text), fill=colour, anchor=anchor)

    title = study.title or "Sun study"
    write(gap, unit * 0.8, title, unit * 1.8)
    where = f"{study.place} · " if study.place else ""
    days = _day_text(*study.days[0]) + " · " if len(study.days) == 1 else ""
    write(gap, unit * 3.1, f"{days}{where}{abs(study.lat):.3f}° {'N' if study.lat >= 0 else 'S'}, {abs(study.lon):.3f}° "
          f"{'E' if study.lon >= 0 else 'W'} · clock times in {zone_text(study.zone)}", unit, soft)
    if north_arrow is not None:
        ax, ay = north_arrow
        cx, cy, r = page.width - gap - unit * 1.6, unit * 2.7, unit * 1.2
        tip = (cx + ax * r, cy - ay * r)
        side = (-ay * r * 0.45, -ax * r * 0.45)
        tail = (cx - ax * r * 0.7, cy + ay * r * 0.7)
        d.polygon([tip, (tail[0] + side[0], tail[1] + side[1]), (cx - ax * r * 0.35, cy + ay * r * 0.35),
                   (tail[0] - side[0], tail[1] - side[1])], fill=ink)
        write(tip[0] + ax * unit * 0.8, tip[1] - ay * unit * 0.8, "N", unit, ink, "mm")
    for i, (shot, pic) in enumerate(zip(shots, pictures)):
        row, col = divmod(i, cols)
        x, y = gap + col * (pw + gap), head + row * (day_h + ph + cap + gap)
        if day_h and col == 0:
            write(x, y, _day_text(shot["day"], shot["name"]), unit * 1.25)
        page.paste(Image.fromarray(pic), (x, y + day_h))
        d.rectangle([x, y + day_h, x + pw - 1, y + day_h + ph - 1], outline=(190, 196, 203))
        time_font = unit * 1.5
        write(x, y + day_h + ph + unit * 0.4, clock_text(shot["clock"]), time_font)
        if shot["sun"] is None:
            note = "the sun is down"
        else:
            side = SIDES[int(((shot["azimuth"] + 22.5) % 360) // 45)]
            note = f"sun {shot['elevation']:.0f}° high in the {side}"
        write(x + pw, y + day_h + ph + unit * 0.8, note, unit * 0.95, soft, "ra")
    return page


def save_page(page, path) -> Path:
    """Write the page as .png or .pdf (a PDF page is about A3 wide)."""
    path = Path(path)
    kind = path.suffix.lower()
    if kind not in (".png", ".pdf"):
        raise StudyError("Save the sun study as a .png or .pdf file.")
    try:
        if kind == ".pdf":
            page.save(path, "PDF", resolution=max(72.0, page.width / 16.5))
        else:
            page.save(path, "PNG")
    except OSError as e:
        raise StudyError(f"Could not write {path.name}: {e.strerror or e}. Is the file open in another program?") from e
    return path
