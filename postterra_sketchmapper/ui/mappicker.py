"""A small map for putting the design on Earth.

The map pictures are Web Mercator tiles: OpenStreetMap streets, or Esri satellite pictures. The design's plan is
drawn on top at its true size. A click puts the design there, dragging moves it, and the round handle turns it.

There is no web browser inside. Tiles come through Qt's network stack, with the app's own User-Agent and no
personal data. They are kept in a disk cache (``<app data>/map_tiles``), so a place seen once shows again when
offline. Without the internet the map is a grey grid with a note, and the place can still be typed. Tests give the
picker a fake fetcher, so they never use the network.

Also here, each sent only when the user asks:

* finding a place by name, and the street address at a point (OpenStreetMap Nominatim, at most one request a
  second);
* reading typed coordinates and Google Maps links (no network at all);
* looking up the ground height (OpenTopoData).
"""
from __future__ import annotations

import json
import math
import re
import time
from collections import OrderedDict, deque
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import unquote, urlencode

import numpy as np
from PySide6 import QtCore, QtGui, QtNetwork, QtWidgets

from ..geo import norm_north, turn_xy
from . import store
from . import theme as th
from .glass import liquid_pictures, paint_liquid_glass

USER_AGENT = b"PostTerraSketchMapper/1.0"  # who is asking (the tile and search policies want a real name)
TILE = 256
MAX_LAT = 85.05112878  # Web Mercator's edge
EARTH_R = 6378137.0
MIN_ZOOM = 2
SOURCES = {  # key: what the switch says, the tile address, the deepest zoom, the credit the map must show
    "streets": {"name": "Streets", "url": "https://tile.openstreetmap.org/{z}/{x}/{y}.png", "max_zoom": 19,
                "credit": "© OpenStreetMap contributors"},
    "satellite": {"name": "Satellite",
                  "url": "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/"
                         "{z}/{y}/{x}",
                  "max_zoom": 19, "credit": "Powered by Esri · Esri, Maxar, Earthstar Geographics, GIS community"},
}
NOMINATIM = "https://nominatim.openstreetmap.org/search"
NOMINATIM_REVERSE = "https://nominatim.openstreetmap.org/reverse"
ELEVATION = "https://api.opentopodata.org/v1/mapzen"  # global terrain heights, metres above sea level


# ---------------------------------------------------------------- Web Mercator
def lonlat_to_world(lon, lat, zoom):
    """World pixel (x, y) of a longitude / latitude at *zoom* (y grows southwards). Works on numbers or arrays."""
    w = TILE * 2.0 ** zoom
    lat = np.clip(lat, -MAX_LAT, MAX_LAT)
    s = np.sin(np.radians(lat))
    x = (np.asarray(lon, float) + 180.0) / 360.0 * w
    y = (0.5 - np.log((1.0 + s) / (1.0 - s)) / (4.0 * math.pi)) * w
    if np.ndim(x) == 0:
        return float(x), float(y)
    return x, y


def world_to_lonlat(x, y, zoom):
    w = TILE * 2.0 ** zoom
    lon = (x / w * 360.0) % 360.0 - 180.0  # the map repeats east-west: any copy gives the same longitude
    lat = math.degrees(math.atan(math.sinh(math.pi - 2.0 * math.pi * y / w)))
    return lon, lat


def metres_per_pixel(lat, zoom) -> float:
    return 2.0 * math.pi * EARTH_R * math.cos(math.radians(lat)) / (TILE * 2.0 ** zoom)


# ---------------------------------------------------------------- typed coordinates and links
_NUM = r"[-+]?\d+(?:\.\d+)?"
_PAIR = re.compile(rf"^\s*([NSEW])?\s*({_NUM})\s*°?\s*([NSEW])?\s*[,;/\s]\s*([NSEW])?\s*({_NUM})\s*°?\s*([NSEW])?\s*$",
                   re.I)
_DMS = re.compile(r"(\d+(?:\.\d+)?)\s*[°º]\s*(?:(\d+(?:\.\d+)?)\s*['′’]\s*)?(?:(\d+(?:\.\d+)?)\s*(?:\"|″|''|”)\s*)?"
                  r"([NSEW])", re.I)


def _plausible(lat, lon):
    return (lat, lon) if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0 else None


def parse_coordinates(text: str):
    """(latitude, longitude) from typed coordinates or a map link, else None.

    Understands "1.5583, 110.3441", "1.5583 N 110.3441 E", 1°33'30"N 110°20'39"E, and links from Google Maps (the
    place's pin, else the view's centre after @), plus ?q= / ?ll= / ?query= links."""
    t = unquote((text or "").strip())
    if not t:
        return None
    for pat in (r"!3d(-?\d+(?:\.\d+)?)!4d(-?\d+(?:\.\d+)?)", r"@(-?\d+(?:\.\d+)?),(-?\d+(?:\.\d+)?)",
                r"[?&](?:q|ll|query|center|destination|daddr)=(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)"):
        m = re.search(pat, t, re.I)
        if m:
            return _plausible(float(m.group(1)), float(m.group(2)))
    dms = _DMS.findall(t)
    if len(dms) == 2:
        lat = lon = None
        for deg, mins, secs, hemi in dms:
            value = float(deg) + float(mins or 0) / 60.0 + float(secs or 0) / 3600.0
            if hemi.upper() in "SW":
                value = -value
            if hemi.upper() in "NS":
                lat = value
            else:
                lon = value
        return _plausible(lat, lon) if lat is not None and lon is not None else None
    m = _PAIR.match(t)
    if not m:
        return None
    a, b = float(m.group(2)), float(m.group(5))
    ha, hb = (m.group(1) or m.group(3) or "").upper(), (m.group(4) or m.group(6) or "").upper()
    if ha in ("S", "W"):
        a = -abs(a)
    if hb in ("S", "W"):
        b = -abs(b)
    if ha in ("E", "W") or hb in ("N", "S") or (not ha and not hb and abs(a) > 90.0 >= abs(b)):
        a, b = b, a  # longitude first
    return _plausible(a, b)


# ---------------------------------------------------------------- place search and ground height
def search_url(query: str, limit: int = 8, near=None) -> str:
    """The place search; *near* (lat, lon) puts places within about 50 km of it first (others still come)."""
    params = {"q": query.strip(), "format": "jsonv2", "limit": int(limit)}
    if near is not None:
        lat, lon = float(near[0]), float(near[1])
        d = 0.5
        params["viewbox"] = f"{lon - d:.4f},{min(lat + d, 85.0):.4f},{lon + d:.4f},{max(lat - d, -85.0):.4f}"
        params["bounded"] = 0
    return NOMINATIM + "?" + urlencode(params)


def address_url(lat: float, lon: float) -> str:
    """The street address at a point (Nominatim reverse, down to buildings)."""
    return NOMINATIM_REVERSE + "?" + urlencode({"lat": f"{lat:.6f}", "lon": f"{lon:.6f}", "format": "jsonv2",
                                                "zoom": 18})


def parse_address(data) -> str | None:
    """The address in Nominatim's reverse answer, else None."""
    try:
        item = json.loads(bytes(data).decode("utf-8"))
    except (ValueError, TypeError, UnicodeDecodeError):
        return None
    name = item.get("display_name") if isinstance(item, dict) and "error" not in item else None
    return str(name) if name else None


def km_between(lat1, lon1, lat2, lon2) -> float:
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = math.sin((p2 - p1) / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(min(1.0, math.sqrt(a)))


def parse_places(data) -> list[dict]:
    """Nominatim's answer as [{"name", "lat", "lon", "box": (south, north, west, east) or None}]."""
    try:
        items = json.loads(bytes(data).decode("utf-8"))
    except (ValueError, TypeError, UnicodeDecodeError):
        return []
    places = []
    for it in items if isinstance(items, list) else []:
        try:
            lat, lon = float(it["lat"]), float(it["lon"])
        except (KeyError, TypeError, ValueError):
            continue
        box = None
        try:
            s, n, w, e = (float(v) for v in it.get("boundingbox") or ())
            box = (s, n, w, e)
        except (TypeError, ValueError):
            pass
        places.append({"name": str(it.get("display_name") or f"{lat:.5f}, {lon:.5f}"), "lat": lat, "lon": lon,
                       "box": box})
    return places


def elevation_url(lat: float, lon: float) -> str:
    return f"{ELEVATION}?locations={lat:.6f},{lon:.6f}"


def parse_elevation(data):
    """The height in metres from OpenTopoData's answer, else None."""
    try:
        value = json.loads(bytes(data).decode("utf-8"))["results"][0]["elevation"]
        return None if value is None else float(value)
    except (ValueError, TypeError, KeyError, IndexError, UnicodeDecodeError):
        return None


_last_call: dict[str, float] = {}


def polite_get(fetcher, url: str, done, min_gap: float = 1.0):
    """fetcher.get(url, done), but never sooner than *min_gap* seconds after the last request to that server."""
    host = QtCore.QUrl(url).host()
    now = time.monotonic()
    wait = _last_call.get(host, -1e9) + min_gap - now
    _last_call[host] = now + max(0.0, wait)
    if wait > 0:
        QtCore.QTimer.singleShot(int(wait * 1000) + 1, lambda: _later(fetcher, url, done))
    else:
        fetcher.get(url, done)


def _later(fetcher, url, done):
    try:
        fetcher.get(url, done)
    except RuntimeError:  # the dialog was closed meanwhile
        pass


# ---------------------------------------------------------------- the network
_E = QtNetwork.QNetworkReply.NetworkError
_NET_DOWN = {_E.ConnectionRefusedError, _E.RemoteHostClosedError, _E.HostNotFoundError, _E.TimeoutError,
             _E.OperationCanceledError, _E.SslHandshakeFailedError, _E.TemporaryNetworkFailureError,
             _E.NetworkSessionFailedError, _E.UnknownNetworkError, _E.ProxyConnectionRefusedError,
             _E.ProxyNotFoundError, _E.ProxyTimeoutError}


class NetworkFetcher(QtCore.QObject):
    """Map tiles and small web requests, with a disk cache.

    * ``tile(key, url, done)`` queues a map tile. At most two download at a time, as the OpenStreetMap tile policy
      asks.
    * ``get(url, done)`` sends one request now.
    * ``done(data, offline)`` gets the bytes, or None. *offline* is True when the internet seems out of reach; the
      bytes then come from the cache, if they are there.
    * ``keep_only(keys)`` forgets queued tiles the view no longer needs, and returns their keys.
    * ``post(url, body, content_type, done)`` sends *body* now (POST, never cached); ``done(answer, status,
      offline)`` gets the answer's bytes (also for a refusal such as 429), the HTTP status (0: no answer) and
      whether the internet seems out of reach.
    """

    MAX_TILES = 2

    def __init__(self, parent=None, cache_dir=None, cache_mb: int = 300):
        super().__init__(parent)
        self._nam = QtNetwork.QNetworkAccessManager(self)
        try:
            if cache_mb > 0:  # 0: no disk cache at all (Send feedback only posts)
                folder = Path(cache_dir) if cache_dir else store.app_data_dir() / "map_tiles"
                folder.mkdir(parents=True, exist_ok=True)
                cache = QtNetwork.QNetworkDiskCache(self)
                cache.setCacheDirectory(str(folder))
                cache.setMaximumCacheSize(int(cache_mb) * 1024 * 1024)
                self._nam.setCache(cache)
        except OSError:
            pass  # no cache: it still works online
        self._queue: deque = deque()
        self._replies: set = set()
        self._tiles_active = 0
        self._stopped = False

    def tile(self, key, url, done):
        self._queue.append((key, url, done))
        self._pump()

    def keep_only(self, keys) -> list:
        dropped = [q[0] for q in self._queue if q[0] not in keys]
        if dropped:
            self._queue = deque(q for q in self._queue if q[0] in keys)
        return dropped

    def get(self, url, done):
        self._send(url, done, tile=False)

    def post(self, url, body: bytes, content_type: str, done, follow_redirects: bool = True):
        """*follow_redirects* False: a 3xx answer comes back as itself (Send feedback: a form that sends you to a
        sign-in page must not count as sent)."""
        if self._stopped:
            return
        req = QtNetwork.QNetworkRequest(QtCore.QUrl(url))
        req.setRawHeader(b"User-Agent", USER_AGENT)
        req.setHeader(QtNetwork.QNetworkRequest.ContentTypeHeader, content_type)
        req.setAttribute(QtNetwork.QNetworkRequest.CacheLoadControlAttribute,
                         QtNetwork.QNetworkRequest.AlwaysNetwork)
        if not follow_redirects:
            req.setAttribute(QtNetwork.QNetworkRequest.RedirectPolicyAttribute,
                             QtNetwork.QNetworkRequest.ManualRedirectPolicy)
        req.setTransferTimeout(60000)
        reply = self._nam.post(req, QtCore.QByteArray(bytes(body)))
        self._replies.add(reply)
        reply.finished.connect(lambda: self._posted(reply, done))

    def _posted(self, reply, done):
        try:
            self._replies.discard(reply)
            status = reply.attribute(QtNetwork.QNetworkRequest.HttpStatusCodeAttribute)
            err = reply.error()
            data = bytes(reply.readAll().data())
            reply.deleteLater()
            if self._stopped:
                return
            status = int(status) if status is not None else 0
            done(data if (data or status) else None, status, not status and err in _NET_DOWN)
        except RuntimeError:  # closed meanwhile
            pass

    def stop(self):
        self._stopped = True
        self._queue.clear()
        for r in list(self._replies):
            r.abort()

    def _pump(self):
        while self._queue and self._tiles_active < self.MAX_TILES and not self._stopped:
            _key, url, done = self._queue.popleft()
            self._send(url, done, tile=True)

    def _send(self, url, done, tile, from_cache=False):
        if self._stopped:
            return
        req = QtNetwork.QNetworkRequest(QtCore.QUrl(url))
        req.setRawHeader(b"User-Agent", USER_AGENT)
        req.setAttribute(QtNetwork.QNetworkRequest.CacheLoadControlAttribute,
                         QtNetwork.QNetworkRequest.AlwaysCache if from_cache
                         else QtNetwork.QNetworkRequest.PreferNetwork)
        req.setTransferTimeout(12000)
        reply = self._nam.get(req)
        self._replies.add(reply)
        if tile:
            self._tiles_active += 1
        reply.finished.connect(lambda: self._finished(reply, url, done, tile, from_cache))

    def _finished(self, reply, url, done, tile, from_cache):
        try:
            self._replies.discard(reply)
            if tile:
                self._tiles_active -= 1
            err = reply.error()
            data = bytes(reply.readAll().data()) if err == _E.NoError else None
            reply.deleteLater()
            if self._stopped:
                return
            if data is None and not from_cache and err in _NET_DOWN:  # offline: try what was kept before
                self._send(url, lambda d, _off: done(d, True), tile, from_cache=True)
                return
            done(data, data is None and (from_cache or err in _NET_DOWN))
            if tile:
                self._pump()
        except RuntimeError:  # the map was closed meanwhile
            pass


# ---------------------------------------------------------------- the map
class MapPicker(QtWidgets.QWidget):
    """The map: pan by dragging, zoom with the wheel (about the cursor) or the + / − buttons.

    The design is given as footprints in the drawing's metres (``set_design``) and placed by ``set_place`` and
    ``set_north``, or shown fixed at real longitudes / latitudes (``set_fixed``: a scan with real coordinates, which
    cannot be moved here). The signals fire only for the user's own moves."""

    placeChanged = QtCore.Signal(float, float)  # latitude, longitude of the drawing's origin
    northChanged = QtCore.Signal(float)  # degrees clockwise from north that the drawing's +Y points
    areaResized = QtCore.Signal(float)  # metres across, while a corner of the Map size's square is dragged

    FILL = QtGui.QColor(255, 122, 26, 115)
    EDGE = QtGui.QColor(214, 84, 0)
    HANDLE_HIT = 14.0
    CORNER_HIT = 10.0

    def __init__(self, parent=None, fetcher=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.setMinimumSize(320, 260)
        self.setCursor(QtCore.Qt.OpenHandCursor)
        self.fetcher = fetcher if fetcher is not None else NetworkFetcher(self)
        self.source = "streets"
        self.zoom = MIN_ZOOM
        self._cx, self._cy = lonlat_to_world(0.0, 20.0, self.zoom)
        self._tiles: OrderedDict = OrderedDict()
        self._failed: dict = {}
        self._pending: set = set()
        self.offline = False
        self._place = None  # (lat, lon) of the drawing's origin
        self._north = 0.0
        self._local: list = []  # footprints: [[ring (N, 2) in the drawing's metres, ...], ...]
        self._fixed = None  # or footprints in (lon, lat)
        self._area = None  # the Map size: the ground the map under the design will cover, a ring in the drawing's m
        self._area_fixed = None  # or that ring in (lon, lat), for a scan placed by its coordinate system
        self.movable = True
        self._drag = None
        self._wheel = 0
        self._want_fit = False  # fit the design again once the map has its real size
        self.corner_radius = 0.0  # rounded corners: what is behind the map (the window's colour field) shows outside
        self._cards: list = []  # floating glass cards over the map: [widget, "left" | "top-right", corner radius]
        self.compass_top = 30.0  # the compass's middle, below a top-right card
        self._frame = None  # the map as last drawn: the glass over it blurs this
        self.zoom_in_button = self._zoom_button("+", "Zoom in (or scroll)", 1)
        self.zoom_out_button = self._zoom_button("−", "Zoom out (or scroll)", -1)

    def _zoom_button(self, text, tip, steps):
        b = QtWidgets.QToolButton(self)
        b.setText(text)
        b.setToolTip(tip)
        b.setFixedSize(30, 30)
        b.setCursor(QtCore.Qt.PointingHandCursor)
        # on the glass pill the map draws behind the two buttons; the text takes the theme's colour
        b.setStyleSheet("QToolButton { background: transparent; border: none; border-radius: 15px; font-size: 17px; "
                        "font-weight: 600; padding: 0; } QToolButton:hover { background: rgba(128, 128, 128, 60); }"
                        "QToolButton:pressed { background: rgba(128, 128, 128, 100); }")
        b.clicked.connect(lambda: self._user_zoom(steps, self._mid()))
        return b

    def resizeEvent(self, e):
        self.place_cards()
        super().resizeEvent(e)
        if self._want_fit:
            self.fit_design()

    # ------------------------------------------------------------ cards floating over the map
    MARGIN = 10

    def add_card(self, widget: QtWidgets.QWidget, where: str = "left", radius: float = 16.0) -> None:
        """Float *widget* over the map on liquid glass (the map under it blurred): "left" runs down the map's left
        side, and the view's middle (zoom, fits, the arrow keys) moves into the part right of it; "top-right" takes
        its own size. Clicks and the wheel on a card don't reach the map. Cards are placed when the map changes size
        and when one is added; call place_cards after showing or hiding one."""
        widget.setParent(self)
        widget.setCursor(QtCore.Qt.ArrowCursor)
        # Qt's own stop, not an event filter: a Python filter on the cards would be called while a map left to the
        # garbage collector is torn down (its cards hide as it goes), and crash the process
        widget.setAttribute(QtCore.Qt.WA_NoMousePropagation, True)
        self._cards.append([widget, where, float(radius)])
        widget.show()
        self.place_cards()

    def place_cards(self) -> None:
        m = self.MARGIN
        below = None
        for w, where, _r in self._cards:
            if not w.isVisibleTo(self):
                continue
            if where == "left":
                w.setGeometry(m, m, w.minimumWidth() or w.sizeHint().width(), max(1, self.height() - 2 * m))
            else:
                hint = w.sizeHint()
                w.setGeometry(self.width() - m - hint.width(), m, hint.width(), hint.height())
                below = m + hint.height()
        self.compass_top = below + 12 + 17 if below is not None else 30.0
        x = int(self.free_rect().left()) + m
        self.zoom_in_button.move(x + 2, m + 2)
        self.zoom_out_button.move(x + 2, m + 36)
        self.update()

    def free_rect(self) -> QtCore.QRectF:
        """The part of the map not under a left card."""
        r = QtCore.QRectF(self.rect())
        for w, where, _r in self._cards:
            if where == "left" and w.isVisibleTo(self):
                r.setLeft(max(r.left(), float(w.geometry().right() + 1)))
        return r

    def _mid(self) -> QtCore.QPointF:
        """The view's middle: the middle of the part no card covers."""
        return self.free_rect().center()


    # ------------------------------------------------------------ what is shown
    @property
    def max_zoom(self) -> int:
        return SOURCES[self.source]["max_zoom"]

    def place(self):
        return self._place

    def north(self) -> float:
        return self._north

    def set_source(self, key: str):
        if key in SOURCES and key != self.source:
            self.source = key
            if self.zoom > self.max_zoom:
                self.zoom_at(self.max_zoom - self.zoom, self._mid())
            self.update()

    def set_design(self, footprints):
        """The plan: [[exterior ring, hole rings...], ...], each ring (N, 2) in the drawing's metres."""
        self._local = [[np.asarray(r, float)[:, :2] for r in rings if len(r) >= 3] for rings in footprints or []]
        self._local = [f for f in self._local if f]
        self.update()

    def set_fixed(self, footprints_lonlat):
        """Show the design at these longitudes / latitudes (it can't be moved); None goes back to placing it."""
        if footprints_lonlat is None:
            self._fixed = None
        else:
            self._fixed = [[np.asarray(r, float)[:, :2] for r in rings if len(r) >= 3] for rings in footprints_lonlat]
            self._fixed = [f for f in self._fixed if f]
        self.movable = footprints_lonlat is None
        self.update()

    def set_area(self, ring_local=None, ring_lonlat=None):
        """The ground the satellite map under the design will cover (its Map size), drawn as a dashed outline: a
        ring (N, 2) in the drawing's metres, placed and turned with the design, or one in (lon, lat). None for both:
        no outline."""
        self._area = None if ring_local is None else np.asarray(ring_local, float)[:, :2]
        self._area_fixed = None if ring_lonlat is None else np.asarray(ring_lonlat, float)[:, :2]
        self.update()

    def area_box(self):
        """(south, north, west, east) around the Map size's outline, or None."""
        ring = self._area_lonlat()
        if ring is None:
            return None
        (w, s), (e, n) = ring.min(axis=0), ring.max(axis=0)
        return float(s), float(n), float(w), float(e)

    def set_place(self, lat, lon):
        self._place = None if lat is None or lon is None else (float(lat), float(lon))
        self.update()

    def set_north(self, degrees):
        self._north = norm_north(degrees)
        self.update()

    def center(self):
        """(latitude, longitude) of the middle of the view."""
        lon, lat = world_to_lonlat(self._cx, self._cy, self.zoom)
        return lat, lon

    def center_on(self, lat, lon, zoom=None):
        if zoom is not None:
            self.zoom = int(min(max(zoom, MIN_ZOOM), self.max_zoom))
        self._cx, self._cy = lonlat_to_world(lon, lat, self.zoom)
        self.update()

    def show_box(self, south, north, west, east, fill=0.6, most=None):
        """Zoom and move so the box fills about *fill* of the view (zoom at most *most*)."""
        free = self.free_rect()
        w, h = max(free.width(), 240), max(free.height(), 200)
        top = int(min(most or self.max_zoom, self.max_zoom))
        z = MIN_ZOOM
        for z in range(top, MIN_ZOOM - 1, -1):
            x0, y0 = lonlat_to_world(west, north, z)
            x1, y1 = lonlat_to_world(east, south, z)
            if abs(x1 - x0) <= w * fill and abs(y1 - y0) <= h * fill:
                break
        self.zoom = z
        x0, y0 = lonlat_to_world(west, north, z)
        x1, y1 = lonlat_to_world(east, south, z)
        self._cx, self._cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        self.update()

    def design_box(self):
        """(south, north, west, east) around the design as shown, or None."""
        pts = [r for rings in self._rings_lonlat() for r in rings]
        if pts:
            allp = np.vstack(pts)
            (w, s), (e, n) = allp.min(axis=0), allp.max(axis=0)
            return float(s), float(n), float(w), float(e)
        if self._place:
            lat, lon = self._place
            dlat = 60.0 / 111320.0
            dlon = dlat / max(math.cos(math.radians(lat)), 0.05)
            return lat - dlat, lat + dlat, lon - dlon, lon + dlon
        return None

    def fit_design(self):
        """Zoom to the design (True), or leave the view when there is nothing placed yet (False)."""
        box = self.design_box()
        if box is None:
            return False
        s, n, w, e = box
        pad_lat, pad_lon = max((n - s) * 0.05, 1e-5), max((e - w) * 0.05, 1e-5)
        self.show_box(s - pad_lat, n + pad_lat, w - pad_lon, e + pad_lon, fill=0.55, most=19)
        return True

    def request_fit(self):
        """Fit the design now, and again when the map gets its real size (until the user moves the view)."""
        self._want_fit = self.fit_design()
        return self._want_fit

    def stop(self):
        stop = getattr(self.fetcher, "stop", None)
        if stop:
            stop()

    # ------------------------------------------------------------ geometry
    def _rings_lonlat(self):
        if self._fixed is not None:
            return self._fixed
        if not self._place or not self._local:
            return []
        return [[self._local_lonlat(r) for r in rings] for rings in self._local]

    def _local_lonlat(self, r):
        """A ring in the drawing's metres at its place on the map, turned (needs a place)."""
        lat0, lon0 = self._place
        k = 180.0 / math.pi / EARTH_R
        c = max(math.cos(math.radians(lat0)), 1e-6)
        e, n = turn_xy(r[:, 0], r[:, 1], self._north)
        return np.column_stack([lon0 + e * k / c, lat0 + n * k])

    def _area_lonlat(self):
        if self._fixed is not None:
            return self._area_fixed
        if self._area is None or not self._place:
            return None
        return self._local_lonlat(self._area)

    def _origin(self):
        """World pixel of the view's top-left corner (the view's middle, _mid, shows the world pixel _cx, _cy)."""
        mid = self._mid()
        return self._cx - mid.x(), self._cy - mid.y()

    def _near_copy(self, wx):
        """Shift for a world x so it is the copy of the world nearest the view (the map repeats east-west)."""
        ww = TILE * 2.0 ** self.zoom
        return round((self._cx - wx) / ww) * ww

    def _geometry(self):
        """Where things are on screen: design paths, the origin point, the turn handle."""
        ox, oy = self._origin()
        g = SimpleNamespace(paths=[], anchor=None, handle=None, size=0.0, centre=None, area=None, corners=[])
        rings_ll = self._rings_lonlat()
        shift = None
        if self._fixed is None and self._place:
            ax, ay = lonlat_to_world(self._place[1], self._place[0], self.zoom)
            shift = self._near_copy(ax)
            g.anchor = QtCore.QPointF(ax + shift - ox, ay - oy)
        pts = []
        for rings in rings_ll:
            path = QtGui.QPainterPath()
            path.setFillRule(QtCore.Qt.OddEvenFill)
            for r in rings:
                wx, wy = lonlat_to_world(r[:, 0], r[:, 1], self.zoom)
                if shift is None:
                    shift = self._near_copy(float(wx[0]))
                sx, sy = wx + shift - ox, wy - oy
                path.addPolygon(QtGui.QPolygonF([QtCore.QPointF(a, b) for a, b in zip(sx, sy)]))
                path.closeSubpath()
                pts.append(np.column_stack([sx, sy]))
            g.paths.append(path)
        area = self._area_lonlat()
        if area is not None and len(area) >= 3:
            wx, wy = lonlat_to_world(area[:, 0], area[:, 1], self.zoom)
            if shift is None:
                shift = self._near_copy(float(wx[0]))
            pts_area = [QtCore.QPointF(a + shift - ox, b - oy) for a, b in zip(wx, wy)]
            g.area = QtGui.QPainterPath()
            g.area.addPolygon(QtGui.QPolygonF(pts_area))
            g.area.closeSubpath()
            g.corners = pts_area if len(pts_area) == 4 else []  # the square's handles: drag one to resize it
        if pts:
            allp = np.vstack(pts)
            lo, hi = allp.min(axis=0), allp.max(axis=0)
            g.size = float(max(hi - lo))
            g.centre = QtCore.QPointF(*((lo + hi) / 2.0))
        if g.anchor is not None and self.movable:
            reach = 0.0
            if pts:
                reach = float(np.max(np.hypot(allp[:, 0] - g.anchor.x(), allp[:, 1] - g.anchor.y())))
            radius = max(58.0, reach + 30.0)
            radius = min(radius, max(58.0, 0.42 * min(self.width(), self.height())))
            t = math.radians(self._north)
            g.handle = QtCore.QPointF(g.anchor.x() + radius * math.sin(t), g.anchor.y() - radius * math.cos(t))
        return g

    def _on_design(self, pos, g) -> bool:
        if g.anchor is not None and math.hypot(pos.x() - g.anchor.x(), pos.y() - g.anchor.y()) <= 16:
            return True
        return any(p.contains(pos) for p in g.paths)

    # ------------------------------------------------------------ tiles
    def _visible_tiles(self):
        ox, oy = self._origin()
        n = 1 << self.zoom
        ty0, ty1 = max(0, math.floor(oy / TILE)), min(n - 1, math.floor((oy + self.height()) / TILE))
        tx0, tx1 = math.floor(ox / TILE), math.floor((ox + self.width()) / TILE)
        return [(tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

    def load_visible(self):
        """Ask for the tiles in view that aren't here yet (nearest the middle first)."""
        z, n, src = self.zoom, 1 << self.zoom, self.source
        visible, want = set(), {}
        now = time.monotonic()
        for tx, ty in self._visible_tiles():
            key = (src, z, tx % n, ty)
            visible.add(key)
            if key in self._tiles or key in self._pending or now - self._failed.get(key, -1e9) < 20.0:
                continue
            d = (tx * TILE + TILE / 2 - self._cx) ** 2 + (ty * TILE + TILE / 2 - self._cy) ** 2
            want[key] = min(d, want.get(key, d))
        for key in self.fetcher.keep_only(visible):
            self._pending.discard(key)
        for key in sorted(want, key=want.get):
            self._pending.add(key)
            url = SOURCES[key[0]]["url"].format(z=key[1], x=key[2], y=key[3])
            self.fetcher.tile(key, url, lambda data, offline, k=key: self._got(k, data, offline))

    def _got(self, key, data, offline):
        self._pending.discard(key)
        img = QtGui.QImage.fromData(data) if data else QtGui.QImage()
        if img.isNull():
            self._failed[key] = time.monotonic()
        else:
            self._failed.pop(key, None)
            self._tiles[key] = img
            self._tiles.move_to_end(key)
            while len(self._tiles) > 260:
                self._tiles.popitem(last=False)
        self.offline = bool(offline)
        self.update()

    def _draw_parent(self, p, target, x, y) -> bool:
        """A blurry stand-in from a wider tile already here, while the sharp one comes."""
        for dz in range(1, 7):
            pz = self.zoom - dz
            if pz < 0:
                break
            img = self._tiles.get((self.source, pz, x >> dz, y >> dz))
            if img is not None:
                size = TILE / (1 << dz)
                src = QtCore.QRectF((x - ((x >> dz) << dz)) * size, (y - ((y >> dz) << dz)) * size, size, size)
                p.drawImage(target, img, src)
                return True
        return False

    # ------------------------------------------------------------ painting
    def paintEvent(self, _e):
        frame = self._render_frame()
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        if self.corner_radius > 0:
            path = QtGui.QPainterPath()
            r = th.radius(self.corner_radius)  # as the theme rounds corners
            path.addRoundedRect(QtCore.QRectF(self.rect()), r, r)
            p.setClipPath(path)
        p.drawImage(QtCore.QPoint(0, 0), frame)
        p.setClipping(False)
        for w, _where, radius in self._cards:
            if w.isVisibleTo(self):
                self._glass(p, QtCore.QRectF(w.geometry()), radius)
        self._paint_zoom(p)
        self._paint_compass(p)
        self._paint_scale(p)
        self._paint_credit(p)
        self._paint_note(p)
        p.end()
        self.load_visible()

    def _render_frame(self) -> QtGui.QImage:
        """The tiles and the design, drawn into a picture the size of the map (kept for the next time)."""
        dpr = max(1.0, self.devicePixelRatioF())
        w, h = max(1, round(self.width() * dpr)), max(1, round(self.height() * dpr))
        frame = self._frame
        if frame is None or frame.width() != w or frame.height() != h:
            frame = QtGui.QImage(w, h, QtGui.QImage.Format_RGB32)
            frame.setDevicePixelRatio(dpr)
            self._frame = frame
        p = QtGui.QPainter(frame)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        p.fillRect(self.rect(), QtGui.QColor(214, 218, 224))
        ox, oy = self._origin()
        n = 1 << self.zoom
        for tx, ty in self._visible_tiles():
            key = (self.source, self.zoom, tx % n, ty)
            target = QtCore.QRectF(tx * TILE - ox, ty * TILE - oy, TILE, TILE)
            img = self._tiles.get(key)
            if img is not None:
                self._tiles.move_to_end(key)
                p.drawImage(target, img)
            elif not self._draw_parent(p, target, tx % n, ty):
                p.fillRect(target, QtGui.QColor(229, 231, 235))
                p.setPen(QtGui.QPen(QtGui.QColor(208, 212, 218), 1))
                p.drawRect(target)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        self._paint_design(p, self._geometry())
        p.end()
        return frame

    def _palette(self) -> dict:
        return th.palette(th.current_theme())

    def _glass(self, p, rect: QtCore.QRectF, radius: float) -> None:
        """Liquid glass in *rect*: the map under it blurred, tinted for the theme, with the bright rim. Small chips
        are frosted all over; big cards bend the map along their rim too."""
        pal = self._palette()
        deep = lens = None
        frame = self._frame
        if frame is not None:
            dpr = frame.devicePixelRatio()
            src = QtCore.QRect(int(rect.x() * dpr), int(rect.y() * dpr), max(1, round(rect.width() * dpr)),
                               max(1, round(rect.height() * dpr))).intersected(frame.rect())
            if not src.isEmpty():
                small = min(rect.width(), rect.height()) < 60
                light = th.qcolor(pal["backdrop"]).lightness() > 128
                deep, lens, _lum = liquid_pictures(frame.copy(src), 10 if small else 26, light)
                lens = None if small else lens
        paint_liquid_glass(p, rect, radius, deep, lens, pal)

    def _paint_zoom(self, p):
        """The glass pill behind the + and − buttons."""
        b = self.zoom_in_button.geometry()
        rect = QtCore.QRectF(b.x() - 2, b.y() - 2, b.width() + 4, 2 * 34 - 2 + 4)
        self._glass(p, rect, rect.width() / 2)
        p.setPen(QtGui.QPen(th.qcolor(self._palette()["glass_line"]), 1))
        y = rect.top() + rect.height() / 2
        p.drawLine(QtCore.QPointF(rect.left() + 8, y), QtCore.QPointF(rect.right() - 8, y))

    def _paint_design(self, p, g):
        if g.area is not None:  # the Map size: dashed, under the design, with a handle at each corner
            p.setBrush(QtCore.Qt.NoBrush)
            p.strokePath(g.area, QtGui.QPen(QtGui.QColor(255, 255, 255, 190), 4.0))
            p.strokePath(g.area, QtGui.QPen(self.EDGE, 2.0, QtCore.Qt.DashLine))
            p.setPen(QtGui.QPen(self.EDGE, 1.6))
            p.setBrush(QtGui.QColor(255, 255, 255))
            for c in g.corners:
                p.drawRect(QtCore.QRectF(c.x() - 4.5, c.y() - 4.5, 9.0, 9.0))
        for path in g.paths:
            p.fillPath(path, self.FILL)
            p.strokePath(path, QtGui.QPen(QtGui.QColor(255, 255, 255, 210), 4.0))
            p.strokePath(path, QtGui.QPen(self.EDGE, 2.0))
        tiny = g.size < 14.0
        if tiny and (g.anchor is not None or g.centre is not None):  # too small to see: a pin shows where it is
            self._paint_pin(p, g.anchor if g.anchor is not None else g.centre)
        if g.anchor is not None and not tiny:
            p.setPen(QtGui.QPen(self.EDGE, 2))
            p.setBrush(QtGui.QColor(255, 255, 255))
            p.drawEllipse(g.anchor, 4.5, 4.5)
        if g.handle is not None:
            pen = QtGui.QPen(QtGui.QColor(214, 84, 0, 200), 1.6, QtCore.Qt.DashLine)
            p.setPen(pen)
            p.drawLine(g.anchor, g.handle)
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 4))
            p.setBrush(self.EDGE)
            p.drawEllipse(g.handle, 10, 10)
            hx, hy = g.handle.x(), g.handle.y()
            p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 1.7))
            p.setBrush(QtCore.Qt.NoBrush)
            p.drawArc(QtCore.QRectF(hx - 5, hy - 5, 10, 10), 90 * 16, -280 * 16)  # a "turn" arrow
            p.setPen(QtCore.Qt.NoPen)
            p.setBrush(QtGui.QColor(255, 255, 255))
            p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(hx - 0.5, hy - 8.4), QtCore.QPointF(hx + 3.6, hy - 5),
                                           QtCore.QPointF(hx - 0.5, hy - 1.6)]))

    def _paint_pin(self, p, at):
        x, y = at.x(), at.y()
        path = QtGui.QPainterPath()
        path.moveTo(x, y)
        path.cubicTo(x - 4, y - 9, x - 11, y - 14, x - 11, y - 21)
        path.arcTo(QtCore.QRectF(x - 11, y - 32, 22, 22), 180, -180)
        path.cubicTo(x + 11, y - 14, x + 4, y - 9, x, y)
        p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2))
        p.setBrush(self.EDGE)
        p.drawPath(path)
        p.setBrush(QtGui.QColor(255, 255, 255))
        p.setPen(QtCore.Qt.NoPen)
        p.drawEllipse(QtCore.QPointF(x, y - 21), 4, 4)

    def _paint_compass(self, p):
        c = QtCore.QPointF(self.width() - self.MARGIN - 18, self.compass_top)
        self._glass(p, QtCore.QRectF(c.x() - 17, c.y() - 17, 34, 34), 17)
        arrow = QtGui.QPolygonF([QtCore.QPointF(c.x(), c.y() - 12), QtCore.QPointF(c.x() - 5, c.y() + 1),
                                 QtCore.QPointF(c.x() + 5, c.y() + 1)])
        p.setPen(QtCore.Qt.NoPen)
        p.setBrush(QtGui.QColor(200, 40, 40))
        p.drawPolygon(arrow)
        f = p.font()
        f.setPointSizeF(7.5)
        f.setBold(True)
        p.setFont(f)
        p.setPen(th.qcolor(self._palette()["text"]))
        p.drawText(QtCore.QRectF(c.x() - 8, c.y() + 1, 16, 12), QtCore.Qt.AlignCenter, "N")

    def _paint_scale(self, p):
        lat, _lon = self.center()
        mpp = metres_per_pixel(lat, self.zoom)
        length = 1.0
        for k in range(-1, 8):
            for m in (1, 2, 5):
                if m * 10 ** k / mpp <= 120:
                    length = m * 10 ** k
        px = length / mpp
        text = f"{length / 1000:g} km" if length >= 1000 else f"{length:g} m"
        f = p.font()
        f.setPointSizeF(8)
        f.setBold(False)
        p.setFont(f)
        x0 = self.free_rect().left() + self.MARGIN
        rect = QtCore.QRectF(x0, self.height() - 38, px + 20, 28)
        self._glass(p, rect, 9)
        y = rect.bottom() - 8
        x = x0 + 10
        p.setPen(QtGui.QPen(th.qcolor(self._palette()["text"]), 1.6))
        p.drawLine(QtCore.QPointF(x, y), QtCore.QPointF(x + px, y))
        p.drawLine(QtCore.QPointF(x, y - 4), QtCore.QPointF(x, y))
        p.drawLine(QtCore.QPointF(x + px, y - 4), QtCore.QPointF(x + px, y))
        p.drawText(QtCore.QRectF(x, rect.top() + 3, px, 12), QtCore.Qt.AlignCenter, text)

    def _paint_credit(self, p):
        f = p.font()
        f.setPointSizeF(7.5)
        f.setBold(False)
        p.setFont(f)
        text = SOURCES[self.source]["credit"]
        w = p.fontMetrics().horizontalAdvance(text) + 18
        rect = QtCore.QRectF(self.width() - self.MARGIN - w, self.height() - self.MARGIN - 20, w, 20)
        self._glass(p, rect, 10)
        p.setPen(th.qcolor(self._palette()["muted"]))
        p.drawText(rect, QtCore.Qt.AlignCenter, text)

    def note(self) -> str:
        """The line shown at the top of the map ('' for none)."""
        if self.offline:
            return "No internet: only map pictures seen before can show. You can still type the latitude and longitude."
        if self.movable and self._place is None:
            return "Click the map where the design goes, or search for the place."
        return ""

    def _paint_note(self, p):
        text = self.note()
        if not text:
            return
        f = p.font()
        f.setPointSizeF(9)
        f.setBold(False)
        p.setFont(f)
        fm = p.fontMetrics()
        free = self.free_rect()
        room = max(120.0, free.width() - 2 * self.MARGIN - 40)
        w = min(fm.horizontalAdvance(text) + 32, room)
        h = fm.height() * (1 if w < room else 2) + 16
        rect = QtCore.QRectF(free.center().x() - w / 2, self.height() - 48 - h, w, h)  # above the scale
        self._glass(p, rect, min(h / 2, 16))
        light = th.qcolor(self._palette()["backdrop"]).lightness() > 128
        p.setPen((QtGui.QColor(150, 60, 0) if light else QtGui.QColor(255, 170, 90)) if self.offline
                 else th.qcolor(self._palette()["text"]))
        p.drawText(rect.adjusted(12, 4, -12, -4), QtCore.Qt.AlignCenter | QtCore.Qt.TextWordWrap, text)

    # ------------------------------------------------------------ the mouse and keys
    def _clamp(self):
        ww = TILE * 2.0 ** self.zoom
        self._cx %= ww
        self._cy = min(max(self._cy, 0.0), ww)

    def zoom_at(self, steps, pos):
        """Zoom by whole steps, keeping the point under *pos* still."""
        nz = int(min(max(self.zoom + steps, MIN_ZOOM), self.max_zoom))
        if nz == self.zoom:
            return
        mid = self._mid()
        dx, dy = pos.x() - mid.x(), pos.y() - mid.y()
        f = 2.0 ** (nz - self.zoom)
        self._cx, self._cy = (self._cx + dx) * f - dx, (self._cy + dy) * f - dy
        self.zoom = nz
        self._clamp()
        self.update()

    def _user_zoom(self, steps, pos):
        self._want_fit = False
        self.zoom_at(steps, pos)

    def _place_at(self, pos):
        ox, oy = self._origin()
        lon, lat = world_to_lonlat(ox + pos.x(), oy + pos.y(), self.zoom)
        lat = min(max(lat, -85.0), 85.0)
        self._place = (lat, lon)
        self.update()
        self.placeChanged.emit(lat, lon)

    # ------------------------------------------------------------ the Map size's square
    def _corner_at(self, pos, g):
        """The square's corner under *pos* (a QPointF on screen), or None."""
        for c in g.corners:
            if math.hypot(pos.x() - c.x(), pos.y() - c.y()) <= self.CORNER_HIT:
                return c
        return None

    @staticmethod
    def _area_mid(g) -> QtCore.QPointF:
        return QtCore.QPointF(sum(c.x() for c in g.corners) / 4.0, sum(c.y() for c in g.corners) / 4.0)

    def _size_at(self, pos, g):
        """Metres across the square whose corner is dragged to *pos*: it stays round its middle, and its size is
        twice the farther of the mouse's distances from the middle along the square's own sides (so a turned
        design works too)."""
        if len(g.corners) != 4:
            return None
        c0, c1, c3 = g.corners[0], g.corners[1], g.corners[3]
        mid = self._area_mid(g)
        ux, uy = pos.x() - mid.x(), pos.y() - mid.y()
        half = 0.0
        for end in (c1, c3):  # the square's two side directions on screen
            ax, ay = end.x() - c0.x(), end.y() - c0.y()
            n = math.hypot(ax, ay)
            if n > 1e-9:
                half = max(half, abs(ux * ax + uy * ay) / n)
        _lon, lat = world_to_lonlat(*self._screen_to_world(mid), self.zoom)
        return 2.0 * half * metres_per_pixel(lat, self.zoom)

    def _screen_to_world(self, at):
        ox, oy = self._origin()
        return at.x() + ox, at.y() + oy

    def mousePressEvent(self, e):
        if e.button() != QtCore.Qt.LeftButton:
            return super().mousePressEvent(e)
        pos = e.position()
        self._want_fit = False
        g = self._geometry()
        if self.movable and g.handle is not None and \
                math.hypot(pos.x() - g.handle.x(), pos.y() - g.handle.y()) <= self.HANDLE_HIT:
            self._drag = ("turn",)
            self.setCursor(QtCore.Qt.ClosedHandCursor)
        elif self._corner_at(pos, g) is not None:
            self._drag = ("size",)
        elif self.movable and self._place is not None and self._on_design(pos, g):
            self._drag = ("move", pos.x() - g.anchor.x(), pos.y() - g.anchor.y())
            self.setCursor(QtCore.Qt.SizeAllCursor)
        else:
            self._drag = ("pan", pos, self._cx, self._cy, False)
            self.setCursor(QtCore.Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        pos = e.position()
        if self._drag is None:
            g = self._geometry()
            corner = self._corner_at(pos, g)
            if self.movable and g.handle is not None and \
                    math.hypot(pos.x() - g.handle.x(), pos.y() - g.handle.y()) <= self.HANDLE_HIT:
                self.setCursor(QtCore.Qt.PointingHandCursor)
                self.setToolTip("Drag to turn the design")
            elif corner is not None:
                mid = self._area_mid(g)
                down_right = (corner.x() - mid.x()) * (corner.y() - mid.y()) > 0  # a "\" corner, else a "/" one
                self.setCursor(QtCore.Qt.SizeFDiagCursor if down_right else QtCore.Qt.SizeBDiagCursor)
                self.setToolTip("Drag to change the Map size: the ground the satellite map under the design covers")
            elif self.movable and self._place is not None and self._on_design(pos, g):
                self.setCursor(QtCore.Qt.SizeAllCursor)
                self.setToolTip("Drag to move the design")
            else:
                self.setCursor(QtCore.Qt.OpenHandCursor)
                self.setToolTip("")
            return
        kind = self._drag[0]
        if kind == "pan":
            _k, start, cx, cy, moved = self._drag
            dx, dy = pos.x() - start.x(), pos.y() - start.y()
            if moved or abs(dx) + abs(dy) > 4:
                self._drag = ("pan", start, cx, cy, True)
                self._cx, self._cy = cx - dx, cy - dy
                self._clamp()
                self.update()
        elif kind == "size":
            metres = self._size_at(pos, self._geometry())
            if metres is not None:
                self.areaResized.emit(metres)
        elif kind == "move":
            self._place_at(QtCore.QPointF(pos.x() - self._drag[1], pos.y() - self._drag[2]))
        elif kind == "turn":
            a = self._geometry().anchor
            angle = math.degrees(math.atan2(pos.x() - a.x(), -(pos.y() - a.y())))
            step = 15.0 if e.modifiers() & QtCore.Qt.ShiftModifier else 0.5
            self._north = norm_north(round(angle / step) * step)
            self.update()
            self.northChanged.emit(self._north)

    def mouseReleaseEvent(self, e):
        if e.button() != QtCore.Qt.LeftButton:
            return super().mouseReleaseEvent(e)
        drag, self._drag = self._drag, None
        if drag and drag[0] == "pan" and not drag[4] and self.movable:
            self._place_at(e.position())  # a click puts the design there
        self.setCursor(QtCore.Qt.OpenHandCursor)

    def wheelEvent(self, e):
        self._wheel += e.angleDelta().y()
        steps = int(self._wheel / 120)
        if steps:
            self._wheel -= steps * 120
            self._user_zoom(steps, e.position())
        e.accept()

    def keyPressEvent(self, e):
        k = e.key()
        mid = self._mid()
        moves = {QtCore.Qt.Key_Left: (-100, 0), QtCore.Qt.Key_Right: (100, 0), QtCore.Qt.Key_Up: (0, -100),
                 QtCore.Qt.Key_Down: (0, 100)}
        if k in (QtCore.Qt.Key_Plus, QtCore.Qt.Key_Equal):
            self._user_zoom(1, mid)
        elif k == QtCore.Qt.Key_Minus:
            self._user_zoom(-1, mid)
        elif k in moves:
            self._want_fit = False
            self._cx += moves[k][0]
            self._cy += moves[k][1]
            self._clamp()
            self.update()
        else:
            super().keyPressEvent(e)
