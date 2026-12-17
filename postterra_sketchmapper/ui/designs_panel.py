"""The Designs panel (in the panel tray, and ☰ Tools › Designs): the design library of designs.py, like SketchUp's
architecture extensions. Pick a kind (Buildings, Stairs, Escalators, Lifts, Pillars, Doors, Windows, Balconies,
Roofs, Walls, Outdoor) or search all of them, click a tile, set its sizes, then click where it goes: the ground for a
ready building, stairs, a lift, pillars or a tree; a wall for doors and windows (pushed into the wall) and for
balconies (hung on it); a building for roofs and wall designs. Each tile is a small drawing of the real design,
drawn when its kind is first shown. The Community kind shows presets other users shared (ui/community_panel.py).
Under the sizes, Scale makes the whole design bigger or smaller (designs.scaled); a preview card beside the panel
shows it in 3D as it will go in (ui/design_preview.py).

A picture of each design ships with the app (icons/design_pictures). One whose code has changed since is drawn again
by a helper program (ui/tile_worker.py) and kept on disk (<app data>/design_tiles), so the window never waits for a
drawing. The tiles of the first kind wait until the panel is first shown, and then take a few at a time."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import threading
import time
from functools import lru_cache
from pathlib import Path

import numpy as np
import shiboken6
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import designs as ds
from ..design_sizes import linked_keys
from ..design_sizes import summary as size_summary
from ..escalator_anim import EscalatorAnimConfig
from ..sourcehash import code_bytes
from .community_panel import CommunityView
from .escalator_anim_tools import EscalatorPlaceOptions
from .sizes_editor import TIPS as SIZE_TIPS
from .sizes_editor import settle_boxes

COLUMNS = 3
COMMUNITY = "Community"  # the kind button of shared presets (after the built-in kinds)
ICON = 52  # px, the drawing on a tile
TILE_BUDGET_MS = 12.0  # max ms spent synchronously drawing tiles per event-loop turn (keeps UI at ~60 fps)
TILE_SCROLL_MAX_H = 336  # max viewport height for large 40-100 tile kinds so Sizes/Scale stay immediately reachable
WALL, WALL_DARK, SKY = (214, 208, 196), (150, 144, 134), (236, 240, 244)
PLACE_WORDS = {"ground": "then click the ground or a floor", "wall": "then click a wall: it is pushed in",
               "facade": "then click a wall: it hangs on it", "roof": "then click a building",
               "material": "then click a building", "site": "then click the ground: the whole building goes there"}


# ------------------------------------------------------------------ the drawings on the tiles
def _wall_around(key, v):
    """A piece of wall round a door or window (for its tile): the surround and the back of the recess."""
    w, h, d = v["width"], v["height"], v["depth"]
    from shapely.geometry import Polygon, box

    hole = Polygon(ds.opening_outline(key, w, h))
    if key == "window_shop":
        hole = Polygon(ds.opening_outline(key, w, h) + (0.0, 0.3))
    low = 0.0 if ds.stands_on_floor(ds.design(key)) else -0.6
    wall = box(-w / 2 - 0.45, low, w / 2 + 0.45, hole.bounds[3] + 0.45).difference(hole)
    m = ds._Mesh()
    m.add(WALL, *ds.front_profile(wall, -0.02, d))
    m.add(WALL_DARK, *ds.front_profile(hole, d, d + 0.05))
    return m


def _scene(key: str):
    """(triangles (n, 3, 3), colours (n, 3)) to draw for the design's tile."""
    d = ds.design(key)
    tris, cols = [], []

    def add(V, F, colour):
        V, F = np.asarray(V, float), np.asarray(F, int)
        tris.append(V[F])
        cols.append(np.tile(np.asarray(colour, float), (len(F), 1)))

    if d.place == "site":
        from .. import design_buildings as db

        for V, F, colour in db.preview(key):
            if len(F):
                add(V, F, colour)
    elif d.place == "facade":
        parts = ds.build(key, d.values())
        for p in parts:
            add(p.vertices, p.faces, p.color)
        V = np.vstack([p.vertices for p in parts])
        lo, hi = V.min(axis=0), V.max(axis=0)
        wall = ds._Mesh()
        wall.add(WALL, *ds.block(lo[0] - 0.4, 0.0, min(lo[2], 0.0) - 0.6, hi[0] + 0.4, 0.3, max(hi[2], 0.0) + 0.4))
        for p in wall.parts("wall"):
            add(p.vertices, p.faces, p.color)
    elif d.place in ("ground", "wall"):
        v = d.values()
        if key in ("colonnade", "arcade"):
            v["count"] = 3
        elif key in ("steel_cpurlin", "steel_hollow"):
            v["length"] = min(v["length"], 0.6)  # show the section profile clearly on the square tile
        for p in ds.build(key, v):
            add(p.vertices, p.faces, p.color)
        if d.place == "wall":
            for p in _wall_around(key, v).parts("wall"):
                add(p.vertices, p.faces, p.color)
            if key == "window_shop":  # the shop window sits 0.3 m up
                for i in range(len(tris) - 2):
                    tris[i] = tris[i] + (0.0, 0.0, 0.3)
    elif d.place == "roof":
        from shapely.geometry import box

        from ..solid import Solid

        poly = box(-3.0, -3.0, 3.0, 3.0) if key == "roof_spire" else box(-5.0, -3.0, 5.0, 3.0)  # a spire: a tower
        v = d.values()
        if key == "roof_parapet":
            s = Solid.from_prism(poly, 0.0, 4.0)
            s = s.offset_face(s.face_at((0.0, 0.0, 4.0), (0, 0, 1)), v["thick"] * 2)
            s = s.push_pull(s.face_at((0.0, -3.0 + v["thick"], 4.0), (0, 0, 1)), v["parapet"] * 1.6)
        else:
            if key == "roof_sawtooth":
                v["spacing"] = 2.0  # a few bays on the small block
            s = Solid.from_roof(poly, 0.0, ds.roof_facets(poly, key, v, 4.0))
        V, F, faces = s.triangles()
        up = s.roof_faces()[faces]
        add(V, F, (205, 92, 60))
        cols[-1][~up] = WALL
    return np.vstack(tris), np.vstack(cols)


def _canvas(size: int, dpr: float) -> QtGui.QImage:
    """A clear picture to draw a tile on. A QImage, not a QPixmap, so the drawing can be made on any thread (the
    3D Warehouse draws its tiles off the window's thread)."""
    img = QtGui.QImage(int(size * dpr), int(size * dpr), QtGui.QImage.Format_ARGB32_Premultiplied)
    img.setDevicePixelRatio(dpr)
    img.fill(Qt.transparent)
    return img


def _pixmap_of(img: QtGui.QImage, dpr: float) -> QtGui.QPixmap:
    pm = QtGui.QPixmap.fromImage(img)
    pm.setDevicePixelRatio(dpr)
    return pm


@lru_cache(maxsize=None)
def _material_pixmap(key: str, size: int, dpr: float) -> QtGui.QPixmap:
    return _pixmap_of(_material_image(key, size, dpr), dpr)


def _material_image(key: str, size: int, dpr: float) -> QtGui.QImage:
    img, tw, th = ds.wall_material(key)
    reps = max(1, round(2.0 / max(tw, th)))  # about 2 m of wall
    tiled = np.ascontiguousarray(np.tile(img, (reps, reps, 1)))
    q = QtGui.QImage(tiled.data, tiled.shape[1], tiled.shape[0], tiled.shape[1] * 3, QtGui.QImage.Format_RGB888)
    pm = _canvas(size, dpr)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
    path = QtGui.QPainterPath()
    r = QtCore.QRectF(size * 0.08, size * 0.08, size * 0.84, size * 0.84)
    path.addRoundedRect(r, size * 0.12, size * 0.12)
    p.setClipPath(path)
    p.drawImage(r, q.copy())
    p.setClipping(False)
    p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 60), 1.0))
    p.drawPath(path)
    p.end()
    return pm


def _finer(tris, cols, parts: int = 10, rounds: int = 4):
    """Big triangles cut into four (a few times) until each is under 1/*parts* of the drawing's size, so drawing
    them far to near puts a recess's back behind its frame (one big triangle sorts badly)."""
    size = float(np.ptp(tris.reshape(-1, 3), axis=0).max()) or 1.0
    for _ in range(rounds):
        e = np.linalg.norm(tris - np.roll(tris, 1, axis=1), axis=2).max(axis=1)
        big = e > size / parts
        if not big.any() or len(tris) > 60000:
            break
        t = tris[big]
        a, b, c = t[:, 0], t[:, 1], t[:, 2]
        ab, bc, ca = (a + b) / 2, (b + c) / 2, (c + a) / 2
        pieces = np.concatenate([np.stack(q, axis=1) for q in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))])
        tris = np.concatenate([tris[~big], pieces])
        cols = np.concatenate([cols[~big], np.tile(cols[big], (4, 1))])
    return tris, cols


def _sarawak_files() -> tuple:
    from .. import design_sarawak as dsw

    return dsw.FILES


# the code a tile's drawing comes from: a change to any of these draws the tiles again
_DRAWN_BY = ("designs.py", "design_buildings.py", "design_materials.py", "design_gothic.py", "design_church.py",
             *_sarawak_files(),
             "solid.py", "ui/designs_panel.py")


@lru_cache(maxsize=1)
def drawing_stamp() -> str:
    """A short fingerprint of the code that draws the tiles, so a kept drawing never outlives its design."""
    root = Path(__file__).resolve().parent.parent
    h = hashlib.sha1(b"design tiles 1")
    for name in _DRAWN_BY:
        path = root / name
        if not path.exists():
            path = root / (name + "c")  # a packaged app keeps only the compiled file
        h.update(code_bytes(path))
    return h.hexdigest()[:12]


def _tile_files(key: str, size: int, dpr: float) -> list:
    """Where a drawing may be kept: drawn ahead in a packaged app (read only), then the user's own app data."""
    name = f"{key}-{int(size)}-{float(dpr):g}.png"
    files = [Path(__file__).resolve().parent.parent / "icons" / "design_tiles" / drawing_stamp() / name]
    try:
        from .store import app_data_dir

        files.append(app_data_dir() / "design_tiles" / drawing_stamp() / name)
    except Exception:  # no app data folder: drawn each time
        pass
    return files


@lru_cache(maxsize=None)
def design_pixmap(key: str, size: int = ICON, dpr: float = 2.0) -> QtGui.QPixmap:
    """A small drawing of the design: its model seen from the front left and a little above, shaded flat, with
    the far faces drawn first. Wall designs show a piece of their texture. Kept on disk once drawn."""
    return _pixmap_of(design_image(key, size, dpr), dpr)


def design_image(key: str, size: int = ICON, dpr: float = 2.0) -> QtGui.QImage:
    """design_pixmap's drawing as a QImage: safe on any thread. From disk when it was drawn before, else the picture
    that ships with the app, else drawn now and kept: on a background thread by the helper program
    (ui/tile_worker.py), so the window stays free."""
    img = _quick_image(key, size, dpr)
    if img is not None:
        return img
    if threading.current_thread() is not threading.main_thread():
        from . import tile_worker

        img = tile_worker.draw(key, size, dpr)
    if img is None:
        img = _draw_design(key, size, dpr)
    files = _tile_files(key, size, dpr)
    try:
        files[-1].parent.mkdir(parents=True, exist_ok=True)
        part = files[-1].with_name(f"{files[-1].stem}-{id(img):x}.part.png")  # two threads may draw the same tile
        img.save(str(part), "PNG")
        part.replace(files[-1])
    except Exception:  # a read-only or full disk: it is simply drawn again next time
        pass
    return img


def _quick_image(key: str, size: int, dpr: float) -> QtGui.QImage | None:
    """The drawing when it needs no drawing (a few ms): kept on this PC, or shipped with the app."""
    px = int(size * dpr)
    for path in _tile_files(key, size, dpr):
        if path.is_file():
            img = QtGui.QImage(str(path))
            if not img.isNull() and img.width() == px:
                img.setDevicePixelRatio(dpr)
                return img
    if px > READY_PX:
        return None
    img = ready_picture(key)
    if img is None:
        return None
    if img.width() != px:
        img = img.scaled(px, px, Qt.IgnoreAspectRatio, Qt.SmoothTransformation)
    img.setDevicePixelRatio(dpr)
    return img


# ---- the pictures that ship with the app (tools/draw_design_pictures.py draws them)
READY = Path(__file__).resolve().parent.parent / "icons" / "design_pictures"  # <key>.webp, and index.json
READY_PX = 480  # pixels each side: the biggest one shown (240 px in the 3D Warehouse's details, on a sharp screen)


@lru_cache(maxsize=1)
def ready_index() -> dict:
    """{piece: design_stamp of the code its shipped picture was drawn from}."""
    try:
        return dict(json.loads((READY / "index.json").read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return {}


def design_source(key: str) -> str:
    """The file piece *key* is built in."""
    build = ds.BUILDERS.get(key)
    if build is not None:
        return build.__module__.rsplit(".", 1)[-1] + ".py"
    return "design_buildings.py" if ds.design(key).place == "site" else "designs.py"


@lru_cache(maxsize=None)
def _source_stamp(path: Path) -> str:
    """The same for a .py file and for the compiled file the packaged app has in its place (which carries the hash
    of its source, Python's own), whatever the line ends."""
    path = Path(path)
    if path.suffix == ".py" and path.exists():
        return importlib.util.source_hash(path.read_bytes().replace(b"\r\n", b"\n")).hex()
    data = code_bytes(path if path.suffix == ".pyc" else path.with_name(path.name + "c"))
    return data.hex() if len(data) == 8 else ""  # not a compiled file that carries its source's hash


def design_stamp(key: str) -> str:
    """A fingerprint of the file piece *key* is built in: a shipped picture is used while it is the same. What the
    pieces share (designs.py, solid.py, the drawing itself) isn't in it, or every change there would draw all the
    pictures again on every PC; tools/draw_design_pictures.py renews those that really look different."""
    return _source_stamp(Path(__file__).resolve().parent.parent / design_source(key))


def ready_picture(key: str) -> QtGui.QImage | None:
    """The picture of piece *key* that ships with the app, READY_PX each side; None when there is none, or the
    piece's code has changed since it was drawn."""
    stamp = ready_index().get(key)
    if not stamp or stamp != design_stamp(key):
        return None
    path = READY / f"{key}.webp"
    img = QtGui.QImage(str(path))
    if img.isNull():  # a Qt without its WebP reader
        try:
            from PIL import Image

            with Image.open(path) as im:
                rgba = im.convert("RGBA")
            img = QtGui.QImage(rgba.tobytes(), rgba.width, rgba.height, rgba.width * 4,
                               QtGui.QImage.Format_RGBA8888).copy()
        except Exception:  # noqa: BLE001 - missing or damaged: drawn instead
            return None
    return img if img.width() == img.height() == READY_PX else None


def _draw_design(key: str, size: int, dpr: float) -> QtGui.QImage:
    if ds.design(key).place == "material":
        return _material_image(key, size, dpr)
    tris, cols = _scene(key)
    place = ds.design(key).place
    return mesh_image(tris, cols, size, dpr, -22.0 if place == "wall" else -36.0 if place == "site" else -32.0)


def mesh_pixmap(tris, colours, size: int, dpr: float = 2.0, az_deg: float = -32.0) -> QtGui.QPixmap:
    """A drawing of triangles *tris* (n, 3, 3) in *colours* (n, 3) seen from the front left (*az_deg*) and a little
    above, shaded flat, far faces first (the Designs tiles, and the picture of a shared component)."""
    return _pixmap_of(mesh_image(tris, colours, size, dpr, az_deg), dpr)


SPECK = 0.0  # px: a drawn triangle no bigger than this each way is left out of a tile (0: only points)


def mesh_image(tris, colours, size: int, dpr: float = 2.0, az_deg: float = -32.0) -> QtGui.QImage:
    """mesh_pixmap's drawing as a QImage: safe on any thread."""
    tris, cols = _finer(np.asarray(tris, float), np.asarray(colours, float))
    az, el = math.radians(az_deg), math.radians(20)
    view = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), -math.sin(el)])  # looking along
    right = np.cross(view, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, view)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(n, axis=1)
    keep = (length > 1e-12) & ((n @ view) < 0)  # faces turned towards the eye
    tris, cols, n = tris[keep], cols[keep], n[keep] / length[keep, None]
    pm = _canvas(size, dpr)
    if not len(tris):
        return pm
    light = np.array([-0.45, -0.7, 0.55])
    light /= np.linalg.norm(light)
    shade = 0.62 + 0.38 * np.clip(n @ light, 0.0, 1.0)
    xs, ys = tris @ right, tris @ up
    depth = (tris @ view).mean(axis=1)
    lo_x, hi_x, lo_y, hi_y = xs.min(), xs.max(), ys.min(), ys.max()
    margin = size * 0.08
    scale = (size - 2 * margin) / max(hi_x - lo_x, hi_y - lo_y, 1e-6)
    ox = margin + ((size - 2 * margin) - (hi_x - lo_x) * scale) / 2
    oy = margin + ((size - 2 * margin) - (hi_y - lo_y) * scale) / 2
    sx, sy = ox + (xs - lo_x) * scale, size - oy - (ys - lo_y) * scale  # on the tile, every triangle at once
    # a triangle inside a third of a pixel is a speck no one sees (a long thin one, a rod, is still drawn)
    seen = (np.ptp(sx, axis=1) > SPECK) | (np.ptp(sy, axis=1) > SPECK)
    rgb = np.clip(cols * shade[:, None], 0, 255).astype(int)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    pen, last = QtGui.QPen(QtGui.QColor(0, 0, 0), 0.6), None
    for i in np.argsort(-depth):  # far to near
        if not seen[i]:
            continue
        c = tuple(rgb[i])
        if c != last:  # neighbouring faces often share a colour: set it only when it changes
            colour = QtGui.QColor(*c)
            pen.setColor(colour)
            p.setPen(pen)
            p.setBrush(colour)
            last = c
        a, b = sx[i], sy[i]
        p.drawPolygon(QtGui.QPolygonF([QtCore.QPointF(a[0], b[0]), QtCore.QPointF(a[1], b[1]),
                                       QtCore.QPointF(a[2], b[2])]))
    p.end()
    return pm


# ------------------------------------------------------------------ the panel
TILE_LINE = 16  # characters a tile's name may take on one line; a longer name goes onto two


def tile_text(name: str, limit: int = TILE_LINE) -> str:
    """Wrap *name* at spaces so no line exceeds *limit* characters when it can be split; otherwise a long
    caption would widen its column and the whole panel."""
    if len(name) <= limit or " " not in name:
        return name
    cuts = [i for i, ch in enumerate(name) if ch == " "]
    i = min(cuts, key=lambda c: (max(c, len(name) - c - 1), abs(c - len(name) / 2)))
    left, right = name[:i], name[i + 1:]
    if max(len(left), len(right)) > limit:
        left = tile_text(left, limit)
        right = tile_text(right, limit)
    return left + "\n" + right


@lru_cache(maxsize=1)
def _tile_placeholder() -> QtGui.QIcon:
    """A soft rounded placeholder icon for a tile whose 3D drawing is queued on the next frame (prevents layout jump
    and avoids UI freezes when opening large 90+ piece Sarawak kinds)."""
    dpr = 2.0
    pm = QtGui.QPixmap(int(ICON * dpr), int(ICON * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    r = QtCore.QRectF(4.0, 4.0, ICON - 8.0, ICON - 8.0)
    p.setPen(QtGui.QPen(QtGui.QColor(156, 168, 184, 105), 1.0))
    p.setBrush(QtGui.QColor(214, 222, 232, 130))
    p.drawRoundedRect(r, 8.0, 8.0)
    p.end()
    return QtGui.QIcon(pm)


class _TileScrollArea(QtWidgets.QScrollArea):
    """Scrollable viewport for the design tile grid: scrolls smoothly per pixel for 40-100 tile categories while
    preserving the grid's minimum width so neither the panel nor the Community tab shifts width."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DesignTileScroll")
        self.setWidgetResizable(True)
        self.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.verticalScrollBar().setSingleStep(22)

    def minimumSizeHint(self) -> QtCore.QSize:
        base = super().minimumSizeHint()
        w = self.widget()
        if w is None:
            return base
        return QtCore.QSize(max(base.width(), w.minimumSizeHint().width()), base.height())

    def sizeHint(self) -> QtCore.QSize:
        base = super().sizeHint()
        w = self.widget()
        if w is None:
            return base
        wh = w.sizeHint()
        return QtCore.QSize(max(base.width(), wh.width()), min(wh.height() + 4, TILE_SCROLL_MAX_H))


def qt_button_text(text: str) -> str:
    """Escape '&' as '&&' for Qt button labels so '&' renders literally instead of becoming a mnemonic underscore."""
    return str(text).replace("&", "&&")


class DesignTile(QtWidgets.QToolButton):
    def __init__(self, d: ds.Design, parent=None):
        super().__init__(parent)
        self.key, self.name = d.key, d.name
        self.setObjectName("DesignTile")
        self.setText(qt_button_text(tile_text(d.name)))
        self.setCheckable(True)
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setIconSize(QtCore.QSize(ICON, ICON))
        self.setAutoRaise(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setToolTip(f"{d.name}: {d.tip} · click it, {PLACE_WORDS[d.place]}")
        self._drawn = False

    def ensure_placeholder(self):
        """Give an un-drawn tile a lightweight placeholder icon so its size is final while queued to draw."""
        if not self._drawn and self.icon().isNull():
            self.setIcon(_tile_placeholder())

    def ensure_icon(self):
        """Draw its picture the first time it is shown (a whole kind of drawings at once would be slow)."""
        if self._drawn:
            return
        self._drawn = True
        if _quick_image(self.key, ICON, 2.0) is not None:
            self.setIcon(QtGui.QIcon(design_pixmap(self.key)))
            return
        from . import tile_worker  # a piece changed since its picture was drawn: the window doesn't wait for it

        if self.icon().isNull():
            self.setIcon(_tile_placeholder())
        tile_worker.later(self.key, ICON, 2.0, self._take_picture)

    def _take_picture(self, img: QtGui.QImage):
        if shiboken6.isValid(self):
            self.setIcon(QtGui.QIcon(_pixmap_of(img, 2.0)))

    def kept_icon(self) -> bool:
        """Take its picture from disk if it was drawn before (quick); False when it still has to be drawn."""
        if not self._drawn and any(p.is_file() for p in _tile_files(self.key, ICON, 2.0)):
            self.ensure_icon()
        return self._drawn


class _WheelOnFocus:
    """A field that takes the mouse wheel only once it has been clicked: rolling the wheel to scroll the panel past
    a size used to change that size instead (the wheel goes on to the panel, which scrolls)."""

    def _focus_first(self):
        self.setFocusPolicy(Qt.StrongFocus)

    def wheelEvent(self, e):
        if self.hasFocus():
            super().wheelEvent(e)
        else:
            e.ignore()


class _SizeBox(_WheelOnFocus, QtWidgets.QDoubleSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._focus_first()

    def event(self, e):
        # Enter belongs to the box (it takes the typed size; in Entity Info it applies the sizes): the window's own
        # Enter shortcut (Finish polygon, which opens the selected group) took it and dropped what was typed
        if e.type() == QtCore.QEvent.ShortcutOverride and e.key() in (Qt.Key_Return, Qt.Key_Enter):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        super().keyPressEvent(e)
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            e.accept()  # (not on to the panel and the window)


class _PercentBox(_WheelOnFocus, QtWidgets.QSpinBox):
    def __init__(self, parent=None):
        super().__init__(parent)
        self._focus_first()

    def event(self, e):
        # Enter takes the typed % (the window's Enter shortcut took it and the % was dropped), as in _SizeBox
        if e.type() == QtCore.QEvent.ShortcutOverride and e.key() in (Qt.Key_Return, Qt.Key_Enter):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e):
        super().keyPressEvent(e)
        if e.key() in (Qt.Key_Return, Qt.Key_Enter):
            e.accept()


class _ScaleSlider(_WheelOnFocus, QtWidgets.QSlider):
    def __init__(self, parent=None):
        super().__init__(Qt.Horizontal, parent)
        self._focus_first()


class DesignsPanel(QtWidgets.QWidget):
    """Kinds at the top, the kind's tiles, then the chosen design's sizes, its Turn and its Scale."""

    chosen = QtCore.Signal(str)  # the key of the design clicked
    selected = QtCore.Signal(str)  # the design whose sizes are on show changed (a tile, a kind, a search)
    sizes_changed = QtCore.Signal()  # a size, the Turn, the Scale or Real textures changed
    from_photo = QtCore.Signal()  # "From a photo…": an ornament traced from a photo (ui/ornamenttools.py)
    community_opened = QtCore.Signal()  # the Community kind was shown: time to fetch its list

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DesignsPanel")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        intro = QtWidgets.QLabel("Pick a design, set its size, then click where it goes: the ground for a ready "
                                 "building, stairs or a tree, a wall for doors, windows and balconies, a building "
                                 "for roofs and walls.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        lay.addWidget(intro)
        self.search = QtWidgets.QLineEdit()
        self.search.setObjectName("DesignSearch")
        self.search.setPlaceholderText(f"Search {len(ds.DESIGNS)} designs: house, door, roof, tree…")
        self.search.setToolTip("Search all designs by name, kind or keyword (Esc to clear)")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._search)
        self.search.installEventFilter(self)
        lay.addWidget(self.search)
        self.photo_btn = QtWidgets.QPushButton("From a photo… (rose window, grille, carved panel, railing)")
        self.photo_btn.setObjectName("DesignFromPhoto")
        self.photo_btn.setToolTip("Copy a complicated ornament from a photo: it is traced, cleaned up by its "
                                  "symmetry and made 3D, ready to push into a wall or stand on the ground")
        self.photo_btn.clicked.connect(self.from_photo.emit)
        lay.addWidget(self.photo_btn)
        self.found = QtWidgets.QLabel()
        self.found.setProperty("muted", True)
        self.found.hide()
        lay.addWidget(self.found)

        kinds = QtWidgets.QGridLayout()
        kinds.setContentsMargins(0, 0, 0, 0)
        kinds.setSpacing(3)
        self.kind_buttons = {}
        group = self._kind_group = QtWidgets.QButtonGroup(self)
        group.setExclusive(True)
        for i, kind in enumerate(ds.CATEGORIES):
            b = QtWidgets.QToolButton()
            b.setObjectName("DesignKind")
            b.setText(qt_button_text(kind))
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            b.setToolTip(f"{kind}: {len(ds.in_category(kind))} designs")
            b.clicked.connect(lambda _=False, k=kind: self.show_kind(k, clear_search=True))
            group.addButton(b)
            kinds.addWidget(b, i // 4, i % 4)
            self.kind_buttons[kind] = b
        b = QtWidgets.QToolButton()
        b.setObjectName("DesignKind")
        b.setText(qt_button_text(COMMUNITY))
        b.setCheckable(True)
        b.setCursor(Qt.PointingHandCursor)
        b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        b.setToolTip("Community: doors, buildings, components and materials other SketchMapper users shared")
        b.clicked.connect(lambda _=False: self.show_kind(COMMUNITY, clear_search=True))
        group.addButton(b)
        n = len(ds.CATEGORIES)
        kinds.addWidget(b, n // 4, n % 4)
        self.kind_buttons[COMMUNITY] = b
        lay.addLayout(kinds)

        from .warehouse_window import SmoothWheelScroller

        self.tile_scroll = _TileScrollArea()
        self.tile_box = QtWidgets.QWidget()
        self.tile_box.setObjectName("DesignTileGrid")
        self.grid = QtWidgets.QGridLayout(self.tile_box)
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(2)
        for c in range(COLUMNS):
            self.grid.setColumnStretch(c, 1)
        self.tile_scroll.setWidget(self.tile_box)
        self._tile_scroller = SmoothWheelScroller(self.tile_scroll, step_px=72.0)
        self.tile_scroll.verticalScrollBar().valueChanged.connect(lambda _v: self._schedule_waiting())
        lay.addWidget(self.tile_scroll)
        self.community = CommunityView()
        self.community.hide()
        lay.addWidget(self.community)
        self.tiles = {}
        self._shown = []
        self._tile_group = QtWidgets.QButtonGroup(self)
        self._tile_group.setExclusive(True)
        for d in ds.DESIGNS:
            t = DesignTile(d, self.tile_box)
            t.clicked.connect(lambda _=False, k=d.key: self.pick(k))
            self._tile_group.addButton(t)
            t.hide()
            self.tiles[d.key] = t

        self.title = QtWidgets.QLabel()
        self.title.setObjectName("DesignTitle")
        f = self.title.font()
        f.setBold(True)
        self.title.setFont(f)
        lay.addWidget(self.title)
        self.tip = QtWidgets.QLabel()
        self.tip.setWordWrap(True)
        self.tip.setProperty("muted", True)
        lay.addWidget(self.tip)
        self.form_box = QtWidgets.QWidget()
        self.form = QtWidgets.QFormLayout(self.form_box)
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setSpacing(4)
        lay.addWidget(self.form_box)
        self.escalator_anim_opts = EscalatorPlaceOptions()
        lay.addWidget(self.escalator_anim_opts)
        self.real = QtWidgets.QCheckBox("Real textures: timber, glass, metal, stone…")
        self.real.setObjectName("DesignRealTextures")
        self.real.setChecked(True)
        self.real.setToolTip("Doors, windows, balconies, stairs, trees and ready buildings come with real textures "
                             "(off: plain colours, like a sketch)")
        self.real.toggled.connect(lambda *_: self.sizes_changed.emit())  # the preview shows the look too
        lay.addWidget(self.real)
        self.paint_tip = QtWidgets.QLabel("To change a texture, use the Paint Bucket: click a door's leaf, its frame "
                                          "or a window's glass to paint that part (Shift+click: every copy). "
                                          "Alt+click a real wall, scan, model or facade photo first to copy its "
                                          "texture.")
        self.paint_tip.setObjectName("DesignPaintTip")
        self.paint_tip.setWordWrap(True)
        self.paint_tip.setProperty("muted", True)
        lay.addWidget(self.paint_tip)
        self.boxes = {}
        self.turn = None
        self.scale_box = self.scale_slider = self.scale_reset = None  # the Scale row (none for roofs, wall designs)
        self.step_box = self.step_slider = self.step_reset = None  # the Step height row (stairs and ladders)
        self.key = None
        self.kind = None
        self._sizes = {}  # sizes set for each design (and its "_turn", "_scale"), kept while the app runs
        self._waiting = []  # tiles still to draw: drawn incrementally inside a frame budget so the UI never freezes
        self._wait_timer = QtCore.QTimer(self, singleShot=True, interval=0, timeout=self._draw_waiting)
        self._lazy = True
        self.show_kind(ds.CATEGORIES[0])
        self._lazy = False

    def eventFilter(self, obj, e):
        if obj is self.search and e.type() == QtCore.QEvent.KeyPress and e.key() == Qt.Key_Escape:
            if self.search.text():
                self.search.clear()
                return True
        return super().eventFilter(obj, e)

    def showEvent(self, e):
        super().showEvent(e)
        self._schedule_waiting()

    def _schedule_waiting(self):
        if self._waiting and self.isVisible() and not self._wait_timer.isActive():
            self._wait_timer.start()

    def _next_waiting_tile(self):
        """Prefer a waiting tile currently inside the scrollable viewport so visible tiles render first."""
        if not self._waiting:
            return None
        if self.tile_scroll.isVisible():
            vp = self.tile_scroll.viewport()
            view_rect = vp.rect()
            for idx, t in enumerate(self._waiting):
                if t._drawn:
                    continue
                if not t.isHidden():
                    pos = t.mapTo(vp, QtCore.QPoint(0, 0))
                    if view_rect.intersects(QtCore.QRect(pos, t.size())):
                        return self._waiting.pop(idx)
        return self._waiting.pop(0)

    def _draw_waiting(self):
        """Draw waiting tiles within a small frame budget (~12 ms), always making forward progress by at least one
        tile per event-loop turn so switching into 90+ piece Sarawak kinds stays responsive."""
        t0 = time.perf_counter()
        drawn_any = False
        while self._waiting:
            t = self._next_waiting_tile()
            if t is None:
                break
            if t._drawn:
                continue
            t.ensure_icon()
            drawn_any = True
            if (time.perf_counter() - t0) * 1000.0 >= TILE_BUDGET_MS:
                break
        if drawn_any:
            self._waiting = [t for t in self._waiting if not t._drawn]
        if self._waiting and self.isVisible():
            self._wait_timer.start()

    def _update_tile_scroll_height(self, count: int):
        if count <= 0:
            self.tile_scroll.hide()
            return
        self.tile_scroll.show()
        self.grid.activate()
        content_h = max(1, self.tile_box.sizeHint().height()) + 4
        target_h = min(content_h, TILE_SCROLL_MAX_H)
        self.tile_scroll.setVerticalScrollBarPolicy(Qt.ScrollBarAsNeeded if content_h > TILE_SCROLL_MAX_H
                                                    else Qt.ScrollBarAlwaysOff)
        self.tile_scroll.setMinimumHeight(target_h)
        self.tile_scroll.setMaximumHeight(target_h)
        self.tile_scroll.updateGeometry()

    # ---- kinds and tiles
    def _show_tiles(self, designs):
        self._wait_timer.stop()
        self._waiting.clear()
        self._tile_scroller.stop()
        self.tile_box.setUpdatesEnabled(False)
        try:
            for key in self._shown:
                t = self.tiles[key]
                self.grid.removeWidget(t)
                t.hide()
            lazy = getattr(self, "_lazy", False)
            t0 = time.perf_counter()
            for i, d in enumerate(designs):
                t = self.tiles[d.key]
                if lazy:
                    if not t.kept_icon():
                        self._waiting.append(t)
                elif not t._drawn:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if elapsed_ms < TILE_BUDGET_MS:
                        t.ensure_icon()
                    else:
                        t.ensure_placeholder()
                        self._waiting.append(t)
                self.grid.addWidget(t, i // COLUMNS, i % COLUMNS)
                t.show()
            self._shown = [d.key for d in designs]
            self._update_tile_scroll_height(len(designs))
            self.tile_scroll.verticalScrollBar().setValue(0)
        finally:
            self.tile_box.setUpdatesEnabled(True)
        self._schedule_waiting()

    def shown(self) -> list:
        """Keys of the tiles on show, in order."""
        return list(self._shown)

    def _design_widgets(self) -> list:
        return [self.photo_btn, self.title, self.tip, self.form_box, self.real, self.paint_tip]

    def show_kind(self, kind: str, clear_search: bool = False):
        if clear_search and self.search.text():
            self.search.blockSignals(True)
            self.search.clear()
            self.search.blockSignals(False)
            self.found.hide()
        self.kind_buttons[kind].setChecked(True)
        if kind == COMMUNITY:
            self._show_tiles([])
            for w in self._design_widgets():
                w.hide()
            self.escalator_anim_opts.hide()
            self.found.hide()
            self.community.show()
            self.kind = COMMUNITY
            self.search.setPlaceholderText("Search what users shared: door, shop, teak, a name…")
            self.community.filter(self.search.text())
            self.community_opened.emit()
            return
        if self.kind == COMMUNITY or not self.community.isHidden():
            self.community.hide()
            for w in self._design_widgets():
                w.show()
            self.escalator_anim_opts.set_design_key(self.key)
            self.search.setPlaceholderText(f"Search {len(ds.DESIGNS)} designs: house, door, roof, tree…")
        self._show_tiles(ds.in_category(kind))
        self.kind = kind
        if self.key is None or self.key not in {d.key for d in ds.in_category(kind)}:
            self.select(ds.in_category(kind)[0].key)

    def find(self, text: str) -> list:
        """Designs whose name, kind or description has every word of *text*; name and kind matches first."""
        words = str(text).lower().split()
        if not words:
            return []

        def has(d, deep):
            hay = f"{d.name} {d.category} {d.key.replace('_', ' ')}" + (f" {d.tip}" if deep else "")
            hay = hay.lower()
            return all(w in hay or (w.endswith("s") and w[:-1] in hay) for w in words)

        first = [d for d in ds.DESIGNS if has(d, False)]
        return first + [d for d in ds.DESIGNS if d not in first and has(d, True)]

    def _search(self, text: str):
        if self.kind == COMMUNITY:
            self.community.filter(text)
            return
        if not str(text).strip():
            self.found.hide()
            self.show_kind(self.kind or ds.CATEGORIES[0])
            return
        hits = self.find(text)
        self._kind_group.setExclusive(False)
        for b in self.kind_buttons.values():
            b.setChecked(False)
        self._kind_group.setExclusive(True)
        self._show_tiles(hits)
        self.found.setText(f"{len(hits)} design{'s' if len(hits) != 1 else ''} found" if hits
                           else "Nothing found: try house, stairs, door, window, balcony, roof, wall, tree")
        self.found.show()
        if hits and self.key not in {d.key for d in hits}:
            self.select(hits[0].key)

    def select(self, key: str):
        """Show *key*'s sizes (without starting to place it)."""
        d = ds.design(key)
        here = key in {x.key for x in ds.in_category(self.kind)} if self.kind else False  # (Church shows Gothic)
        if not here and not (self.search.text().strip() and not self.tiles[key].isHidden()):
            self.show_kind(d.category, clear_search=True)
        self.key = key
        self.tiles[key].setChecked(True)
        self.title.setText(d.name)
        self.tip.setText(f"{d.tip}. Click the tile, {PLACE_WORDS[d.place]}.")
        while self.form.rowCount():
            self.form.removeRow(0)
        self.boxes = {}
        kept = self._sizes.get(key, {})
        vals = d.values({k: v for k, v in kept.items() if not k.startswith("_")})  # (a stair's riser = climb / steps)
        linked = linked_keys(d)
        for prm in d.params:
            box = _SizeBox()
            box.setRange(prm.lo, prm.hi)
            box.setDecimals(prm.decimals)
            box.setSingleStep(prm.step)
            box.setValue(vals[prm.key])
            if prm.unit:
                box.setSuffix(prm.unit if prm.unit == "°" else f" {prm.unit}")
            if prm.key in SIZE_TIPS:
                box.setToolTip(SIZE_TIPS[prm.key])
            if prm.key in linked:  # the others follow it (ui/sizes_editor.py), once it is typed (not at each digit)
                box.setKeyboardTracking(False)
                box.valueChanged.connect(lambda _v=0.0, k=prm.key: self._size_typed(k))
            else:
                box.valueChanged.connect(self._changed)
            self.form.addRow(prm.label, box)
            self.boxes[prm.key] = box
        self.turn = None
        if d.place in ("ground", "site"):
            self.turn = _SizeBox()
            self.turn.setRange(-360.0, 360.0)
            self.turn.setDecimals(0)
            self.turn.setSingleStep(15.0)
            self.turn.setWrapping(True)
            self.turn.setSuffix("°")
            self.turn.setValue(kept.get("_turn", 0.0))
            self.turn.setToolTip("Turn it before you place it (15° a step)")
            self.turn.valueChanged.connect(self._changed)
            self.form.addRow("Turn", self.turn)
        self._add_scale_row(d, kept.get("_scale", 1.0))
        self._add_step_row(d)
        self.size_note = None  # what a stair's sizes come to: steps of how many mm, pitch, comfort, footprint
        if key in ds.LINKED:
            self.size_note = QtWidgets.QLabel()
            self.size_note.setObjectName("DesignSizeNote")
            self.size_note.setWordWrap(True)
            self.size_note.setProperty("muted", True)
            self.form.addRow(self.size_note)
            self._update_size_note()
        self.escalator_anim_opts.set_design_key(key)
        self.selected.emit(key)

    def _size_typed(self, key: str):
        """A size others hang on was set (a stair's climb, steps, riser, overall width): they follow it."""
        if self.key is not None:
            settle_boxes(ds.design(self.key), self.boxes, key)
        self._changed()

    def _update_size_note(self):
        if getattr(self, "size_note", None) is not None and self.key is not None:
            self.size_note.setText(size_summary(self.key, self.values(), self.scale()))

    # ---- Scale: the whole design bigger or smaller, on top of its sizes (designs.scaled)
    def _add_scale_row(self, d, scale: float):
        self.scale_box = self.scale_slider = self.scale_reset = None
        lo, hi = ds.scale_range(d.key, self.values())
        if lo == hi:  # roofs and wall designs follow the building they go on
            return
        row = QtWidgets.QWidget()
        row.setObjectName("DesignScaleRow")
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        self.scale_slider = _ScaleSlider()
        self.scale_slider.setObjectName("DesignScaleSlider")
        self.scale_box = _PercentBox()
        self.scale_box.setObjectName("DesignScale")
        self.scale_box.setSuffix(" %")
        self.scale_box.setSingleStep(5)
        self.scale_box.setKeyboardTracking(False)  # typing 150 is one change, not 1, 15 and 150
        self.scale_reset = QtWidgets.QToolButton()
        self.scale_reset.setObjectName("DesignScaleReset")
        self.scale_reset.setText("1:1")
        self.scale_reset.setAutoRaise(True)
        self.scale_reset.setCursor(Qt.PointingHandCursor)
        self.scale_reset.setToolTip("Back to 100 %: the sizes above as they are")
        self.scale_reset.clicked.connect(lambda: self.set_scale(1.0))
        self._scale_limits(lo, hi)
        pct = round(min(hi, max(lo, float(scale))) * 100)
        self.scale_box.setValue(pct)
        self.scale_slider.setValue(pct)
        self.scale_slider.valueChanged.connect(self.scale_box.setValue)
        self.scale_box.valueChanged.connect(self._scale_changed)
        tip = ("Make the whole design bigger or smaller (100 % = the sizes above): it is drawn that many times its "
               "sizes, rails, frames and all" if d.place in ("ground", "facade") else
               "Make the whole design bigger or smaller (100 % = the sizes above): its sizes are multiplied, as far "
               "as each size can go" + ("; its depth into the wall stays" if d.place == "wall" else
                                        "; its doors and windows keep their real size"))
        for w in (self.scale_slider, self.scale_box):
            w.setToolTip(tip)
        h.addWidget(self.scale_slider, 1)
        h.addWidget(self.scale_box)
        h.addWidget(self.scale_reset)
        self.form.addRow("Scale", row)

    def _scale_limits(self, lo: float, hi: float):
        for w in (self.scale_slider, self.scale_box):
            w.blockSignals(True)
            w.setRange(round(lo * 100), round(hi * 100))
            w.blockSignals(False)

    def _scale_changed(self, pct):
        if self.scale_slider is not None and self.scale_slider.value() != pct:
            self.scale_slider.blockSignals(True)
            self.scale_slider.setValue(pct)
            self.scale_slider.blockSignals(False)
        self._changed()

    def scale(self) -> float:
        """The Scale row as a factor (1.0 = 100 %; 1.0 for designs without one)."""
        return self.scale_box.value() / 100.0 if self.scale_box is not None else 1.0

    def set_scale(self, factor: float):
        if self.scale_box is not None:
            self.scale_box.setValue(round(float(factor) * 100))

    # ---- Step height: a stair's (or a ladder's) steps taller or lower, as a % of the design's own riser
    def _add_step_row(self, d):
        """Stairs and ladders: each step's height (the Riser) as a % of the design's own (100 %); the climb stays,
        so the number of steps follows, as when the Riser is typed (design_sizes.settle)."""
        self.step_box = self.step_slider = self.step_reset = None
        if "riser" not in self.boxes or "steps" not in self.boxes:
            return
        base = self.step_base()
        rb = self.boxes["riser"]
        row = QtWidgets.QWidget()
        row.setObjectName("DesignStepRow")
        h = QtWidgets.QHBoxLayout(row)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(4)
        self.step_slider = _ScaleSlider()
        self.step_slider.setObjectName("DesignStepSlider")
        self.step_box = _PercentBox()
        self.step_box.setObjectName("DesignStepHeight")
        self.step_box.setSuffix(" %")
        self.step_box.setKeyboardTracking(False)
        self.step_reset = QtWidgets.QToolButton()
        self.step_reset.setObjectName("DesignStepReset")
        self.step_reset.setText("1:1")
        self.step_reset.setAutoRaise(True)
        self.step_reset.setCursor(Qt.PointingHandCursor)
        rung = d.key == "ladder"
        self.step_reset.setToolTip(f"Back to the design's own {'rung spacing' if rung else 'step height'} "
                                   f"({base * 1000:.0f} mm)")
        for w in (self.step_slider, self.step_box):
            w.setRange(int(math.ceil(rb.minimum() / base * 100 - 1e-6)), int(math.floor(rb.maximum() / base * 100 + 1e-6)))
            w.setToolTip(("Rungs further apart or closer (100 % = " if rung else "Steps taller or lower (100 % = ")
                         + f"{base * 1000:.0f} mm): the climb stays, so the number of "
                         + ("rungs" if rung else "steps") + " follows")
        self.step_box.setSingleStep(5)
        self._sync_step_row()
        self.step_slider.valueChanged.connect(self._step_slid)
        self.step_slider.sliderReleased.connect(self._sync_step_row)
        self.step_box.valueChanged.connect(self.set_step_height)
        self.step_reset.clicked.connect(lambda: self.set_step_height(100))
        h.addWidget(self.step_slider, 1)
        h.addWidget(self.step_box)
        h.addWidget(self.step_reset)
        self.form.addRow("Rung spacing" if rung else "Step height", row)

    def step_base(self) -> float:
        """The riser that is 100 % on the Step height row: the design's own (its climb shared over its steps)."""
        return float(ds.design(self.key).values()["riser"]) if self.key is not None else 1.0

    def step_height(self) -> float:
        """The Step height row as a factor of the design's own riser (1.0 for designs without steps)."""
        if self.step_box is None or "riser" not in self.boxes:
            return 1.0
        return float(self.boxes["riser"].value()) / self.step_base()

    def _step_slid(self, pct):
        self.set_step_height(pct)

    def set_step_height(self, pct):
        """Make each step *pct* % of the design's own height: the Riser takes it and the steps follow it."""
        if self.step_box is None or "riser" not in self.boxes:
            return
        rb, sb = self.boxes["riser"], self.boxes["steps"]
        now, want = float(rb.value()), self.step_base() * float(pct) / 100.0
        steps = int(round(sb.value()))
        climb = float(self.boxes["height"].value()) if "height" in self.boxes else now * steps
        if (not self.step_slider.isSliderDown() and abs(want - now) > 1e-6
                and int(math.floor(climb / want + 0.5)) == steps):
            # a click, a key or a typed % that whole steps would bring back to where it was: one step more or less
            sb.setValue(steps - 1 if want > now else steps + 1)  # (the steps box's own change settles the rest)
            self._sync_step_row()
            return
        rb.blockSignals(True)
        rb.setValue(want)
        rb.blockSignals(False)
        self._size_typed("riser")  # the climb stays, the steps follow (and _changed shows the riser it came to)

    def _sync_step_row(self):
        """The Step height row shows the riser the stairs have (whole steps: 150 % may come to 147 %)."""
        if self.step_box is None or "riser" not in self.boxes:
            return
        pct = round(self.step_height() * 100)
        widgets = (self.step_box,) if self.step_slider.isSliderDown() else (self.step_box, self.step_slider)
        for w in widgets:  # (the slider stays under the mouse while it is dragged)
            if w.value() != pct:
                w.blockSignals(True)
                w.setValue(pct)
                w.blockSignals(False)

    def pick(self, key: str):
        """A tile was clicked: show its sizes and start placing it."""
        self.select(key)
        self.chosen.emit(key)

    def _changed(self, *_):
        if self.key is not None:
            if self.scale_box is not None and ds.design(self.key).place in ds.SCALED_BY_SIZES:
                # a door's, window's or building's Scale goes as far as its sizes allow: new sizes, new limits
                lo, hi = ds.scale_range(self.key, self.values())
                if (self.scale_box.minimum(), self.scale_box.maximum()) != (round(lo * 100), round(hi * 100)):
                    pct = self.scale_box.value()
                    self._scale_limits(lo, hi)
                    for w in (self.scale_box, self.scale_slider):  # (a value past a new limit is pulled in)
                        w.blockSignals(True)
                        w.setValue(min(round(hi * 100), max(round(lo * 100), pct)))
                        w.blockSignals(False)
            self._sync_step_row()
            self._sizes[self.key] = dict(self.values(), _turn=self.turn_deg(), _scale=self.scale())
            self._update_size_note()
        self.sizes_changed.emit()

    def values(self) -> dict:
        return {k: float(b.value()) for k, b in self.boxes.items()}

    def turn_deg(self) -> float:
        return float(self.turn.value()) if self.turn is not None else 0.0

    # ---- what was set for a design that is not the one on show (it is being placed while another kind is open)
    def values_for(self, key: str) -> dict:
        """The sizes set for design *key*: the fields when it is on show, else what was set for it last (or its
        own sizes)."""
        if key == self.key:
            return self.values()
        kept = self._sizes.get(key, {})
        return ds.design(key).values({k: v for k, v in kept.items() if not k.startswith("_")})

    def turn_for(self, key: str) -> float:
        return self.turn_deg() if key == self.key else float(self._sizes.get(key, {}).get("_turn", 0.0))

    def scale_for(self, key: str) -> float:
        return self.scale() if key == self.key else float(self._sizes.get(key, {}).get("_scale", 1.0))

    def real_textures(self) -> bool:
        """Do models come with real textures (timber, glass, metal ...), or plain colours?"""
        return self.real.isChecked()

    def escalator_anim_config(self) -> EscalatorAnimConfig:
        """Animation settings (enabled, direction, speed) for newly placed escalators and travelators."""
        return self.escalator_anim_opts.config()
