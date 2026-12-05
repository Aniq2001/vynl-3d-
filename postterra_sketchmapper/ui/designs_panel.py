"""The Designs panel (in the panel tray, and ☰ Tools › Designs): the design library of designs.py, like SketchUp's
architecture extensions. Pick a kind (Stairs, Escalators, Pillars, Doors, Windows, Roofs, Walls), click a tile, set
its sizes, then click where it goes: the ground for stairs, escalators and pillars, a wall for doors and windows
(pushed into the wall), a building for roofs and wall designs. Each tile is a small drawing of the real design."""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import designs as ds

COLUMNS = 3
ICON = 52  # px, the drawing on a tile
WALL, WALL_DARK, SKY = (214, 208, 196), (150, 144, 134), (236, 240, 244)
PLACE_WORDS = {"ground": "then click the ground or a floor", "wall": "then click a wall: it is pushed in",
               "roof": "then click a building", "material": "then click a building"}


# ------------------------------------------------------------------ the drawings on the tiles
def _wall_around(key, v):
    """A piece of wall round a door or window (for its tile): the surround and the back of the recess."""
    w, h, d = v["width"], v["height"], v["depth"]
    from shapely.geometry import Polygon, box

    hole = Polygon(ds.opening_outline(key, w, h))
    if key == "window_shop":
        hole = Polygon(ds.opening_outline(key, w, h) + (0.0, 0.3))
    low = 0.0 if ds.design(key).category == "Doors" else -0.6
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

    if d.place in ("ground", "wall"):
        v = d.values()
        if key == "colonnade":
            v["count"] = 3
        for p in ds.build(key, v):
            add(p.vertices, p.faces, p.color)
        if d.place == "wall":
            for colour, (vs, fs) in _wall_around(key, v).groups.items():
                for V, F in zip(vs, fs):
                    add(V, F - F.min(), colour)
            if key == "window_shop":  # the shop window sits 0.3 m up
                for i in range(len(tris) - 2):
                    tris[i] = tris[i] + (0.0, 0.0, 0.3)
    elif d.place == "roof":
        from shapely.geometry import box

        from ..solid import Solid

        poly = box(-5.0, -3.0, 5.0, 3.0)
        v = d.values()
        if key == "roof_parapet":
            s = Solid.from_prism(poly, 0.0, 4.0)
            s = s.offset_face(s.face_at((0.0, 0.0, 4.0), (0, 0, 1)), v["thick"] * 2)
            s = s.push_pull(s.face_at((0.0, -3.0 + v["thick"], 4.0), (0, 0, 1)), v["parapet"] * 1.6)
        else:
            s = Solid.from_roof(poly, 0.0, ds.roof_facets(poly, key, v, 4.0))
        V, F, faces = s.triangles()
        up = np.array([s.normal(f)[2] > 0.3 for f in range(len(s.faces))])[faces]
        add(V, F, (205, 92, 60))
        cols[-1][~up] = WALL
    return np.vstack(tris), np.vstack(cols)


@lru_cache(maxsize=None)
def _material_pixmap(key: str, size: int, dpr: float) -> QtGui.QPixmap:
    img, tw, th = ds.wall_material(key)
    reps = max(1, round(2.0 / max(tw, th)))  # about 2 m of wall
    tiled = np.ascontiguousarray(np.tile(img, (reps, reps, 1)))
    q = QtGui.QImage(tiled.data, tiled.shape[1], tiled.shape[0], tiled.shape[1] * 3, QtGui.QImage.Format_RGB888)
    pm = QtGui.QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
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


@lru_cache(maxsize=None)
def design_pixmap(key: str, size: int = ICON, dpr: float = 2.0) -> QtGui.QPixmap:
    """A small drawing of the design: its model seen from the front left and a little above, shaded flat, with
    the far faces drawn first. Wall designs show a piece of their texture."""
    if ds.design(key).place == "material":
        return _material_pixmap(key, size, dpr)
    tris, cols = _scene(key)
    az, el = math.radians(-32 if ds.design(key).place != "wall" else -22), math.radians(20)
    view = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), -math.sin(el)])  # looking along
    right = np.cross(view, (0.0, 0.0, 1.0))
    right /= np.linalg.norm(right)
    up = np.cross(right, view)
    n = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    length = np.linalg.norm(n, axis=1)
    keep = (length > 1e-12) & ((n @ view) < 0)  # faces turned towards the eye
    tris, cols, n = tris[keep], cols[keep], n[keep] / length[keep, None]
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
    pm = QtGui.QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    for i in np.argsort(-depth):  # far to near
        c = np.clip(cols[i] * shade[i], 0, 255).astype(int)
        colour = QtGui.QColor(*c)
        p.setPen(QtGui.QPen(colour, 0.6))
        p.setBrush(colour)
        pts = [QtCore.QPointF(ox + (x - lo_x) * scale, size - oy - (y - lo_y) * scale) for x, y in zip(xs[i], ys[i])]
        p.drawPolygon(QtGui.QPolygonF(pts))
    p.end()
    return pm


# ------------------------------------------------------------------ the panel
class DesignTile(QtWidgets.QToolButton):
    def __init__(self, d: ds.Design, parent=None):
        super().__init__(parent)
        self.key, self.name = d.key, d.name
        self.setObjectName("DesignTile")
        self.setText(d.name)
        self.setCheckable(True)
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setIconSize(QtCore.QSize(ICON, ICON))
        self.setAutoRaise(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setToolTip(f"{d.name}: {d.tip} · click it, {PLACE_WORDS[d.place]}")
        self.setIcon(QtGui.QIcon(design_pixmap(d.key)))


class DesignsPanel(QtWidgets.QWidget):
    """Kinds at the top, the kind's tiles, then the chosen design's sizes."""

    chosen = QtCore.Signal(str)  # the key of the design clicked
    sizes_changed = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("DesignsPanel")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        intro = QtWidgets.QLabel("Pick a design, set its size, then click where it goes: the ground for stairs and "
                                 "pillars, a wall for doors and windows, a building for roofs and walls.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        lay.addWidget(intro)

        kinds = QtWidgets.QGridLayout()
        kinds.setContentsMargins(0, 0, 0, 0)
        kinds.setSpacing(3)
        self.kind_buttons = {}
        group = QtWidgets.QButtonGroup(self)
        group.setExclusive(True)
        for i, kind in enumerate(ds.CATEGORIES):
            b = QtWidgets.QToolButton()
            b.setObjectName("DesignKind")
            b.setText(kind)
            b.setCheckable(True)
            b.setCursor(Qt.PointingHandCursor)
            b.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
            b.setToolTip(f"{kind}: {len(ds.in_category(kind))} designs")
            b.clicked.connect(lambda _=False, k=kind: self.show_kind(k))
            group.addButton(b)
            kinds.addWidget(b, i // 4, i % 4)
            self.kind_buttons[kind] = b
        lay.addLayout(kinds)

        self.grid = QtWidgets.QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(2)
        for c in range(COLUMNS):
            self.grid.setColumnStretch(c, 1)
        lay.addLayout(self.grid)
        self.tiles = {}
        self._tile_group = QtWidgets.QButtonGroup(self)
        self._tile_group.setExclusive(True)
        for d in ds.DESIGNS:
            t = DesignTile(d)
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
        self.form = QtWidgets.QFormLayout()
        self.form.setContentsMargins(0, 0, 0, 0)
        self.form.setSpacing(4)
        lay.addLayout(self.form)
        self.boxes = {}
        self.turn = None
        self.key = None
        self._sizes = {}  # sizes set for each design, kept while the app runs
        self.show_kind(ds.CATEGORIES[0])

    # ---- kinds and tiles
    def show_kind(self, kind: str):
        self.kind_buttons[kind].setChecked(True)
        for t in self.tiles.values():
            self.grid.removeWidget(t)
            t.hide()
        for i, d in enumerate(ds.in_category(kind)):
            t = self.tiles[d.key]
            self.grid.addWidget(t, i // COLUMNS, i % COLUMNS)
            t.show()
        self.kind = kind
        if self.key is None or ds.design(self.key).category != kind:
            self.select(ds.in_category(kind)[0].key)

    def select(self, key: str):
        """Show *key*'s sizes (without starting to place it)."""
        d = ds.design(key)
        if d.category != getattr(self, "kind", None):
            self.show_kind(d.category)
        self.key = key
        self.tiles[key].setChecked(True)
        self.title.setText(d.name)
        self.tip.setText(f"{d.tip}. Click the tile, {PLACE_WORDS[d.place]}.")
        while self.form.rowCount():
            self.form.removeRow(0)
        self.boxes = {}
        kept = self._sizes.get(key, {})
        for prm in d.params:
            box = QtWidgets.QDoubleSpinBox()
            box.setRange(prm.lo, prm.hi)
            box.setDecimals(prm.decimals)
            box.setSingleStep(prm.step)
            box.setValue(kept.get(prm.key, prm.default))
            if prm.unit:
                box.setSuffix(prm.unit if prm.unit == "°" else f" {prm.unit}")
            box.valueChanged.connect(self._changed)
            self.form.addRow(prm.label, box)
            self.boxes[prm.key] = box
        self.turn = None
        if d.place == "ground":
            self.turn = QtWidgets.QDoubleSpinBox()
            self.turn.setRange(-360.0, 360.0)
            self.turn.setDecimals(0)
            self.turn.setSingleStep(15.0)
            self.turn.setWrapping(True)
            self.turn.setSuffix("°")
            self.turn.setValue(kept.get("_turn", 0.0))
            self.turn.setToolTip("Turn it before you place it (15° a step)")
            self.turn.valueChanged.connect(self._changed)
            self.form.addRow("Turn", self.turn)

    def pick(self, key: str):
        """A tile was clicked: show its sizes and start placing it."""
        self.select(key)
        self.chosen.emit(key)

    def _changed(self, *_):
        if self.key is not None:
            self._sizes[self.key] = dict(self.values(), _turn=self.turn_deg())
        self.sizes_changed.emit()

    def values(self) -> dict:
        return {k: float(b.value()) for k, b in self.boxes.items()}

    def turn_deg(self) -> float:
        return float(self.turn.value()) if self.turn is not None else 0.0
