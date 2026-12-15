"""Theme tokens, saved preferences, icons, and 3D orbit preview for the 3D Warehouse window.

Kept self-contained so the 3D Warehouse stays readable across light, dark, and festive
app themes without leaking styles into other windows.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion, store
from . import theme as th

MAX_RECENTS = 40
PREVIEW_MAX_TRIS = 5000

DENSITIES = (
    ("compact", "Compact", 86, 132),
    ("standard", "Standard", 108, 162),
    ("gallery", "Gallery", 136, 198),
)
SORT_MODES = (
    ("relevant", "Relevant"),
    ("az", "Name A–Z"),
    ("za", "Name Z–A"),
    ("favorites", "Favorites first"),
)
PLACE_FILTERS = (
    ("all", "All"),
    ("favorites", "★ Favorites"),
    ("recent", "Recent"),
    ("ground", "Ground"),
    ("wall", "Wall"),
    ("facade", "Facade"),
    ("roof", "Roofs"),
)
SCALE_PRESETS = (
    (0.75, "75%"),
    (1.0, "100%"),
    (1.25, "125%"),
    (1.5, "150%"),
)
PLACE_TAG = {
    "ground": "Ground",
    "wall": "Wall cut",
    "facade": "Facade",
    "roof": "Roof",
    "material": "Material",
    "site": "Building",
}
SKETCHUP_CHIPS = ("Bench", "Palm Tree", "Car", "Lamp Post", "Malay Roof", "Office Chair")
SKETCHUP_CATEGORIES = (
    ("furniture", "Furniture", "#2563eb"),
    ("vehicles", "Vehicles", "#7c3aed"),
    ("landscape", "Landscape", "#059669"),
    ("lighting", "Lighting", "#d97706"),
    ("people", "People", "#0284c7"),
    ("architecture", "Architecture", "#db2777"),
)
SKETCHUP_FORMATS = (
    (".skp 2021+", True),
    (".dae", False),
    (".kmz", False),
    (".glb / .obj", False),
    (".zip", False),
)

_DENSITY_KEYS = {d[0] for d in DENSITIES}
_SORT_KEYS = {s[0] for s in SORT_MODES}
_FILTER_KEYS = {f[0] for f in PLACE_FILTERS}
_DEFAULT_AZ = {"wall": -22.0, "site": -36.0}


def ease_out_cubic(t: float) -> float:
    t = min(1.0, max(0.0, t))
    inv = 1.0 - t
    return 1.0 - inv * inv * inv


def mix_color(a: QtGui.QColor, b: QtGui.QColor, t: float) -> QtGui.QColor:
    """Linearly blend two QColors by *t* in [0, 1]."""
    t = min(1.0, max(0.0, t))
    return QtGui.QColor(
        round(a.red() + (b.red() - a.red()) * t),
        round(a.green() + (b.green() - a.green()) * t),
        round(a.blue() + (b.blue() - a.blue()) * t),
        round(a.alpha() + (b.alpha() - a.alpha()) * t),
    )


def _shortest_angle_delta(current: float, target: float) -> float:
    return ((target - current + 180.0) % 360.0) - 180.0


# ------------------------------------------------------------------ saved preferences
class WarehousePrefs(QtCore.QObject):
    """Saved favourites, recent models, and view settings for the 3D Warehouse."""

    changed = QtCore.Signal()

    def __init__(self, settings: QtCore.QSettings | None = None, parent=None):
        super().__init__(parent)
        self._settings = settings
        self._favorites = list(dict.fromkeys(self._read_list("warehouse/favorites")))
        self._fav_set = set(self._favorites)
        self._recents = self._read_list("warehouse/recents")[:MAX_RECENTS]

        density = str(self._box().value("warehouse/density", "standard") or "standard")
        self._density = density if density in _DENSITY_KEYS else "standard"

        sort_mode = str(self._box().value("warehouse/sort_mode", "relevant") or "relevant")
        self._sort_mode = sort_mode if sort_mode in _SORT_KEYS else "relevant"

    def _box(self) -> QtCore.QSettings:
        return self._settings if self._settings is not None else store.settings()

    def _read_list(self, key: str) -> list[str]:
        raw = self._box().value(key, "")
        if isinstance(raw, (list, tuple)):
            return [str(x) for x in raw if x]
        if isinstance(raw, str) and raw.strip():
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, list):
                    return [str(x) for x in parsed if x]
            except ValueError:
                return [s for s in raw.split("\n") if s]
        return []

    def is_favorite(self, key: str | None) -> bool:
        return bool(key) and key in self._fav_set

    def favorites(self) -> list[str]:
        return list(self._favorites)

    def favorite_count(self) -> int:
        return len(self._favorites)

    def toggle_favorite(self, key: str) -> bool:
        if not key:
            return False
        starred = key not in self._fav_set
        if starred:
            self._fav_set.add(key)
            self._favorites.insert(0, key)
        else:
            self._fav_set.remove(key)
            self._favorites = [k for k in self._favorites if k != key]
        self._box().setValue("warehouse/favorites", json.dumps(self._favorites))
        self.changed.emit()
        return starred

    def recents(self) -> list[str]:
        return list(self._recents)

    def record_recent(self, key: str) -> None:
        if not key:
            return
        self._recents = ([key] + [k for k in self._recents if k != key])[:MAX_RECENTS]
        self._box().setValue("warehouse/recents", json.dumps(self._recents))
        self.changed.emit()

    @property
    def density(self) -> str:
        return self._density

    def set_density(self, mode: str) -> None:
        if mode in _DENSITY_KEYS and mode != self._density:
            self._density = mode
            self._box().setValue("warehouse/density", mode)
            self.changed.emit()

    @property
    def sort_mode(self) -> str:
        return self._sort_mode

    def set_sort_mode(self, mode: str) -> None:
        if mode in _SORT_KEYS and mode != self._sort_mode:
            self._sort_mode = mode
            self._box().setValue("warehouse/sort_mode", mode)
            self.changed.emit()


_SHARED_PREFS: WarehousePrefs | None = None


def prefs() -> WarehousePrefs:
    global _SHARED_PREFS
    if _SHARED_PREFS is None:
        _SHARED_PREFS = WarehousePrefs()
    return _SHARED_PREFS


# ------------------------------------------------------------------ theme palette & scoped QSS
@dataclass(frozen=True)
class StudioPalette:
    dark: bool
    canvas: str
    surface: str
    card: str
    card_hover: str
    card_selected: str
    stage_top: str
    stage_bot: str
    border: str
    border_strong: str
    ink: str
    muted: str
    accent: str
    accent_hover: str
    accent_pressed: str
    accent_soft: str
    gold: str
    pill_bg: str
    pill_ink: str


_DARK_PALETTE = StudioPalette(
    dark=True,
    canvas="#0e131a",
    surface="#151c26",
    card="#1a2230",
    card_hover="#202a3b",
    card_selected="#1b2d47",
    stage_top="#1a2332",
    stage_bot="#131a24",
    border="#273244",
    border_strong="#36465e",
    ink="#f1f5f9",
    muted="#94a3b8",
    accent="#3b82f6",
    accent_hover="#4f90ff",
    accent_pressed="#2563eb",
    accent_soft="rgba(59, 130, 246, 0.22)",
    gold="#f59e0b",
    pill_bg="#222d3f",
    pill_ink="#cbd5e1",
)

_LIGHT_PALETTE = StudioPalette(
    dark=False,
    canvas="#f2f5f9",
    surface="#ffffff",
    card="#ffffff",
    card_hover="#f8fafc",
    card_selected="#eef4ff",
    stage_top="#f7f9fc",
    stage_bot="#edf2f8",
    border="#e2e8f0",
    border_strong="#cbd5e1",
    ink="#0f172a",
    muted="#64748b",
    accent="#2563eb",
    accent_hover="#1d4ed8",
    accent_pressed="#1e40af",
    accent_soft="rgba(37, 99, 235, 0.12)",
    gold="#f59e0b",
    pill_bg="#f1f5f9",
    pill_ink="#475569",
)


def is_dark_palette(palette: QtGui.QPalette) -> bool:
    win = palette.color(QtGui.QPalette.Window)
    text = palette.color(QtGui.QPalette.WindowText)
    return win.lightness() < text.lightness()


def studio_palette(widget: QtWidgets.QWidget | None = None, *, dark: bool | None = None) -> StudioPalette:
    if dark is None:
        if widget is not None and getattr(widget, "_explicit_dark", None) is not None:
            dark = bool(widget._explicit_dark)
        elif widget is not None and not widget.styleSheet():
            dark = is_dark_palette(widget.palette())
        else:
            app = QtWidgets.QApplication.instance()
            dark = is_dark_palette(app.palette()) if app is not None else False
    return _DARK_PALETTE if dark else _LIGHT_PALETTE


def warehouse_stylesheet(p: StudioPalette) -> str:
    """Opaque stylesheet scoped to WarehouseWindow so festive themes don't bleed through."""
    sb_handle = "#36465e" if p.dark else "#cbd5e1"
    sb_hover = "#4b5f7d" if p.dark else "#94a3b8"
    chip_border = "#2d3b50" if p.dark else "#dde4ee"
    ghost_hover = "#232e40" if p.dark else "#f1f5f9"
    badge_bg = "qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 #2563eb, stop:1 #4f46e5)"
    hero_top = "#182334" if p.dark else "#f5f9ff"
    hero_border = "#283a56" if p.dark else "#d6e4fa"
    live_bg = "rgba(16, 185, 129, 0.16)" if p.dark else "#ecfdf5"
    live_border = "rgba(52, 211, 153, 0.42)" if p.dark else "#a7f3d0"
    live_ink = "#34d399" if p.dark else "#047857"
    step_bg = "rgba(59, 130, 246, 0.18)" if p.dark else "#eff6ff"
    step_ink = "#60a5fa" if p.dark else p.accent
    down_arrow = th.control_icon("down", p.muted)
    return f"""
    QDialog#WarehouseWindow {{
        background: {p.canvas};
        color: {p.ink};
    }}
    QFrame#WarehouseHeader {{
        background: {p.surface};
        border: 1px solid {p.border};
        border-radius: 14px;
    }}
    QLabel#WarehouseTitle {{
        color: {p.ink};
        font-size: 16px;
        font-weight: 700;
        background: transparent;
    }}
    QLabel#WarehouseProBadge {{
        background: {badge_bg};
        color: #ffffff;
        border-radius: 6px;
        padding: 2px 7px;
        font-size: 10px;
        font-weight: 800;
        letter-spacing: 0.8px;
    }}
    QLabel#WarehouseSubtitle, QLabel#WarehouseShortcutHint, QLabel#WarehouseStatus, QLabel#WarehouseCredit {{
        color: {p.muted};
        background: transparent;
    }}
    QFrame#WarehouseSidebarCard, QFrame#WarehouseGalleryCard, QFrame#WarehouseDetails {{
        background: {p.surface};
        border: 1px solid {p.border};
        border-radius: 14px;
    }}
    QListWidget#WarehousePlaces {{
        background: transparent;
        border: none;
        outline: none;
        padding: 6px 4px;
        color: {p.ink};
    }}
    QListWidget#WarehousePlaces::item,
    QListWidget#WarehousePlaces::item:hover,
    QListWidget#WarehousePlaces::item:selected {{
        background: transparent;
    }}
    QListWidget#WarehouseTiles {{
        background: {p.canvas};
        border: 1px solid {p.border};
        border-radius: 12px;
        outline: none;
        padding: 8px;
        color: {p.ink};
    }}
    QListWidget#WarehouseTiles::item,
    QListWidget#WarehouseTiles::item:hover,
    QListWidget#WarehouseTiles::item:selected {{
        background: transparent;
    }}
    QLineEdit#WarehouseSearch, QLineEdit#SketchUpSearch {{
        background: {p.canvas};
        color: {p.ink};
        border: 1px solid {p.border_strong};
        border-radius: 10px;
        padding: 7px 12px;
        font-size: 13px;
        selection-background-color: {p.accent};
        selection-color: #ffffff;
    }}
    QLineEdit#WarehouseSearch:hover, QLineEdit#SketchUpSearch:hover {{
        border-color: {p.accent};
    }}
    QLineEdit#WarehouseSearch:focus, QLineEdit#SketchUpSearch:focus {{
        border: 1.5px solid {p.accent};
        background: {p.surface};
    }}
    QComboBox#WarehouseSort {{
        background: {p.canvas};
        color: {p.ink};
        border: 1px solid {p.border_strong};
        border-radius: 9px;
        padding: 5px 26px 5px 10px;
        min-height: 20px;
        font-size: 12px;
    }}
    QComboBox#WarehouseSort:hover {{
        border-color: {p.accent};
    }}
    QComboBox#WarehouseSort::drop-down {{
        border: none;
        width: 22px;
        subcontrol-origin: padding;
        subcontrol-position: center right;
    }}
    QComboBox#WarehouseSort::down-arrow {{
        image: url({down_arrow});
        width: 10px;
        height: 10px;
    }}
    QComboBox#WarehouseSort QAbstractItemView {{
        background: {p.surface};
        color: {p.ink};
        border: 1px solid {p.border_strong};
        border-radius: 8px;
        padding: 4px;
        selection-background-color: {p.accent};
        selection-color: #ffffff;
        outline: none;
    }}
    QFrame#WarehouseDensityGroup {{
        background: {p.canvas};
        border: 1px solid {p.border};
        border-radius: 9px;
    }}
    QPushButton[whSeg="true"] {{
        background: transparent;
        color: {p.muted};
        border: 1px solid transparent;
        border-radius: 7px;
        padding: 4px 9px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton[whSeg="true"]:hover {{
        color: {p.ink};
    }}
    QPushButton[whSeg="true"]:checked {{
        background: {p.surface};
        color: {p.accent};
        border: 1px solid {p.border_strong};
    }}
    QPushButton[whChip="true"] {{
        background: {p.canvas};
        color: {p.muted};
        border: 1px solid {chip_border};
        border-radius: 11px;
        min-height: 16px;
        padding: 4px 12px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton[whChip="true"]:hover {{
        color: {p.ink};
        border-color: {p.accent};
    }}
    QPushButton[whChip="true"]:checked {{
        background: {p.accent};
        color: #ffffff;
        border-color: {p.accent};
    }}
    QPushButton[whGhost="true"] {{
        background: {p.surface};
        color: {p.ink};
        border: 1px solid {p.border_strong};
        border-radius: 9px;
        padding: 6px 12px;
        font-size: 12px;
        font-weight: 500;
    }}
    QPushButton[whGhost="true"]:hover {{
        background: {ghost_hover};
        border-color: {p.accent};
    }}
    QPushButton[whGhost="true"]:disabled {{
        color: {p.muted};
        border-color: {p.border};
        background: {p.canvas};
    }}
    QPushButton#WarehousePlace {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {p.accent}, stop:1 {p.accent_hover});
        color: #ffffff;
        border: 1px solid {p.accent_pressed};
        border-radius: 10px;
        font-size: 13px;
        font-weight: 700;
        padding: 8px 16px;
    }}
    QPushButton#WarehousePlace:hover {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3b82f6, stop:1 {p.accent});
    }}
    QPushButton#WarehousePlace:pressed {{
        background: {p.accent_pressed};
    }}
    QPushButton#WarehousePlace:disabled {{
        background: {p.pill_bg};
        color: {p.muted};
        border-color: {p.border};
    }}
    QLabel[whMetaPill="true"] {{
        background: {p.pill_bg};
        color: {p.pill_ink};
        border: 1px solid {p.border};
        border-radius: 8px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[whMetaAccent="true"] {{
        background: {p.accent_soft};
        color: {p.accent};
        border: 1px solid {p.accent_soft};
        border-radius: 8px;
        padding: 2px 8px;
        font-size: 11px;
        font-weight: 700;
    }}
    QLabel#WarehouseDetailName {{
        color: {p.ink};
        font-size: 15px;
        font-weight: 700;
        background: transparent;
    }}
    QLabel#WarehouseDetailFacts {{
        color: {p.ink};
        font-size: 12px;
        background: transparent;
    }}
    QLabel#WarehouseDetailText {{
        color: {p.muted};
        font-size: 12px;
        background: transparent;
    }}
    QFrame#WarehouseScaleBar {{
        background: {p.canvas};
        border: 1px solid {p.border};
        border-radius: 10px;
    }}
    QFrame#WarehouseFooter {{
        background: {p.surface};
        border: 1px solid {p.border};
        border-radius: 12px;
    }}
    QFrame#SketchUpHeroCard {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {hero_top}, stop:1 {p.surface});
        border: 1px solid {hero_border};
        border-radius: 14px;
    }}
    QLabel#SketchUpTitle {{
        color: {p.ink};
        font-size: 16px;
        font-weight: 700;
        background: transparent;
    }}
    QLabel#SketchUpSubtitle, QLabel[suMuted="true"] {{
        color: {p.muted};
        font-size: 12px;
        background: transparent;
    }}
    QLabel#SketchUpStatus {{
        color: {p.accent};
        font-size: 12px;
        font-weight: 500;
        background: transparent;
    }}
    QLabel#SketchUpWatchPill[suWatchState="on"],
    QLabel#SketchUpWatcherStatus[suWatchState="on"] {{
        background: {live_bg};
        color: {live_ink};
        border: 1px solid {live_border};
        border-radius: 11px;
        min-height: 16px;
        padding: 4px 11px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel#SketchUpWatchPill[suWatchState="off"],
    QLabel#SketchUpWatcherStatus[suWatchState="off"] {{
        background: {p.pill_bg};
        color: {p.muted};
        border: 1px solid {p.border};
        border-radius: 11px;
        min-height: 16px;
        padding: 4px 11px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton#SketchUpInBrowser {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {p.accent}, stop:1 {p.accent_hover});
        color: #ffffff;
        border: 1px solid {p.accent_pressed};
        border-radius: 10px;
        font-size: 12px;
        font-weight: 700;
        padding: 7px 15px;
    }}
    QPushButton#SketchUpInBrowser:hover {{
        background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #3b82f6, stop:1 {p.accent});
    }}
    QPushButton#SketchUpInBrowser:pressed {{
        background: {p.accent_pressed};
    }}
    QPushButton[suChip="true"] {{
        background: {p.surface};
        color: {p.pill_ink};
        border: 1px solid {chip_border};
        border-radius: 11px;
        min-height: 16px;
        padding: 3px 11px;
        font-size: 11px;
        font-weight: 600;
    }}
    QPushButton[suChip="true"]:hover {{
        color: {p.accent};
        border-color: {p.accent};
        background: {p.card_selected};
    }}
    QFrame[suBentoCard="true"] {{
        background: {p.card};
        border: 1px solid {p.border};
        border-radius: 14px;
    }}
    QLabel[suKicker="true"] {{
        color: {p.accent};
        font-size: 10px;
        font-weight: 700;
        letter-spacing: 0.7px;
        background: transparent;
    }}
    QLabel[suCardTitle="true"] {{
        color: {p.ink};
        font-size: 14px;
        font-weight: 700;
        background: transparent;
    }}
    QFrame#SketchUpFolderBox, QFrame#SketchUpImportBox {{
        background: {p.canvas};
        border: 1px solid {p.border};
        border-radius: 10px;
    }}
    QLabel#SketchUpFolderPath {{
        color: {p.ink};
        font-size: 11px;
        font-weight: 600;
        background: transparent;
    }}
    QCheckBox#WatchDownloads {{
        color: {p.ink};
        font-size: 12px;
        font-weight: 600;
        spacing: 8px;
        background: transparent;
    }}
    QLabel[suStepBadge="true"] {{
        background: {step_bg};
        color: {step_ink};
        border-radius: 10px;
        font-size: 10px;
        font-weight: 700;
    }}
    QPushButton[suCatBtn="true"] {{
        background: {p.canvas};
        color: {p.ink};
        border: 1px solid {p.border};
        border-radius: 10px;
        padding: 9px 10px;
        font-size: 12px;
        font-weight: 600;
        text-align: left;
    }}
    QPushButton[suCatBtn="true"]:hover {{
        background: {p.card_hover};
        border-color: {p.accent};
        color: {p.accent};
    }}
    QPushButton[suCatBtn="true"]:pressed {{
        background: {p.card_selected};
    }}
    QLabel[suFormatPill="true"] {{
        background: {p.pill_bg};
        color: {p.pill_ink};
        border: 1px solid {p.border};
        border-radius: 9px;
        padding: 4px 9px;
        font-size: 11px;
        font-weight: 600;
    }}
    QLabel[suFormatNative="true"] {{
        background: {live_bg};
        color: {live_ink};
        border: 1px solid {live_border};
        border-radius: 9px;
        padding: 4px 9px;
        font-size: 11px;
        font-weight: 700;
    }}
    QDialog#WarehouseWindow QScrollBar:vertical {{
        background: transparent;
        width: 8px;
        margin: 4px 2px 4px 0px;
    }}
    QDialog#WarehouseWindow QScrollBar::handle:vertical {{
        background: {sb_handle};
        border-radius: 4px;
        min-height: 28px;
    }}
    QDialog#WarehouseWindow QScrollBar::handle:vertical:hover {{
        background: {sb_hover};
    }}
    QDialog#WarehouseWindow QScrollBar::add-line:vertical,
    QDialog#WarehouseWindow QScrollBar::sub-line:vertical,
    QDialog#WarehouseWindow QScrollBar::add-page:vertical,
    QDialog#WarehouseWindow QScrollBar::sub-page:vertical {{
        background: transparent;
        height: 0px;
    }}
    """


# ------------------------------------------------------------------ icons
def draw_star(painter: QtGui.QPainter, center: QtCore.QPointF, outer_r: float, filled: bool, color: QtGui.QColor):
    """Draw a 5-point star centered at *center*."""
    inner_r = outer_r * 0.44
    pts = [
        QtCore.QPointF(
            center.x() + (outer_r if i % 2 == 0 else inner_r) * math.cos(math.radians(-90.0 + i * 36.0)),
            center.y() + (outer_r if i % 2 == 0 else inner_r) * math.sin(math.radians(-90.0 + i * 36.0)),
        )
        for i in range(10)
    ]
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    painter.setPen(QtGui.QPen(color.darker(110) if filled else color, 1.0 if filled else 1.25))
    painter.setBrush(color if filled else Qt.NoBrush)
    painter.drawPolygon(QtGui.QPolygonF(pts))
    painter.restore()


def draw_cube_emblem(size: int = 28) -> QtGui.QPixmap:
    """Cube icon for the 3D Warehouse header."""
    dpr = 2.0
    pm = QtGui.QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    box = QtCore.QRectF(1.0, 1.0, size - 2.0, size - 2.0)
    grad = QtGui.QLinearGradient(box.topLeft(), box.bottomRight())
    grad.setColorAt(0.0, QtGui.QColor("#2563eb"))
    grad.setColorAt(1.0, QtGui.QColor("#4f46e5"))
    p.setPen(Qt.NoPen)
    p.setBrush(grad)
    p.drawRoundedRect(box, 7.5, 7.5)

    cx, cy, r = size / 2.0, size / 2.0 + 0.5, size * 0.30
    pt = lambda dx, dy: QtCore.QPointF(cx + r * dx, cy + r * dy)
    top, ur, lr, bot, ll, ul, mid = (
        pt(0.0, -1.0), pt(0.88, -0.46), pt(0.88, 0.50), pt(0.0, 0.98),
        pt(-0.88, 0.50), pt(-0.88, -0.46), pt(0.0, 0.04),
    )
    for poly, alpha in (([top, ur, mid, ul], 235), ([ul, mid, bot, ll], 165), ([mid, ur, lr, bot], 115)):
        p.setBrush(QtGui.QColor(255, 255, 255, alpha))
        p.drawPolygon(QtGui.QPolygonF(poly))
    p.end()
    return pm


def draw_place_icon(painter: QtGui.QPainter, rect: QtCore.QRectF, source, ink: QtGui.QColor, accent: QtGui.QColor,
                    selected: bool) -> None:
    """Sidebar icon for a warehouse place."""
    painter.save()
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    col = QtGui.QColor(accent if selected else ink)
    if not selected:
        col.setAlpha(170)
    painter.setPen(QtGui.QPen(col, 1.4, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    painter.setBrush(Qt.NoBrush)

    cx, cy = rect.center().x(), rect.center().y()
    r = min(rect.width(), rect.height()) * 0.38
    pt = lambda dx, dy: QtCore.QPointF(cx + r * dx, cy + r * dy)

    if source is None:  # 2x2 grid
        s, g = r * 0.72, r * 0.28
        for dx in (-1, 1):
            for dy in (-1, 1):
                painter.drawRoundedRect(
                    QtCore.QRectF(cx + dx * g - s / 2 + dx * s / 2, cy + dy * g - s / 2 + dy * s / 2, s, s),
                    1.4, 1.4,
                )
    elif source == "polyhaven":  # 4-point sparkle
        pts = [(0, -1.15), (0.34, -0.34), (1.15, 0), (0.34, 0.34),
               (0, 1.15), (-0.34, 0.34), (-1.15, 0), (-0.34, -0.34)]
        painter.drawPolygon(QtGui.QPolygonF([pt(x, y) for x, y in pts]))
    elif source == "mine":
        draw_star(painter, QtCore.QPointF(cx, cy), r * 1.05, filled=selected, color=col)
    elif source == "files":  # download arrow + tray
        painter.drawLine(pt(0.0, -1.0), pt(0.0, 0.35))
        painter.drawLine(pt(-0.45, -0.05), pt(0.0, 0.42))
        painter.drawLine(pt(0.45, -0.05), pt(0.0, 0.42))
        painter.drawLine(pt(-0.85, 0.85), pt(0.85, 0.85))
    elif source == "folder":
        pts = [(-1.0, -0.65), (-0.25, -0.65), (0.0, -0.32), (1.0, -0.32), (1.0, 0.78), (-1.0, 0.78)]
        painter.drawPolygon(QtGui.QPolygonF([pt(x, y) for x, y in pts]))
    elif source == "designs":  # isometric cube
        top, ur, lr, bot, ll, ul, mid = (
            pt(0.0, -1.05), pt(0.92, -0.48), pt(0.92, 0.52), pt(0.0, 1.05),
            pt(-0.92, 0.52), pt(-0.92, -0.48), pt(0.0, 0.04),
        )
        painter.drawPolygon(QtGui.QPolygonF([top, ur, lr, bot, ll, ul]))
        for corner in (ul, ur, bot):
            painter.drawLine(mid, corner)
    elif source == "community":
        painter.drawEllipse(pt(-0.32, -0.42), r * 0.36, r * 0.36)
        painter.drawArc(QtCore.QRectF(cx - r, cy + r * 0.08, r * 1.35, r * 1.15), 25 * 16, 130 * 16)
        painter.drawEllipse(pt(0.48, -0.32), r * 0.28, r * 0.28)
    elif source == "sketchup":  # globe
        painter.drawEllipse(QtCore.QPointF(cx, cy), r * 0.95, r * 0.95)
        painter.drawEllipse(QtCore.QPointF(cx, cy), r * 0.46, r * 0.95)
        painter.drawLine(pt(-0.92, 0.0), pt(0.92, 0.0))
    elif source == "designs:Church":
        painter.drawLine(pt(0.0, -1.02), pt(0.0, 0.98))
        painter.drawLine(pt(-0.72, -0.32), pt(0.72, -0.32))
    elif isinstance(source, str) and source.startswith("designs:"):
        poly = QtGui.QPolygonF([pt(0.0, -0.72), pt(0.72, 0.0), pt(0.0, 0.72), pt(-0.72, 0.0)])
        if selected:
            painter.setBrush(col)
        painter.drawPolygon(poly)
    painter.restore()


def draw_globe_emblem(size: int = 36, *, dark: bool = False) -> QtGui.QPixmap:
    """Rounded globe badge for the SketchUp 3D Warehouse header."""
    dpr = 2.0
    pm = QtGui.QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    box = QtCore.QRectF(1.0, 1.0, size - 2.0, size - 2.0)
    grad = QtGui.QLinearGradient(box.topLeft(), box.bottomRight())
    if dark:
        grad.setColorAt(0.0, QtGui.QColor("#1e2f4b"))
        grad.setColorAt(1.0, QtGui.QColor("#17253d"))
        border, stroke = QtGui.QColor("#334c75"), QtGui.QColor("#60a5fa")
    else:
        grad.setColorAt(0.0, QtGui.QColor("#eff6ff"))
        grad.setColorAt(1.0, QtGui.QColor("#dbeafe"))
        border, stroke = QtGui.QColor("#bfdbfe"), QtGui.QColor("#2563eb")
    p.setPen(QtGui.QPen(border, 1.0))
    p.setBrush(grad)
    p.drawRoundedRect(box, 10.0, 10.0)

    cx, cy, r = size / 2.0, size / 2.0, size * 0.27
    p.setPen(QtGui.QPen(stroke, 1.5, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    p.drawEllipse(QtCore.QPointF(cx, cy), r, r)
    p.drawEllipse(QtCore.QPointF(cx, cy), r * 0.48, r)
    p.drawLine(QtCore.QPointF(cx - r * 0.96, cy), QtCore.QPointF(cx + r * 0.96, cy))
    p.end()
    return pm


def draw_category_icon(kind: str, color: str, *, dark: bool = False, size: int = 24) -> QtGui.QIcon:
    """Small tinted vector icon for SketchUp category starter buttons."""
    dpr = 2.0
    pm = QtGui.QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)

    base = QtGui.QColor(color)
    tint = QtGui.QColor(base)
    tint.setAlpha(46 if dark else 28)
    stroke = base.lighter(135) if dark else base

    p.setPen(Qt.NoPen)
    p.setBrush(tint)
    p.drawRoundedRect(QtCore.QRectF(1.0, 1.0, size - 2.0, size - 2.0), 7.0, 7.0)

    cx, cy = size / 2.0, size / 2.0
    pt = lambda dx, dy: QtCore.QPointF(cx + dx, cy + dy)
    p.setPen(QtGui.QPen(stroke, 1.45, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin))
    p.setBrush(Qt.NoBrush)
    if kind == "furniture":
        p.drawRoundedRect(QtCore.QRectF(cx - 5, cy - 5, 10, 6), 1.8, 1.8)
        p.drawLine(pt(-6, 1), pt(6, 1))
        p.drawLine(pt(-4.5, 1), pt(-4.5, 6))
        p.drawLine(pt(4.5, 1), pt(4.5, 6))
    elif kind == "vehicles":
        p.drawRoundedRect(QtCore.QRectF(cx - 6.5, cy - 1, 13, 5), 1.6, 1.6)
        p.drawPolygon(QtGui.QPolygonF([pt(-4.2, -1), pt(-2.5, -5), pt(2.5, -5), pt(4.2, -1)]))
        p.drawEllipse(pt(-3.6, 4.8), 1.6, 1.6)
        p.drawEllipse(pt(3.6, 4.8), 1.6, 1.6)
    elif kind == "landscape":
        p.drawEllipse(pt(0, -2.5), 5.0, 4.6)
        p.drawLine(pt(0, 2.1), pt(0, 6.2))
        p.drawLine(pt(-3.0, 6.2), pt(3.0, 6.2))
    elif kind == "lighting":
        p.drawEllipse(pt(0, -2.0), 4.2, 4.2)
        p.drawLine(pt(-2.2, 3.4), pt(2.2, 3.4))
        p.drawLine(pt(-1.6, 5.6), pt(1.6, 5.6))
    elif kind == "people":
        p.drawEllipse(pt(0, -3.6), 2.6, 2.6)
        p.drawArc(QtCore.QRectF(cx - 5.4, cy + 0.5, 10.8, 8.4), 20 * 16, 140 * 16)
    elif kind == "architecture":
        p.drawPolygon(QtGui.QPolygonF([pt(0, -6.0), pt(6.0, -1.2), pt(-6.0, -1.2)]))
        p.drawRect(QtCore.QRectF(cx - 4.8, cy - 1.2, 9.6, 7.0))
        p.drawLine(pt(0, 1.6), pt(0, 5.8))
    p.end()
    return QtGui.QIcon(pm)


# ------------------------------------------------------------------ 3D orbit preview
@lru_cache(maxsize=48)
def _cached_design_scene(key: str) -> tuple[np.ndarray, np.ndarray, float] | None:
    """Return (tris, cols, default_az) for orbit preview, capped to PREVIEW_MAX_TRIS so dragging stays smooth."""
    from .. import designs as ds
    from . import designs_panel as dp

    if key not in ds.BY_KEY:
        return None
    d = ds.design(key)
    if d.place == "material":
        return None
    tris, cols = dp._scene(key)
    tris = np.asarray(tris, float)
    cols = np.asarray(cols, float)
    if not len(tris):
        return None
    if len(tris) > PREVIEW_MAX_TRIS:
        areas = np.linalg.norm(np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]), axis=1)
        keep = np.argsort(-areas)[:PREVIEW_MAX_TRIS]
        tris, cols = tris[keep], cols[keep]

    flat = tris.reshape(-1, 3)
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    center = np.array([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, lo[2]], float)
    return tris - center, cols, _DEFAULT_AZ.get(d.place, -32.0)


def render_orbit_image(
    tris: np.ndarray,
    cols: np.ndarray,
    width: int,
    height: int,
    dpr: float = 2.0,
    az_deg: float = -32.0,
    el_deg: float = 22.0,
    zoom: float = 1.0,
    dark: bool = False,
) -> QtGui.QImage:
    """Render *tris* from an orbit camera with a floor grid and ground shadow."""
    img = QtGui.QImage(int(width * dpr), int(height * dpr), QtGui.QImage.Format_ARGB32_Premultiplied)
    img.setDevicePixelRatio(dpr)
    img.fill(Qt.transparent)
    if not len(tris):
        return img

    az = math.radians(az_deg)
    el = math.radians(max(-15.0, min(80.0, el_deg)))
    view = np.array([math.sin(az) * math.cos(el), math.cos(az) * math.cos(el), -math.sin(el)], float)
    right = np.cross(view, (0.0, 0.0, 1.0))
    rnorm = np.linalg.norm(right)
    right = right / rnorm if rnorm > 1e-9 else np.array([1.0, 0.0, 0.0])
    up = np.cross(right, view)

    # Bounding-sphere fit keeps the model steady in frame while orbiting
    flat = tris.reshape(-1, 3)
    lo, hi = flat.min(axis=0), flat.max(axis=0)
    mid = (lo + hi) * 0.5
    radius = float(np.linalg.norm(hi - lo) * 0.5) or 1.0
    scale = (min(width, height) * 0.80 / (2.0 * radius)) * max(0.6, min(2.4, zoom))

    def project(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rel = pts - mid
        return width * 0.5 + (rel @ right) * scale, height * 0.52 - (rel @ up) * scale

    p = QtGui.QPainter(img)
    p.setRenderHint(QtGui.QPainter.Antialiasing)

    span = max(hi[0] - lo[0], hi[1] - lo[1], 0.8) * 0.72
    p.setPen(QtGui.QPen(QtGui.QColor(148, 163, 184, 34 if dark else 48), 0.8))
    for s in np.linspace(-span, span, 5):
        ax, ay = project(np.array([[s, -span, 0.0], [s, span, 0.0]]))
        bx, by = project(np.array([[-span, s, 0.0], [span, s, 0.0]]))
        p.drawLine(QtCore.QPointF(ax[0], ay[0]), QtCore.QPointF(ax[1], ay[1]))
        p.drawLine(QtCore.QPointF(bx[0], by[0]), QtCore.QPointF(bx[1], by[1]))

    gx, gy = project(np.array([[0.0, 0.0, 0.0]]))
    rx = max(14.0, (hi[0] - lo[0] + hi[1] - lo[1]) * 0.28 * scale)
    ry = max(5.0, rx * max(0.18, abs(math.sin(el)) * 0.65))
    shadow = QtGui.QRadialGradient(QtCore.QPointF(gx[0], gy[0]), rx)
    shadow.setColorAt(0.0, QtGui.QColor(0, 0, 0, 62 if dark else 34))
    shadow.setColorAt(1.0, QtGui.QColor(0, 0, 0, 0))
    p.setPen(Qt.NoPen)
    p.setBrush(shadow)
    p.drawEllipse(QtCore.QPointF(gx[0], gy[0]), rx, ry)

    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    lengths = np.linalg.norm(normals, axis=1)
    keep = (lengths > 1e-12) & ((normals @ view) < 0)
    if not keep.any():
        p.end()
        return img
    vt, vc = tris[keep], cols[keep]
    vn = normals[keep] / lengths[keep, None]

    key_light = -view * 0.55 - right * 0.50 + up * 0.65
    key_light /= np.linalg.norm(key_light)
    fill_light = right * 0.45 + up * 0.55 - view * 0.25
    fill_light /= np.linalg.norm(fill_light)
    shade = 0.52 + 0.40 * np.clip(vn @ key_light, 0.0, 1.0) + 0.14 * np.clip(vn @ fill_light, 0.0, 1.0)
    rgb = np.clip(vc * shade[:, None], 0, 255).astype(int)

    rel = vt - mid
    sx = width * 0.5 + (rel @ right) * scale
    sy = height * 0.52 - (rel @ up) * scale
    depth = (vt @ view).mean(axis=1)

    pen = QtGui.QPen(QtGui.QColor(0, 0, 0), 0.55)
    last = None
    for i in np.argsort(-depth):
        c = (int(rgb[i, 0]), int(rgb[i, 1]), int(rgb[i, 2]))
        if c != last:
            qcol = QtGui.QColor(*c)
            pen.setColor(qcol)
            p.setPen(pen)
            p.setBrush(qcol)
            last = c
        a, b = sx[i], sy[i]
        p.drawPolygon(QtGui.QPolygonF([
            QtCore.QPointF(a[0], b[0]),
            QtCore.QPointF(a[1], b[1]),
            QtCore.QPointF(a[2], b[2]),
        ]))
    p.end()
    return img


class InteractivePreviewStage(QtWidgets.QFrame):
    """Preview widget in the 3D Warehouse details pane: shows the model thumbnail, and lets you
    drag to orbit, scroll to zoom, or spin built-in Designs."""

    favorite_toggled = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("WarehousePreviewStage")
        self.setFixedSize(294, 240)
        self.setMouseTracking(True)

        self._item = None
        self._design_key: str | None = None
        self._scene_data: tuple[np.ndarray, np.ndarray, float] | None = None
        self._orbit_active = False
        self._dragging = False
        self._drag_pos = QtCore.QPointF()
        self._az = -32.0
        self._el = 22.0
        self._zoom = 1.0
        self._dark = False
        self._starred = False

        self._vel_az = 0.0
        self._vel_el = 0.0
        self._target_zoom: float | None = None
        self._reset_anim: tuple[float, float, float, float, float, float, float] | None = None
        self._last_spin_t = time.perf_counter()

        # Also exposed as WarehouseWindow.d_picture
        self.label = QtWidgets.QLabel(self)
        self.label.setObjectName("WarehousePreview")
        self.label.setGeometry(0, 0, 294, 240)
        self.label.setAlignment(Qt.AlignCenter)
        self.label.setAttribute(Qt.WA_TransparentForMouseEvents, True)

        self.hint_pill = QtWidgets.QLabel("3D · Drag to orbit", self)
        self.hint_pill.setObjectName("WarehouseOrbitHint")
        self.hint_pill.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.hint_pill.adjustSize()
        self.hint_pill.move(10, 210)
        self.hint_pill.setVisible(False)

        self.fav_btn = self._overlay_btn("☆", "WarehousePreviewFav", "Add or remove Favorite (★)",
                                         (30, 30), (256, 8), clicked=self._on_fav_clicked)
        self.spin_btn = self._overlay_btn("↻", "WarehouseSpinBtn", "Toggle 360° turntable spin",
                                          (28, 26), (226, 206), checkable=True, visible=False,
                                          toggled=self._on_spin_toggled)
        self.reset_btn = self._overlay_btn("⟲", "WarehouseResetBtn", "Reset 3D view (or double-click)",
                                           (28, 26), (258, 206), visible=False, clicked=self.reset_view)

        self._spin_timer = QtCore.QTimer(self, interval=16, timeout=self._tick_spin)
        self._spin_timer.setTimerType(Qt.PreciseTimer)
        self._glide_timer = QtCore.QTimer(self, interval=16, timeout=self._tick_glide)
        self._glide_timer.setTimerType(Qt.PreciseTimer)
        self.apply_palette(studio_palette(self))

    def _overlay_btn(self, text: str, name: str, tip: str, size: tuple[int, int], pos: tuple[int, int], *,
                     checkable: bool = False, visible: bool = True, clicked=None, toggled=None) -> QtWidgets.QPushButton:
        btn = QtWidgets.QPushButton(text, self)
        btn.setObjectName(name)
        btn.setCheckable(checkable)
        btn.setCursor(Qt.PointingHandCursor)
        btn.setToolTip(tip)
        btn.setFixedSize(*size)
        btn.move(*pos)
        btn.setVisible(visible)
        if clicked is not None:
            btn.clicked.connect(clicked)
        if toggled is not None:
            btn.toggled.connect(toggled)
        return btn

    def apply_palette(self, pal: StudioPalette) -> None:
        self._dark = pal.dark
        btn_bg = "rgba(21, 28, 38, 0.84)" if pal.dark else "rgba(255, 255, 255, 0.88)"
        self.setStyleSheet(
            f"QFrame#WarehousePreviewStage {{"
            f"  background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 {pal.stage_top}, stop:1 {pal.stage_bot});"
            f"  border: 1px solid {pal.border}; border-radius: 12px;"
            f"}}"
            f"QLabel#WarehousePreview {{ background: transparent; border: none; }}"
            f"QLabel#WarehouseOrbitHint {{"
            f"  background: {btn_bg}; color: {pal.muted}; border: 1px solid {pal.border};"
            f"  border-radius: 9px; padding: 2px 8px; font-size: 10px; font-weight: 600;"
            f"}}"
            f"QPushButton#WarehouseSpinBtn, QPushButton#WarehouseResetBtn, QPushButton#WarehousePreviewFav {{"
            f"  background: {btn_bg}; color: {pal.ink}; border: 1px solid {pal.border_strong};"
            f"  border-radius: 8px; font-size: 13px; font-weight: 700; padding: 0px;"
            f"}}"
            f"QPushButton#WarehouseSpinBtn:hover, QPushButton#WarehouseResetBtn:hover,"
            f"QPushButton#WarehousePreviewFav:hover {{ border-color: {pal.accent}; color: {pal.accent}; }}"
            f"QPushButton#WarehouseSpinBtn:checked {{"
            f"  background: {pal.accent}; color: #ffffff; border-color: {pal.accent};"
            f"}}"
        )
        self._refresh_fav_style()
        if self._orbit_active and self._scene_data is not None:
            self._render_orbit()

    def _stop_glide(self) -> None:
        self._glide_timer.stop()
        self._vel_az = 0.0
        self._vel_el = 0.0
        self._target_zoom = None
        self._reset_anim = None

    def set_item(self, item, starred: bool = False) -> None:
        self.stop_spin()
        self._stop_glide()
        self._item = item
        self._starred = starred
        self._scene_data = None
        self._orbit_active = False
        self._zoom = 1.0
        self._el = 22.0
        self._az = -32.0

        can_orbit = False
        self._design_key = None
        if item is not None and item.source == "designs":
            from .. import designs as ds

            d = ds.BY_KEY.get(item.ident)
            if d is not None and d.place != "material":
                can_orbit = True
                self._design_key = item.ident
                self._az = _DEFAULT_AZ.get(d.place, -32.0)

        self.fav_btn.setVisible(item is not None)
        self._refresh_fav_style()
        self.spin_btn.setVisible(can_orbit)
        self.reset_btn.setVisible(can_orbit)
        self.hint_pill.setVisible(can_orbit)
        if can_orbit:
            self.hint_pill.setText("3D · Drag to orbit")
            self.hint_pill.adjustSize()
            self.setCursor(Qt.OpenHandCursor)
        else:
            self.unsetCursor()

    def set_starred(self, starred: bool) -> None:
        self._starred = starred
        self._refresh_fav_style()

    def _refresh_fav_style(self) -> None:
        self.fav_btn.setText("★" if self._starred else "☆")
        self.fav_btn.setStyleSheet(
            "QPushButton#WarehousePreviewFav { color: #f59e0b; border-color: #f59e0b; }" if self._starred else ""
        )

    def _on_fav_clicked(self) -> None:
        if self._item is not None:
            self.favorite_toggled.emit(self._item.key)

    def _ensure_scene(self) -> bool:
        if self._scene_data is not None:
            return True
        if not self._design_key:
            return False
        data = _cached_design_scene(self._design_key)
        if data is None:
            return False
        self._scene_data = data
        self._az = data[2]
        return True

    def _render_orbit(self) -> None:
        if self._scene_data is None:
            return
        tris, cols, _az0 = self._scene_data
        dpr = max(1.0, float(self.devicePixelRatioF() or 2.0))
        img = render_orbit_image(
            tris, cols, self.width(), self.height(), dpr=dpr,
            az_deg=self._az, el_deg=self._el, zoom=self._zoom, dark=self._dark,
        )
        pm = QtGui.QPixmap.fromImage(img)
        pm.setDevicePixelRatio(dpr)
        self.label.setGraphicsEffect(None)
        self.label.setPixmap(pm)

    def set_orbit_angles(self, az_deg: float, el_deg: float = 22.0, zoom: float = 1.0) -> bool:
        self._stop_glide()
        if not self._ensure_scene():
            return False
        self._orbit_active = True
        self._az = float(az_deg)
        self._el = max(-15.0, min(80.0, float(el_deg)))
        self._zoom = max(0.6, min(2.4, float(zoom)))
        self._render_orbit()
        return True

    def reset_view(self) -> None:
        self.stop_spin()
        self._stop_glide()
        if not self._ensure_scene():
            return
        home_az = self._scene_data[2]
        self._orbit_active = True
        if (motion.enabled() and self.isVisible() and
                (abs(_shortest_angle_delta(self._az, home_az)) > 0.5
                 or abs(self._el - 22.0) > 0.5 or abs(self._zoom - 1.0) > 0.01)):
            self._reset_anim = (time.perf_counter(), self._az, home_az, self._el, 22.0, self._zoom, 1.0)
            self._glide_timer.start()
            return
        self._az, self._el, self._zoom = home_az, 22.0, 1.0
        self._render_orbit()

    def stop_spin(self) -> None:
        self._spin_timer.stop()
        if self.spin_btn.isChecked():
            self.spin_btn.blockSignals(True)
            self.spin_btn.setChecked(False)
            self.spin_btn.blockSignals(False)

    def _on_spin_toggled(self, on: bool) -> None:
        if on:
            self._stop_glide()
            if not self._ensure_scene():
                self.stop_spin()
                return
            self._orbit_active = True
            self.hint_pill.setVisible(False)
            self._render_orbit()
            if motion.enabled():
                self._last_spin_t = time.perf_counter()
                self._spin_timer.start()
        else:
            self._spin_timer.stop()

    def _tick_spin(self) -> None:
        if not self.isVisible() or self._scene_data is None:
            self.stop_spin()
            return
        now = time.perf_counter()
        dt = min(0.05, max(0.008, now - self._last_spin_t))
        self._last_spin_t = now
        self._az = (self._az + 66.0 * dt) % 360.0
        self._render_orbit()

    def _tick_glide(self) -> None:
        if not self.isVisible() or self._scene_data is None or not motion.enabled():
            self._stop_glide()
            return

        active = False
        if self._reset_anim is not None:
            t0, az0, az1, el0, el1, z0, z1 = self._reset_anim
            t = (time.perf_counter() - t0) / 0.22
            if t >= 1.0:
                self._az, self._el, self._zoom = az1, el1, z1
                self._reset_anim = None
            else:
                e = ease_out_cubic(t)
                self._az = (az0 + _shortest_angle_delta(az0, az1) * e) % 360.0
                self._el = el0 + (el1 - el0) * e
                self._zoom = z0 + (z1 - z0) * e
                active = True
        else:
            if abs(self._vel_az) > 0.08 or abs(self._vel_el) > 0.05:
                self._az = (self._az + self._vel_az) % 360.0
                self._el = max(-12.0, min(78.0, self._el + self._vel_el))
                self._vel_az *= 0.84
                self._vel_el *= 0.82
                active = True
            else:
                self._vel_az = self._vel_el = 0.0

            if self._target_zoom is not None:
                dz = self._target_zoom - self._zoom
                if abs(dz) < 0.004:
                    self._zoom = self._target_zoom
                    self._target_zoom = None
                else:
                    self._zoom += dz * 0.32
                    active = True

        self._render_orbit()
        if not active:
            self._glide_timer.stop()

    def mousePressEvent(self, event: QtGui.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._design_key and self._ensure_scene():
            self.stop_spin()
            self._stop_glide()
            self._dragging = True
            self._orbit_active = True
            self._drag_pos = event.position()
            self.hint_pill.setVisible(False)
            self.setCursor(Qt.ClosedHandCursor)
            self._render_orbit()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging and self._scene_data is not None:
            delta = event.position() - self._drag_pos
            self._drag_pos = event.position()
            d_az = -delta.x() * 0.9
            d_el = delta.y() * 0.65
            self._az = (self._az + d_az) % 360.0
            self._el = max(-12.0, min(78.0, self._el + d_el))
            self._vel_az = self._vel_az * 0.45 + max(-12.0, min(12.0, d_az)) * 0.55
            self._vel_el = self._vel_el * 0.45 + max(-8.0, min(8.0, d_el)) * 0.55
            self._render_orbit()
            event.accept()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._dragging:
            self._dragging = False
            if self._design_key:
                self.setCursor(Qt.OpenHandCursor)
            if motion.enabled() and (abs(self._vel_az) > 0.35 or abs(self._vel_el) > 0.25):
                self._glide_timer.start()
            else:
                self._vel_az = self._vel_el = 0.0
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QtGui.QMouseEvent) -> None:
        if self._design_key:
            self.reset_view()
            event.accept()
            return
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QtGui.QWheelEvent) -> None:
        if self._design_key and self._ensure_scene():
            dy = event.angleDelta().y()
            if dy:
                self._orbit_active = True
                self.hint_pill.setVisible(False)
                base = self._target_zoom if self._target_zoom is not None else self._zoom
                nxt = max(0.65, min(2.2, base * (1.1 if dy > 0 else 0.91)))
                if motion.enabled() and self.isVisible():
                    self._reset_anim = None
                    self._target_zoom = nxt
                    if not self._glide_timer.isActive():
                        self._glide_timer.start()
                else:
                    self._zoom = nxt
                    self._render_orbit()
                event.accept()
                return
        super().wheelEvent(event)

    def hideEvent(self, event: QtGui.QHideEvent) -> None:
        self.stop_spin()
        self._stop_glide()
        super().hideEvent(event)
