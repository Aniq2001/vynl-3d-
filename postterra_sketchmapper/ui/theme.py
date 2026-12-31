"""Light, dark and high-contrast themes: colours, the Qt stylesheet, 3D view colours and tinted Tabler icons."""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from string import Template

from PySide6 import QtCore, QtGui, QtWidgets

ICON_DIR = Path(__file__).resolve().parent.parent / "icons"

PALETTES = {
    "light": {
        "bg": "#ffffff", "panel": "#fafaf8", "line": "#D3D1C7", "text": "#2C2C2A", "muted": "#6b6a65",
        "accent": "#185FA5", "accent_hover": "#134d86", "accent_soft": "#E6F1FB", "accent_text": "#0C447C",
        "ok": "#EAF3DE", "ok_text": "#27500A", "chip": "#F1EFE8", "field": "#ffffff",
        # liquid glass: see-through panels over a soft colour backdrop
        "glass": "rgba(255, 255, 255, 52%)", "glass_strong": "rgba(255, 255, 255, 82%)",
        "glass_hover": "rgba(255, 255, 255, 68%)", "glass_edge": "rgba(255, 255, 255, 92%)",
        "glass_line": "rgba(30, 40, 60, 10%)", "glass_track": "rgba(30, 40, 60, 7%)", "accent_top": "#3d86d4",
        "backdrop": "#e8edf5", "blobs": ("#93c4ff", "#a3ead0", "#cfc0ff", "#ffd3b6"), "on_accent": "#ffffff",
    },
    "dark": {
        "bg": "#16181d", "panel": "#1c1f26", "line": "#2c313a", "text": "#e4e6ea", "muted": "#8b919a",
        "accent": "#378ADD", "accent_hover": "#4a97e6", "accent_soft": "#2d3d55", "accent_text": "#9cc6f0",
        "ok": "#1f3a24", "ok_text": "#97C459", "chip": "#262b33", "field": "#22262e",
        "glass": "rgba(30, 34, 44, 58%)", "glass_strong": "rgba(58, 64, 80, 78%)",
        "glass_hover": "rgba(80, 88, 108, 55%)", "glass_edge": "rgba(255, 255, 255, 16%)",
        "glass_line": "rgba(255, 255, 255, 8%)", "glass_track": "rgba(0, 0, 0, 28%)", "accent_top": "#5aa2ee",
        "backdrop": "#0b0e15", "blobs": ("#1e4fd0", "#0d6b64", "#5b26c4", "#8a1840"), "on_accent": "#ffffff",
    },
    # like Windows' High Contrast Black: solid black panels (no see-through glass, no colour backdrop), white text
    # and lines, a bright yellow accent with black text on it; the stylesheet adds bold text and thicker borders
    "contrast": {
        "bg": "#000000", "panel": "#000000", "line": "#ffffff", "text": "#ffffff", "muted": "#e0e0e0",
        "accent": "#ffd400", "accent_hover": "#ffe14d", "accent_soft": "#3a3000", "accent_text": "#ffd400",
        "ok": "#003a00", "ok_text": "#7dff7d", "chip": "#000000", "field": "#000000",
        "glass": "#000000", "glass_strong": "#000000", "glass_hover": "#1f1f1f", "glass_edge": "#ffffff",
        "glass_line": "#ffffff", "glass_track": "#333333", "accent_top": "#ffd400",
        "backdrop": "#000000", "blobs": (), "on_accent": "#000000", "highlight": "#ffd400",
    },
}
THEMES = tuple(PALETTES)  # "light", "dark", "contrast"

# which Tabler icon each tool of gui.TOOLS uses
TOOL_ICONS = {
    "select": "pointer", "rect": "square", "poly": "polygon", "pushpull": "arrow-autofit-height",
    "movebld": "arrows-move", "rotatebld": "rotate-clockwise", "tape": "ruler-measure", "paint": "bucket",
    "place": "sticker", "move": "drag-drop", "circle": "circle", "scalebld": "arrows-maximize",
    "eraser": "eraser", "text": "typography", "section": "section", "line": "line", "offset": "offset",
    "curve": "curve", "cut": "scissors", "roof": "roof", "protractor": "su-protractor",
}


@dataclass(frozen=True)
class ViewStyle:
    """Colours used inside the 3D / plan views (hex strings)."""
    bg: str
    bg_top: str
    ground: str
    grid: str
    label_text: str
    label_bg: str
    outline: str
    highlight: str
    plan_bg: str
    plan_fill: str
    plan_line: str
    plan_grid: str
    sky_top: str
    sky_bottom: str


VIEW_STYLES = {
    "light": ViewStyle(bg="#ffffff", bg_top="#ffffff", ground="#dfe6d8", grid="#c3ccba",
                       label_text="#2C2C2A", label_bg="#ffffff", outline="#000000", highlight="#185FA5",
                       plan_bg="#fbfbf9", plan_fill="#FAECE7", plan_line="#993C1D", plan_grid="#E8E6DE",
                       sky_top="#dfe9f3", sky_bottom="#f4f6f8"),
    # dark panels round the same white scene, as SketchUp's; the plan too: both draw the same
    # guides, dimensions and labels
    "dark": ViewStyle(bg="#ffffff", bg_top="#ffffff", ground="#dfe6d8", grid="#c3ccba",
                      label_text="#2C2C2A", label_bg="#ffffff", outline="#000000", highlight="#185FA5",
                      plan_bg="#fbfbf9", plan_fill="#FAECE7", plan_line="#993C1D", plan_grid="#E8E6DE",
                      sky_top="#1b2230", sky_bottom="#232b3a"),
    "contrast": ViewStyle(bg="#000000", bg_top="#000000", ground="#1e1e1e", grid="#6a6a6a",
                          label_text="#ffffff", label_bg="#000000", outline="#000000", highlight="#378ADD",
                          plan_bg="#000000", plan_fill="#1a1a1a", plan_line="#ffffff", plan_grid="#2a2a2a",
                          sky_top="#000000", sky_bottom="#000000"),
}


def _name(name: str) -> str:
    return name if name in THEMES else "light"


def is_glass(name: str) -> bool:
    """Whether the theme has see-through glass over the 3D view (high contrast is solid)."""
    return _name(name) != "contrast"


# ---------------------------------------------------------------------------------------------- the active theme
# The theme the UI wears now (see appearance.py): its full palette and key are worked out once when it is set.
_active: dict = {"theme": None, "palette": None, "key": ""}


def set_active(t) -> None:
    """Make *t* (an appearance.Theme) the theme every palette(), stylesheet() and glass painter uses."""
    from .appearance import palette_for, theme_key

    colours = dict(PALETTES["contrast"]) if is_contrast(t) else palette_for(t)
    _active.update(theme=t, palette=colours, key=theme_key(t))


def is_contrast(t) -> bool:
    """Whether the appearance.Theme *t* is the High contrast look (its own fixed colours, solid, bold)."""
    return getattr(t, "preset", "") == "contrast"


def contrast_theme():
    """High contrast as an appearance.Theme: black, white and yellow, no see-through glass, on the dark base."""
    from .appearance import Theme

    p = PALETTES["contrast"]
    return Theme(name="High contrast", base="dark", accent=p["accent"], highlight=p["highlight"], text=p["text"],
                 muted=p["muted"], panel=p["panel"], backdrop=p["backdrop"], blobs=(), builtin=True,
                 preset="contrast", glass_style="solid")


def active():
    """The active appearance.Theme (the Light preset until one is set)."""
    if _active["theme"] is None:
        from .appearance import preset

        set_active(preset("light"))
    return _active["theme"]


@lru_cache(maxsize=2)
def _preset_palette(base: str) -> dict:
    from .appearance import palette_for, preset

    return palette_for(preset(base))


def palette(name: str | None = None) -> dict:
    """The colours of the active theme; asked for by base name ("light"/"dark"), the active theme when it has that
    base, else that base's preset."""
    t = active()
    if name is not None and _name(name) == "contrast":
        return _active["palette"] if is_contrast(t) else PALETTES["contrast"]
    if name is None or (_name(name) == t.base and not is_contrast(t)):
        return _active["palette"]
    return _preset_palette(_name(name))


def theme_key() -> str:
    """Changes whenever the active theme does: a key for caches of pictures drawn in it."""
    active()
    return _active["key"]


def roundness() -> float:
    return active().roundness


def radius(r: float) -> float:
    """A corner radius *r* of the usual look, as the active theme rounds it."""
    return r * active().roundness


def blur_scale() -> float:
    return active().blur


def glass_style() -> str:
    return active().glass_style


def see_through() -> float:
    return active().see_through / 100.0


def view_style(name: str) -> ViewStyle:
    return VIEW_STYLES[_name(name)]


def readable_outline_rgb(rgb, theme: str) -> tuple[int, int, int]:
    """Outline colours saved in a file keep their hue; very light ones are darkened where the scene is white."""
    r, g, b = (int(c) for c in rgb[:3])
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
    if _name(theme) == "contrast" or lum <= 0.75:
        return (r, g, b)
    f = 0.6 / lum
    return (int(r * f), int(g * f), int(b * f))


def qcolor(value: str) -> QtGui.QColor:
    """A palette colour as a QColor: "#rrggbb", or "rgba(r, g, b, a%)" as the stylesheet uses for glass."""
    value = value.strip()
    if value.startswith("rgba("):
        r, g, b, a = (part.strip() for part in value[5:-1].split(","))
        alpha = float(a[:-1]) / 100 if a.endswith("%") else float(a) / (255 if float(a) > 1 else 1)
        return QtGui.QColor(int(r), int(g), int(b), round(max(0.0, min(1.0, alpha)) * 255))
    return QtGui.QColor(value)


_BACKDROP_BASE = QtCore.QSize(384, 240)  # drawn small once; the blobs are so soft that scaling up can't be seen
_BLOB_SPOTS = ((0.10, 0.16, 0.62), (0.90, 0.10, 0.55), (0.80, 0.95, 0.66), (0.16, 0.88, 0.52))
_backdrops: dict = {}


@lru_cache(maxsize=4)
def _backdrop_base(colour: str, blobs: tuple, light: bool) -> QtGui.QImage:
    img = QtGui.QImage(_BACKDROP_BASE, QtGui.QImage.Format_RGB32)
    img.fill(QtGui.QColor(colour))
    painter = QtGui.QPainter(img)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    w, h = img.width(), img.height()
    strength = 150 if light else 120
    for blob, (fx, fy, fr) in zip(blobs, _BLOB_SPOTS):
        c = QtGui.QColor(blob)
        grad = QtGui.QRadialGradient(QtCore.QPointF(fx * w, fy * h), fr * max(w, h))
        c.setAlpha(strength)
        grad.setColorAt(0.0, c)
        c.setAlpha(strength // 3)
        grad.setColorAt(0.55, c)
        c.setAlpha(0)
        grad.setColorAt(1.0, c)
        painter.fillRect(img.rect(), grad)
    painter.end()
    return img


def backdrop(name: str, size: QtCore.QSize) -> QtGui.QImage:
    """The soft colour field behind the glass panels, *size* big (the last few sizes are kept)."""
    p = palette(name)
    base = (p["backdrop"], tuple(p["blobs"]), qcolor(p["backdrop"]).lightness() > 128)
    key = (*base, size.width(), size.height())
    img = _backdrops.get(key)
    if img is None:
        img = _backdrop_base(*base).scaled(max(1, size.width()), max(1, size.height()), QtCore.Qt.IgnoreAspectRatio,
                                          QtCore.Qt.SmoothTransformation)
        if len(_backdrops) >= 6:
            _backdrops.pop(next(iter(_backdrops)))
        _backdrops[key] = img
    return img


_QSS = Template("""
QWidget { color: $text; font-family: "$font_family"; font-size: $font_size; }
QMainWindow { background: transparent; }
QDialog { background: $panel; }
QMainWindow::separator { background: transparent; width: 8px; height: 8px; }
QDockWidget { color: $text; titlebar-close-icon: url($icon_close); titlebar-normal-icon: url($icon_float); }
QDockWidget::title { background: transparent; padding: 6px 12px 2px 12px; text-align: left; font-weight: 600; }
QDockWidget::close-button, QDockWidget::float-button { border: none; background: transparent; border-radius: 5px;
    padding: 0px; }
QDockWidget::close-button:hover, QDockWidget::float-button:hover { background: $glass_hover; }
QDockWidget::close-button:pressed, QDockWidget::float-button:pressed { background: $glass_strong; }
#GlassSheet { background: $glass; border: 1px solid $glass_edge; border-radius: 16px; }
QLabel#FloatTitle { font-weight: 600; font-size: 9.5pt; padding: 2px 0px; }
QToolButton#FloatClose { qproperty-icon: url($icon_close); border: 1px solid transparent; border-radius: 7px;
    padding: 3px; }
QToolButton#FloatClose:hover { background: $glass_hover; border-color: $glass_edge; }
QToolButton#FloatClose:pressed { background: $accent_soft; border-color: $accent; }
QDockWidget[floating="true"] #GlassSheet { background: $panel; border-radius: 0px; }
QScrollArea { background: transparent; border: none; }
QScrollArea > QWidget > QWidget { background: transparent; }
QTabWidget::pane { border: none; background: transparent; }
QTabBar { background: transparent; qproperty-drawBase: 0; }
QTabBar::tab { background: transparent; color: $muted; border: 1px solid transparent; border-radius: 8px;
    padding: 5px 12px; margin-right: 3px; font-weight: 500; }
QTabBar::tab:hover { background: $glass_hover; color: $text; border-color: $glass_line; }
QTabBar::tab:selected { background: $accent_soft; color: $accent_text; border-color: $glass_edge; font-weight: 600; }
QTabBar::tab:disabled { color: $muted; }
QStackedWidget { background: transparent; }
QToolBar { background: transparent; border: none; spacing: 2px; padding: 0px; }
QToolBar#TopBarHolder { background: $glass; border: none; border-bottom: 1px solid $glass_line; }
QToolBar#RailHolder { background: transparent; border: none; padding: 6px 0px 6px 6px; }
QToolBar#RailHolder[place="left"] { padding: 6px 0px 6px 6px; }
QToolBar#RailHolder[place="right"] { padding: 6px 6px 6px 0px; }
QToolBar#RailHolder[place="top"] { padding: 4px 6px 0px 6px; }
QToolBar#RailHolder[place="bottom"] { padding: 0px 6px 4px 6px; }
QToolBar#RailHolder::handle { width: 10px; height: 10px; background: transparent; }  /* our six dots only */
QToolBar#TrayHolder::handle { width: 10px; height: 10px; background: transparent; }
QToolButton { background: transparent; border: 1px solid transparent; border-radius: 9px; padding: 4px; color: $text; }
QToolButton:hover { background: $glass_hover; border-color: $glass_edge; }
QToolButton:pressed { background: $accent_soft; border-color: $accent; color: $accent_text; }
QToolButton:checked { background: $glass_strong; color: $accent_text; border-color: $glass_edge; }
QToolButton:checked:hover { background: $glass_strong; border-color: $accent; }
QToolButton:focus { border-color: $accent; }
QToolButton:disabled { color: $muted; }
QPushButton { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 $glass_strong, stop:1 $glass_hover);
    border: 1px solid $glass_edge; border-bottom-color: $glass_line; border-radius: 10px; padding: 5px 13px;
    color: $text; font-weight: 500; }
QPushButton:hover { background: $glass_strong; border-color: $accent; }
QPushButton:pressed, QPushButton:checked { background: $accent_soft; color: $accent_text; border-color: $accent; }
QPushButton:focus { border-color: $accent; }
QPushButton:disabled { color: $muted; background: $glass; border-color: $glass_line; }
QPushButton[primary="true"] { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 $accent_top, stop:1 $accent);
    color: $on_accent; border: 1px solid $accent; border-top-color: $glass_edge; font-weight: 600; padding: 5px 14px; }
QPushButton[primary="true"]:hover { background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 $accent_top,
    stop:1 $accent_hover); border-color: $accent_hover; }
QPushButton[primary="true"]:pressed { background: $accent_hover; border-color: $accent_hover; color: $on_accent; }
QPushButton[primary="true"]:disabled { background: $glass_track; color: $muted; border-color: $glass_line; }
QLineEdit, QAbstractSpinBox, QComboBox { background: $glass_strong; border: 1px solid $glass_line; border-radius: 9px;
    padding: 4px 8px; selection-background-color: $accent; selection-color: $on_accent; }
QLineEdit:hover, QAbstractSpinBox:hover, QComboBox:hover { border-color: $line; }
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QComboBox:on { border-color: $accent; background: $field; }
QLineEdit:disabled, QAbstractSpinBox:disabled, QComboBox:disabled { color: $muted; background: $glass; }
QLineEdit#FindBox { border-radius: 11px; padding: 4px 10px; background: $glass_strong; border: 1px solid $glass_line; }
QLineEdit#FindBox:hover { border-color: $line; background: $field; }
QLineEdit#FindBox:focus { border-color: $accent; background: $field; }
QPlainTextEdit, QTextEdit { background: $glass_strong; border: 1px solid $glass_line; border-radius: 11px;
    padding: 5px 7px; selection-background-color: $accent; selection-color: $on_accent; }
QPlainTextEdit:hover, QTextEdit:hover { border-color: $line; }
QPlainTextEdit:focus, QTextEdit:focus { border-color: $accent; background: $field; }
QAbstractSpinBox { padding: 3px 1px 3px 6px; }
QAbstractSpinBox::up-button, QAbstractSpinBox::down-button { subcontrol-origin: border; width: 14px; border: none;
    background: transparent; }
QAbstractSpinBox::up-button { subcontrol-position: top right; margin: 2px 2px 0px 0px; }
QAbstractSpinBox::down-button { subcontrol-position: bottom right; margin: 0px 2px 2px 0px; }
QAbstractSpinBox::up-button:hover, QAbstractSpinBox::down-button:hover { background: $glass_hover; border-radius: 5px; }
QAbstractSpinBox::up-button:pressed, QAbstractSpinBox::down-button:pressed { background: $accent_soft; border-radius: 5px; }
QAbstractSpinBox::up-arrow { image: url($icon_up); width: 7px; height: 7px; }
QAbstractSpinBox::down-arrow { image: url($icon_down); width: 7px; height: 7px; }
QAbstractSpinBox::up-arrow:disabled, QAbstractSpinBox::up-arrow:off { image: none; }
QAbstractSpinBox::down-arrow:disabled, QAbstractSpinBox::down-arrow:off { image: none; }
QComboBox { padding-right: 26px; }
QComboBox::drop-down { subcontrol-origin: padding; subcontrol-position: center right; width: 24px; border: none;
    background: transparent; border-radius: 7px; }
QComboBox::drop-down:hover { background: $glass_hover; }
QComboBox::down-arrow { image: url($icon_down); width: 10px; height: 10px; }
QCheckBox, QRadioButton { spacing: 6px; }
QCheckBox::indicator, QTreeView::indicator, QListView::indicator, QTableView::indicator { width: 15px; height: 15px;
    border-radius: 5px; border: 1px solid $line; background: $field; }
QCheckBox::indicator:hover, QTreeView::indicator:hover, QListView::indicator:hover, QTableView::indicator:hover {
    border-color: $accent; }
QCheckBox::indicator:checked, QTreeView::indicator:checked, QListView::indicator:checked,
QTableView::indicator:checked { background: $accent; border-color: $accent; image: url($icon_check); }
QCheckBox::indicator:indeterminate, QTreeView::indicator:indeterminate { background: $accent_soft;
    border-color: $accent; }
QCheckBox::indicator:disabled { background: $chip; border-color: $glass_line; }
QRadioButton::indicator { width: 14px; height: 14px; border-radius: 8px; border: 1px solid $line; background: $field; }
QRadioButton::indicator:hover { border-color: $accent; }
QRadioButton::indicator:checked { width: 6px; height: 6px; border: 5px solid $accent; border-radius: 8px; background: $on_accent; }
QRadioButton::indicator:disabled { background: $chip; border-color: $glass_line; }
QTableView, QTableWidget { background: transparent; border: none; gridline-color: $glass_line; }
QComboBox QAbstractItemView { background: transparent; border: none; padding: 4px; outline: 0;
    selection-background-color: $accent_soft; selection-color: $accent_text; }
QComboBox QAbstractItemView::item { padding: 4px 9px; border-radius: 7px; }
QComboBox QAbstractItemView::item:selected, QComboBox QAbstractItemView::item:hover { background: $accent_soft;
    color: $accent_text; }
QGroupBox { border: 1px solid $glass_line; border-radius: 12px; margin-top: 15px; padding: 10px 8px 6px 8px;
    background: $glass; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 5px; color: $text; font-weight: 600; }
QTreeWidget, QListWidget { background: transparent; border: none; outline: 0; show-decoration-selected: 0; }
QTreeWidget::item, QListWidget::item { padding: 3px 6px; border-radius: 7px; }
QTreeWidget::item:hover, QListWidget::item:hover { background: $glass_hover; }
QTreeWidget::item:selected, QListWidget::item:selected { background: $accent_soft; color: $accent_text; }
QTreeWidget::item:selected:hover, QListWidget::item:selected:hover { background: $accent_soft; color: $accent_text; }
QTreeWidget::item:first { border-top-right-radius: 0px; border-bottom-right-radius: 0px; }
QTreeWidget::item:last { border-top-left-radius: 0px; border-bottom-left-radius: 0px; }
QTreeWidget::item:middle { border-radius: 0px; }
QTreeView::branch, QTreeView::branch:selected { background: transparent; }
QHeaderView::section { background: transparent; border: none; border-bottom: 1px solid $glass_line; padding: 4px 6px;
    color: $muted; font-weight: 600; }
QMenu { background: transparent; border: none; padding: 7px; }
QMenu::item { padding: 5px 22px 5px 10px; border-radius: 7px; }
QMenu::item:selected { background: $accent_soft; color: $accent_text; }
QMenu::item:disabled { color: $muted; }
QMenu::separator { height: 1px; background: $glass_line; margin: 5px 6px; }
QStatusBar { background: transparent; border: none; color: $muted; }
QStatusBar QLabel { color: $muted; }
QStatusBar QLabel#CommandPrompt { color: $text; }
QSlider::groove:horizontal { height: 5px; background: $glass_track; border-radius: 3px; }
QSlider::sub-page:horizontal { background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 $accent_top, stop:1 $accent);
    border-radius: 3px; }
QSlider::handle:horizontal { background: #ffffff; border: 1px solid $line; width: 16px; margin: -6px 0;
    border-radius: 8px; }
QSlider::handle:horizontal:hover { border-color: $accent; background: $field; }
QSlider::handle:horizontal:pressed { background: $accent_soft; border-color: $accent; }
QToolTip { background: transparent; color: $text; border: none; padding: 6px 10px; }
QScrollBar:vertical { background: transparent; width: 8px; margin: 3px 1px; }
QScrollBar:horizontal { background: transparent; height: 8px; margin: 1px 3px; }
QScrollBar::handle:vertical { background: $glass_line; border-radius: 3px; min-height: 28px; }
QScrollBar::handle:horizontal { background: $glass_line; border-radius: 3px; min-width: 28px; }
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover { background: $muted; }
QScrollBar::handle:vertical:pressed, QScrollBar::handle:horizontal:pressed { background: $accent; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QLabel[muted="true"] { color: $muted; }
QLabel#ThemeWarning { color: #3b2a00; background: #ffd98a; border: 1px solid #e0a83a; border-radius: 8px; padding: 6px 9px; }
QLabel[heading="true"] { font-size: 11pt; font-weight: 600; }
QLabel#TrayTitle { font-weight: 600; padding-bottom: 2px; }
QLabel#TraySectionHeading { color: $muted; font-size: 8.5pt; font-weight: 600; padding-top: 2px; }
#TrayFold { background: transparent; border: none; }
QToolButton#TrayFoldHeader { background: $glass_strong; border: 1px solid $glass_line; border-radius: 9px;
    padding: 5px 8px; color: $text; font-weight: 600; text-align: left; }
QToolButton#TrayFoldHeader:hover { background: $glass_hover; border-color: $accent; }
QToolButton#TrayFoldHeader:checked { background: $glass_strong; color: $text; border-color: $glass_edge; }
#TopBar { background: transparent; }
#TopBar QLabel#AppName { font-weight: 700; font-size: 9pt; }
#TopBar #Segmented { border-radius: 10px; }
#TopBar #Segmented QToolButton { padding: 2px 9px; font-size: 8.5pt; border-radius: 7px; }
#TopBar #Segmented #GlassPill { border-radius: 7px; }
#TopBar QPushButton[primary="true"] { padding: 2px 10px; font-size: 8.5pt; border-radius: 8px; }
#TopBar QLineEdit#FindBox { padding: 2px 8px; font-size: 8.5pt; border-radius: 9px; }
#TopBar QLabel[muted="true"] { font-size: 8.5pt; }
#TopBar QLabel#XmasStar { color: $highlight; font-size: 14pt; padding: 0px 1px 2px 2px; }
#TopBar QToolButton#PanelToggle:checked { background: transparent; border-color: transparent; }
#TopBar QToolButton#PanelToggle:checked:hover { background: $glass_hover; border-color: $glass_edge; }
#ToolRail { background: $glass; border: 1px solid $glass_edge; border-radius: 12px; }
#ToolRail QToolButton { color: $muted; font-size: 8pt; padding: 4px 0px; border-radius: 7px; }
#ToolRail QToolButton:hover { background: $glass_hover; border-color: transparent; }
#ToolRail QToolButton:checked { background: $accent_soft; color: $accent_text; border-color: transparent; }
QToolButton[pilled="true"]:checked { background: transparent; border-color: transparent; }
#ToolRail QToolButton[pilled="true"]:checked { background: transparent; border-color: transparent; }
#Segmented { background: $glass_track; border: 1px solid $glass_line; border-radius: 12px; }
#Segmented QToolButton { padding: 4px 14px; color: $muted; border: none; border-radius: 9px; background: transparent; }
#Segmented QToolButton:hover { color: $text; background: transparent; }
#Segmented QToolButton:checked { background: transparent; color: $text; font-weight: 600; }
#GlassPill { background: $glass_strong; border: 1px solid $glass_edge; border-radius: 9px; }
#GlassPill[accent="true"] { background: $accent_soft; border: 1px solid $glass_edge; border-radius: 10px; }
#StepBar #GlassPill { border-radius: 14px; }
#ViewChip { background: transparent; color: $text; }
QToolButton[step="true"] { color: $muted; padding: 4px 6px; }
QToolButton[step="true"][state="current"] { color: $accent_text; font-weight: 600; background: transparent; }
QToolButton[step="true"][state="done"] { color: $text; background: transparent; }
QToolButton[chip="true"] { border: 1px solid $glass_edge; border-radius: 12px; padding: 3px 11px; color: $text;
    background: $glass_strong; }
QToolButton[chip="true"]:hover { border-color: $accent; background: $glass_hover; }
QToolButton[chip="true"]:checked { background: $accent_soft; color: $accent_text; border-color: $accent; }
#Chips { background: transparent; }
#Chips QToolButton { border: 1px solid $glass_edge; border-radius: 12px; padding: 2px 7px; color: $text;
    background: $glass_strong; }
#Chips QToolButton:hover { border-color: $accent; }
#Chips QToolButton:checked { background: $accent_soft; color: $accent_text; border-color: $accent; }
QPushButton[dashed="true"] { border: 1px dashed $glass_line; background: transparent; }
QPushButton[dashed="true"]:hover { border-color: $accent; background: $glass_hover; }
QFrame#PasteBox { border: 1px dashed $glass_line; border-radius: 10px; background: transparent; }
QFrame#PasteBox:focus, QFrame#PasteBox:hover { border-color: $accent; background: $glass_hover; }
QLabel#PasteTitle { font-weight: 600; }
QLabel#PasteMessage { color: $muted; }
QListWidget#LibraryGrid { background: transparent; }
QListWidget#LibraryGrid::item { padding: 2px; border: 2px solid transparent; border-radius: 12px; }
QListWidget#LibraryGrid::item:hover { background: $glass_hover; border: 2px solid $glass_edge; }
QListWidget#LibraryGrid::item:selected { background: transparent; border: 2px solid $accent; }
QFrame#HintCard { background: $accent_soft; border: 1px solid $glass_edge; border-radius: 12px; }
QFrame#HintCard QLabel { color: $accent_text; }
QFrame#OkCard { background: $glass_strong; border: 1px solid $glass_edge; border-radius: 12px; }
QFrame#OkCard[kind="ok"] { background: $ok; }
QFrame#OkCard[kind="ok"] QLabel { color: $ok_text; }
QFrame#Card { background: $glass_strong; border: 1px solid $glass_edge; border-radius: 12px; }
#Fold QToolButton#FoldHeader { color: $muted; padding: 4px 6px; border-radius: 7px; }
#Fold QToolButton#FoldHeader:hover { color: $text; background: $glass_hover; }
QFrame#StepLine, QFrame#RailLine { background: $glass_line; border: none; }
#ViewBar { background: transparent; }
#ViewSwitchBar { background: transparent; }
#WallBar, #WallBar > QWidget { background: transparent; }
#WallBar QLabel#WallBarLabel { color: $muted; }
QScrollArea#WallBarScroll, QScrollArea#WallBarScroll > QWidget > QWidget { background: transparent; }
#PresentBar, #PresentTitle { background: transparent; border: none; }
#PresentTitle QLabel#PresentTitleText { font-size: 20px; font-weight: 600; }
#PresentTitle QLabel#PresentSubtitle { color: $muted; }
#PresentBar QToolButton { padding: 4px 8px; border-radius: 10px; }
QToolButton#PresentFull { background: transparent; border: none; border-radius: 12px; padding: 7px; }
""")


def _icon_dir() -> Path:
    import tempfile

    path = Path(tempfile.gettempdir()) / "postterra-glass-icons"
    path.mkdir(parents=True, exist_ok=True)
    return path


# the lines of each small stylesheet icon, on a 32 x 32 grid
CONTROL_STROKES = {
    "down": (((7, 12), (16, 21), (25, 12)),),
    "up": (((7, 20), (16, 11), (25, 20)),),
    "check": (((7, 17), (13, 23), (25, 9)),),
    # a panel's title buttons: Qt draws these at most 10 px wide, so they fill the grid with a heavier line
    "close": (((6, 6), (26, 26)), ((26, 6), (6, 26))),
    "float": (((11, 9), (11, 5), (27, 5), (27, 21), (23, 21)), ((5, 11), (21, 11), (21, 27), (5, 27), (5, 11))),
}
CONTROL_PEN = {"close": 5.0, "float": 4.5}  # line width on the 32 grid (4 for the others)


@lru_cache(maxsize=32)
def control_icon(kind: str, color: str) -> str:
    """A small PNG for the stylesheet in *color* (one of CONTROL_STROKES: chevrons, a tick, a panel's close and
    pop-out marks); its path, with forward slashes as url() wants. Drawn with lines, so it works before any window
    exists."""
    strokes, width = CONTROL_STROKES[kind], CONTROL_PEN.get(kind, 4.0)
    drawing = hashlib.md5(repr((strokes, width)).encode()).hexdigest()[:8]  # a new drawing never reuses an old file
    path = _icon_dir() / f"{kind}-{color.lstrip('#').lower()}-{drawing}.png"
    if not path.exists():
        img = QtGui.QImage(32, 32, QtGui.QImage.Format_ARGB32_Premultiplied)
        img.fill(0)
        p = QtGui.QPainter(img)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        pen = QtGui.QPen(QtGui.QColor(color), width, QtCore.Qt.SolidLine, QtCore.Qt.RoundCap, QtCore.Qt.RoundJoin)
        p.setPen(pen)
        try:
            for points in strokes:
                p.drawPolyline([QtCore.QPointF(x, y) for x, y in points])
        finally:
            p.end()
        img.save(str(path))
    return path.as_posix()


def _size_text(value: float, unit: str) -> str:
    v = round(value, 1)
    return f"{int(v) if v == int(v) else v}{unit}"


def stylesheet(what) -> str:
    """The Qt stylesheet for a theme: *what* is an appearance.Theme, or "light"/"dark" for that base's preset. Its
    font and size go into every widget, its roundness scales every corner radius, and the few larger or smaller texts
    keep their size relative to the font size."""
    from .appearance import clean_font, palette_for, preset

    if isinstance(what, str):
        t = contrast_theme() if _name(what) == "contrast" else preset(_name(what))
    else:
        t = what
    if t is _active["theme"]:
        p = _active["palette"]
    else:
        p = dict(PALETTES["contrast"]) if is_contrast(t) else palette_for(t)
    template = _QSS.template
    if t.font_size != 9.0:
        k = t.font_size / 9.0
        template = re.sub(r"font-size: (\d+(?:\.\d+)?)(pt|px)",
                          lambda m: "font-size: " + _size_text(float(m[1]) * k, m[2]), template)
    if t.roundness != 1.0:
        template = re.sub(r"radius: (\d+(?:\.\d+)?)px",
                          lambda m: f"radius: {round(float(m[1]) * t.roundness)}px", template)
    icons = {"icon_down": control_icon("down", p["muted"]), "icon_up": control_icon("up", p["muted"]),
             "icon_check": control_icon("check", p["on_accent"]), "icon_close": control_icon("close", p["muted"]),
             "icon_float": control_icon("float", p["muted"])}
    qss = Template(template).substitute(p, font_family=clean_font(t.font_family) or "Segoe UI",
                                        font_size=_size_text(t.font_size, "pt"), **icons)
    if is_contrast(t):
        qss += _CONTRAST_QSS.substitute(p)
    return qss


# High contrast: on top of the normal stylesheet, bolder text, 2 px borders on everything you can click or type in,
# and a yellow ring round whatever has the keyboard focus.
_CONTRAST_QSS = Template("""
QWidget { font-weight: 600; }
QPushButton, QToolButton, QLineEdit, QAbstractSpinBox, QComboBox, QPlainTextEdit, QTextEdit, QListView, QTreeView,
QTableView, QTabBar::tab, QGroupBox, QMenu { border: 2px solid $line; }
QToolButton { border-color: transparent; }
QToolButton:hover, QToolButton:checked { border: 2px solid $accent; }
QToolButton#TrayFoldHeader { border: 2px solid $line; }
QToolButton#TrayFoldHeader:hover, QToolButton#TrayFoldHeader:checked { border: 2px solid $accent; }
QTabBar::tab:selected { background: $accent; color: $on_accent; border: 2px solid $accent; }
QScrollBar::handle:vertical, QScrollBar::handle:horizontal { background: $line; }
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover { background: $accent; }
QPushButton:focus, QToolButton:focus, QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus, QListView:focus,
QTreeView:focus, QTableView:focus, QPlainTextEdit:focus, QTextEdit:focus, QCheckBox:focus, QRadioButton:focus,
QSlider:focus { border: 2px solid $accent; }
QListView::item:selected, QTreeView::item:selected, QTableView::item:selected, QMenu::item:selected {
    background: $accent; color: $on_accent; }
QPushButton:checked, QPushButton:pressed { background: $accent; color: $on_accent; }
QToolTip { background: #000000; color: #ffffff; border: 2px solid #ffffff; }
""")


def round_menu(menu: QtWidgets.QMenu) -> QtWidgets.QMenu:
    """Make *menu* and its submenus see-through around the edges before they first show, so the stylesheet's rounded
    corners are round (and drop Windows' square shadow, which would show around them). Returns *menu*."""
    for m in [menu, *menu.findChildren(QtWidgets.QMenu)]:
        if not m.property("roundMenu"):
            m.setProperty("roundMenu", True)
            m.setWindowFlag(QtCore.Qt.FramelessWindowHint, True)
            m.setWindowFlag(QtCore.Qt.NoDropShadowWindowHint, True)
            m.setAttribute(QtCore.Qt.WA_TranslucentBackground, True)
    return menu


def current_theme() -> str:
    """The theme apply_theme last gave the application ("light" when none yet)."""
    app = QtWidgets.QApplication.instance()
    return _name(app.property("ptTheme") or "light") if app is not None else "light"


def apply_theme(app: QtWidgets.QApplication, name: str) -> None:
    """Dress *app* in the preset of *name* ("light" / "dark" / "contrast")."""
    from .appearance import preset

    apply(app, contrast_theme() if _name(name) == "contrast" else preset(_name(name)))


_APPLIED: dict = {}  # what apply() last gave each application: (style sheet, palette colours)


def apply(app: QtWidgets.QApplication, t) -> None:
    """Dress *app* in the theme *t* (an appearance.Theme): it becomes the active theme.

    Giving the same theme again restyles nothing: setting the style, palette and style sheet makes Qt polish every
    widget again, which took 2 s when the window re-applied its start theme at the end of its build."""
    set_active(t)
    p = palette()
    app.setProperty("ptTheme", "contrast" if is_contrast(t) else t.base)
    sheet = stylesheet(t)
    same = _APPLIED.get(id(app)) == (sheet, tuple(sorted(p.items()))) and app.styleSheet() == sheet
    if not same:
        _restyle(app, p, sheet)
    from .windowglass import install  # dialogs and menus as liquid glass, title bars in the theme

    install(app, t.base).restyle()


def _restyle(app: QtWidgets.QApplication, p: dict, sheet: str) -> None:
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    roles = {
        QtGui.QPalette.Window: p["panel"], QtGui.QPalette.WindowText: p["text"], QtGui.QPalette.Base: p["field"],
        QtGui.QPalette.AlternateBase: p["panel"], QtGui.QPalette.Text: p["text"], QtGui.QPalette.Button: p["field"],
        QtGui.QPalette.ButtonText: p["text"], QtGui.QPalette.Highlight: p["accent"],
        QtGui.QPalette.HighlightedText: p["on_accent"], QtGui.QPalette.ToolTipBase: p["bg"],
        QtGui.QPalette.ToolTipText: p["text"], QtGui.QPalette.PlaceholderText: p["muted"],
        QtGui.QPalette.Mid: p["line"], QtGui.QPalette.Dark: p["line"], QtGui.QPalette.Light: p["bg"],
    }
    for role, colour in roles.items():
        pal.setColor(role, QtGui.QColor(colour))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor(p["muted"]))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor(p["muted"]))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText, QtGui.QColor(p["muted"]))
    app.setPalette(pal)
    app.setStyleSheet(sheet)
    _APPLIED[id(app)] = (sheet, tuple(sorted(p.items())))


@lru_cache(maxsize=512)
def _svg_pixmap(name: str, color: str, size: int) -> QtGui.QPixmap | None:
    path = ICON_DIR / f"{name}.svg"
    if not path.exists():
        return None
    from PySide6 import QtSvg

    data = path.read_text(encoding="utf-8").replace("currentColor", color)
    renderer = QtSvg.QSvgRenderer(QtCore.QByteArray(data.encode("utf-8")))
    if not renderer.isValid():
        return None
    pm = QtGui.QPixmap(size * 2, size * 2)
    pm.fill(QtGui.QColor(0, 0, 0, 0))
    painter = QtGui.QPainter(pm)
    painter.setRenderHint(QtGui.QPainter.Antialiasing)
    renderer.render(painter)
    painter.end()
    pm.setDevicePixelRatio(2.0)
    return pm



def icon(name: str, color: str, size: int = 24) -> QtGui.QIcon:
    """A Tabler icon drawn in *color*; an empty QIcon when the file is missing."""
    pm = _svg_pixmap(name, color, size)
    return QtGui.QIcon(pm) if pm is not None else QtGui.QIcon()
