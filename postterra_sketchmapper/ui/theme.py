"""Light and dark themes: colours, the Qt stylesheet, 3D view colours and tinted Tabler icons."""
from __future__ import annotations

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
    },
    "dark": {
        "bg": "#16181d", "panel": "#1c1f26", "line": "#2c313a", "text": "#e4e6ea", "muted": "#8b919a",
        "accent": "#378ADD", "accent_hover": "#4a97e6", "accent_soft": "#2d3d55", "accent_text": "#9cc6f0",
        "ok": "#1f3a24", "ok_text": "#97C459", "chip": "#262b33", "field": "#22262e",
    },
}

# which Tabler icon each tool of gui.TOOLS uses
TOOL_ICONS = {
    "select": "pointer", "rect": "square", "poly": "polygon", "pushpull": "arrow-autofit-height",
    "movebld": "arrows-move", "rotatebld": "rotate-clockwise", "tape": "ruler-measure", "paint": "bucket",
    "place": "sticker", "move": "drag-drop",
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
    "light": ViewStyle(bg="#eef1f4", bg_top="#fbfcfd", ground="#dfe6d8", grid="#c3ccba",
                       label_text="#2C2C2A", label_bg="#ffffff", outline="#B45309", highlight="#185FA5",
                       plan_bg="#fbfbf9", plan_fill="#FAECE7", plan_line="#993C1D", plan_grid="#E8E6DE",
                       sky_top="#dfe9f3", sky_bottom="#f4f6f8"),
    "dark": ViewStyle(bg="#1d2127", bg_top="#465061", ground="#8b9481", grid="#a6ae9c",
                      label_text="#ffffff", label_bg="#2b2f38", outline="#ffd21f", highlight="#378ADD",
                      plan_bg="#191c22", plan_fill="#3a2620", plan_line="#D85A30", plan_grid="#262b33",
                      sky_top="#1b2230", sky_bottom="#232b3a"),
}


def _name(name: str) -> str:
    return "dark" if name == "dark" else "light"


def view_style(name: str) -> ViewStyle:
    return VIEW_STYLES[_name(name)]


def readable_outline_rgb(rgb, theme: str) -> tuple[int, int, int]:
    """Outline colours saved in a file keep their hue; very light ones are darkened on the light theme."""
    r, g, b = (int(c) for c in rgb[:3])
    lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255
    if _name(theme) != "light" or lum <= 0.75:
        return (r, g, b)
    f = 0.6 / lum
    return (int(r * f), int(g * f), int(b * f))


_QSS = Template("""
QWidget { color: $text; font-family: "Segoe UI"; font-size: 9pt; }
QMainWindow, QDialog { background: $panel; }
QMainWindow::separator { background: $line; width: 1px; height: 1px; }
QDockWidget { color: $text; }
QDockWidget::title { background: $panel; padding: 6px 8px; border-bottom: 1px solid $line; text-align: left; }
QScrollArea { background: $panel; border: none; }
QScrollArea > QWidget > QWidget { background: $panel; }
QTabWidget::pane { border: none; }
QToolBar { background: $panel; border: none; spacing: 2px; padding: 0px; }
QToolBar#TopBarHolder { background: $bg; border-bottom: 1px solid $line; }
QToolBar#RailHolder { background: $panel; border-right: 1px solid $line; }
QToolButton { background: transparent; border: none; border-radius: 6px; padding: 4px; color: $text; }
QToolButton:hover { background: $chip; }
QToolButton:checked { background: $accent_soft; color: $accent_text; }
QToolButton:disabled { color: $muted; }
QPushButton { background: $field; border: 1px solid $line; border-radius: 6px; padding: 5px 12px; }
QPushButton:hover { border-color: $accent; }
QPushButton:pressed, QPushButton:checked { background: $accent_soft; color: $accent_text; border-color: $accent; }
QPushButton:disabled { color: $muted; background: $panel; }
QPushButton[primary="true"] { background: $accent; color: #ffffff; border: 1px solid $accent; font-weight: 600; }
QPushButton[primary="true"]:hover { background: $accent_hover; }
QLineEdit, QAbstractSpinBox, QComboBox { background: $field; border: 1px solid $line; border-radius: 6px;
    padding: 3px 6px; selection-background-color: $accent; selection-color: #ffffff; }
QLineEdit:focus, QAbstractSpinBox:focus, QComboBox:focus { border-color: $accent; }
QComboBox QAbstractItemView { background: $bg; border: 1px solid $line; selection-background-color: $accent_soft;
    selection-color: $accent_text; }
QGroupBox { border: 1px solid $line; border-radius: 8px; margin-top: 16px; padding: 10px 6px 6px 6px; background: $bg; }
QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: $text; font-weight: 600; }
QTreeWidget, QListWidget { background: $panel; border: none; outline: 0; }
QTreeWidget::item, QListWidget::item { padding: 3px; border-radius: 4px; }
QTreeWidget::item:selected, QListWidget::item:selected { background: $accent_soft; color: $accent_text; }
QHeaderView::section { background: $panel; border: none; border-bottom: 1px solid $line; padding: 4px; color: $muted; }
QMenu { background: $bg; border: 1px solid $line; padding: 4px; }
QMenu::item { padding: 5px 22px 5px 12px; border-radius: 4px; }
QMenu::item:selected { background: $accent_soft; color: $accent_text; }
QMenu::item:disabled { color: $muted; }
QMenu::separator { height: 1px; background: $line; margin: 4px 6px; }
QStatusBar { background: $panel; border-top: 1px solid $line; color: $muted; }
QStatusBar QLabel { color: $muted; }
QSlider::groove:horizontal { height: 4px; background: $line; border-radius: 2px; }
QSlider::sub-page:horizontal { background: $accent; border-radius: 2px; }
QSlider::handle:horizontal { background: #ffffff; border: 2px solid $accent; width: 12px; margin: -6px 0;
    border-radius: 8px; }
QToolTip { background: $bg; color: $text; border: 1px solid $line; padding: 4px; }
QScrollBar:vertical { background: transparent; width: 10px; margin: 0; }
QScrollBar:horizontal { background: transparent; height: 10px; margin: 0; }
QScrollBar::handle:vertical { background: $line; border-radius: 4px; min-height: 24px; }
QScrollBar::handle:horizontal { background: $line; border-radius: 4px; min-width: 24px; }
QScrollBar::add-line, QScrollBar::sub-line { width: 0; height: 0; }
QScrollBar::add-page, QScrollBar::sub-page { background: transparent; }
QLabel[muted="true"] { color: $muted; }
QLabel[heading="true"] { font-size: 11pt; font-weight: 600; }
#TopBar { background: $bg; }
#TopBar QLabel#AppName { font-weight: 700; font-size: 10pt; }
#ToolRail { background: $panel; }
#ToolRail QToolButton { color: $muted; font-size: 8pt; padding: 5px 0px; }
#ToolRail QToolButton:checked { background: $accent_soft; color: $accent_text; }
#Segmented { background: $chip; border-radius: 8px; }
#Segmented QToolButton { padding: 4px 12px; color: $muted; border: 1px solid transparent; border-radius: 6px; }
#Segmented QToolButton:checked { background: $bg; color: $text; border: 1px solid $line; }
QToolButton[step="true"] { color: $muted; padding: 4px 6px; }
QToolButton[step="true"][state="current"] { color: $accent_text; font-weight: 600; background: transparent; }
QToolButton[step="true"][state="done"] { color: $text; background: transparent; }
QToolButton[chip="true"] { border: 1px solid $line; border-radius: 7px; padding: 3px 10px; color: $text; background: $field; }
QToolButton[chip="true"]:checked { background: $accent_soft; color: $accent_text; border-color: transparent; }
#Chips { background: transparent; }
#Chips QToolButton { border: 1px solid $line; border-radius: 11px; padding: 2px 10px; color: $text; background: $field; }
#Chips QToolButton:checked { background: $accent_soft; color: $accent_text; border-color: transparent; }
QPushButton[dashed="true"] { border: 1px dashed $line; background: transparent; }
QPushButton[dashed="true"]:hover { border-color: $accent; }
QListWidget#LibraryGrid { background: transparent; }
QListWidget#LibraryGrid::item { padding: 2px; border: 2px solid transparent; border-radius: 9px; }
QListWidget#LibraryGrid::item:selected { background: transparent; border: 2px solid $accent; }
QFrame#HintCard { background: $accent_soft; border-radius: 8px; }
QFrame#HintCard QLabel { color: $accent_text; }
QFrame#OkCard { background: $chip; border-radius: 8px; }
QFrame#OkCard[kind="ok"] { background: $ok; }
QFrame#OkCard[kind="ok"] QLabel { color: $ok_text; }
QFrame#Card { background: $bg; border: 1px solid $line; border-radius: 8px; }
#Fold QToolButton#FoldHeader { color: $muted; padding: 4px 0px; }
QFrame#StepLine, QFrame#RailLine { background: $line; border: none; }
#WallBar, #WallBar > QWidget { background: $panel; }
#ViewBar { background: $bg; border-bottom: 1px solid $line; }
#ViewSwitchBar { background: $panel; border-bottom: 1px solid $line; }
#WallBar { background: $panel; border-top: 1px solid $line; }
#WallBar QLabel#WallBarLabel { color: $muted; }
QScrollArea#WallBarScroll, QScrollArea#WallBarScroll > QWidget > QWidget { background: transparent; }
#PresentBar, #PresentTitle { background: $panel; border: 1px solid $line; border-radius: 12px; }
#PresentBar { border-radius: 20px; }
#PresentTitle QLabel#PresentTitleText { font-size: 20px; font-weight: 600; }
#PresentTitle QLabel#PresentSubtitle { color: $muted; }
#PresentBar QToolButton { padding: 4px 8px; border-radius: 8px; }
QToolButton#PresentFull { background: $panel; border: 1px solid $line; border-radius: 8px; padding: 6px; }
""")


def stylesheet(name: str) -> str:
    return _QSS.substitute(PALETTES[_name(name)])


def apply_theme(app: QtWidgets.QApplication, name: str) -> None:
    p = PALETTES[_name(name)]
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    roles = {
        QtGui.QPalette.Window: p["panel"], QtGui.QPalette.WindowText: p["text"], QtGui.QPalette.Base: p["field"],
        QtGui.QPalette.AlternateBase: p["panel"], QtGui.QPalette.Text: p["text"], QtGui.QPalette.Button: p["field"],
        QtGui.QPalette.ButtonText: p["text"], QtGui.QPalette.Highlight: p["accent"],
        QtGui.QPalette.HighlightedText: "#ffffff", QtGui.QPalette.ToolTipBase: p["bg"],
        QtGui.QPalette.ToolTipText: p["text"], QtGui.QPalette.PlaceholderText: p["muted"],
        QtGui.QPalette.Mid: p["line"], QtGui.QPalette.Dark: p["line"], QtGui.QPalette.Light: p["bg"],
    }
    for role, colour in roles.items():
        pal.setColor(role, QtGui.QColor(colour))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor(p["muted"]))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor(p["muted"]))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.WindowText, QtGui.QColor(p["muted"]))
    app.setPalette(pal)
    app.setStyleSheet(stylesheet(name))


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
