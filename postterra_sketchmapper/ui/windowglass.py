"""Liquid glass for every window the app opens besides its main window.

The main window's cards are glass over the 3D view (:mod:`.glass`). Dialogs, message boxes, Qt's own input and colour
boxes and the menus get the same look from one application-wide event filter, :class:`WindowGlass`, which
:func:`.theme.apply_theme` installs (it costs about a microsecond an event):

* a dialog paints the theme's soft colour field (the one behind the main window's cards) and, a few pixels in, a sheet
  of liquid glass over it that holds the controls: the dialog's layout margins grow by :data:`GROW` for it;
* a menu is see-through: when it opens, the part of the window under it is taken once (:func:`snapshot_behind`) and
  the menu is drawn as liquid glass over it, as the cards are over the 3D view;
* on Windows the title bars follow the theme: dark in the dark theme, and the colour field's colour.

A window with the property ``glass`` set to ``"backdrop"`` gets only the colour field (it lays its own glass, as the
Location dialog does over its map); ``"none"`` leaves it alone.
"""
from __future__ import annotations

import sys
from collections import OrderedDict

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import QEvent, Qt

from . import theme as th
from .glass import liquid_pictures, paint_liquid_glass

INSET = 7.0  # the colour field shows this far around a dialog's glass sheet
RADIUS = 14.0  # the sheet's corners
GROW = 8  # added to a dialog's layout margins, so its controls sit on the sheet
MENU_RADIUS = 10.0  # a menu's corners (as the stylesheet's)

_PICTURES = 8  # sheets' pictures kept: (theme, width, height) -> (deep, lens)


def _key(w) -> int:
    """The C++ object's address: Qt makes some windows itself, and their Python wrappers don't last."""
    import shiboken6

    return int(shiboken6.getCppPointer(w)[0])


def _light(theme: str) -> bool:
    return th.qcolor(th.PALETTES[th._name(theme)]["backdrop"]).lightness() > 128


def owner_window(widget: QtWidgets.QWidget) -> QtWidgets.QWidget | None:
    """The ordinary window a popup opens over: its parent's window, past any other popups (a submenu's menu)."""
    w = widget.parentWidget()
    while w is not None:
        win = w.window()
        if win.windowType() != Qt.Popup:  # (Qt.Popup holds the Window bit: compare the type, not the flags)
            return win
        w = win.parentWidget()
    active = QtWidgets.QApplication.activeWindow()
    return active if active is not widget and active is not None and active.windowType() != Qt.Popup else None


def snapshot_behind(widget: QtWidgets.QWidget, theme: str | None = None,
                    owner: QtWidgets.QWidget | None = None) -> QtGui.QImage:
    """What lies under the popup *widget* at its place now (its own size): the window it opens over, drawn by Qt
    (the 3D view too), and the theme's colour field where it reaches past that window."""
    theme = theme or th.current_theme()
    size = widget.size()
    dpr = max(1.0, widget.devicePixelRatioF())
    img = QtGui.QImage(max(1, round(size.width() * dpr)), max(1, round(size.height() * dpr)),
                       QtGui.QImage.Format_RGB32)
    img.setDevicePixelRatio(dpr)
    p = QtGui.QPainter(img)
    p.drawImage(QtCore.QRect(QtCore.QPoint(0, 0), size), th.backdrop(theme, size))
    owner = owner if owner is not None else owner_window(widget)
    if owner is not None and owner.isVisible():
        at = owner.mapFromGlobal(widget.mapToGlobal(QtCore.QPoint(0, 0)))
        part = QtCore.QRect(at, size).intersected(owner.rect())
        if not part.isEmpty():
            p.drawPixmap(part.topLeft() - at, owner.grab(part))
    p.end()
    return img


class WindowGlass(QtCore.QObject):
    """The application-wide filter: see the module's note."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.theme = "light"
        self._sheets: OrderedDict = OrderedDict()
        self._popups: dict = {}  # popup's address -> (deep, lens) of what lay under it when it opened

    # ------------------------------------------------------------------ the theme
    def set_theme(self, name: str) -> None:
        self.theme = th._name(name)
        app = QtWidgets.QApplication.instance()
        for w in app.topLevelWidgets() if app is not None else ():
            if w.isVisible():
                self._title_bar(w, refresh=True)
                if isinstance(w, QtWidgets.QDialog):
                    w.update()

    def palette(self) -> dict:
        return th.PALETTES[self.theme]

    # ------------------------------------------------------------------ events
    def eventFilter(self, obj, ev):
        t = ev.type()
        if t == QEvent.Paint:
            if isinstance(obj, QtWidgets.QDialog) and obj.isWindow():
                self._paint_dialog(obj)
            elif isinstance(obj, QtWidgets.QMenu):
                self._paint_menu(obj)
        elif t == QEvent.Polish:
            if isinstance(obj, QtWidgets.QDialog):
                self._grow_margins(obj)
            elif isinstance(obj, QtWidgets.QMenu):
                self._see_through(obj)
        elif t == QEvent.Show:
            if isinstance(obj, QtWidgets.QMenu):
                self._take_behind(obj)
            elif isinstance(obj, QtWidgets.QWidget) and obj.isWindow():
                if isinstance(obj, QtWidgets.QDialog):
                    self._grow_margins(obj)
                self._title_bar(obj)
        elif t == QEvent.Hide and isinstance(obj, QtWidgets.QMenu):
            self._popups.pop(_key(obj), None)
        return False

    # ------------------------------------------------------------------ dialogs
    def _grow_margins(self, dlg: QtWidgets.QDialog) -> None:
        """Once, when the dialog has its layout: room for the colour field around the glass sheet."""
        if dlg.property("glassMargins") or dlg.property("glass") in ("none", "backdrop") or not dlg.isWindow():
            return
        lay = dlg.layout()
        if lay is None:
            return
        dlg.setProperty("glassMargins", True)
        m = lay.contentsMargins()
        lay.setContentsMargins(m.left() + GROW, m.top() + GROW, m.right() + GROW, m.bottom() + GROW)

    def sheet_pictures(self, size: QtCore.QSize):
        """(deep, lens) of the colour field under a dialog's sheet, for a dialog *size* big."""
        key = (self.theme, size.width(), size.height())
        pics = self._sheets.get(key)
        if pics is None:
            field = th.backdrop(self.theme, size)
            i = int(INSET)
            part = field.copy(i, i, max(1, size.width() - 2 * i), max(1, size.height() - 2 * i))
            deep, lens, _lum = liquid_pictures(part, 26, _light(self.theme))
            pics = (deep, lens)
            if len(self._sheets) >= _PICTURES:
                self._sheets.popitem(last=False)
            self._sheets[key] = pics
        return pics

    def _paint_dialog(self, dlg: QtWidgets.QDialog) -> None:
        mode = dlg.property("glass")
        if mode == "none":
            return
        p = QtGui.QPainter(dlg)
        p.drawImage(QtCore.QPoint(0, 0), th.backdrop(self.theme, dlg.size()))
        if mode != "backdrop":
            deep, lens = self.sheet_pictures(dlg.size())
            rect = QtCore.QRectF(dlg.rect()).adjusted(INSET, INSET, -INSET, -INSET)
            paint_liquid_glass(p, rect, RADIUS, deep, lens, self.palette())
        p.end()

    # ------------------------------------------------------------------ menus
    def _see_through(self, menu: QtWidgets.QMenu) -> None:
        """Before the menu's window is made: no frame or square shadow, and see-through around the round corners."""
        if menu.property("roundMenu") or menu.testAttribute(Qt.WA_WState_Created):
            return
        menu.setProperty("roundMenu", True)
        menu.setWindowFlag(Qt.FramelessWindowHint, True)
        menu.setWindowFlag(Qt.NoDropShadowWindowHint, True)
        menu.setAttribute(Qt.WA_TranslucentBackground, True)

    def _take_behind(self, menu: QtWidgets.QMenu) -> None:
        if menu.property("glass") == "none":
            return
        try:
            behind = snapshot_behind(menu, self.theme)
        except RuntimeError:  # the window went while the menu opened
            return
        deep, lens, _lum = liquid_pictures(behind, 18, _light(self.theme))
        self._popups[_key(menu)] = (deep, lens)

    def _paint_menu(self, menu: QtWidgets.QMenu) -> None:
        if menu.property("glass") == "none":
            return
        deep, lens = self._popups.get(_key(menu), (None, None))
        p = QtGui.QPainter(menu)
        rect = QtCore.QRectF(menu.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        paint_liquid_glass(p, rect, MENU_RADIUS, deep, lens, self.palette())
        p.end()

    # ------------------------------------------------------------------ title bars (Windows)
    def _title_bar(self, w: QtWidgets.QWidget, refresh: bool = False) -> None:
        """Dark title bars in the dark theme, in the colour field's colour (Windows 10 1809+ / 11; ignored
        elsewhere)."""
        if sys.platform != "win32" or QtGui.QGuiApplication.platformName() != "windows":
            return
        if w.windowFlags() & Qt.FramelessWindowHint or w.windowType() not in (Qt.Window, Qt.Dialog):
            return
        if not w.testAttribute(Qt.WA_WState_Created):
            return
        set_title_bar(int(w.winId()), self.theme, refresh)


def set_title_bar(hwnd: int, theme: str, refresh: bool = False) -> bool:
    """Ask Windows for a dark (or light) title bar coloured like the theme's colour field; True when it took."""
    import ctypes
    from ctypes import wintypes

    try:
        dwm = ctypes.WinDLL("dwmapi")
    except OSError:
        return False
    dwm.DwmSetWindowAttribute.argtypes = [wintypes.HWND, wintypes.DWORD, ctypes.c_void_p, wintypes.DWORD]
    dwm.DwmSetWindowAttribute.restype = ctypes.c_long
    dark = ctypes.c_int(1 if th._name(theme) == "dark" else 0)
    ok = dwm.DwmSetWindowAttribute(hwnd, 20, ctypes.byref(dark), 4) == 0  # DWMWA_USE_IMMERSIVE_DARK_MODE
    c = th.qcolor(th.PALETTES[th._name(theme)]["backdrop"])
    colour = ctypes.c_uint(c.red() | (c.green() << 8) | (c.blue() << 16))
    dwm.DwmSetWindowAttribute(hwnd, 35, ctypes.byref(colour), 4)  # DWMWA_CAPTION_COLOR (Windows 11)
    if refresh:  # redraw the frame now, not at the next activation
        user32 = ctypes.WinDLL("user32")
        user32.SetWindowPos.argtypes = [wintypes.HWND, wintypes.HWND, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_int, wintypes.UINT]
        user32.SetWindowPos(hwnd, None, 0, 0, 0, 0, 0x0001 | 0x0002 | 0x0004 | 0x0010 | 0x0020)
    return ok


_installed: WindowGlass | None = None


def install(app: QtWidgets.QApplication, theme: str) -> WindowGlass:
    """The one filter on *app* (made the first time), set to *theme*."""
    global _installed
    if _installed is None or _installed.parent() is not app:
        _installed = WindowGlass(app)
        app.installEventFilter(_installed)
    _installed.set_theme(theme)
    return _installed


def installed() -> WindowGlass | None:
    return _installed
