"""Liquid glass for every window the app opens besides its main window.

The main window's cards are glass over the 3D view (:mod:`.glass`). Dialogs, message boxes, Qt's own input and colour
boxes and the menus get the same look from one application-wide event filter, :class:`WindowGlass`, which
:func:`.theme.apply_theme` installs (it costs about a microsecond an event):

* a dialog paints the theme's soft colour field (the one behind the main window's cards) and, a few pixels in, a sheet
  of liquid glass over it that holds the controls: the dialog's layout margins grow by :data:`GROW` for it;
* menus, drop-down lists and tooltips are see-through: when one opens, the part of the window under it is taken
  once (:func:`snapshot_behind`) and it is drawn as liquid glass over that, as the cards are over the 3D view;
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
POPUP_RADIUS = {"menu": 10.0, "list": 10.0, "tip": 8.0}  # corners of menus, drop-down lists and tooltips

_PICTURES = 8  # sheets' pictures kept: (theme, width, height) -> (deep, lens)

# Qt's own methods, called unbound: a dialog may keep one of its controls under a Qt method's name (the text
# sticker dialog's ``size`` is a spin box)
_W = QtWidgets.QWidget
_prop = QtCore.QObject.property


def _key(w) -> int:
    """The C++ object's address: Qt makes some windows itself, and their Python wrappers don't last."""
    import shiboken6

    return int(shiboken6.getCppPointer(w)[0])


def popup_kind(w) -> str | None:
    """"menu", "list" (a drop-down list's window), "tip" (a tooltip) or None."""
    if isinstance(w, QtWidgets.QMenu):
        return "menu"
    if isinstance(w, QtWidgets.QFrame):
        name = w.metaObject().className()
        if name == "QComboBoxPrivateContainer":
            return "list"
        if name == "QTipLabel":
            return "tip"
    return None


def _light(theme: str) -> bool:
    return th.qcolor(th.palette(theme)["backdrop"]).lightness() > 128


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
        self.app = None  # the application it filters
        self._sheets: OrderedDict = OrderedDict()
        self._popups: dict = {}  # popup's address -> (deep, lens) of what lay under it when it opened
        self._under_tips: dict = {}  # tooltip's address -> what lay under it, sharp: shows round its corners

    # ------------------------------------------------------------------ the theme
    def set_theme(self, name: str) -> None:
        self.theme = th._name(name)
        app = QtWidgets.QApplication.instance()
        for w in app.topLevelWidgets() if app is not None else ():
            if _W.isVisible(w):
                self._title_bar(w, refresh=True)
                if isinstance(w, QtWidgets.QDialog):
                    _W.update(w)

    def palette(self) -> dict:
        return th.palette(self.theme)

    def restyle(self) -> None:
        """The theme's colours, glass or roundness changed: draw the dialogs' sheets and the popups again."""
        self._sheets.clear()
        app = QtWidgets.QApplication.instance()
        for w in app.topLevelWidgets() if app is not None else ():
            if _W.isVisible(w) and isinstance(w, QtWidgets.QDialog):
                _W.update(w)

    # ------------------------------------------------------------------ events
    def eventFilter(self, obj, ev):
        t = ev.type()
        if t not in (QEvent.Paint, QEvent.Polish, QEvent.Show, QEvent.Hide, QEvent.Move):
            return False
        try:
            if t == QEvent.Paint:
                if isinstance(obj, QtWidgets.QDialog) and _W.isWindow(obj):
                    self._paint_dialog(obj)
                elif kind := popup_kind(obj):
                    self._paint_popup(obj, kind)
            elif t == QEvent.Polish:
                if isinstance(obj, QtWidgets.QDialog):
                    self._grow_margins(obj)
                elif popup_kind(obj):
                    self._see_through(obj)
            elif t == QEvent.Show:
                if popup_kind(obj):
                    self._take_behind(obj)
                elif isinstance(obj, QtWidgets.QWidget) and _W.isWindow(obj):
                    if isinstance(obj, QtWidgets.QDialog):
                        self._grow_margins(obj)
                        self._festive(obj, True)
                    self._title_bar(obj)
            elif t == QEvent.Move:  # a tooltip shown again elsewhere moves while it shows: what is under it changed
                if popup_kind(obj) == "tip" and _W.isVisible(obj):
                    self._take_behind(obj)
                    _W.update(obj)
            elif popup_kind(obj):
                self._popups.pop(_key(obj), None)
                self._under_tips.pop(_key(obj), None)
            elif isinstance(obj, QtWidgets.QDialog) and _W.isWindow(obj):
                self._festive(obj, False)
        except Exception:  # never let the look stop a window from working
            import traceback

            traceback.print_exc()
        return False

    # ------------------------------------------------------------------ dialogs
    def _festive(self, dlg: QtWidgets.QDialog, shown: bool) -> None:
        """A shown dialog snows with the theme (ui/festive.py repaints it); a hidden one stops."""
        from . import festive

        clock = festive.clock()
        if shown and _prop(dlg, "glass") not in ("none", "backdrop"):
            clock.register(dlg, needs=festive.FALLING)  # dialogs repaint for snow or petals only, never decorations
        else:
            clock.unregister(dlg)
        clock.sync()

    def _grow_margins(self, dlg: QtWidgets.QDialog) -> None:
        """Once, when the dialog has its layout: room for the colour field around the glass sheet."""
        if _prop(dlg, "glassMargins") or _prop(dlg, "glass") in ("none", "backdrop") or not _W.isWindow(dlg):
            return
        lay = _W.layout(dlg)
        if lay is None:
            return
        QtCore.QObject.setProperty(dlg, "glassMargins", True)
        m = lay.contentsMargins()
        lay.setContentsMargins(m.left() + GROW, m.top() + GROW, m.right() + GROW, m.bottom() + GROW)

    def sheet_pictures(self, size: QtCore.QSize):
        """(deep, lens) of the colour field under a dialog's sheet, for a dialog *size* big."""
        key = (self.theme, th.theme_key(), size.width(), size.height())
        pics = self._sheets.get(key)
        if pics is None:
            field = th.backdrop(self.theme, size)
            i = int(INSET)
            part = field.copy(i, i, max(1, size.width() - 2 * i), max(1, size.height() - 2 * i))
            deep, lens, _lum = liquid_pictures(part, int(26 * th.blur_scale()), _light(self.theme))
            pics = (deep, lens)
            if len(self._sheets) >= _PICTURES:
                self._sheets.popitem(last=False)
            self._sheets[key] = pics
        return pics

    def _paint_dialog(self, dlg: QtWidgets.QDialog) -> None:
        mode = _prop(dlg, "glass")
        if mode == "none":
            return
        size = _W.size(dlg)
        p = QtGui.QPainter(dlg)
        try:
            p.drawImage(QtCore.QPoint(0, 0), th.backdrop(self.theme, size))
            if mode != "backdrop":
                deep, lens = self.sheet_pictures(size)
                rect = QtCore.QRectF(0, 0, size.width(), size.height()).adjusted(INSET, INSET, -INSET, -INSET)
                paint_liquid_glass(p, rect, RADIUS, deep, lens, self.palette())
                from . import festive

                festive.paint_dialog(dlg, p, rect, RADIUS)  # snow and a snow cap, when the theme has them
        finally:
            p.end()

    # ------------------------------------------------------------------ menus, drop-down lists, tooltips
    def _see_through(self, popup: QtWidgets.QWidget) -> None:
        """Before the popup's window is made: no frame or square shadow, and see-through around the round
        corners."""
        if _prop(popup, "roundMenu") or _W.testAttribute(popup, Qt.WA_WState_Created) or _prop(popup, "glass") == "none":
            return
        popup.setProperty("roundMenu", True)
        popup.setAttribute(Qt.WA_TranslucentBackground, True)
        if isinstance(popup, QtWidgets.QMenu):
            popup.setWindowFlag(Qt.FramelessWindowHint, True)
            popup.setWindowFlag(Qt.NoDropShadowWindowHint, True)

    def _take_behind(self, popup: QtWidgets.QWidget) -> None:
        if _prop(popup, "glass") == "none":
            return
        try:
            behind = snapshot_behind(popup, self.theme)
        except RuntimeError:  # the window went while the popup opened
            return
        small = min(behind.width(), behind.height()) < 120 * behind.devicePixelRatio()
        deep, lens, _lum = liquid_pictures(behind, int((10 if small else 18) * th.blur_scale()), _light(self.theme))
        self._popups[_key(popup)] = (deep, None if small else lens)
        if popup_kind(popup) == "tip":
            self._under_tips[_key(popup)] = behind

    def _paint_popup(self, popup: QtWidgets.QWidget, kind: str) -> None:
        if _prop(popup, "glass") == "none":
            return
        deep, lens = self._popups.get(_key(popup), (None, None))
        p = QtGui.QPainter(popup)
        try:
            under = self._under_tips.get(_key(popup)) if kind == "tip" else None
            if under is not None:  # Windows may not make a tooltip see-through: its corners would stay black
                p.drawImage(QtCore.QPoint(0, 0), under)
            rect = QtCore.QRectF(_W.rect(popup)).adjusted(0.5, 0.5, -0.5, -0.5)
            paint_liquid_glass(p, rect, POPUP_RADIUS[kind], deep, lens, self.palette())
        finally:
            p.end()

    # ------------------------------------------------------------------ title bars (Windows)
    def _title_bar(self, w: QtWidgets.QWidget, refresh: bool = False) -> None:
        """Dark title bars in the dark theme, in the colour field's colour (Windows 10 1809+ / 11; ignored
        elsewhere)."""
        if sys.platform != "win32" or QtGui.QGuiApplication.platformName() != "windows":
            return
        if _W.windowFlags(w) & Qt.FramelessWindowHint or _W.windowType(w) not in (Qt.Window, Qt.Dialog):
            return
        if not _W.testAttribute(w, Qt.WA_WState_Created):
            return
        set_title_bar(int(_W.winId(w)), self.theme, refresh)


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
    c = th.qcolor(th.palette(theme)["backdrop"])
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
    """The one filter on *app* (made the first time), set to *theme*. It takes itself off again when the app quits
    and before Python shuts down: Qt still sends events while it closes, and a filter whose Python side is gone
    would crash the process on its way out."""
    global _installed
    if _installed is None or _installed.app is not app:
        # no Qt parent: Python owns it and deletes it in uninstall, while Python still runs (a Python-made QObject
        # left as the app's child is deleted in Qt's last clean-up, after Python has gone: a crash on the way out)
        _installed = WindowGlass()
        _installed.app = app
        app.installEventFilter(_installed)
        app.aboutToQuit.connect(uninstall)
        import atexit

        atexit.register(uninstall)  # runs before PySide's own clean-up, which was registered first
    _installed.set_theme(theme)
    return _installed


def uninstall() -> None:
    """Take the filter off the application (windows keep their look until they repaint)."""
    global _installed
    glass, _installed = _installed, None
    if glass is None:
        return
    try:
        app = QtWidgets.QApplication.instance()
        if app is not None:
            app.removeEventFilter(glass)
    except RuntimeError:  # the application or the filter has gone already
        pass
    glass._sheets.clear()
    glass._popups.clear()
    glass._under_tips.clear()
    import shiboken6

    if shiboken6.isValid(glass):
        shiboken6.delete(glass)


def installed() -> WindowGlass | None:
    return _installed
