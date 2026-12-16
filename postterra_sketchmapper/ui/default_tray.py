"""SketchUp's Default Tray: one glass card of folding sections, each with a chevron and a close × (a mixin for the main
window).

The sections are the panel tray's own pages (ui/tray.py), never second copies: while the Default Tray shows, each of
its sections borrows its panel's page, and gives it back when the tray hides or the section closes. Its first sections
are SketchUp's (SKETCHUP_SECTIONS, the order of the user's screenshot); any panel of the panel tray can be added. A
click on a panel icon while the Default Tray holds that panel unfolds its section there instead of opening the page a
second time beside it.

The Tags panel gets SketchUp's head (add tag, add tag folder, search, more), collapsible tag folders with folder-level
show/hide eyes, an eye per tag, and an editable Dashes column; the Materials panel gets a swatch and the name of the
material in use, Select / Edit tabs, Back / Forward / Home and a library box over its thumbnails (ui/tray_heads.py).
Both show the same in the panel tray.

Options (☰ Window › Default Tray): show or hide it, a tick for every section, dock on the left, dock on the right or
float (a window of its own), reset to SketchUp's sections. A section folds when its header is clicked and closes with
its ×; its right-click menu moves it up or down. Everything is kept for the next start under "su/tray/…".

On the same side as the Scene the tray takes the Scene's place (never a second card beside it); hiding the tray brings
the Scene back. Present hides it with the other panels.

Hooks (no method here shares a name with another window part: tests/test_window_parts.py): gui calls
``_init_default_tray``; ui/tray.py's ``_tray_toggled`` asks ``_dt_takes_panel``; ui/large_toolset.py calls
``_dt_present_widgets`` and ``_dt_retint``; gui's ``_panel_docks`` lists ``default_tray``.
"""
from __future__ import annotations

from string import Template

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import store
from . import theme as th
from .floatpanel import RADIUS, FloatPanel
from .tray import PANELS
from .tray_heads import (DASH_PATTERNS, FOLDER_ROLE, HOME_LIBRARY, MATERIAL_LIBRARIES, DashesDelegate, LibraryHistory,
                         TagEyeDelegate, layout_widgets)

SKETCHUP_SECTIONS = ("outliner", "components", "styles", "tags", "shadows", "fog", "scenes", "instructor", "materials")
TRAY_PLACES = ("left", "right", "float")
TRAY_WIDTH = 300

_SECTION_QSS = Template("""
QFrame#TraySection { background: transparent; border: none; }
QWidget#TraySectionHead { background: $glass_strong; border: 1px solid $glass_line; border-radius: 8px; }
QPushButton#TraySectionHeader, QPushButton#TraySectionHeader:checked, QPushButton#TraySectionHeader:hover,
QPushButton#TraySectionHeader:pressed { background: transparent; border: none; color: $text; font-weight: 600;
    text-align: left; padding: 3px 2px; }
QToolButton#TraySectionClose { border: 1px solid transparent; border-radius: 6px; padding: 2px; }
QToolButton#TraySectionClose:hover { background: $glass_hover; border-color: $glass_edge; }
""")


def _setting(key, default=None):
    value = store.settings().value(key, None)
    return default if value is None else value


def _flag(key, default=False) -> bool:
    value = _setting(key, None)
    return default if value is None else str(value).lower() in ("true", "1")


def _put(key, value) -> None:
    s = store.settings()
    s.setValue(key, value)
    s.sync()


def _keys(text) -> list:
    return [k for k in str(text or "").split(",") if k]


class TraySection(QtWidgets.QFrame):
    """One section of the Default Tray: a header (chevron and title: click to fold), a close ×, and a body that holds
    the panel's page."""

    foldChanged = QtCore.Signal(str, bool)
    closeWanted = QtCore.Signal(str)
    moveWanted = QtCore.Signal(str, int)

    def __init__(self, key: str, title: str, open_: bool = True, parent=None):
        super().__init__(parent)
        self.key = key
        self.setObjectName("TraySection")
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(0)
        self.head = QtWidgets.QWidget()
        self.head.setObjectName("TraySectionHead")
        self.head.setAttribute(Qt.WA_StyledBackground, True)
        h = QtWidgets.QHBoxLayout(self.head)
        h.setContentsMargins(4, 1, 3, 1)
        h.setSpacing(2)
        self.header = QtWidgets.QPushButton(title)
        self.header.setObjectName("TraySectionHeader")
        self.header.setCheckable(True)
        self.header.setChecked(bool(open_))
        self.header.setFlat(True)
        self.header.setAutoDefault(False)
        self.header.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.header.setCursor(Qt.PointingHandCursor)
        self.header.setToolTip(f"Fold or unfold {title} (right-click: move it up or down, close it)")
        self.header.toggled.connect(self._toggled)
        self.header.setContextMenuPolicy(Qt.CustomContextMenu)
        self.header.customContextMenuRequested.connect(self._menu_at)
        self.chevron = self.header  # its icon: down when open, right when folded
        self.close_btn = QtWidgets.QToolButton()
        self.close_btn.setObjectName("TraySectionClose")
        self.close_btn.setAutoRaise(True)
        self.close_btn.setCursor(Qt.PointingHandCursor)
        self.close_btn.setToolTip(f"Take {title} out of the Default Tray (☰ Window › Default Tray puts it back)")
        self.close_btn.clicked.connect(lambda: self.closeWanted.emit(self.key))
        h.addWidget(self.header, 1)
        h.addWidget(self.close_btn)
        self.body = QtWidgets.QWidget()
        self.body.setObjectName("TraySectionBody")
        b = QtWidgets.QVBoxLayout(self.body)
        b.setContentsMargins(0, 2, 0, 4)
        b.setSpacing(0)
        v.addWidget(self.head)
        v.addWidget(self.body)
        self.body.setVisible(bool(open_))
        self._icons = (QtGui.QIcon(), QtGui.QIcon())

    def title(self) -> str:
        return self.header.text()

    def is_open(self) -> bool:
        return self.header.isChecked()

    def set_open(self, on: bool) -> None:
        self.header.setChecked(bool(on))

    def set_icons(self, opened: QtGui.QIcon, folded: QtGui.QIcon, close: QtGui.QIcon) -> None:
        self._icons = (opened, folded)
        self.header.setIcon(self._icons[0 if self.is_open() else 1])
        self.close_btn.setIcon(close)

    def _toggled(self, on: bool) -> None:
        self.body.setVisible(on)
        self.header.setIcon(self._icons[0 if on else 1])
        self.foldChanged.emit(self.key, on)

    def header_menu(self) -> QtWidgets.QMenu:
        menu = QtWidgets.QMenu(self)
        menu.addAction("Move up", lambda: self.moveWanted.emit(self.key, -1))
        menu.addAction("Move down", lambda: self.moveWanted.emit(self.key, 1))
        menu.addAction("Close", lambda: self.closeWanted.emit(self.key))
        menu.addSeparator()
        menu.addAction("Fold" if self.is_open() else "Unfold", lambda: self.set_open(not self.is_open()))
        return menu

    def _menu_at(self, pos) -> None:
        menu = th.round_menu(self.header_menu())
        menu.exec(self.header.mapToGlobal(pos))
        menu.deleteLater()


class TrayWindow(QtWidgets.QWidget):
    """The floating Default Tray: a small window of its own over the main window."""

    closedByUser = QtCore.Signal()
    shownChanged = QtCore.Signal(bool)
    moved = QtCore.Signal()

    def __init__(self, parent):
        super().__init__(parent, Qt.Tool)
        self.setObjectName("DefaultTrayWindow")
        self.setWindowTitle("Default Tray")
        self.setAttribute(Qt.WA_StyledBackground, True)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(6, 6, 6, 6)
        self.resize(TRAY_WIDTH, 640)
        self.hide()

    def closeEvent(self, e) -> None:
        if e.spontaneous():  # its × (not the app closing)
            self.closedByUser.emit()
        super().closeEvent(e)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not e.spontaneous():
            self.shownChanged.emit(True)

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        if not e.spontaneous():
            self.shownChanged.emit(False)

    def moveEvent(self, e) -> None:
        super().moveEvent(e)
        self.moved.emit()

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self.moved.emit()


class DefaultTray:
    """Mixed into MainWindow."""

    # ------------------------------------------------------------------ the card and its window
    def _init_default_tray(self):
        self._dt_titles = {k: t for k, t, *_ in PANELS}
        self._dt_bodies = {k: page.widget() for k, page in self.tray_pages.items()}  # each panel's own page
        self.tray_sections = {}
        self._dt_order = []
        self._dt_wanted = False
        self._dt_place = "right"
        self._dt_scene_back = False  # the tray took the Scene's place: hiding it brings the Scene back
        self._dt_busy = 0
        self._dt_swatch_key = None
        self._dt_head_buttons = []
        self._dt_icon_cache = {}
        self._dt_collapsed_folders: set[str] = set()
        self._dt_folder_visible: dict[str, bool] = {}
        panel = FloatPanel("Default Tray", self.plotter.interactor.parentWidget(), "right", "DefaultTray")
        panel.setMinimumWidth(240)
        panel.close_btn.setToolTip("Hide the Default Tray (☰ Window › Default Tray brings it back)")
        panel.close_btn.clicked.connect(self._dt_closed_by_user)
        self.dt_scroll = QtWidgets.QScrollArea()
        self.dt_scroll.setObjectName("DefaultTrayScroll")
        self.dt_scroll.setWidgetResizable(True)
        self.dt_scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.dt_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        column = QtWidgets.QWidget()
        column.setObjectName("DefaultTrayColumn")
        self._dt_column = QtWidgets.QVBoxLayout(column)
        self._dt_column.setContentsMargins(0, 0, 4, 0)
        self._dt_column.setSpacing(4)
        self._dt_column.addStretch(1)
        self.dt_scroll.setWidget(column)
        panel.setWidget(self.dt_scroll)
        panel.visibilityChanged.connect(self._dt_visibility)
        panel.visibilityChanged.connect(lambda *_: QtCore.QTimer.singleShot(0, self, self._sync_side_buttons))
        panel.geometryWanted.connect(self._queue_place_panels)
        panel.widthDragged.connect(lambda w: _put("su/tray/width", int(w)))
        if getattr(self, "glass", None) is not None:  # liquid glass, as the other cards (gui._init_panel_layout)
            self.glass.attach(panel, RADIUS, blur_radius=26, style="liquid")
        self.default_tray = panel
        window = TrayWindow(self)
        window.closedByUser.connect(self._dt_closed_by_user)
        window.shownChanged.connect(self._dt_visibility)
        window.moved.connect(lambda: self._dt_geo_timer.start())
        self.default_tray_window = window
        self._dt_geo_timer = QtCore.QTimer(self, singleShot=True, interval=500, timeout=self._dt_save_window)
        self.scene_dock.visibilityChanged.connect(self._dt_scene_shown)
        self._dt_menu()
        self._dt_tags_head()
        self._dt_materials_head()
        self._dt_restore()
        self._dt_timer = QtCore.QTimer(self, interval=250, timeout=self._dt_tick)
        self._dt_timer.start()
        self._dt_retint()

    def _dt_restore(self):
        """The sections, folds, place, width and the shown state the tray was left with."""
        s = store.settings()
        order = _keys(s.value("su/tray/sections")) if s.contains("su/tray/sections") else list(SKETCHUP_SECTIONS)
        folded = set(_keys(_setting("su/tray/folded", "")))
        for key in order:
            self._dt_add(key, open_=key not in folded, save=False)
        place = str(_setting("su/tray/place", "right"))
        self._dt_place = place if place in TRAY_PLACES else "right"
        if self._dt_place != "float":
            self.default_tray.set_side(self._dt_place)
        else:
            self._dt_put_scroll(self.default_tray_window)
        try:
            width = int(_setting("su/tray/width", TRAY_WIDTH))
        except (TypeError, ValueError):
            width = TRAY_WIDTH
        self.default_tray.set_width(width)
        geometry = str(_setting("su/tray/window", "") or "")
        if geometry:
            self.default_tray_window.restoreGeometry(QtCore.QByteArray.fromHex(geometry.encode("ascii")))
        self._dt_sync_menu()
        if _flag("su/tray/wanted"):
            if self._dt_place == "float":  # a window of its own: after the main window has shown
                self._dt_wanted = True
                QtCore.QTimer.singleShot(0, self, lambda: self.show_default_tray(True, keep=False))
            else:
                self.show_default_tray(True, keep=False)

    def default_tray_shown(self) -> bool:
        """The Default Tray is switched on (Present or a folded side may hide it for a while)."""
        return self._dt_wanted

    def default_tray_place(self) -> str:
        return self._dt_place

    def _dt_visible(self) -> bool:
        return self.default_tray.isVisibleTo(self) or not self.default_tray_window.isHidden()

    def show_default_tray(self, on: bool = True, keep: bool = True) -> None:
        """Show or hide the Default Tray (☰ Window › Default Tray; *keep*: for the next start too)."""
        on = bool(on)
        self._dt_wanted = on
        if keep:
            _put("su/tray/wanted", on)
        self._dt_sync_menu()
        if self.is_presenting:  # Present has hidden the panels: the choice shows on leaving
            shown = self._present_state["shown"]
            for w in (self.default_tray, self.default_tray_window):
                if w in shown:
                    shown[w] = on and ((w is self.default_tray_window) == (self._dt_place == "float"))
            return
        if not on:
            self.default_tray.hide()
            self.default_tray_window.hide()
            self._dt_visibility()  # Qt tells only a window on screen: the pages go back now
            return
        if self._dt_place == "float":
            self._dt_put_scroll(self.default_tray_window)
            self.default_tray_window.show()
            self.default_tray_window.raise_()
            self.default_tray.hide()
            self._dt_visibility()
            return
        folded = getattr(self, "_folded", {}).get(self._dt_place)
        if folded is not None:  # that side is folded away (Ctrl+Alt+B): the tray comes back with it
            if self.default_tray not in folded[0]:
                folded[0].append(self.default_tray)
            return
        self._dt_put_scroll(self.default_tray)
        self.default_tray.set_side(self._dt_place)
        self.default_tray_window.hide()
        self.default_tray.show()
        self._dt_visibility()  # the pages move in now, not only when Qt says the card is on screen

    def dock_default_tray(self, place: str) -> None:
        """Dock the tray on the "left" or "right" of the 3D view, or "float" it in a window of its own."""
        if place not in TRAY_PLACES:
            return
        self._dt_place = place
        _put("su/tray/place", place)
        self._dt_sync_menu()
        if place == "float":
            self._dt_put_scroll(self.default_tray_window)
        else:
            self.default_tray.set_side(place)
            self._dt_put_scroll(self.default_tray)
        if self._dt_wanted and not self.is_presenting:
            if place == "float":
                self.default_tray_window.show()
                self.default_tray_window.raise_()
                self.default_tray.hide()
            else:
                self.default_tray.show()
                self.default_tray_window.hide()
            self._dt_visibility()

    def _dt_put_scroll(self, holder) -> None:
        """Move the column of sections into the card or the floating window."""
        if holder is self.default_tray_window:
            if self.dt_scroll.parentWidget() is not holder:
                holder.layout().addWidget(self.dt_scroll)
        elif self.dt_scroll.parentWidget() is not holder:
            holder.setWidget(self.dt_scroll)
        self.dt_scroll.show()

    def _dt_closed_by_user(self, *_):
        self.show_default_tray(False)

    def _dt_save_window(self):
        if not self.default_tray_window.isHidden():
            _put("su/tray/window", bytes(self.default_tray_window.saveGeometry().toHex()).decode("ascii"))

    def _dt_present_widgets(self) -> tuple:
        return (self.default_tray, self.default_tray_window)

    # ------------------------------------------------------------------ shown, hidden: lend and give back the pages
    def _dt_visibility(self, *_):
        if self.is_presenting:  # Present hides it for a while: the pages stay where they are
            return
        if self._dt_visible():
            self._dt_busy += 1
            try:  # a panel open by its icon gives its page to its section (one page, one place)
                for key in self._dt_order:
                    act = self.tray_actions.get(key)
                    if act is not None and act.isChecked():
                        act.setChecked(False)
            finally:
                self._dt_busy -= 1
            self._dt_lend_all()
            for key in self._dt_order:
                self._tray_sig.pop(key, None)
            QtCore.QTimer.singleShot(0, self, self._dt_refresh)
        else:
            self._dt_give_back_all()
        self._dt_fit_scene()

    def _dt_lend(self, key) -> None:
        sec = self.tray_sections.get(key)
        body = self._dt_bodies.get(key)
        if sec is None or body is None:
            return
        page = self.tray_pages[key]
        if page.widget() is body:
            page.takeWidget()
        if body.parentWidget() is not sec.body:
            sec.body.layout().addWidget(body)
        body.show()

    def _dt_give_back(self, key) -> None:
        body = self._dt_bodies.get(key)
        page = self.tray_pages.get(key)
        if body is None or page is None or page.widget() is body:
            return
        sec = self.tray_sections.get(key)
        if sec is not None:
            sec.body.layout().removeWidget(body)
        page.setWidget(body)
        body.show()

    def _dt_lend_all(self) -> None:
        for key in self._dt_order:
            self._dt_lend(key)
        need = max((self._dt_bodies[k].minimumSizeHint().width() for k in self._dt_order if k in self._dt_bodies),
                   default=0)
        need += self.dt_scroll.verticalScrollBar().sizeHint().width() + 30
        if self.default_tray.wanted_width() < need:
            self.default_tray.set_width(need)

    def _dt_give_back_all(self) -> None:
        for key in self._dt_order:
            self._dt_give_back(key)

    def _dt_fit_scene(self) -> None:
        """Docked on the Scene's side, the tray takes the Scene's place (as a panel of the panel tray does); away
        from it, or hidden, it gives the place back."""
        if self.is_presenting:
            return
        tray = self.default_tray
        same = tray.isVisibleTo(self) and self.scene_dock.side == tray.side
        self._dt_busy += 1
        try:
            if same:
                if self.scene_dock.isVisibleTo(self):
                    self._dt_scene_back = True
                    self.scene_dock.hide()
                if getattr(self, "_scene_return", False) and self.tray_dock.side == tray.side:
                    self._scene_return = False  # a panel had taken the Scene's place: now the tray brings it back
                    self._dt_scene_back = True
            elif self._dt_scene_back and self.scene_dock.side not in getattr(self, "_folded", {}):
                self._dt_scene_back = False
                self.scene_dock.show()
        finally:
            self._dt_busy -= 1

    def _dt_scene_shown(self, shown) -> None:
        """The Scene came back (its icon, ☰ View › Panels) on the tray's side: the tray makes room, as a panel does."""
        if not shown or self._dt_busy or self.is_presenting:
            return
        if self.default_tray.isVisibleTo(self) and self.scene_dock.side == self.default_tray.side:
            self._dt_scene_back = False
            self.show_default_tray(False)

    def _dt_takes_panel(self, key) -> bool:
        """A panel icon was clicked (ui/tray.py): if the Default Tray shows that panel, unfold its section there."""
        if key not in self.tray_sections or not self._dt_visible() or self.is_presenting:
            return False
        self.fold_tray_section(key, True)
        QtCore.QTimer.singleShot(0, self, lambda k=key: self._dt_after_panel_icon(k))
        return True

    def _dt_after_panel_icon(self, key) -> None:
        act = self.tray_actions.get(key)
        if act is not None and act.isChecked():
            act.setChecked(False)
        sec = self.tray_sections.get(key)
        if sec is not None:
            self.dt_scroll.ensureWidgetVisible(sec, 0, 0)
        if self._dt_place == "float":
            self.default_tray_window.raise_()

    # ------------------------------------------------------------------ sections
    def tray_section_order(self) -> list:
        return list(self._dt_order)

    def tray_page_body(self, key):
        """The panel's own page (in its panel, or lent to its section)."""
        return self._dt_bodies.get(key)

    def _dt_add(self, key, open_=True, save=True) -> None:
        if key in self.tray_sections or key not in self._dt_bodies:
            return
        sec = TraySection(key, self._dt_titles.get(key, key), open_)
        sec.foldChanged.connect(self._dt_fold_changed)
        sec.closeWanted.connect(self.close_tray_section)
        sec.moveWanted.connect(self.move_tray_section)
        self.tray_sections[key] = sec
        self._dt_order.append(key)
        self._dt_relayout()
        self._dt_style_section(sec)
        if self._dt_visible():
            self._dt_lend(key)
            self._tray_sig.pop(key, None)
        if save:
            self._dt_save_sections()
        self._dt_sync_menu()

    def add_tray_section(self, key) -> None:
        """Put panel *key* in the Default Tray (last), or unfold it if it is there."""
        if key in self.tray_sections:
            self.fold_tray_section(key, True)
            return
        if self.current_panel() == key and self._dt_visible():
            self.tray_actions[key].setChecked(False)  # its page moves to the section
        self._dt_add(key)

    def close_tray_section(self, key) -> None:
        """Take panel *key* out of the Default Tray (its page goes back to its panel)."""
        sec = self.tray_sections.pop(key, None)
        if sec is None:
            return
        self._dt_give_back(key)
        self._dt_order.remove(key)
        self._dt_column.removeWidget(sec)
        sec.hide()
        sec.setParent(None)
        sec.deleteLater()
        self._dt_save_sections()
        self._dt_sync_menu()

    def fold_tray_section(self, key, open_: bool) -> None:
        sec = self.tray_sections.get(key)
        if sec is not None:
            sec.set_open(open_)

    def move_tray_section(self, key, step: int) -> None:
        if key not in self._dt_order:
            return
        i = self._dt_order.index(key)
        j = i + int(step)
        if not 0 <= j < len(self._dt_order):
            return
        self._dt_order[i], self._dt_order[j] = self._dt_order[j], self._dt_order[i]
        self._dt_relayout()
        self._dt_save_sections()

    def reset_tray_sections(self) -> None:
        """SketchUp's sections, in its order, all unfolded."""
        for key in list(self._dt_order):
            if key not in SKETCHUP_SECTIONS:
                self.close_tray_section(key)
        for key in SKETCHUP_SECTIONS:
            self._dt_add(key, save=False)
        self._dt_order = [k for k in SKETCHUP_SECTIONS if k in self.tray_sections]
        for sec in self.tray_sections.values():
            sec.set_open(True)
        self._dt_relayout()
        self._dt_save_sections()
        self._dt_sync_menu()

    def _dt_relayout(self) -> None:
        lay = self._dt_column
        for key in self._dt_order:
            sec = self.tray_sections.get(key)
            if sec is not None:
                lay.removeWidget(sec)
        idx = 0
        for key in self._dt_order:
            sec = self.tray_sections.get(key)
            if sec is not None:
                lay.insertWidget(idx, sec)
                idx += 1

    def _dt_fold_changed(self, key, on) -> None:
        if on:
            self._tray_sig.pop(key, None)
            QtCore.QTimer.singleShot(0, self, self._dt_refresh)
        self._dt_save_sections()

    def _dt_save_sections(self) -> None:
        s = store.settings()
        s.setValue("su/tray/sections", ",".join(self._dt_order))
        s.setValue(
            "su/tray/folded",
            ",".join(k for k in self._dt_order if k in self.tray_sections and not self.tray_sections[k].is_open()),
        )
        s.sync()

    # ------------------------------------------------------------------ filled while open
    def _dt_tick(self) -> None:
        self._dt_sync_swatch()
        self._dt_refresh()

    def _dt_refresh(self) -> None:
        """Fill in each open section again when what it shows has changed (as the panel tray's refresh)."""
        if not self._dt_visible():
            return
        for key in self._dt_order:
            sec = self.tray_sections.get(key)
            if sec is None or not sec.is_open():
                continue
            fill = getattr(self, f"_fill_{key}", None)
            if fill is None:
                continue
            sig = self._panel_signature(key)
            if self._tray_sig.get(key) == sig:
                continue
            self._tray_sig[key] = sig
            fill()

    # ------------------------------------------------------------------ ☰ Window › Default Tray
    def _dt_menu(self) -> None:
        mb = self.main_menu
        menu = QtWidgets.QMenu("&Window", mb)
        tray = menu.addMenu("Default Tray")
        tray.setToolTipsVisible(True)
        acts = {}
        show = tray.addAction("Show Default Tray")
        show.setCheckable(True)
        show.setToolTip("SketchUp's Default Tray: Outliner, Components, Styles, Tags, Shadows, Fog, Scenes, "
                        "Instructor and Materials in one card of folding sections")
        show.triggered.connect(lambda on: self.show_default_tray(on))
        acts["show"] = show
        tray.addSeparator()
        for key, title, _icon, tip in PANELS:
            act = tray.addAction(title)
            act.setCheckable(True)
            act.setToolTip(f"{title} in the Default Tray: {tip}")
            act.triggered.connect(lambda on, k=key: self.add_tray_section(k) if on else self.close_tray_section(k))
            acts[key] = act
        tray.addSeparator()
        group = QtGui.QActionGroup(self)
        for place, text, tip in (("left", "Dock on the left", "The tray on the left of the 3D view"),
                                 ("right", "Dock on the right", "The tray on the right of the 3D view"),
                                 ("float", "Float", "The tray in a window of its own, anywhere on the screen")):
            act = QtGui.QAction(text, self, checkable=True, toolTip=tip)
            act.triggered.connect(lambda _=False, p=place: self.dock_default_tray(p))
            group.addAction(act)
            tray.addAction(act)
            acts[place] = act
        tray.addSeparator()
        acts["reset"] = tray.addAction("Reset to SketchUp's sections", self.reset_tray_sections)
        menu.addSeparator()
        menu.addAction("Model Info", lambda: self.open_panel("modelinfo"))
        menu.addAction("Entity Info", lambda: self.open_panel("entity"))
        actions = mb.actions()
        view = next((i for i, a in enumerate(actions)
                     if a.menu() is not None and a.text().replace("&", "") == "View"), None)
        if view is not None and view + 1 < len(actions):
            mb.insertMenu(actions[view + 1], menu)
        else:
            mb.addMenu(menu)
        self.window_menu = menu
        self.default_tray_actions = acts

    def _dt_sync_menu(self) -> None:
        acts = getattr(self, "default_tray_actions", None)
        if not acts:
            return
        acts["show"].setChecked(self._dt_wanted)
        for key, _title, _icon, _tip in PANELS:
            if key in acts:
                acts[key].setChecked(key in self.tray_sections)
        acts[self._dt_place].setChecked(True)

    # ------------------------------------------------------------------ Tags: SketchUp's head, the eye, Dashes
    def _dt_head_button(self, icon, tip, slot=None) -> QtWidgets.QToolButton:
        b = QtWidgets.QToolButton()
        b.setAutoRaise(True)
        b.setToolTip(tip)
        b.setIconSize(QtCore.QSize(18, 18))
        b.setProperty("suIcon", icon)
        b.setCursor(Qt.PointingHandCursor)
        if slot is not None:
            b.clicked.connect(lambda *_: slot())
        self._dt_head_buttons.append(b)
        return b

    def _dt_tags_head(self) -> None:
        body = self._dt_bodies.get("tags")
        t = getattr(self, "layer_tree", None)
        if body is None or t is None:
            return
        head = QtWidgets.QWidget()
        head.setObjectName("TagsHead")
        h = QtWidgets.QHBoxLayout(head)
        h.setContentsMargins(0, 0, 0, 0)
        h.setSpacing(2)
        self.tag_add_btn = self._dt_head_button("su-tag-add", "Add a tag, then type its name", self._dt_add_tag)
        self.tag_folder_btn = self._dt_head_button(
            "su-folder-add",
            "Add a tag folder (group tags and show/hide them together)",
            self.add_tag_folder_interactive,
        )
        self.tag_folder_btn.setEnabled(True)
        self.tag_search = QtWidgets.QLineEdit()
        self.tag_search.setPlaceholderText("Search")
        self.tag_search.setClearButtonEnabled(True)
        self.tag_search.setToolTip("Show only the tags whose name has these letters")
        self.tag_search.textChanged.connect(lambda *_: self._dt_filter_tags())
        self.tag_details_btn = self._dt_head_button(
            "su-details", "More for the selected tag: zoom to it, select what is on it, make it current, colour, "
                          "folder, dash style, rename, delete", self._dt_tag_details)
        h.addWidget(self.tag_add_btn)
        h.addWidget(self.tag_folder_btn)
        h.addWidget(self.tag_search, 1)
        h.addWidget(self.tag_details_btn)
        body.layout().insertWidget(0, head)
        for label in body.findChildren(QtWidgets.QLabel):
            if label.text().startswith("Tags are the app's layers"):
                label.setText("Tags are the app's layers: click the eye to show or hide one (or a whole folder), "
                              "Locked keeps things still, click Dashes to pick a line style, double-click a name to "
                              "rename it.")
        t.setColumnCount(3)
        t.setHeaderLabels(["Name", "Locked", "Dashes"])
        head = t.header()  # the name gets the room, Locked and Dashes only what they need
        head.setStretchLastSection(False)
        head.setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        head.setSectionResizeMode(1, QtWidgets.QHeaderView.ResizeToContents)
        head.setSectionResizeMode(2, QtWidgets.QHeaderView.ResizeToContents)
        t.setItemDelegateForColumn(0, TagEyeDelegate(t, self._dt_eye_icons))
        t.setItemDelegateForColumn(2, DashesDelegate(t))
        t.itemClicked.connect(self._dt_tag_item_clicked)
        t.itemCollapsed.connect(self._dt_folder_collapsed)
        t.itemExpanded.connect(self._dt_folder_expanded)
        self._dt_tag_timer = QtCore.QTimer(self, singleShot=True, interval=0, timeout=self._dt_filter_tags)
        t.model().rowsInserted.connect(lambda *_: self._dt_tag_timer.start())
        self._dt_rebuild_tag_tree()

    def _dt_eye_icons(self):
        pal = th.palette(self.theme_name)
        key = ("eye", pal["text"], pal["muted"])
        icons = self._dt_icon_cache.get(key)
        if icons is None:
            icons = (th.icon("eye", pal["text"], 18), th.icon("eye-off", pal["muted"], 18))
            self._dt_icon_cache[key] = icons
        return icons

    def _dt_folder_icon(self) -> QtGui.QIcon:
        pal = th.palette(self.theme_name)
        key = ("folder-open", pal["text"])
        icon = self._dt_icon_cache.get(key)
        if icon is None:
            icon = th.icon("folder-open", pal["text"], 14)
            self._dt_icon_cache[key] = icon
        return icon

    # ------------------------------------------------------------------ Tag Folders & Dashes
    def _dt_next_folder_name(self) -> str:
        taken = {f.lower() for f in getattr(self.project, "tag_folders", ())}
        name, n = "Tag Folder", 1
        while name.lower() in taken:
            name, n = f"Tag Folder {n}", n + 1
        return name

    def add_tag_folder(self, name: str = "") -> str:
        """Create a tag folder (or auto-name if *name* is blank) and refresh the Tags tree."""
        clean = str(name or "").strip() or self._dt_next_folder_name()
        canon = self.project.add_tag_folder(clean)
        self._dt_folder_visible.setdefault(canon, True)
        self._layers_changed(f"Tag folder {canon} added")
        return canon

    def add_tag_folder_interactive(self) -> str | None:
        """Add a new tag folder and start inline editing its name in the Tags list."""
        name = self.add_tag_folder("")
        t = getattr(self, "layer_tree", None)
        if t is not None:
            it = self._dt_find_folder_item(name)
            if it is not None:
                t.setCurrentItem(it)
                t.scrollToItem(it)
                t.editItem(it, 0)
        return name

    def rename_tag_folder(self, old: str, new: str) -> bool:
        """Rename a tag folder and update all tags inside it."""
        clean = str(new or "").strip()
        cur = self.project._find_tag_folder(old) if hasattr(self.project, "_find_tag_folder") else None
        if cur is None or not self.project.rename_tag_folder(cur, clean):
            return False
        if cur in self._dt_collapsed_folders:
            self._dt_collapsed_folders.discard(cur)
            self._dt_collapsed_folders.add(clean)
        if cur in self._dt_folder_visible:
            self._dt_folder_visible[clean] = self._dt_folder_visible.pop(cur)
        self._layers_changed(f"Tag folder renamed to {clean}")
        return True

    def delete_tag_folder(self, name: str) -> bool:
        """Delete a tag folder and ungroup its tags cleanly back to top-level."""
        cur = self.project._find_tag_folder(name) if hasattr(self.project, "_find_tag_folder") else name
        if not self.project.delete_tag_folder(name):
            return False
        self._dt_collapsed_folders.discard(cur)
        self._dt_folder_visible.pop(cur, None)
        self._layers_changed(f"Tag folder {cur} deleted (tags moved to top level)")
        return True

    def set_tag_folder(self, layer_name: str, folder: str) -> bool:
        """Move *layer_name* into *folder* (or top-level when *folder* is empty)."""
        if not self.project.set_layer_folder(layer_name, folder):
            return False
        lay = self.project.layer(layer_name)
        target = lay.folder if lay is not None else ""
        if target:
            self._dt_folder_visible.setdefault(target, True)
            msg = f"Tag {layer_name} moved to folder {target}"
        else:
            msg = f"Tag {layer_name} moved to top level"
        self._layers_changed(msg)
        return True

    def _dt_set_folder_visible(self, folder: str, visible: bool | None = None, *, later: bool = False) -> bool:
        cur = self.project._find_tag_folder(folder) if hasattr(self.project, "_find_tag_folder") else None
        if cur is None:
            return False
        kids = [lay for lay in self.project.layers if lay.folder == cur]
        if visible is None:
            target = (not any(lay.visible for lay in kids)) if kids else (not self._dt_folder_visible.get(cur, True))
        else:
            target = bool(visible)
        self._dt_folder_visible[cur] = target
        self.project.set_tag_folder_visible(cur, target)
        self._layers_changed(f"Tag folder {cur} {'shown' if target else 'hidden'}", later=later)
        return True

    def toggle_tag_folder_visible(self, folder: str, visible: bool | None = None) -> bool:
        """Show or hide all tags inside *folder* in one click (returns True if folder exists)."""
        return self._dt_set_folder_visible(folder, visible, later=False)

    def set_tag_dash(self, layer_name: str, dash: str) -> bool:
        """Set a tag's dash line style (Default, Dashed, Dotted, Dash-Dot, Long Dash)."""
        if not self.project.set_layer_dash(layer_name, dash):
            return False
        lay = self.project.layer(layer_name)
        actual = lay.dash if lay is not None else dash
        self._layers_changed(f"Tag {layer_name} dash style: {actual}")
        return True

    def _dt_find_folder_item(self, folder: str):
        t = getattr(self, "layer_tree", None)
        if t is None:
            return None
        for i in range(t.topLevelItemCount()):
            it = t.topLevelItem(i)
            if it.data(0, FOLDER_ROLE) == folder:
                return it
        return None

    def _dt_find_tag_item(self, name: str):
        t = getattr(self, "layer_tree", None)
        if t is None:
            return None
        for i in range(t.topLevelItemCount()):
            it = t.topLevelItem(i)
            if it.data(0, FOLDER_ROLE):
                for j in range(it.childCount()):
                    ch = it.child(j)
                    if ch.data(0, Qt.UserRole) == name:
                        return ch
            elif it.data(0, Qt.UserRole) == name:
                return it
        return None

    def _dt_tag_item_clicked(self, item, col: int) -> None:
        if item is not None and col == 2 and not item.data(0, FOLDER_ROLE):
            self.layer_tree.editItem(item, 2)

    def _dt_folder_collapsed(self, item) -> None:
        folder = item.data(0, FOLDER_ROLE) if item is not None else None
        if folder:
            self._dt_collapsed_folders.add(folder)
            self._dt_fit_tag_tree()

    def _dt_folder_expanded(self, item) -> None:
        folder = item.data(0, FOLDER_ROLE) if item is not None else None
        if folder:
            self._dt_collapsed_folders.discard(folder)
            self._dt_fit_tag_tree()

    def _dt_fit_tag_tree(self) -> None:
        t = getattr(self, "layer_tree", None)
        if t is None:
            return
        count = 0
        for i in range(t.topLevelItemCount()):
            it = t.topLevelItem(i)
            if it.isHidden():
                continue
            count += 1
            if it.data(0, FOLDER_ROLE) and it.isExpanded():
                for j in range(it.childCount()):
                    if not it.child(j).isHidden():
                        count += 1
        row = t.sizeHintForRow(0) if t.topLevelItemCount() else t.fontMetrics().height() + 6
        rows = min(max(count, 1), 8)
        t.setFixedHeight(t.header().sizeHint().height() + rows * max(row, 1) + 2 * t.frameWidth() + 4)

    def _dt_make_tag_item(self, layer) -> QtWidgets.QTreeWidgetItem:
        current = layer.name == self.project.current_layer
        dash = getattr(layer, "dash", "Default") or "Default"
        it = QtWidgets.QTreeWidgetItem([layer.name + ("  (current)" if current else ""), "", dash])
        it.setData(0, Qt.UserRole, layer.name)
        it.setData(0, FOLDER_ROLE, None)
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
        it.setCheckState(0, Qt.Checked if layer.visible else Qt.Unchecked)
        it.setCheckState(1, Qt.Checked if layer.locked else Qt.Unchecked)
        pm = QtGui.QPixmap(12, 12)
        pm.fill(QtGui.QColor(*layer.color))
        it.setIcon(0, QtGui.QIcon(pm))
        if current:
            font = it.font(0)
            font.setBold(True)
            it.setFont(0, font)
        return it

    def _dt_rebuild_tag_tree(self, selected_folder: str | None = None) -> None:
        t = getattr(self, "layer_tree", None)
        if t is None or not hasattr(self.project, "layers") or t.columnCount() < 3:
            return
        keep_layer = self._current_layer_item_name()
        folders = list(getattr(self.project, "tag_folders", ()))
        for lay in self.project.layers:
            f = getattr(lay, "folder", "")
            if f and f not in folders:
                folders.append(f)
        t.blockSignals(True)
        t.clear()
        folder_items: dict[str, QtWidgets.QTreeWidgetItem] = {}
        # Layer "0" (Untagged) stays first at top level when ungrouped
        zero = next((lay for lay in self.project.layers if lay.name == "0" and not getattr(lay, "folder", "")), None)
        if zero is not None:
            zit = self._dt_make_tag_item(zero)
            t.addTopLevelItem(zit)
            if selected_folder is None and keep_layer == "0":
                t.setCurrentItem(zit)
        # Collapsible tag folders
        for fname in folders:
            members = [lay for lay in self.project.layers if getattr(lay, "folder", "") == fname]
            vis = any(lay.visible for lay in members) if members else self._dt_folder_visible.get(fname, True)
            self._dt_folder_visible[fname] = vis
            fit = QtWidgets.QTreeWidgetItem([fname, "", ""])
            fit.setData(0, Qt.UserRole, ("folder", fname))
            fit.setData(0, FOLDER_ROLE, fname)
            fit.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable | Qt.ItemIsUserCheckable | Qt.ItemIsEditable)
            fit.setCheckState(0, Qt.Checked if vis else Qt.Unchecked)
            fit.setIcon(0, self._dt_folder_icon())
            font = fit.font(0)
            font.setBold(True)
            fit.setFont(0, font)
            t.addTopLevelItem(fit)
            fit.setExpanded(fname not in self._dt_collapsed_folders)
            folder_items[fname] = fit
            if selected_folder == fname:
                t.setCurrentItem(fit)
        # Remaining tags (inside their folder or at top level)
        for layer in self.project.layers:
            if layer is zero:
                continue
            it = self._dt_make_tag_item(layer)
            parent = folder_items.get(getattr(layer, "folder", ""))
            if parent is not None:
                parent.addChild(it)
            else:
                t.addTopLevelItem(it)
            if selected_folder is None and layer.name == keep_layer:
                t.setCurrentItem(it)
        t.setRootIsDecorated(bool(folder_items))
        t.blockSignals(False)
        self._dt_filter_tags()
        self._dt_fit_tag_tree()

    def _refresh_layers(self):
        selected_folder = None
        t = getattr(self, "layer_tree", None)
        if t is not None and t.currentItem() is not None:
            selected_folder = t.currentItem().data(0, FOLDER_ROLE)
        super()._refresh_layers()
        self._dt_rebuild_tag_tree(selected_folder=selected_folder)

    def _current_layer_item_name(self):
        name = super()._current_layer_item_name()
        return None if isinstance(name, tuple) else name

    def _make_layer_current(self, item):
        if item is None or item.data(0, FOLDER_ROLE):
            return
        super()._make_layer_current(item)

    def _layer_item_changed(self, item, col):
        folder = item.data(0, FOLDER_ROLE) if item is not None else None
        if folder:
            if col == 0:
                checked = item.checkState(0) == Qt.Checked
                if checked != self._dt_folder_visible.get(folder, True):
                    self._dt_set_folder_visible(folder, checked, later=True)
                    return
                text = item.text(0).strip()
                if text and text != folder:
                    if self.project.rename_tag_folder(folder, text):
                        if folder in self._dt_collapsed_folders:
                            self._dt_collapsed_folders.discard(folder)
                            self._dt_collapsed_folders.add(text)
                        if folder in self._dt_folder_visible:
                            self._dt_folder_visible[text] = self._dt_folder_visible.pop(folder)
                        self._layers_changed(f"Tag folder renamed to {text}", later=True)
                    else:
                        self.statusBar().showMessage(f"Could not rename tag folder to {text!r}", 4000)
                        QtCore.QTimer.singleShot(0, self, self._refresh_layers)
            return
        if item is not None and col == 2:
            name = item.data(0, Qt.UserRole)
            layer = self.project.layer(name) if isinstance(name, str) else None
            if layer is not None:
                dash = item.text(2).strip() or "Default"
                if dash != (getattr(layer, "dash", "Default") or "Default"):
                    if self.project.set_layer_dash(name, dash):
                        self._layers_changed(f"Tag {name} dash style: {layer.dash}", later=True)
                    else:
                        QtCore.QTimer.singleShot(0, self, self._refresh_layers)
            return
        super()._layer_item_changed(item, col)

    def _dt_move_tag_to_new_folder(self, layer_name: str) -> None:
        default = self._dt_next_folder_name()
        text, ok = QtWidgets.QInputDialog.getText(self, "New Tag Folder", "Folder name", text=default)
        if ok and text.strip():
            self.set_tag_folder(layer_name, text.strip())

    def layer_menu_for(self, item) -> QtWidgets.QMenu:
        folder = item.data(0, FOLDER_ROLE) if item is not None else None
        if folder:
            menu = QtWidgets.QMenu(self)
            vis = self._dt_folder_visible.get(folder, True)
            menu.addAction(
                "Hide all tags in folder" if vis else "Show all tags in folder",
                lambda f=folder, v=not vis: self.toggle_tag_folder_visible(f, v),
            )
            menu.addSeparator()
            menu.addAction("Rename Folder", lambda it=item: self.layer_tree.editItem(it, 0))
            menu.addAction("Delete Folder", lambda f=folder: self.delete_tag_folder(f))
            return menu
        menu = super().layer_menu_for(item)
        name = item.data(0, Qt.UserRole) if item is not None else None
        layer = self.project.layer(name) if isinstance(name, str) else None
        if layer is not None:
            menu.addSeparator()
            folder_menu = menu.addMenu("Move to Folder")
            top_act = folder_menu.addAction("(No folder / Top-level)", lambda n=name: self.set_tag_folder(n, ""))
            top_act.setCheckable(True)
            top_act.setChecked(not getattr(layer, "folder", ""))
            folders = list(getattr(self.project, "tag_folders", ()))
            if folders:
                folder_menu.addSeparator()
                for fname in folders:
                    act = folder_menu.addAction(fname, lambda n=name, f=fname: self.set_tag_folder(n, f))
                    act.setCheckable(True)
                    act.setChecked(getattr(layer, "folder", "") == fname)
            folder_menu.addSeparator()
            folder_menu.addAction("New Folder…", lambda n=name: self._dt_move_tag_to_new_folder(n))
            dash_menu = menu.addMenu("Set Dash Style")
            cur_dash = getattr(layer, "dash", "Default") or "Default"
            for pat in DASH_PATTERNS:
                act = dash_menu.addAction(pat, lambda n=name, p=pat: self.set_tag_dash(n, p))
                act.setCheckable(True)
                act.setChecked(cur_dash == pat)
        return menu

    def _dt_filter_tags(self) -> None:
        t = getattr(self, "layer_tree", None)
        search = getattr(self, "tag_search", None)
        if t is None or search is None:
            return
        text = search.text().strip().lower()
        for i in range(t.topLevelItemCount()):
            it = t.topLevelItem(i)
            folder = it.data(0, FOLDER_ROLE)
            if folder:
                folder_match = (not text) or (text in str(folder).lower())
                any_child_visible = False
                for j in range(it.childCount()):
                    ch = it.child(j)
                    cname = str(ch.data(0, Qt.UserRole) or ch.text(0)).lower()
                    ch_hide = bool(text) and (not folder_match) and (text not in cname)
                    if ch.isHidden() != ch_hide:
                        ch.setHidden(ch_hide)
                    if not ch_hide:
                        any_child_visible = True
                f_hide = bool(text) and (not folder_match) and (not any_child_visible)
                if it.isHidden() != f_hide:
                    it.setHidden(f_hide)
            else:
                name = str(it.data(0, Qt.UserRole) or it.text(0)).lower()
                hide = bool(text) and text not in name
                if it.isHidden() != hide:
                    it.setHidden(hide)

    def _dt_add_tag(self) -> None:
        """SketchUp's ⊕: a new tag called Tag (Tag 1, Tag 2 … when taken), its name ready to type."""
        names = {layer.name for layer in self.project.layers}
        name, n = "Tag", 1
        while name in names:
            name, n = f"Tag {n}", n + 1
        try:
            self.project.add_layer(name)
        except ValueError as e:
            self.statusBar().showMessage(str(e), 6000)
            return
        self._layers_changed(f"Tag {name} added: type its name")
        t = self.layer_tree
        it = self._dt_find_tag_item(name)
        if it is not None:
            t.setCurrentItem(it)
            t.scrollToItem(it)
            t.editItem(it, 0)

    def _dt_tag_details(self) -> None:
        item = self.layer_tree.currentItem()
        if item is None:
            self.statusBar().showMessage("Click a tag in the list first", 4000)
            return
        menu = th.round_menu(self.layer_menu_for(item))
        b = self.tag_details_btn
        menu.exec(b.mapToGlobal(QtCore.QPoint(0, b.height())))
        menu.deleteLater()

    # ------------------------------------------------------------------ Materials: swatch, name, Select / Edit, library
    def _dt_materials_head(self) -> None:
        body = self._dt_bodies.get("materials")
        if body is None or getattr(self, "mat_list", None) is None:
            return
        lay = body.layout()
        head = QtWidgets.QWidget()
        head.setObjectName("MaterialHead")
        v = QtWidgets.QVBoxLayout(head)
        v.setContentsMargins(0, 0, 0, 0)
        v.setSpacing(6)
        top = QtWidgets.QHBoxLayout()
        top.setSpacing(8)
        self.mat_swatch = QtWidgets.QLabel()
        self.mat_swatch.setObjectName("MaterialSwatch")
        self.mat_swatch.setFixedSize(64, 64)
        self.mat_swatch.setAlignment(Qt.AlignCenter)
        self.mat_swatch.setToolTip("The material the Paint Bucket (B) paints with")
        self.mat_name = QtWidgets.QLineEdit()
        self.mat_name.setObjectName("MaterialName")
        self.mat_name.setReadOnly(True)
        self.mat_name.setToolTip("The material the Paint Bucket (B) paints with")
        note = QtWidgets.QLabel("Pick one below, then click a wall or roof.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        col = QtWidgets.QVBoxLayout()
        col.setSpacing(4)
        col.addWidget(self.mat_name)
        col.addWidget(note)
        col.addStretch(1)
        top.addWidget(self.mat_swatch)
        top.addLayout(col, 1)
        self.mat_tabs = QtWidgets.QTabBar()
        self.mat_tabs.setObjectName("MaterialTabs")
        self.mat_tabs.addTab("Select")
        self.mat_tabs.addTab("Edit")
        self.mat_tabs.setTabToolTip(0, "Pick a material from the library")
        self.mat_tabs.setTabToolTip(1, "A colour or a picture of your own, and the size of its tiles")
        self.mat_tabs.setExpanding(False)
        self.mat_tabs.setDrawBase(False)
        lib = QtWidgets.QWidget()
        lib.setObjectName("MaterialLibraryRow")
        r = QtWidgets.QHBoxLayout(lib)
        r.setContentsMargins(0, 0, 0, 0)
        r.setSpacing(2)
        self.mat_back = self._dt_head_button("su-arrow-left", "Back to the library before",
                                             lambda: self._dt_library_step(True))
        self.mat_forward = self._dt_head_button("su-arrow-right", "Forward again", lambda: self._dt_library_step(False))
        self.mat_home = self._dt_head_button("su-home", "The app's own materials",
                                             lambda: self.mat_library.setCurrentText(HOME_LIBRARY))
        self.mat_library = QtWidgets.QComboBox()
        self.mat_library.setObjectName("MaterialLibrary")
        self.mat_library.addItems(list(MATERIAL_LIBRARIES))
        self.mat_library.setToolTip("Which materials to show; a kind other than the app's own also searches the free "
                                    "ambientCG materials below for it")
        for w in (self.mat_back, self.mat_forward, self.mat_home):
            r.addWidget(w)
        r.addWidget(self.mat_library, 1)
        v.addLayout(top)
        v.addWidget(self.mat_tabs)
        v.addWidget(lib)
        lay.insertWidget(0, head)
        self._dt_history = LibraryHistory(HOME_LIBRARY)
        self._dt_history_step = False
        # the page's own parts: the thumbnails and what picks one go on Select; Colour / Image / Share and the tile
        # size on Edit
        marks = [self.mat_w, self.mat_h] + body.findChildren(QtWidgets.QPushButton, "MaterialShare")
        parts = {"select": [lib], "edit": []}
        for i in range(1, lay.count()):
            widgets = layout_widgets(lay.itemAt(i))
            if widgets:
                edit = any(w is m for w in widgets for m in marks)
                parts["edit" if edit else "select"] += widgets
        self._dt_mat_parts = parts
        self._dt_mat_hid = []  # what this head hid (others' own hiding is left alone)
        self.mat_tabs.currentChanged.connect(lambda *_: self._dt_apply_mat_view())
        self.mat_library.currentTextChanged.connect(self._dt_library_chosen)
        self._dt_apply_mat_view()
        self._dt_sync_library_buttons()

    def _dt_library_names(self, name):
        local = MATERIAL_LIBRARIES.get(name, (None, None))[0]
        if local is None:
            return None
        if local == "map":
            from .. import mapphoto

            return set(mapphoto.NAMES.values())
        return set(local)

    def _dt_apply_mat_view(self) -> None:
        """Show the Select or the Edit tab's parts, and the library's thumbnails."""
        edit = self.mat_tabs.currentIndex() == 1
        names = self._dt_library_names(self.mat_library.currentText())
        shown = 0
        for i in range(self.mat_list.count()):
            it = self.mat_list.item(i)
            keep = names is None or (it.data(Qt.UserRole) or it.text()) in names
            it.setHidden(not keep)
            shown += keep
        want = [(w, not edit) for w in self._dt_mat_parts["select"]] + [(w, edit) for w in self._dt_mat_parts["edit"]]
        for w, on in want:
            if w is self.mat_list and not shown:
                on = False  # nothing of this kind in the app: the free materials below show it
            hid = any(w is h for h in self._dt_mat_hid)
            if not on and not w.isHidden():
                w.hide()
                self._dt_mat_hid.append(w)
            elif on and hid:
                w.show()
                self._dt_mat_hid = [h for h in self._dt_mat_hid if h is not w]

    def _dt_library_chosen(self, name) -> None:
        if not self._dt_history_step:
            self._dt_history.visit(name)
        self._dt_apply_mat_view()
        self._dt_sync_library_buttons()
        word = MATERIAL_LIBRARIES.get(name, (None, None))[1]
        box = getattr(self, "acg_box", None)
        if word and box is not None:  # the free ambientCG materials of that kind (fetched once, then kept)
            box.search_edit.setText(word)
            box.search()

    def _dt_library_step(self, back: bool) -> None:
        name = self._dt_history.back() if back else self._dt_history.forward()
        if name is None:
            return
        self._dt_history_step = True
        try:
            self.mat_library.setCurrentText(name)
        finally:
            self._dt_history_step = False
        self._dt_sync_library_buttons()

    def _dt_sync_library_buttons(self) -> None:
        back, forward = self._dt_history.can_go()
        self.mat_back.setEnabled(back)
        self.mat_forward.setEnabled(forward)

    def _dt_sync_swatch(self) -> None:
        """The swatch and name follow the Paint Bucket's material (cheap when it hasn't changed)."""
        if getattr(self, "mat_swatch", None) is None or getattr(self, "t_source", None) is None:
            return
        custom = getattr(self, "_custom_texture", None)
        key = (self.t_source.currentText(), id(custom))
        if key == self._dt_swatch_key:
            return
        self._dt_swatch_key = key
        try:
            current = self._current_material()
        except Exception:  # noqa: BLE001 - a material still loading must not stop the timer
            current = None
        name, img = (current[0], current[1]) if current else ("Default", None)
        self.mat_name.setText(str(name))
        if img is None:
            self.mat_swatch.clear()
            return
        from ..gui import thumb_icon

        self.mat_swatch.setPixmap(thumb_icon(np.asarray(img), 64).pixmap(64, 64))

    # ------------------------------------------------------------------ the theme
    def _dt_icons(self):
        pal = th.palette(self.theme_name)
        return (th.icon("chevron-down", pal["muted"], 16), th.icon("chevron-right", pal["muted"], 16),
                th.icon("su-x", pal["muted"], 14))

    def _dt_style_section(self, sec) -> None:
        pal = th.palette(self.theme_name)
        sec.setStyleSheet(_SECTION_QSS.substitute(pal))
        sec.set_icons(*self._dt_icons())

    def _dt_retint(self) -> None:
        if not hasattr(self, "default_tray"):
            return
        pal = th.palette(self.theme_name)
        for sec in self.tray_sections.values():
            self._dt_style_section(sec)
        self.default_tray_window.setStyleSheet(f"QWidget#DefaultTrayWindow {{ background: {pal['panel']}; }}")
        for b in self._dt_head_buttons:
            b.setIcon(th.icon(b.property("suIcon"), pal["text"], 18))
        if getattr(self, "layer_tree", None) is not None:
            ficon = self._dt_folder_icon()
            t = self.layer_tree
            t.blockSignals(True)
            for i in range(t.topLevelItemCount()):
                it = t.topLevelItem(i)
                if it.data(0, FOLDER_ROLE):
                    it.setIcon(0, ficon)
            t.blockSignals(False)
            t.viewport().update()
        if getattr(self, "mat_tabs", None) is not None:  # High contrast draws tabs from a style sheet: give them room
            self.mat_tabs.setStyleSheet("QTabBar::tab { padding: 3px 14px; }" if th.is_contrast(th.active()) else "")
