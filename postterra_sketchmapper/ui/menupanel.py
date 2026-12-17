"""The ☰ menu, drawn as one panel instead of a cascade of lists.

A search box across the top, the menu's sections (File, Edit, Workflow, Tools, View, Help) down the left with icons,
and the chosen section's commands on the right: each with an icon and its shortcut, a switch for on/off settings and
a dot for one-of-several choices; submenus become small headed groups. The File section starts with four big tiles
(New, Open, Save, Import). Typing searches every command; ↑ ↓ and Enter run one from the keyboard.

The panel is made from the window's QMenu each time it opens, so whatever other parts of the app add to that menu
shows up here, and the shortcuts (registered from the menu) keep working.
"""
from __future__ import annotations

import time
from dataclasses import dataclass

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import motion
from . import theme as th
from .glass import liquid_pictures, paint_liquid_glass

SECTION_ICONS = {"file": "file", "map": "map", "3d warehouse": "building-warehouse", "edit": "pencil",
                 "workflow": "list-numbers", "tools": "tool", "view": "eye", "window": "layout-sidebar-right", "help": "help-circle"}
# the start of a command's text -> its icon (commands with their own icon, like the tools, keep theirs)
ACTION_ICONS = (
    ("new empty scene", "file-plus"), ("open project", "folder-open"), ("save project", "device-floppy"),
    ("save as", "device-floppy-plus"), ("new model", "file-plus"),
    ("tiff / geotiff photo studio", "photo-studio"), ("put an aerial photo", "photo-on-ground"),
    ("open a scan", "focus-2"), ("import 3d model", "cube"), ("import dxf", "polygon"),
    ("export 3d model", "download"), ("export for maps", "map"), ("location on earth", "map"),
    ("sketchup files", "cube"), ("add a sample model", "cube"), ("try the demo scan", "player-play"),
    ("save screenshot", "camera"), ("quit", "logout"), ("undo", "arrow-back-up"), ("redo", "arrow-forward-up"),
    ("delete", "trash"), ("auto 3d model", "sparkles"), ("command line", "terminal"), ("list the commands", "terminal"),
    ("reset view", "focus-2"), ("present", "presentation"), ("plan (top) view", "square"),
    ("split view", "layout-columns"), ("panels", "layout-columns"), ("toggle points", "eye"), ("toggle edges", "line"), ("clear measurements", "eraser"),
    ("quick guide", "help-circle"), ("search commands", "search"), ("section plane", "section"),
    ("scenes", "camera"), ("face style", "bucket"),
)
QUICK = ("New empty scene", "Open project…", "Save project…", "Import 3D model…")  # tiles on the File page
ROW_H = 32


def plain(text: str) -> str:
    """Menu text without its & keyboard markers ("&&" stays one "&")."""
    return text.replace("&&", "\0").replace("&", "").replace("\0", "&")


def icon_name(text: str) -> str | None:
    low = plain(text).lower()
    return next((name for start, name in ACTION_ICONS if low.startswith(start)), None)


@dataclass
class Item:
    action: QtGui.QAction
    text: str
    section: str
    group: str = ""  # the submenu it sits in ("" when directly in the section)

    @property
    def exclusive(self) -> bool:
        g = self.action.actionGroup()
        return g is not None and g.isExclusive()


@dataclass
class Section:
    title: str
    icon: str
    entries: list  # ("item", Item) | ("header", text) | ("gap", "")

    @property
    def items(self) -> list:
        return [e[1] for e in self.entries if e[0] == "item"]


def read_menu(menu: QtWidgets.QMenu) -> list[Section]:
    """The menu's top-level submenus as sections (loose top-level commands go in a "More" section)."""
    sections, loose = [], []
    for act in menu.actions():
        if act.isSeparator() or not act.isVisible():
            continue
        if act.menu() is None:
            loose.append(act)
            continue
        title = plain(act.text())
        entries = []
        _collect(act.menu(), title, "", entries)
        while entries and entries[-1][0] == "gap":
            entries.pop()
        sections.append(Section(title, SECTION_ICONS.get(title.lower(), "menu-2"), entries))
    if loose:
        sections.append(Section("More", "menu-2", [("item", Item(a, plain(a.text()), "More")) for a in loose]))
    return sections


def _collect(menu, section, group, entries):
    for act in menu.actions():
        if not act.isVisible():
            continue
        if act.isSeparator():
            if entries and entries[-1][0] == "item":
                entries.append(("gap", ""))
            continue
        if act.menu() is not None:
            sub = plain(act.text())
            name = f"{group} › {sub}" if group else sub
            if entries and entries[-1][0] == "gap":
                entries.pop()
            entries.append(("header", name))
            _collect(act.menu(), section, name, entries)
            entries.append(("gap", ""))
            continue
        entries.append(("item", Item(act, plain(act.text()), section, group)))


# --------------------------------------------------------------------------- painting helpers
def _font(widget, px: int, bold: bool = False) -> QtGui.QFont:
    f = QtGui.QFont(widget.font())
    f.setPixelSize(px)
    f.setBold(bold)
    return f


def _icon_pixmap(item_icon: QtGui.QIcon, name: str | None, colour: str, size: int) -> QtGui.QPixmap | None:
    if name:
        ic = th.icon(name, colour, size)
        if not ic.isNull():
            return ic.pixmap(size, size)
    if not item_icon.isNull():
        return item_icon.pixmap(size, size)
    return None


class _Sheet(QtWidgets.QFrame):
    """The panel's rounded card."""

    def __init__(self, panel):
        super().__init__(panel)
        self.panel = panel
        self.setObjectName("MenuSheet")

    def paintEvent(self, _e):
        c = self.panel.colours
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5)
        deep, lens = self.panel.glass_pictures()  # liquid glass over what lay under the panel when it opened
        paint_liquid_glass(qp, r, 14, deep, lens, c)
        side = self.panel.side.geometry()  # a soft tint behind the section list
        tint = QtGui.QColor(c["chip"])
        tint.setAlpha(110)
        qp.setPen(Qt.NoPen)
        qp.setBrush(tint)
        qp.drawRoundedRect(QtCore.QRectF(side).adjusted(-6, -6, 6, 6), 10, 10)


class _SectionButton(QtWidgets.QAbstractButton):
    def __init__(self, panel, index: int, section: Section):
        super().__init__(panel.side)
        self.panel, self.index, self.section = panel, index, section
        self.setCheckable(True)
        self.setFixedHeight(36)
        self.setCursor(Qt.PointingHandCursor)
        self.setMouseTracking(True)
        self.setText(section.title)
        self.clicked.connect(lambda: panel.show_section(index))

    def enterEvent(self, e):
        if not self.panel.search.text():
            self.panel.show_section(self.index)  # like a menu: pointing at a section opens it
        super().enterEvent(e)

    def paintEvent(self, _e):
        c = self.panel.colours
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        on = self.isChecked()
        if on:
            qp.setPen(Qt.NoPen)
            qp.setBrush(QtGui.QColor(c["bg"]))
            qp.drawRoundedRect(r, 9, 9)
            qp.setBrush(QtGui.QColor(c["accent"]))
            qp.drawRoundedRect(QtCore.QRectF(r.left() + 2, r.top() + 9, 3, r.height() - 18), 1.5, 1.5)
        elif self.underMouse():
            qp.setPen(Qt.NoPen)
            qp.setBrush(QtGui.QColor(c["accent_soft"]))
            qp.drawRoundedRect(r, 9, 9)
        colour = c["accent_text"] if on else c["text"]
        pm = _icon_pixmap(QtGui.QIcon(), self.section.icon, colour, 18)
        if pm is not None:
            qp.drawPixmap(QtCore.QPointF(14, (self.height() - 18) / 2), pm)
        qp.setFont(_font(self, 13, on))
        qp.setPen(QtGui.QColor(colour))
        qp.drawText(QtCore.QRectF(42, 0, self.width() - 46, self.height()), Qt.AlignVCenter | Qt.AlignLeft,
                    self.section.title)


class _Tile(QtWidgets.QAbstractButton):
    """A big square button for the most used File commands."""

    def __init__(self, panel, item: Item):
        super().__init__()
        self.panel, self.item = panel, item
        self.setFixedHeight(68)
        self.setMinimumWidth(80)
        self.setCursor(Qt.PointingHandCursor)
        self.setEnabled(item.action.isEnabled())
        self.setToolTip(item.text + (f"  ({sc})" if (sc := _shortcut(item.action)) else ""))
        self.clicked.connect(lambda: panel.run(item))

    def paintEvent(self, _e):
        c = self.panel.colours
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(1, 1, -1, -1)
        hot = self.underMouse() and self.isEnabled()
        qp.setPen(QtGui.QPen(QtGui.QColor(c["accent"] if hot else c["line"]), 1))
        qp.setBrush(QtGui.QColor(c["accent_soft"] if hot else c["panel"]))
        qp.drawRoundedRect(r, 10, 10)
        colour = c["accent_text"] if hot else (c["text"] if self.isEnabled() else c["muted"])
        pm = _icon_pixmap(self.item.action.icon(), icon_name(self.item.text), colour, 22)
        if pm is not None:
            qp.drawPixmap(QtCore.QPointF((self.width() - 22) / 2, 12), pm)
        qp.setFont(_font(self, 12))
        qp.setPen(QtGui.QColor(colour))
        label = self.item.text.replace("…", "").replace(" empty scene", "").replace(" project", "")
        label = label.replace("Import 3D model", "Import")
        qp.drawText(QtCore.QRectF(4, 40, self.width() - 8, 22), Qt.AlignCenter, label)


def _shortcut(act: QtGui.QAction) -> str:
    return act.shortcut().toString(QtGui.QKeySequence.NativeText)


class Row(QtWidgets.QWidget):
    """One command: icon, text, and its shortcut, switch or choice dot."""

    def __init__(self, panel, item: Item, tag: str = ""):
        super().__init__()
        self.panel, self.item, self.tag = panel, item, tag
        self.hot = False
        self.setFixedHeight(ROW_H)
        self.setMouseTracking(True)
        tip = item.action.toolTip()
        if tip and plain(tip) != item.text:
            self.setToolTip(tip)
        if item.action.isEnabled():
            self.setCursor(Qt.PointingHandCursor)

    def enterEvent(self, e):
        self.panel.set_hot(self)
        super().enterEvent(e)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self.rect().contains(e.position().toPoint()):
            self.panel.run(self.item)

    def paintEvent(self, _e):
        c = self.panel.colours
        act = self.item.action
        enabled = act.isEnabled()
        qp = QtGui.QPainter(self)
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        r = QtCore.QRectF(self.rect()).adjusted(0, 1, 0, -1)
        if self.hot and enabled:
            qp.setPen(Qt.NoPen)
            qp.setBrush(QtGui.QColor(c["accent_soft"]))
            qp.drawRoundedRect(r, 8, 8)
        colour = c["muted"] if not enabled else (c["accent_text"] if self.hot else c["text"])
        indent = 10 if not self.item.group or self.tag else 18
        pm = _icon_pixmap(act.icon(), icon_name(self.item.text), colour, 18)
        if pm is not None:
            qp.drawPixmap(QtCore.QPointF(indent, (self.height() - 18) / 2), pm)
        right = self.width() - 10
        if act.isCheckable():
            right = self._paint_check(qp, c, right, enabled)
        else:
            sc = _shortcut(act)
            if sc:
                qp.setFont(_font(self, 12))
                qp.setPen(QtGui.QColor(c["muted"]))
                w = qp.fontMetrics().horizontalAdvance(sc)
                qp.drawText(QtCore.QRectF(right - w, 0, w, self.height()), Qt.AlignVCenter | Qt.AlignRight, sc)
                right -= w + 12
        if self.tag:
            qp.setFont(_font(self, 11))
            qp.setPen(QtGui.QColor(c["muted"]))
            w = min(qp.fontMetrics().horizontalAdvance(self.tag) + 4, 170)  # + a little: whole words aren't cut
            tag = qp.fontMetrics().elidedText(self.tag, Qt.ElideLeft, w)
            qp.drawText(QtCore.QRectF(right - w, 0, w, self.height()), Qt.AlignVCenter | Qt.AlignRight, tag)
            right -= w + 10
        qp.setFont(_font(self, 13))
        qp.setPen(QtGui.QColor(colour))
        left = indent + 28
        text = qp.fontMetrics().elidedText(self.item.text, Qt.ElideRight, int(right - left))
        qp.drawText(QtCore.QRectF(left, 0, right - left, self.height()), Qt.AlignVCenter | Qt.AlignLeft, text)

    def _paint_check(self, qp, c, right, enabled) -> float:
        on = self.item.action.isChecked()
        accent = QtGui.QColor(c["accent"] if enabled else c["muted"])
        mid = self.height() / 2
        if self.item.exclusive:  # one of several: a dot
            box = QtCore.QRectF(right - 16, mid - 8, 16, 16)
            qp.setBrush(Qt.NoBrush)
            qp.setPen(QtGui.QPen(accent if on else QtGui.QColor(c["line"]), 1.6))
            qp.drawEllipse(box.adjusted(1, 1, -1, -1))
            if on:
                qp.setPen(Qt.NoPen)
                qp.setBrush(accent)
                qp.drawEllipse(box.adjusted(4.5, 4.5, -4.5, -4.5))
            return right - 28
        track = QtCore.QRectF(right - 30, mid - 9, 30, 18)  # on / off: a switch
        qp.setPen(Qt.NoPen)
        qp.setBrush(accent if on else QtGui.QColor(c["line"]))
        qp.drawRoundedRect(track, 9, 9)
        qp.setBrush(QtGui.QColor("#ffffff"))
        knob = 14
        x = track.right() - knob - 2 if on else track.left() + 2
        qp.drawEllipse(QtCore.QRectF(x, mid - knob / 2, knob, knob))
        return right - 42


class _Header(QtWidgets.QLabel):
    def __init__(self, panel, text: str):
        super().__init__(text.upper())
        self.panel = panel
        self.setFixedHeight(26)
        self.setContentsMargins(12, 8, 0, 0)
        self.setFont(_font(self, 11, True))
        self.setStyleSheet(f"color: {panel.colours['muted']}; background: transparent; letter-spacing: 1px;")


class MenuPanel(QtWidgets.QWidget):
    """The ☰ menu panel. popup(anchor) opens it under a button; it reads `menu` afresh every time."""

    def __init__(self, menu: QtWidgets.QMenu, parent=None):
        super().__init__(parent, Qt.Popup | Qt.FramelessWindowHint | Qt.NoDropShadowWindowHint)
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setObjectName("MenuPanel")
        self.menu = menu
        self.colours = dict(th.palette("light"))
        self.sections: list[Section] = []
        self.current = 0
        self.rows: list[Row] = []
        self.hot: Row | None = None
        self.closed_at = 0.0
        self._behind = None  # what lay under the panel when it opened (windowglass.snapshot_behind)
        self._pictures = None  # (sheet size, deep, lens) made from it
        outer = QtWidgets.QVBoxLayout(self)
        outer.setContentsMargins(18, 8, 18, 26)  # room for the shadow
        self.sheet = _Sheet(self)
        shadow = QtWidgets.QGraphicsDropShadowEffect(self.sheet)
        shadow.setBlurRadius(34)
        shadow.setOffset(0, 10)
        shadow.setColor(QtGui.QColor(0, 0, 0, 70))
        self.sheet.setGraphicsEffect(shadow)
        outer.addWidget(self.sheet)
        v = QtWidgets.QVBoxLayout(self.sheet)
        v.setContentsMargins(14, 14, 14, 10)
        v.setSpacing(12)
        self.search = QtWidgets.QLineEdit(placeholderText="Search commands…")
        self.search.setObjectName("MenuSearch")
        self.search.setClearButtonEnabled(True)
        self.search.setMinimumHeight(36)
        self._search_icon = self.search.addAction(QtGui.QIcon(), QtWidgets.QLineEdit.LeadingPosition)
        self.search.textChanged.connect(self._search_changed)
        self.search.installEventFilter(self)
        v.addWidget(self.search)
        body = QtWidgets.QHBoxLayout()
        body.setSpacing(18)
        self.side = QtWidgets.QWidget(self.sheet)
        self.side.setFixedWidth(150)
        self.side_lay = QtWidgets.QVBoxLayout(self.side)
        self.side_lay.setContentsMargins(0, 0, 0, 0)
        self.side_lay.setSpacing(2)
        body.addWidget(self.side)
        self.scroll = QtWidgets.QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        self.scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        # The scroll area holds every list built since the panel opened, one showing: a section pointed at again is
        # shown, not built again (building ~30 rows per hover made the menu lag). popup() reads the menu afresh.
        self.holder = QtWidgets.QWidget()
        self.holder_lay = QtWidgets.QVBoxLayout(self.holder)
        self.holder_lay.setContentsMargins(0, 0, 0, 0)
        self.holder_lay.setSpacing(0)
        self.scroll.setWidget(self.holder)
        self._pages: dict = {}  # section index or "search" -> (page, its layout, its rows)
        self.page, self.page_lay = self._new_page("search")
        for w in (self.scroll, self.scroll.viewport(), self.holder):
            w.setAutoFillBackground(False)
        self.scroll.setStyleSheet("QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }")
        body.addWidget(self.scroll, 1)
        v.addLayout(body, 1)
        self.footer = QtWidgets.QLabel("↑ ↓ choose   ·   Enter run   ·   Esc close")
        self.footer.setAlignment(Qt.AlignCenter)
        v.addWidget(self.footer)
        self.resize(720, 520)
        self.set_theme("light")

    # ------------------------------------------------------------------ look
    def set_theme(self, name: str) -> None:
        self.colours = dict(th.palette(name))
        c = self.colours
        self.search.setStyleSheet(
            f"QLineEdit#MenuSearch {{ background: {c['glass_strong']}; color: {c['text']}; "
            f"border: 1px solid {c['glass_line']};"
            f" border-radius: 10px; padding: 0 10px 0 4px; font-size: 14px; }}"
            f"QLineEdit#MenuSearch:focus {{ border: 1.5px solid {c['accent']}; }}")
        self._search_icon.setIcon(th.icon("search", c["muted"], 16))
        self.footer.setStyleSheet(f"color: {c['muted']}; font-size: 11px; background: transparent;")
        self.update()

    # ------------------------------------------------------------------ opening
    def popup(self, anchor: QtWidgets.QWidget, text: str = "") -> None:
        """Open under *anchor* (left edges lined up), on the last used section, with the search box ready."""
        self.sections = read_menu(self.menu)
        if getattr(self, "arrange", None) is not None:
            self.sections = self.arrange(self.sections)
        self.resize(720, max(520, 132 + 38 * len(self.sections)))  # every section's name shows
        self._drop_pages()
        self.current = min(self.current, max(len(self.sections) - 1, 0))
        self._build_side()
        self.search.blockSignals(True)
        self.search.setText(text)
        self.search.blockSignals(False)
        if text:
            self._search_changed(text)
        else:
            self.show_section(self.current, force=True)
        m = self.layout().contentsMargins()
        at = anchor.mapToGlobal(QtCore.QPoint(0, anchor.height() + 4)) - QtCore.QPoint(m.left(), m.top())
        screen = (anchor.screen() or QtGui.QGuiApplication.primaryScreen()).availableGeometry()
        at.setX(max(screen.left(), min(at.x(), screen.right() - self.width())))
        at.setY(max(screen.top(), min(at.y(), screen.bottom() - self.height())))
        self.move(at)
        self._take_behind()
        self.setWindowOpacity(1.0)
        self.show()
        self.raise_()
        self.activateWindow()
        self.search.setFocus(Qt.PopupFocusReason)
        if motion.enabled():
            motion.animate(self, b"windowOpacity", 1.0, ms=160, start=0.0)

    def _take_behind(self):
        from .windowglass import snapshot_behind

        self._pictures = None
        try:
            name = th.current_theme()
            owner = self.parentWidget().window() if self.parentWidget() is not None else None
            self._behind = snapshot_behind(self, name, owner)
        except RuntimeError:
            self._behind = None

    def glass_pictures(self):
        """(deep, lens) for the sheet's liquid glass, made once per opening; (None, None) gives solid glass."""
        if self._behind is None:
            return None, None
        size = self.sheet.size()
        if self._pictures is None or self._pictures[0] != size:
            dpr = self._behind.devicePixelRatio()
            g = self.sheet.geometry()
            part = self._behind.copy(QtCore.QRect(round(g.x() * dpr), round(g.y() * dpr), round(g.width() * dpr),
                                                  round(g.height() * dpr)))
            light = th.qcolor(self.colours["backdrop"]).lightness() > 128
            deep, lens, _lum = liquid_pictures(part, 22, light)
            self._pictures = (size, deep, lens)
        return self._pictures[1], self._pictures[2]

    def hideEvent(self, e):
        self.closed_at = time.monotonic()
        super().hideEvent(e)

    def recently_closed(self, within: float = 0.3) -> bool:
        """True just after the panel closed (so the ☰ click that closed it doesn't open it again)."""
        return time.monotonic() - self.closed_at < within

    def _build_side(self):
        while self.side_lay.count():
            w = self.side_lay.takeAt(0).widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
        self.section_buttons = []
        for i, s in enumerate(self.sections):
            b = _SectionButton(self, i, s)
            self.side_lay.addWidget(b)
            self.section_buttons.append(b)
        self.side_lay.addStretch(1)

    # ------------------------------------------------------------------ pages
    def _new_page(self, key):
        page = QtWidgets.QWidget(self.holder)
        page.setAutoFillBackground(False)
        lay = QtWidgets.QVBoxLayout(page)
        lay.setContentsMargins(0, 0, 6, 0)
        lay.setSpacing(1)
        page.hide()
        self.holder_lay.addWidget(page)
        self._pages[key] = (page, lay, [])
        return page, lay

    def _turn_to(self, key) -> bool:
        """Show the list kept under *key* and put the others away; False when there is none yet."""
        if key not in self._pages:
            return False
        self.set_hot(None)
        page, lay, rows = self._pages[key]
        for other, _l, _r in self._pages.values():
            if other is not page and not other.isHidden():
                other.hide()
        self.page, self.page_lay, self.rows = page, lay, rows
        page.show()
        return True

    def _drop_pages(self) -> None:
        """Forget every list but the search one (popup() reads the menu afresh)."""
        for key in [k for k in self._pages if k != "search"]:
            page = self._pages.pop(key)[0]
            page.hide()
            self.holder_lay.removeWidget(page)
            page.setParent(None)
            page.deleteLater()

    def _clear_page(self):
        self.set_hot(None)
        self.rows.clear()

        def drop(w):  # gone at once (deleteLater alone would leave it showing until the event loop runs)
            w.hide()
            w.setParent(None)
            w.deleteLater()

        while self.page_lay.count():
            it = self.page_lay.takeAt(0)
            if it.widget() is not None:
                drop(it.widget())
            elif it.layout() is not None:
                lay = it.layout()
                while lay.count():
                    sub = lay.takeAt(0).widget()
                    if sub is not None:
                        drop(sub)

    def show_section(self, i: int, force: bool = False) -> None:
        if not self.sections:
            return
        i = max(0, min(i, len(self.sections) - 1))
        if i == self.current and not force and self.rows and not self.search.text():
            return
        self.current = i
        for b in getattr(self, "section_buttons", []):
            b.setChecked(b.index == i)
            b.update()
        if self._turn_to(i):  # built since the panel opened: just show it
            self._settle_page()
            self.scroll.verticalScrollBar().setValue(0)
            return
        self._new_page(i)
        self._turn_to(i)
        section = self.sections[i]
        quick = []
        if section.title.lower() == "file":
            by_text = {it.text: it for it in section.items}
            quick = [by_text[t] for t in QUICK if t in by_text]
        if len(quick) == len(QUICK):
            tiles = QtWidgets.QHBoxLayout()
            tiles.setSpacing(8)
            tiles.setContentsMargins(0, 0, 0, 8)
            for it in quick:
                tiles.addWidget(_Tile(self, it))
            self.page_lay.addLayout(tiles)
        skip = {id(it) for it in quick} if len(quick) == len(QUICK) else set()
        for kind, value in section.entries:
            if kind == "header":
                self.page_lay.addWidget(_Header(self, value))
            elif kind == "gap":
                self.page_lay.addSpacing(6)
            elif id(value) not in skip:
                self._add_row(Row(self, value))
        self.page_lay.addStretch(1)
        self._settle_page()
        self.scroll.verticalScrollBar().setValue(0)

    def _settle_page(self) -> None:
        """Lay the new list out now, at its full height. Left to Qt's queued layout pass, the next frame drew a long
        list squeezed into the old short list's height, its rows on top of each other."""
        for i in range(self.page_lay.count()):  # new rows would only show on Qt's next pass; till then the layout skips them
            it = self.page_lay.itemAt(i)
            subs = [it.widget()] if it.widget() is not None else [
                it.layout().itemAt(k).widget() for k in range(it.layout().count())] if it.layout() is not None else []
            for w in subs:
                if w is not None and not w.testAttribute(Qt.WA_WState_ExplicitShowHide):  # never one hidden on purpose
                    w.show()
        self.page_lay.activate()
        self.holder_lay.activate()
        view = self.scroll.viewport()
        self.holder.resize(view.width(), max(view.height(), self.holder_lay.totalSizeHint().height()))
        self.holder_lay.activate()

    def _add_row(self, row: Row):
        self.page_lay.addWidget(row)
        self.rows.append(row)

    def _search_changed(self, text: str):
        words = text.lower().split()
        if not words:
            self.show_section(self.current, force=True)
            return
        for b in getattr(self, "section_buttons", []):
            b.setChecked(False)
            b.update()
        self._turn_to("search")
        self._clear_page()
        found = []
        for s in self.sections:
            for it in s.items:
                hay = f"{it.text} {it.group} {it.section}".lower()
                if all(w in hay for w in words):
                    first = it.text.lower().startswith(words[0])
                    found.append((not first, not it.action.isEnabled(), it))
        for _a, _b, it in sorted(found, key=lambda f: (f[0], f[1])):
            self._add_row(Row(self, it, tag=" › ".join(p for p in (it.section, it.group) if p)))
        if not found:
            empty = QtWidgets.QLabel(f"No command matches “{text}”.")
            empty.setStyleSheet(f"color: {self.colours['muted']}; background: transparent; padding: 18px;")
            empty.setAlignment(Qt.AlignCenter)
            self.page_lay.addWidget(empty)
        self.page_lay.addStretch(1)
        self._settle_page()
        self.scroll.verticalScrollBar().setValue(0)
        self._move_hot(1, from_top=True)

    # ------------------------------------------------------------------ choosing and running
    def set_hot(self, row: Row | None) -> None:
        if row is self.hot:
            return
        for r in (self.hot, row):
            if r is not None:
                r.hot = r is row
                r.update()
        self.hot = row
        if row is not None:
            self.scroll.ensureWidgetVisible(row, 0, 4)

    def _move_hot(self, step: int, from_top: bool = False) -> None:
        live = [r for r in self.rows if r.item.action.isEnabled()]
        if not live:
            self.set_hot(None)
            return
        if from_top or self.hot not in live:
            self.set_hot(live[0] if step > 0 else live[-1])
            return
        self.set_hot(live[(live.index(self.hot) + step) % len(live)])

    def run(self, item: Item) -> None:
        act = item.action
        if not act.isEnabled():
            return
        if act.isCheckable() and not item.exclusive:  # a switch: flip it and stay open
            act.trigger()
            for r in self.rows:
                r.update()
            return
        self.hide()
        QtCore.QTimer.singleShot(0, act.trigger)  # after the panel is gone (dialogs open on top of the window)

    def eventFilter(self, obj, e):
        if obj is self.search and e.type() == QtCore.QEvent.KeyPress:
            key = e.key()
            if key in (Qt.Key_Down, Qt.Key_Up):
                self._move_hot(1 if key == Qt.Key_Down else -1)
                return True
            if key in (Qt.Key_Return, Qt.Key_Enter):
                if self.hot is None:
                    self._move_hot(1, from_top=True)
                if self.hot is not None:
                    self.run(self.hot.item)
                return True
            if key == Qt.Key_Escape:
                if self.search.text():
                    self.search.clear()
                else:
                    self.hide()
                return True
            if not self.search.text() and key in (Qt.Key_Tab, Qt.Key_Backtab, Qt.Key_Left, Qt.Key_Right):
                step = -1 if key in (Qt.Key_Backtab, Qt.Key_Left) else 1
                self.show_section((self.current + step) % max(len(self.sections), 1))
                return True
        return super().eventFilter(obj, e)

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.hide()
            return
        super().keyPressEvent(e)
