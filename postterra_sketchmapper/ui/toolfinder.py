"""The top bar's "Find a tool…" box, just left of the panel buttons. Type a few words and every tool, camera tool, side
panel and ☰ command that has them all is listed under the box: its icon, its name, where it lives (Tools, View ›
Camera, Panel…) and its key. Enter runs the first one (↑ ↓ choose another), a click runs a row, Esc clears the box.

Words may come in any order. A command whose name has them comes before one that has some only in its tooltip, so
"door" still finds Designs… by its description. The list is a popup that never takes the keyboard: the keys stay in
the box, and once a command runs they go back to the 3D view."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from . import theme as th
from .menupanel import plain, read_menu

MAX_ROWS = 8
ROW_HEIGHT = 30
WHERE_ROLE = Qt.UserRole  # where the command lives ("Tools", "View › Camera", "Panel")
KEY_ROLE = Qt.UserRole + 1  # its shortcut, as the user sees it ("" when it has none)


@dataclass
class Entry:
    action: QtGui.QAction
    name: str
    where: str
    tip: str


def _tip(act: QtGui.QAction) -> str:
    tip = act.toolTip() or ""
    return "" if plain(tip) == plain(act.text()) else tip


def collect(menu: QtWidgets.QMenu, extras) -> list[Entry]:
    """Every command of *menu* (where: its section, or "Section › submenu"), then *extras*, (action, where) pairs for
    what is not in the menu (Shapes, the Sun, the side panels). Each action once, the first place it is found."""
    out, seen = [], set()

    def add(act, where):
        name = plain(act.text()).strip()
        if not name or act in seen:
            return
        seen.add(act)
        out.append(Entry(act, name, where, _tip(act)))

    for section in read_menu(menu):
        for item in section.items:
            add(item.action, f"{section.title} › {item.group}" if item.group else section.title)
    for act, where in extras:
        add(act, where)
    return out


def rank(entries: list[Entry], query: str) -> list[Entry]:
    """The entries that have every word of *query* (in any order), best first: a name that starts with the query,
    then names that have every word, then those with some words only in the tooltip; ties keep the menu's order."""
    words = plain(query).lower().split()
    if not words:
        return []
    whole = " ".join(words)
    scored = []
    for i, e in enumerate(entries):
        name = e.name.lower()
        hay = f"{name} {e.tip.lower()}"
        if not all(w in hay for w in words):
            continue
        if name.startswith(whole):
            score = 0
        elif all(w in name for w in words):
            score = 1
        else:
            score = 2
        scored.append((score, i, e))
    return [e for _s, _i, e in sorted(scored, key=lambda t: (t[0], t[1]))]


class _RowPainter(QtWidgets.QStyledItemDelegate):
    """One result: icon, name, where it lives (muted) and its key at the right; the chosen row on a soft accent."""

    def __init__(self, box: "FindBox"):
        super().__init__(box)
        self.box = box

    def sizeHint(self, option, index) -> QtCore.QSize:
        return QtCore.QSize(option.rect.width(), ROW_HEIGHT)

    def paint(self, qp: QtGui.QPainter, option, index) -> None:
        c = self.box.colours
        r = QtCore.QRectF(option.rect).adjusted(2, 1, -2, -1)
        enabled = bool(index.flags() & Qt.ItemIsEnabled)
        qp.save()
        qp.setRenderHint(QtGui.QPainter.Antialiasing)
        if enabled and option.state & QtWidgets.QStyle.State_Selected or (
                enabled and index.row() == self.box.current_row()):
            qp.setPen(Qt.NoPen)
            qp.setBrush(QtGui.QColor(c["accent_soft"]))
            qp.drawRoundedRect(r, 8, 8)
        x = r.left() + 8
        ico = index.data(Qt.DecorationRole)
        if isinstance(ico, QtGui.QIcon) and not ico.isNull():
            mode = QtGui.QIcon.Normal if enabled else QtGui.QIcon.Disabled
            ico.paint(qp, QtCore.QRect(int(x), int(r.center().y() - 8), 16, 16), Qt.AlignCenter, mode)
        x += 24
        font = QtGui.QFont(option.font)
        qp.setFont(font)
        fm = QtGui.QFontMetricsF(font)
        key = index.data(KEY_ROLE) or ""
        key_w = fm.horizontalAdvance(key) + 10 if key else 0
        right = r.right() - 8 - key_w
        name = index.data(Qt.DisplayRole) or ""
        where = index.data(WHERE_ROLE) or ""
        text_c = QtGui.QColor(c["text"] if enabled else c["muted"])
        muted = QtGui.QColor(c["muted"])
        name_w = min(fm.horizontalAdvance(name), max(0.0, right - x))
        qp.setPen(text_c)
        qp.drawText(QtCore.QRectF(x, r.top(), name_w + 1, r.height()), Qt.AlignVCenter | Qt.AlignLeft,
                    fm.elidedText(name, Qt.ElideRight, name_w + 1))
        if where and right - (x + name_w + 10) > 20:
            qp.setPen(muted)
            room = right - (x + name_w + 10)
            qp.drawText(QtCore.QRectF(x + name_w + 10, r.top(), room, r.height()), Qt.AlignVCenter | Qt.AlignLeft,
                        fm.elidedText(where, Qt.ElideRight, room))
        if key:
            qp.setPen(muted)
            qp.drawText(QtCore.QRectF(r.right() - 8 - key_w, r.top(), key_w, r.height()),
                        Qt.AlignVCenter | Qt.AlignRight, key)
        qp.restore()


class FindBox(QtWidgets.QLineEdit):
    """The "Find a tool…" box and its results popup (see the module's docstring)."""

    ran = QtCore.Signal(object)  # the QAction that was run

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("FindBox")
        self.setPlaceholderText("Find a tool…")
        self.setToolTip("Find a tool or command: type a few words, Enter runs the first match  (Ctrl+K)")
        self.setClearButtonEnabled(True)
        self.setMinimumWidth(140)
        self.setMaximumWidth(220)
        self.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        self._search_icon = self.addAction(QtGui.QIcon(), QtWidgets.QLineEdit.LeadingPosition)
        self._source: Callable[[], list[Entry]] = lambda: []
        self._leave_to = None
        self._results: list[Entry] = []
        self.colours = th.palette("light")
        # the popup: a window of its own (it may reach past the top bar) that never takes the keyboard from the box
        self.popup = QtWidgets.QWidget(self, Qt.Tool | Qt.FramelessWindowHint | Qt.WindowDoesNotAcceptFocus)
        self.popup.setObjectName("FindPopup")
        self.popup.setAttribute(Qt.WA_ShowWithoutActivating)
        self.popup.setAttribute(Qt.WA_TranslucentBackground)  # the card's rounded corners show what is behind
        outer = QtWidgets.QVBoxLayout(self.popup)
        outer.setContentsMargins(0, 0, 0, 0)
        self._card = QtWidgets.QFrame(self.popup)
        self._card.setObjectName("FindCard")
        outer.addWidget(self._card)
        inner = QtWidgets.QVBoxLayout(self._card)
        inner.setContentsMargins(6, 6, 6, 6)
        self._list = QtWidgets.QListWidget(self._card)
        self._list.setFocusPolicy(Qt.NoFocus)
        self._list.setUniformItemSizes(True)
        self._list.setMouseTracking(True)
        self._list.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._list.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self._list.setItemDelegate(_RowPainter(self))
        self._list.itemEntered.connect(self._hovered)
        self._list.itemClicked.connect(lambda item: self._run(self._list.row(item)))
        inner.addWidget(self._list)
        self.textChanged.connect(self._search)
        self.set_theme("light")

    # ------------------------------------------------------------------ set up

    def set_source(self, fn: Callable[[], list[Entry]]) -> None:
        """Where the commands come from: called at each search, so new or renamed commands are found too."""
        self._source = fn

    def set_leave_to(self, widget: QtWidgets.QWidget) -> None:
        """Who gets the keys back after a command runs or Esc (the 3D view)."""
        self._leave_to = widget

    def set_theme(self, name: str) -> None:
        c = self.colours = th.palette(name)
        self._search_icon.setIcon(th.icon("search", c["muted"], 16))
        self.popup.setStyleSheet(
            f"QFrame#FindCard {{ background: {c['panel']}; border: 1px solid {c['line']}; border-radius: 12px; }}"
            f" QListWidget {{ background: transparent; border: none; outline: 0; color: {c['text']}; }}")
        self._list.viewport().update()

    # ------------------------------------------------------------------ what it shows

    def entries(self) -> list[Entry]:
        return list(self._source())

    def results(self) -> list[Entry]:
        return list(self._results)

    def current_row(self) -> int:
        return self._list.currentRow()

    def popup_list(self) -> QtWidgets.QListWidget:
        return self._list

    def _search(self, text: str) -> None:
        self._list.clear()
        self._results = rank(self.entries(), text)[:MAX_ROWS] if text.strip() else []
        if not text.strip():
            self.popup.hide()
            return
        for e in self._results:
            item = QtWidgets.QListWidgetItem(e.action.icon(), e.name)
            item.setData(WHERE_ROLE, e.where)
            item.setData(KEY_ROLE, e.action.shortcut().toString(QtGui.QKeySequence.NativeText))
            item.setToolTip(e.tip)
            if not e.action.isEnabled():
                item.setFlags(Qt.NoItemFlags)  # shown greyed: it can't be run now
            self._list.addItem(item)
        if not self._results:
            item = QtWidgets.QListWidgetItem(f"Nothing called “{text.strip()}”")
            item.setFlags(Qt.NoItemFlags)
            self._list.addItem(item)
        self._list.setCurrentRow(self._step(-1, 1))
        self._show_popup()

    def _show_popup(self) -> None:
        rows = max(1, self._list.count())
        width = max(self.width(), 360)
        self._list.setFixedHeight(rows * ROW_HEIGHT + 2)
        self.popup.setFixedSize(width, rows * ROW_HEIGHT + 2 + 14)
        right = self.mapToGlobal(QtCore.QPoint(self.width(), self.height() + 4))
        x = right.x() - width  # the box sits at the right of the top bar: the list opens to its left
        screen = self.screen().availableGeometry() if self.screen() else None
        if screen is not None:
            x = max(screen.left(), min(x, screen.right() - width))
        self.popup.move(x, right.y())
        self.popup.show()
        self.popup.raise_()

    def _step(self, row: int, direction: int) -> int:
        """The next row that can be run from *row* in *direction* (or *row* if there is none)."""
        r = row + direction
        while 0 <= r < self._list.count():
            if self._list.item(r).flags() & Qt.ItemIsEnabled:
                return r
            r += direction
        return row

    def _hovered(self, item) -> None:
        if item.flags() & Qt.ItemIsEnabled:
            self._list.setCurrentItem(item)

    # ------------------------------------------------------------------ keys

    def event(self, e) -> bool:
        # Enter, Esc and the arrows belong to the box while it has the keys, not to the window's shortcuts
        # (Enter finishes a polygon, Esc cancels a tool)
        if e.type() == QtCore.QEvent.ShortcutOverride and e.key() in (
                Qt.Key_Return, Qt.Key_Enter, Qt.Key_Escape, Qt.Key_Up, Qt.Key_Down):
            e.accept()
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        key = e.key()
        if key in (Qt.Key_Down, Qt.Key_Up):
            if self.text().strip() and not self.popup.isVisible():
                self._search(self.text())
            self._list.setCurrentRow(self._step(self._list.currentRow(), 1 if key == Qt.Key_Down else -1))
            self._list.viewport().update()
            return
        if key in (Qt.Key_Return, Qt.Key_Enter):
            if self.text().strip() and not self.popup.isVisible():
                self._search(self.text())  # show what Enter would run before running anything
                return
            self._run(self._list.currentRow())
            return
        if key == Qt.Key_Escape:
            self.clear()
            self.popup.hide()
            self._leave()
            return
        super().keyPressEvent(e)

    def _run(self, row: int) -> None:
        if not 0 <= row < len(self._results):
            return
        entry = self._results[row]
        if not entry.action.isEnabled():
            return
        self.clear()
        self.popup.hide()
        self._leave()
        entry.action.trigger()
        self.ran.emit(entry.action)

    def _leave(self) -> None:
        if self._leave_to is not None:
            self._leave_to.setFocus(Qt.OtherFocusReason)
        else:
            self.clearFocus()

    def focusInEvent(self, e) -> None:
        super().focusInEvent(e)
        if self.text().strip():  # back in the box with words in it (Ctrl+K): show their matches again
            self._search(self.text())

    def focusOutEvent(self, e) -> None:
        super().focusOutEvent(e)
        self.popup.hide()

    def hideEvent(self, e) -> None:
        super().hideEvent(e)
        self.popup.hide()
