"""The Community kind of the Designs panel: presets other SketchMapper users shared
(community.py). A tile per preset (its picture, name and author); click one to download it once and place it like
a built-in design. Each tile's ⋯ menu: About (description, author, licence), Remove download and Report…. Refresh fetches the
list again; Share sends the selection. Offline, only what was downloaded is shown. No network here: the main window
(ui/communitytools.py) feeds it."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

COLUMNS = 3
ICON = 52
KIND_WORDS = {"design": "Design", "component": "Component", "material": "Material", "theme": "Theme"}


def about_text(entry) -> str:
    """What the tile's About says: name, kind, category, author, description and the licence."""
    kind = KIND_WORDS.get(entry.kind, entry.kind)
    lines = [f"{entry.name} · {kind} · {entry.category}", f"by {entry.author or 'someone who left no name'}"]
    local = getattr(entry, "local", "")
    if local == "pending":
        lines.append("Status: sent, and being checked (until then only this PC shows it).")
    elif local == "local":
        lines.append("Status: saved in Community on this PC (online sharing is not set up yet).")
    if entry.description:
        lines += ["", entry.description]
    if entry.tags:
        lines += ["", "Tags: " + ", ".join(entry.tags)]
    lines += ["", "Licence: CC0 1.0 (public domain): use it for anything, no need to ask or credit."]
    return "\n".join(lines)


class CommunityTile(QtWidgets.QWidget):
    """A preset's tile: the picture and name (click it to place it) and a small ⋯ menu."""

    def __init__(self, entry, parent=None):
        super().__init__(parent)
        self.entry = entry
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.button = QtWidgets.QToolButton()
        self.button.setObjectName("DesignTile")
        self.button.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.button.setIconSize(QtCore.QSize(ICON, ICON))
        self.button.setAutoRaise(True)
        self.button.setCursor(Qt.PointingHandCursor)
        self.button.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Fixed)  # width: the grid's
        self.button.setMinimumWidth(ICON + 12)
        local = getattr(entry, "local", "")
        extra = " (being checked)" if local == "pending" else " (saved on this PC)" if local == "local" else ""
        self.button.setToolTip(f"{entry.name} by {entry.author or '?'}{extra}: click it, then click where it goes")
        lay.addWidget(self.button)
        self.more = QtWidgets.QToolButton(self.button)
        self.more.setObjectName("CommunityTileMore")
        self.more.setText("⋯")
        self.more.setAutoRaise(True)
        self.more.setCursor(Qt.PointingHandCursor)
        self.more.setPopupMode(QtWidgets.QToolButton.InstantPopup)
        self.more.setToolTip("About this preset, or remove it from this PC" if local
                              else "About this preset, or remove its download")
        self.menu = QtWidgets.QMenu(self.more)
        self.about_act = self.menu.addAction("About")
        self.remove_act = self.menu.addAction("Remove from this PC" if local else "Remove download")
        self.remove_act.setEnabled(False)
        self.report_act = None if local else self.menu.addAction("Report…")
        self.more.setMenu(self.menu)
        self._note = ""
        self._show_text()

    def resizeEvent(self, e):
        super().resizeEvent(e)
        self.more.move(self.button.width() - self.more.sizeHint().width() - 1, 1)
        self._show_text()

    def _lines(self) -> list:
        local = getattr(self.entry, "local", "")
        if local == "pending":
            sub = "Being checked"
        elif local == "local":
            sub = "Shared on this PC"
        else:
            sub = f"by {self.entry.author}" if self.entry.author else ""
        return [t for t in (self.entry.name, self._note or sub) if t]

    def _show_text(self):
        """Each line shortened with … to the tile's width: a long name or author never widens the panel (the
        tooltip has them whole)."""
        fm = self.button.fontMetrics()
        w = max(self.button.width() - 18, ICON)  # the style's padding: else Qt elides mid-word too
        self.button.setText("\n".join(fm.elidedText(t, Qt.ElideRight, w) for t in self._lines()))

    def text(self) -> str:
        """The tile's words in full (the button may show them shortened)."""
        return "\n".join(self._lines())

    def click(self):
        self.button.click()

    def set_picture(self, pixmap: QtGui.QPixmap):
        self.button.setIcon(QtGui.QIcon(pixmap))

    def has_picture(self) -> bool:
        return not self.button.icon().isNull()

    def set_note(self, text: str):
        """A word under the name instead of the author: "Downloading…", "Needs a newer SketchMapper" ..."""
        self._note = str(text or "")
        self._show_text()

    def note(self) -> str:
        return self._note

    def set_downloaded(self, yes: bool):
        self.remove_act.setEnabled(bool(yes))


class CommunityView(QtWidgets.QWidget):
    """The community's tiles, with a status line, Refresh, Share, and the About text of the last tile asked."""

    chosen = QtCore.Signal(object)  # the Entry clicked
    share_clicked = QtCore.Signal()
    refresh_clicked = QtCore.Signal()
    online_setup_clicked = QtCore.Signal()
    remove_clicked = QtCore.Signal(object)  # the Entry whose download goes
    report_clicked = QtCore.Signal(object)  # the Entry someone says should not be there

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("CommunityView")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        row = QtWidgets.QHBoxLayout()
        self.status = QtWidgets.QLabel("Looking for shared presets…")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        row.addWidget(self.status, 1)
        self.refresh_btn = QtWidgets.QToolButton()
        self.refresh_btn.setText("Refresh")
        self.refresh_btn.setToolTip("Fetch the list of shared presets again")
        self.refresh_btn.clicked.connect(self.refresh_clicked.emit)
        row.addWidget(self.refresh_btn)
        self.share_btn = QtWidgets.QToolButton()
        self.share_btn.setText("Share…")
        self.share_btn.setToolTip("Share what is selected with everyone (Anthony or Aniq looks at it first)")
        self.share_btn.clicked.connect(self.share_clicked.emit)
        row.addWidget(self.share_btn)
        self.online_btn = QtWidgets.QToolButton()
        self.online_btn.setText("Connect…")
        self.online_btn.setToolTip("Connect to an online community library or paste a team link")
        self.online_btn.clicked.connect(self.online_setup_clicked.emit)
        row.addWidget(self.online_btn)
        lay.addLayout(row)
        self.grid = QtWidgets.QGridLayout()
        self.grid.setContentsMargins(0, 0, 0, 0)
        self.grid.setSpacing(2)
        for c in range(COLUMNS):
            self.grid.setColumnStretch(c, 1)
        lay.addLayout(self.grid)
        self.about = QtWidgets.QLabel()
        self.about.setObjectName("CommunityAbout")
        self.about.setWordWrap(True)
        self.about.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self.about.hide()
        lay.addWidget(self.about)
        credit = QtWidgets.QLabel("Shared by SketchMapper users under CC0: free for any use.")
        credit.setWordWrap(True)
        credit.setProperty("muted", True)
        lay.addWidget(credit)
        self.tiles: dict = {}
        self._order: list = []
        self._filter = ""

    # ------------------------------------------------------------------ the tiles
    def show_entries(self, entries, status: str, downloaded=()):
        """Show *entries* (community.Entry); *status* "online" / "cached" / "offline" (then they are the
        downloaded ones); *downloaded*: ids kept on this computer."""
        for t in self.tiles.values():
            self.grid.removeWidget(t)
            t.deleteLater()
        self.tiles, self._order = {}, []
        have = set(downloaded)
        for e in entries:
            t = CommunityTile(e)
            t.button.clicked.connect(lambda _=False, e=e: self.chosen.emit(e))
            t.about_act.triggered.connect(lambda _=False, e=e: self.show_about(e))
            t.remove_act.triggered.connect(lambda _=False, e=e: self.remove_clicked.emit(e))
            if t.report_act is not None:
                t.report_act.triggered.connect(lambda _=False, e=e: self.report_clicked.emit(e))
            t.set_downloaded(e.id in have)
            self.tiles[e.id] = t
            self._order.append(e.id)
        n = len(entries)
        local_n = sum(1 for e in entries if getattr(e, "local", ""))
        remote_n = n - local_n
        if status == "offline":
            if not n:
                self.status.setText("No internet: nothing downloaded yet. Refresh when you are online.")
            elif local_n == n:
                self.status.setText(f"No internet: showing {n} preset{'s' if n != 1 else ''} saved on this PC.")
            else:
                self.status.setText(f"No internet: showing the {n} preset{'s' if n != 1 else ''} you downloaded.")
        elif status == "unavailable":
            if not n:
                self.status.setText("Online community library isn't reachable right now. Select a model and press "
                                    "Share… to add one on this PC, or click Connect… to change libraries.")
            elif local_n == n:
                self.status.setText(f"Online community library isn't reachable right now — showing {n} "
                                    f"preset{'s' if n != 1 else ''} you shared on this PC.")
            else:
                self.status.setText(f"Online community library isn't reachable right now — showing {n} "
                                    f"preset{'s' if n != 1 else ''} saved on this PC.")
        elif n:
            if local_n and remote_n:
                self.status.setText(f"{n} presets ({remote_n} community, {local_n} shared on this PC).")
            elif local_n:
                self.status.setText(f"{n} preset{'s' if n != 1 else ''} shared on this PC.")
            else:
                self.status.setText(f"{n} preset{'s' if n != 1 else ''} shared by SketchMapper users.")
        else:
            self.status.setText("Nothing shared yet: select something you made and press Share.")
        self._lay_out()

    def _matches(self, e) -> bool:
        words = self._filter.lower().split()
        hay = " ".join([e.name, e.category, e.author, e.kind, e.description, *e.tags]).lower()
        return all(w in hay or (w.endswith("s") and w[:-1] in hay) for w in words)

    def _lay_out(self):
        for t in self.tiles.values():
            self.grid.removeWidget(t)
            t.hide()
        shown = [i for i in self._order if self._matches(self.tiles[i].entry)]
        for k, i in enumerate(shown):
            self.grid.addWidget(self.tiles[i], k // COLUMNS, k % COLUMNS)
            self.tiles[i].show()

    def filter(self, text: str):
        """Show the tiles whose name, category, author, tags or description have every word of *text*."""
        self._filter = str(text or "")
        self._lay_out()

    def shown(self) -> list:
        """Ids of the tiles on show, in order."""
        return [i for i in self._order if not self.tiles[i].isHidden()]

    def set_picture(self, eid: str, pixmap: QtGui.QPixmap):
        if eid in self.tiles:
            self.tiles[eid].set_picture(pixmap)

    def set_note(self, eid: str, text: str):
        if eid in self.tiles:
            self.tiles[eid].set_note(text)

    def set_downloaded(self, eid: str, yes: bool):
        if eid in self.tiles:
            self.tiles[eid].set_downloaded(yes)

    def show_about(self, entry):
        self.about.setText(about_text(entry))
        self.about.show()
