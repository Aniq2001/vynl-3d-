"""The Materials panel's "Free materials (ambientCG)" list: a search box, tiles with ambientCG's pictures, and the
credit. A click downloads the material's colour map once (kept in a folder, so the next click needs no internet)
and hands it to *use(title, picture, (width, height) metres)*: the window makes it the Paint Bucket's material."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import ambientcg as acg


class AmbientCGBox(QtWidgets.QGroupBox):
    """*fetcher*: get(url, done(data, offline)) (ui.mappicker.NetworkFetcher in the app); *folder*: where colour
    maps are kept; *use*: called with (title, picture, size in metres) when one is picked."""

    def __init__(self, fetcher, folder, use, parent=None):
        super().__init__("Free materials (ambientCG)", parent)
        self.setObjectName("AmbientCGBox")
        self.fetcher = fetcher
        self.folder = Path(folder)
        self.use = use
        self._found: dict = {}
        v = QtWidgets.QVBoxLayout(self)
        row = QtWidgets.QHBoxLayout()
        self.search_edit = QtWidgets.QLineEdit()
        self.search_edit.setPlaceholderText("Search: brick, planks, tiles, concrete, roof…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.returnPressed.connect(self.search)
        row.addWidget(self.search_edit, 1)
        self.search_btn = QtWidgets.QPushButton("Search")
        self.search_btn.setAutoDefault(False)
        self.search_btn.clicked.connect(self.search)
        row.addWidget(self.search_btn)
        v.addLayout(row)
        self.list = QtWidgets.QListWidget()
        self.list.setObjectName("AmbientCGList")
        self.list.setViewMode(QtWidgets.QListView.IconMode)
        self.list.setIconSize(QtCore.QSize(56, 56))
        self.list.setGridSize(QtCore.QSize(88, 86))
        self.list.setResizeMode(QtWidgets.QListView.Adjust)
        self.list.setMovement(QtWidgets.QListView.Static)
        self.list.setWordWrap(True)
        self.list.setMinimumHeight(120)
        self.list.itemClicked.connect(self._clicked)
        v.addWidget(self.list)
        self.status = QtWidgets.QLabel("Search ambientCG's free materials: a click paints with the real thing.")
        self.status.setWordWrap(True)
        self.status.setProperty("muted", True)
        v.addWidget(self.status)
        self.credit = QtWidgets.QLabel(f'<a href="https://ambientcg.com">{acg.CREDIT}</a>')
        self.credit.setOpenExternalLinks(True)
        self.credit.setProperty("muted", True)
        v.addWidget(self.credit)

    # ------------------------------------------------------------------ searching
    def search(self):
        q = self.search_edit.text().strip()
        if not q:
            self.status.setText("Type what you look for: brick, planks, tiles, concrete, roof…")
            return
        self.status.setText(f"Searching ambientCG for “{q}”…")
        self.fetcher.get(acg.search_url(q), lambda data, offline, q=q: self._found_some(q, data, offline))

    def _found_some(self, q, data, offline):
        if data is None:
            self.status.setText("No internet: ambientCG can't be searched now. Materials you used before still "
                                "work." if offline else f"ambientCG did not answer for “{q}”: try again later.")
            return
        found = acg.parse_assets(data)
        self.list.clear()
        self._found = {m.id: m for m in found}
        blank = QtGui.QPixmap(56, 56)
        blank.fill(QtGui.QColor(200, 200, 200))
        for m in found:
            item = QtWidgets.QListWidgetItem(QtGui.QIcon(blank), m.title)
            item.setData(Qt.UserRole, m.id)
            item.setToolTip(f"{m.title} · {m.size_m[0]:g} × {m.size_m[1]:g} m · " + ", ".join(m.tags[:6]))
            self.list.addItem(item)
            if m.thumb_url:
                self.fetcher.get(m.thumb_url, lambda d, _off, item=item: self._thumb(item, d))
        self.status.setText(f"{len(found)} material{'s' if len(found) != 1 else ''} for “{q}”: click one to paint "
                            "with it." if found else f"Nothing found for “{q}”.")

    def _thumb(self, item, data):
        pm = QtGui.QPixmap()
        if data is not None and pm.loadFromData(bytes(data)):
            try:
                item.setIcon(QtGui.QIcon(pm))
            except RuntimeError:  # a new search cleared the list meanwhile
                pass

    def shown(self) -> list:
        return [self.list.item(i).data(Qt.UserRole) for i in range(self.list.count())]

    # ------------------------------------------------------------------ picking
    def _kept(self, m) -> Path:
        return self.folder / f"{m.id}.jpg"

    def _clicked(self, item):
        m = self._found.get(item.data(Qt.UserRole)) if item is not None else None
        if m is not None:
            self.pick(m)

    def pick(self, m: acg.Material):
        """Use material *m*: its colour map from the folder, or downloaded once (the zip is not kept)."""
        path = self._kept(m)
        if path.is_file():
            try:
                self._use(m, acg.color_image(path.read_bytes()))
                return
            except ValueError:
                path.unlink(missing_ok=True)
        if m.zip_size > acg.MAX_ZIP:
            self.status.setText(f"{m.title} is too big to download here ({m.zip_size / 2 ** 20:.0f} MB).")
            return
        mb = f" ({m.zip_size / 2 ** 20:.1f} MB)" if m.zip_size else ""
        self.status.setText(f"Downloading {m.title}{mb}…")
        self.fetcher.get(m.zip_url, lambda data, offline, m=m: self._downloaded(m, data, offline))

    def _downloaded(self, m, data, offline):
        if data is None:
            self.status.setText(f"{m.title} could not be downloaded" + (": no internet." if offline else "."))
            return
        try:
            blob = acg.color_bytes(data)
            img = acg.color_image(blob)
        except ValueError as e:
            self.status.setText(f"{m.title} can't be used: {e}.")
            return
        self._keep(m, blob, img)
        self._use(m, img)

    def _keep(self, m, blob, img):
        from PIL import Image

        path = self._kept(m)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            part = path.with_name(path.name + ".part")
            if blob[:3] == b"\xff\xd8\xff":
                part.write_bytes(blob)
            else:
                Image.fromarray(img).save(part, format="JPEG", quality=92)
            part.replace(path)
        except OSError:
            pass  # not kept: the next click downloads it again

    def _use(self, m, img):
        self.status.setText(f"Painting with {m.title} ({m.size_m[0]:g} × {m.size_m[1]:g} m): click a wall or roof.")
        self.use(m.title, img, m.size_m)
