"""The sticker library on the Stickers step: search, category chips, a grid of tiles, Upload image, Add text and
the paste box (a picture copied anywhere becomes a sticker)."""
from __future__ import annotations

import math

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..library import CATEGORIES, LibraryItem, StickerLibrary
from . import theme as th
from .paste_image import picture_from
from .widgets import Segmented

CHIPS = ("All", *CATEGORIES)
SLIDER_MIN, SLIDER_MAX, SLIDER_STEPS = 0.1, 50.0, 1000  # the paste preview's Size slider, in metres
PREVIEW = 64  # the paste preview's picture, in pixels
COLUMNS = 3
MAX_ROWS = 3  # taller libraries scroll


def _qimage(img: np.ndarray) -> QtGui.QImage:
    img = np.ascontiguousarray(img)
    if img.ndim == 2:
        img = np.ascontiguousarray(np.dstack([img] * 3))
    h, w = img.shape[:2]
    if img.shape[2] == 3:
        img = np.ascontiguousarray(np.dstack([img, np.full((h, w), 255, np.uint8)]))
    return QtGui.QImage(img.data, w, h, 4 * w, QtGui.QImage.Format_RGBA8888).copy()


def tile_pixmap(img: np.ndarray, size: int = 96) -> QtGui.QPixmap:
    """A square tile: the sticker fitted inside, on its own edge colour when that is solid (so a sign fills the
    tile), otherwise on dark grey (so white text on a clear background still shows)."""
    corners = img[[0, 0, -1, -1], [0, -1, 0, -1]] if img.ndim == 3 else None
    solid = (corners is not None and img.shape[2] == 4 and corners[:, 3].min() > 250
             and np.ptp(corners[:, :3].astype(int), axis=0).max() < 12)
    bg = QtGui.QColor(*map(int, corners[0, :3])) if solid else QtGui.QColor("#555a62")
    canvas = QtGui.QPixmap(size, size)
    canvas.fill(Qt.transparent)
    p = QtGui.QPainter(canvas)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
    path = QtGui.QPainterPath()
    path.addRoundedRect(QtCore.QRectF(0, 0, size, size), size * 0.09, size * 0.09)
    p.setClipPath(path)
    p.fillRect(canvas.rect(), bg)
    pm = QtGui.QPixmap.fromImage(_qimage(img))
    inner = int(size * (0.86 if solid else 0.8))
    pm = pm.scaled(inner, inner, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    p.drawPixmap((size - pm.width()) // 2, (size - pm.height()) // 2, pm)
    p.end()
    return canvas


def slider_width(pos: int) -> float:
    """The sticker width (m) at Size slider position *pos*: 0.1 m to 50 m, the small sizes getting most of the
    travel (each step is the same share bigger)."""
    return SLIDER_MIN * (SLIDER_MAX / SLIDER_MIN) ** (pos / SLIDER_STEPS)


def slider_pos(width: float) -> int:
    """The Size slider position for *width* (m); widths past either end sit at that end."""
    if width <= SLIDER_MIN:
        return 0
    if width >= SLIDER_MAX:
        return SLIDER_STEPS
    return int(round(SLIDER_STEPS * math.log(width / SLIDER_MIN) / math.log(SLIDER_MAX / SLIDER_MIN)))


class ElidedLabel(QtWidgets.QLabel):
    """One line of text cut short with "…" when it doesn't fit (the whole text in its tooltip): a long name, such as a
    copied file's, never widens the panel."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._full = ""
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)

    def set_full_text(self, text: str) -> None:
        self._full = text
        self.setToolTip(text)
        self._elide()

    def full_text(self) -> str:
        return self._full

    def resizeEvent(self, e) -> None:
        super().resizeEvent(e)
        self._elide()

    def _elide(self) -> None:
        self.setText(self.fontMetrics().elidedText(self._full, Qt.ElideMiddle, max(self.width(), 24)))


class PasteBox(QtWidgets.QFrame):
    """A dashed box under Upload image / Add text: a picture copied anywhere (a browser's Copy image, a screenshot,
    a picture file copied in File Explorer) is pasted here with Ctrl+V, right-click > Paste or the Paste button. When
    there is no picture to paste, the box says why (a copied link is never downloaded)."""

    pasted = QtCore.Signal(object)  # paste_image.PastedPicture
    sizeChanged = QtCore.Signal(float)  # the preview's Size was moved: the width (m) the sticker should have
    MESSAGE_MS = 6000

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("PasteBox")
        self.setFocusPolicy(Qt.StrongFocus)  # a click on the box gives it Ctrl+V
        self.setContextMenuPolicy(Qt.CustomContextMenu)
        self.customContextMenuRequested.connect(self._menu)
        self.setToolTip("Copy a picture anywhere (right-click it > Copy image, or Win+Shift+S), then click here and "
                        "press Ctrl+V. It goes in the library, ready to stick on a wall or roof.")
        self.mime_source = lambda: QtWidgets.QApplication.clipboard().mimeData()  # what was copied

        lay = QtWidgets.QGridLayout(self)
        lay.setContentsMargins(12, 8, 8, 8)
        lay.setHorizontalSpacing(8)
        lay.setVerticalSpacing(2)
        self.title = QtWidgets.QLabel("Paste a picture here")
        self.title.setObjectName("PasteTitle")
        self.sub = QtWidgets.QLabel("copy any image · Ctrl+V")
        self.sub.setProperty("muted", True)
        self.paste_btn = QtWidgets.QPushButton("Paste")
        self.paste_btn.clicked.connect(self.paste)
        self.message = QtWidgets.QLabel()
        self.message.setObjectName("PasteMessage")
        self.message.setWordWrap(True)
        self.message.hide()
        lay.addWidget(self.title, 0, 0)
        lay.addWidget(self.sub, 1, 0)
        lay.addWidget(self.paste_btn, 0, 1, 2, 1, Qt.AlignVCenter)
        lay.addWidget(self.message, 2, 0, 1, 2)
        lay.addWidget(self._build_preview(), 3, 0, 1, 2)
        lay.setColumnStretch(0, 1)
        self._message_timer = QtCore.QTimer(self)
        self._message_timer.setSingleShot(True)
        self._message_timer.setInterval(self.MESSAGE_MS)
        self._message_timer.timeout.connect(self.message.hide)

    def _build_preview(self) -> QtWidgets.QWidget:
        """After a paste: the picture, its name, how big it will be on the wall, and a Size slider + metres box."""
        part = self.preview_part = QtWidgets.QWidget()
        g = QtWidgets.QGridLayout(part)
        g.setContentsMargins(0, 8, 0, 0)
        g.setHorizontalSpacing(8)
        g.setVerticalSpacing(4)
        self.preview = QtWidgets.QLabel()
        self.preview.setFixedSize(PREVIEW, PREVIEW)
        self.pic_name = ElidedLabel()
        self.pic_name.setObjectName("PasteTitle")
        self.size_text = QtWidgets.QLabel()
        self.size_text.setProperty("muted", True)
        self.size_text.setToolTip("How big it will be on the wall (width × height)")
        self.close_btn = QtWidgets.QToolButton()
        self.close_btn.setText("×")
        self.close_btn.setAutoRaise(True)
        self.close_btn.setToolTip("Close the preview")
        self.close_btn.clicked.connect(self.close_preview)
        self.size_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.size_slider.setRange(0, SLIDER_STEPS)
        self.size_slider.setToolTip("How wide it will be on the wall: 10 cm to 50 m (type any size in the box)")
        self.size_box = QtWidgets.QDoubleSpinBox()
        self.size_box.setRange(0.05, 500)
        self.size_box.setDecimals(2)
        self.size_box.setSingleStep(0.25)
        self.size_box.setSuffix(" m")
        self.size_box.setMinimumWidth(68)
        self.size_box.setToolTip("Width on the wall; the height keeps the picture's shape")
        self._quiet = False
        self.size_slider.valueChanged.connect(self._slider_moved)
        self.size_box.valueChanged.connect(self._box_changed)
        g.addWidget(self.preview, 0, 0, 2, 1)
        g.addWidget(self.pic_name, 0, 1)
        g.addWidget(self.close_btn, 0, 2, Qt.AlignTop)
        g.addWidget(self.size_text, 1, 1, 1, 2)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(QtWidgets.QLabel("Size"))
        row.addWidget(self.size_slider, 1)
        row.addWidget(self.size_box)
        g.addLayout(row, 2, 0, 1, 3)
        g.setColumnStretch(1, 1)
        part.hide()
        return part

    def show_preview(self, image, name: str) -> None:
        """Show the picture just pasted (as its library tile looks) and its name."""
        self.preview.setPixmap(tile_pixmap(image, PREVIEW))
        self.pic_name.set_full_text(name)
        self.preview_part.show()

    def close_preview(self) -> None:
        self.preview_part.hide()

    def in_preview(self) -> bool:
        return not self.preview_part.isHidden()

    def set_size(self, width: float, height: float) -> None:
        """Show the size the sticker will have (metres) without asking for a new one."""
        self._quiet = True
        try:
            if abs(self.size_box.value() - width) > 1e-9:  # (setting the same value rewrites the text being typed)
                self.size_box.setValue(width)
            self.size_slider.setValue(slider_pos(width))
        finally:
            self._quiet = False
        self.size_text.setText(f"{width:.2f} × {height:.2f} m")

    def _slider_moved(self, pos: int) -> None:
        if self._quiet:
            return
        width = slider_width(pos)
        self._quiet = True
        try:
            self.size_box.setValue(width)
        finally:
            self._quiet = False
        self.sizeChanged.emit(width)

    def _box_changed(self, width: float) -> None:
        if self._quiet:
            return
        self._quiet = True
        try:
            self.size_slider.setValue(slider_pos(width))
        finally:
            self._quiet = False
        self.sizeChanged.emit(width)

    def paste(self) -> bool:
        """Paste what was copied."""
        mime = self.mime_source()
        return self.paste_from(mime if mime is not None else QtCore.QMimeData())

    def paste_from(self, mime: QtCore.QMimeData) -> bool:
        """Hand on the picture in *mime*; without one, say why under the box."""
        found = picture_from(mime)
        if isinstance(found, str):
            self.message.setText(found)
            self.message.show()
            self._message_timer.start()
            return False
        self._message_timer.stop()
        self.message.hide()
        self.pasted.emit(found)
        return True

    def event(self, e) -> bool:
        if e.type() == QtCore.QEvent.ShortcutOverride and e.matches(QtGui.QKeySequence.Paste):
            e.accept()  # Ctrl+V in the box is the box's (the window's own paste doesn't fire as well)
            return True
        return super().event(e)

    def keyPressEvent(self, e) -> None:
        if e.matches(QtGui.QKeySequence.Paste):
            self.paste()
            e.accept()
            return
        super().keyPressEvent(e)

    def _menu(self, pos) -> None:
        m = QtWidgets.QMenu(self)
        m.addAction("Paste", self.paste)
        m.exec(self.mapToGlobal(pos))


class LibraryPanel(QtWidgets.QWidget):
    """Search box, category chips, the tile grid (the window's ``lib_list``), the two add buttons and the paste box."""

    picked = QtCore.Signal(object)  # LibraryItem
    uploadClicked = QtCore.Signal()
    textClicked = QtCore.Signal()
    pasted = QtCore.Signal(object)  # a picture pasted in the paste box (paste_image.PastedPicture)
    listChanged = QtCore.Signal()  # the tiles shown were rebuilt

    def __init__(self, store: StickerLibrary, grid: QtWidgets.QListWidget, parent=None):
        super().__init__(parent)
        self.setObjectName("LibraryPanel")
        self.store = store
        self.grid = grid
        self._items: list[LibraryItem] = []
        self._icons: dict = {}
        self._pressed_row = None
        self._fit_timer = QtCore.QTimer(self)
        self._fit_timer.setSingleShot(True)
        self._fit_timer.setInterval(0)
        self._fit_timer.timeout.connect(self._fit_grid)

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(8)
        self._search = QtWidgets.QLineEdit()
        self._search.setPlaceholderText("Search stickers")
        self._search.setClearButtonEnabled(True)
        self._search_icon = self._search.addAction(QtGui.QIcon(), QtWidgets.QLineEdit.LeadingPosition)
        self._search.textChanged.connect(lambda *_: self.refresh())
        lay.addWidget(self._search)

        self._chips = Segmented(CHIPS)
        self._chips.setObjectName("Chips")
        self._chips.layout().setContentsMargins(0, 0, 0, 0)
        self._chips.layout().setSpacing(3)  # all five chips fit the Workflow panel at its narrowest
        self._chips.changed.connect(lambda *_: self.refresh())
        lay.addWidget(self._chips)

        g = self.grid
        g.setViewMode(QtWidgets.QListView.IconMode)
        g.setMovement(QtWidgets.QListView.Static)  # (this also turns dragging off, so turn it back on below)
        g.setResizeMode(QtWidgets.QListView.Adjust)
        g.setWrapping(True)
        g.setUniformItemSizes(True)
        g.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        g.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        g.setFrameShape(QtWidgets.QFrame.NoFrame)
        g.setObjectName("LibraryGrid")
        g.setDragEnabled(True)  # drag a tile onto the 3D view to place it there
        g.setDragDropMode(QtWidgets.QAbstractItemView.DragOnly)
        g.setDefaultDropAction(Qt.CopyAction)
        g.setContextMenuPolicy(Qt.CustomContextMenu)
        g.customContextMenuRequested.connect(self._menu)
        g.currentRowChanged.connect(self._row_changed)
        g.itemClicked.connect(self._item_clicked)
        g.viewport().installEventFilter(self)
        lay.addWidget(g)

        row = QtWidgets.QHBoxLayout()
        row.setSpacing(8)
        self.upload_btn = QtWidgets.QPushButton("Upload image")
        self.text_btn = QtWidgets.QPushButton("Add text")
        for b, sig in ((self.upload_btn, self.uploadClicked), (self.text_btn, self.textClicked)):
            b.setProperty("dashed", True)
            b.clicked.connect(sig.emit)
            row.addWidget(b)
        lay.addLayout(row)
        self.paste_box = PasteBox()
        self.paste_box.pasted.connect(self.pasted.emit)
        lay.addWidget(self.paste_box)
        self.refresh()

    # -- state --------------------------------------------------------------------------------------------
    def category(self) -> str | None:
        i = self._chips.index()
        return None if i <= 0 else CHIPS[i]

    def query(self) -> str:
        return self._search.text().strip()

    def shown(self) -> list[LibraryItem]:
        return list(self._items)

    def current(self) -> LibraryItem | None:
        row = self.grid.currentRow()
        return self._items[row] if 0 <= row < len(self._items) else None

    # -- building the grid ------------------------------------------------------------------------------------
    def _icon(self, it: LibraryItem) -> QtGui.QIcon:
        try:
            key = (str(it.path), it.path.stat().st_mtime_ns)
        except OSError:
            key = (str(it.path), 0)
        if key not in self._icons:
            pm = tile_pixmap(it.image)
            icon = QtGui.QIcon(pm)
            icon.addPixmap(pm, QtGui.QIcon.Selected)  # the chosen tile gets a blue ring, not a dimmed picture
            self._icons[key] = icon
        return self._icons[key]

    def refresh(self) -> None:
        """Rebuild the tiles for the chosen category and search text, keeping the chosen tile if it is still
        shown."""
        keep = self.current()
        self._items = self.store.items(self.category(), self.query())
        self.grid.blockSignals(True)
        self.grid.clear()
        for it in self._items:
            w = QtWidgets.QListWidgetItem(self._icon(it), "")
            w.setToolTip(f"{it.name}  ·  {it.category}")
            w.setData(Qt.AccessibleTextRole, it.name)
            self.grid.addItem(w)
        row = next((i for i, it in enumerate(self._items) if keep is not None and it.path == keep.path), -1)
        self.grid.setCurrentRow(row)
        self.grid.blockSignals(False)
        self._fit_grid()
        self.listChanged.emit()

    def _fit_grid(self) -> None:
        """Three tiles per row, as wide as the panel allows; up to three rows show before the grid scrolls."""
        need = math.ceil(len(self._items) / COLUMNS)
        inner_scroll = need > MAX_ROWS
        policy = Qt.ScrollBarAlwaysOn if inner_scroll else Qt.ScrollBarAlwaysOff
        if self.grid.verticalScrollBarPolicy() != policy:
            self.grid.setVerticalScrollBarPolicy(policy)
        width = self.grid.contentsRect().width()
        if width <= 0:
            return
        if inner_scroll:
            gbar = self.grid.verticalScrollBar()
            width -= gbar.width() if gbar.isVisible() else gbar.sizeHint().width()
        area = self.parentWidget()  # the page's scroll area: its bar comes when the grid grows taller ...
        while area is not None and not isinstance(area, QtWidgets.QAbstractScrollArea):
            area = area.parentWidget()
        bar = area.verticalScrollBar() if area is not None else None
        if bar is not None and area.verticalScrollBarPolicy() == Qt.ScrollBarAsNeeded and not bar.isVisible():
            width -= bar.sizeHint().width()  # ... so tiles sized as if it were there (else they flash, 12-14)
        cell = max(48, (width - 2) // COLUMNS)
        if self.grid.gridSize().width() != cell:
            self.grid.setGridSize(QtCore.QSize(cell, cell))
            self.grid.setIconSize(QtCore.QSize(cell - 10, cell - 10))
        rows = max(1, min(MAX_ROWS, need))
        height = rows * cell + 2 * self.grid.frameWidth() + 6
        if self.grid.minimumHeight() != height or self.grid.maximumHeight() != height:
            self.grid.setFixedHeight(height)

    def eventFilter(self, obj, e):
        if obj is self.grid.viewport() and e.type() == QtCore.QEvent.Resize:
            if not self._fit_timer.isActive():
                self._fit_timer.start()
        return super().eventFilter(obj, e)

    # -- picking ----------------------------------------------------------------------------------------------
    def _row_changed(self, row: int) -> None:
        self._pressed_row = row
        if 0 <= row < len(self._items):
            self.picked.emit(self._items[row])

    def _item_clicked(self, w) -> None:
        """A click on the tile that is already chosen picks it again (for example after using another tool)."""
        row = self.grid.row(w)
        if row != self._pressed_row and 0 <= row < len(self._items):
            self.picked.emit(self._items[row])
        self._pressed_row = None

    def select(self, item: LibraryItem) -> None:
        """Choose *item*'s tile; when the search or the chip hides it, they are cleared first."""
        if not any(i.path == item.path for i in self._items):
            self._search.blockSignals(True)
            self._search.clear()
            self._search.blockSignals(False)
            self._chips.set_index(0)
            self.refresh()
        row = next((i for i, it in enumerate(self._items) if it.path == item.path), -1)
        if row < 0:
            return
        if self.grid.currentRow() == row:
            self.picked.emit(self._items[row])
        else:
            self.grid.setCurrentRow(row)
        self.grid.scrollToItem(self.grid.item(row))

    # -- changing the library ---------------------------------------------------------------------------------
    def add_image(self, name: str, image, category: str | None = None) -> LibraryItem:
        """Save a new sticker (in *category*, else the chosen chip, else Logos) and choose it."""
        it = self.store.add(name, image, category or self.category() or "Logos")
        self.refresh()
        self.select(it)
        return it

    def rename_item(self, item: LibraryItem, name: str) -> LibraryItem:
        new = self.store.rename(item, name)
        self.refresh()
        self.select(new)
        return new

    def move_item(self, item: LibraryItem, category: str) -> LibraryItem:
        new = self.store.move(item, category)
        self.refresh()
        self.select(new)
        return new

    def remove_item(self, item: LibraryItem) -> None:
        self.store.remove(item)
        self.refresh()

    def _ask_rename(self, item: LibraryItem) -> None:
        name, ok = QtWidgets.QInputDialog.getText(self, "Rename sticker", "Name:", text=item.name)
        if ok and name.strip():
            self.rename_item(item, name.strip())

    def _menu(self, pos) -> None:
        w = self.grid.itemAt(pos)
        if w is None:
            return
        it = self._items[self.grid.row(w)]
        m = QtWidgets.QMenu(self)
        m.addAction("Rename…", lambda: self._ask_rename(it))
        sub = m.addMenu("Move to category")
        for cat in CATEGORIES:
            act = sub.addAction(cat, lambda c=cat: self.move_item(it, c))
            act.setEnabled(cat != it.category)
        m.addSeparator()
        m.addAction("Remove from library", lambda: self.remove_item(it))
        m.exec(self.grid.viewport().mapToGlobal(pos))

    # -- theme ------------------------------------------------------------------------------------------------
    def retint(self, theme_name: str) -> None:
        p = th.palette(theme_name)
        self._search_icon.setIcon(th.icon("search", p["muted"], 16))
        self.upload_btn.setIcon(th.icon("upload", p["text"], 16))
        self.text_btn.setIcon(th.icon("typography", p["text"], 16))
        self.paste_box.paste_btn.setIcon(th.icon("clipboard", p["text"], 16))
