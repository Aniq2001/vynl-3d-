"""The Stickers on a photo window: see a wall's stickers on a real photo of the building.

Open a photo, pick the wall, and drag the four round handles onto the wall's corners in the photo (BL bottom-left,
BR bottom-right, TR top-right, TL top-left): the wall's stickers are laid on the photo in perspective. Add another
wall keeps that one and starts the next; Save picture… writes a JPG or PNG the photo's size.
"""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..photo_ground import MAX_SIDE, PHOTO_FILTER
from ..photo_wrap import place_on_photo, wall_sticker_image, wall_stickers
from ..walls import building_walls

PREVIEW_SIDE = 1400  # pixels: what the window shows is worked out on a photo this big at most (it's quick)
WALL_PX = 2048  # the longest side of a wall's sticker picture
NO_PHOTO = ("Open a photo of the building (Photo…), then drag the four round handles onto the wall's corners: "
            "BL bottom-left, BR bottom-right, TR top-right, TL top-left.")
NO_STICKERS = "This wall has no stickers. Pick another wall, or put stickers on it first."
PLACE = ("Drag the four round handles onto the corners of the {wall} in the photo: BL bottom-left, BR "
         "bottom-right, TR top-right, TL top-left. Then Save picture…, or Add another wall.")
ADDED = "{n} wall{s} on the photo. Pick the next wall and drag the handles onto it, or Save picture…"


def _qimage(img) -> QtGui.QImage:
    rgb = img.convert("RGB")
    w, h = rgb.size
    return QtGui.QImage(rgb.tobytes(), w, h, 3 * w, QtGui.QImage.Format_RGB888).copy()


def _middle(size: QtCore.QSize) -> list[QtCore.QPointF]:
    w, h = size.width(), size.height()
    return [QtCore.QPointF(0.25 * w, 0.8 * h), QtCore.QPointF(0.75 * w, 0.8 * h),
            QtCore.QPointF(0.75 * w, 0.3 * h), QtCore.QPointF(0.25 * w, 0.3 * h)]


class PhotoCanvas(QtWidgets.QWidget):
    """The photo, fitted to the widget, with four draggable round handles. Corners are in the photo's pixels;
    cornersChanged fires when a handle is let go, and every 60 ms while one is dragged."""

    cornersChanged = QtCore.Signal()
    LABELS = ("BL", "BR", "TR", "TL")
    RADIUS = 8

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("PhotoCanvas")
        self.setMinimumSize(480, 320)
        self.setMouseTracking(True)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)
        self._image = QtGui.QImage()
        self._size = QtCore.QSize()
        self._corners: list[QtCore.QPointF] = []
        self._drag = None
        self._tick = QtCore.QTimer(self, singleShot=True, interval=60)
        self._tick.timeout.connect(self.cornersChanged.emit)

    # ---- the photo and the corners
    def set_photo(self, image: QtGui.QImage, size: QtCore.QSize | None = None):
        """Show *image*: the photo, or a smaller copy of a photo *size* pixels big (corners stay in those)."""
        self._image = image
        self._size = QtCore.QSize(size) if size is not None else image.size()
        self.update()

    def corners(self) -> list[QtCore.QPointF]:
        return [QtCore.QPointF(p) for p in self._corners]

    def set_corners(self, points):
        self._corners = [QtCore.QPointF(p) for p in points]
        self.update()

    # ---- photo pixels <-> widget pixels
    def _fit(self):
        if self._size.isEmpty():
            return 1.0, QtCore.QPointF(0, 0)
        s = min(self.width() / self._size.width(), self.height() / self._size.height())
        return s, QtCore.QPointF((self.width() - self._size.width() * s) / 2,
                                 (self.height() - self._size.height() * s) / 2)

    def to_widget(self, p: QtCore.QPointF) -> QtCore.QPointF:
        s, o = self._fit()
        return QtCore.QPointF(o.x() + p.x() * s, o.y() + p.y() * s)

    def to_photo(self, p: QtCore.QPointF) -> QtCore.QPointF:
        s, o = self._fit()
        return QtCore.QPointF((p.x() - o.x()) / s, (p.y() - o.y()) / s)

    def _handle_at(self, pos: QtCore.QPointF):
        best, best_d = None, self.RADIUS + 6
        for i, c in enumerate(self._corners):
            d = QtCore.QLineF(self.to_widget(c), pos).length()
            if d <= best_d:
                best, best_d = i, d
        return best

    # ---- mouse
    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            i = self._handle_at(e.position())
            if i is not None:
                self._drag = i
                self.setCursor(Qt.ClosedHandCursor)
                e.accept()
                return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._drag is not None:
            p = self.to_photo(e.position())
            w, h = self._size.width(), self._size.height()
            self._corners[self._drag] = QtCore.QPointF(min(max(p.x(), -w), 2 * w), min(max(p.y(), -h), 2 * h))
            self.update()
            if not self._tick.isActive():
                self._tick.start()
            return
        self.setCursor(Qt.OpenHandCursor if self._handle_at(e.position()) is not None else Qt.ArrowCursor)

    def mouseReleaseEvent(self, e):
        if self._drag is not None and e.button() == Qt.LeftButton:
            self._drag = None
            self._tick.stop()
            self.setCursor(Qt.OpenHandCursor)
            self.cornersChanged.emit()
            e.accept()
            return
        super().mouseReleaseEvent(e)

    # ---- drawing
    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            p.fillRect(self.rect(), QtGui.QColor("#555a62"))
            if self._image.isNull():
                p.setPen(QtGui.QColor(235, 238, 243))
                p.drawText(self.rect(), Qt.AlignCenter, "No photo yet: Photo… opens one")
                return
            s, o = self._fit()
            p.drawImage(QtCore.QRectF(o.x(), o.y(), self._size.width() * s, self._size.height() * s), self._image)
            if len(self._corners) != 4:
                return
            accent = self.palette().color(QtGui.QPalette.Highlight)
            pts = [self.to_widget(c) for c in self._corners]
            p.setPen(QtGui.QPen(accent, 1.0))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(QtGui.QPolygonF(pts))
            mid = QtCore.QPointF(sum(q.x() for q in pts) / 4, sum(q.y() for q in pts) / 4)
            f = p.font()
            f.setPointSizeF(8.0)
            f.setBold(True)
            p.setFont(f)
            for q, label in zip(pts, self.LABELS):
                p.setPen(QtGui.QPen(QtGui.QColor(255, 255, 255), 2.0))
                p.setBrush(accent)
                p.drawEllipse(q, self.RADIUS, self.RADIUS)
                out = q - mid
                n = max(1.0, (out.x() ** 2 + out.y() ** 2) ** 0.5)
                at = q + out / n * 20
                box = QtCore.QRectF(at.x() - 14, at.y() - 8, 28, 16)
                p.setPen(Qt.NoPen)
                p.setBrush(QtGui.QColor(0, 0, 0, 150))
                p.drawRoundedRect(box, 8, 8)
                p.setPen(QtGui.QColor(255, 255, 255))
                p.drawText(box, Qt.AlignCenter, label)
        finally:
            p.end()


class PhotoWrapDialog(QtWidgets.QDialog):
    """See the module text. Opens on *building_id*'s wall *wall_index* when given, else on the first wall with
    stickers."""

    def __init__(self, project, building_id=None, wall_index=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Stickers on a photo")
        self.setObjectName("PhotoWrapDialog")
        self.resize(1000, 760)
        self.project = project
        self._photo = None  # the photo (PIL RGB, at most MAX_SIDE a side)
        self._base = None  # the photo with the walls added so far
        self._preview_base = None  # a smaller copy of _base, for the window
        self._pictures = {}  # (building id, wall index) -> the wall's sticker picture (or None)
        self._counts = {}  # building id -> {wall index: stickers on it}
        self._placed = 0
        self._path = None

        self.open_btn = QtWidgets.QPushButton("Photo…")
        self.open_btn.setToolTip("Open a photo of the building (JPG, PNG or TIFF)")
        self.open_btn.clicked.connect(self.choose_photo)
        self.building = QtWidgets.QComboBox()
        self.wall = QtWidgets.QComboBox()
        self.wall.setMinimumContentsLength(22)
        self.canvas = PhotoCanvas()
        self.note = QtWidgets.QLabel(NO_PHOTO, wordWrap=True)
        self.add_btn = QtWidgets.QPushButton("Add another wall")
        self.add_btn.setToolTip("Keep this wall on the photo and place the next one")
        self.add_btn.clicked.connect(self.add_wall)
        self.save_btn = QtWidgets.QPushButton("Save picture…")
        self.save_btn.setDefault(True)
        self.save_btn.clicked.connect(self.save_dialog)
        close = QtWidgets.QPushButton("Close")
        close.clicked.connect(self.close)

        top = QtWidgets.QHBoxLayout()
        top.addWidget(self.open_btn)
        top.addSpacing(12)
        top.addWidget(QtWidgets.QLabel("Building"))
        top.addWidget(self.building, 1)
        top.addWidget(QtWidgets.QLabel("Wall"))
        top.addWidget(self.wall, 1)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addWidget(self.add_btn)
        bottom.addStretch(1)
        bottom.addWidget(self.save_btn)
        bottom.addWidget(close)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top)
        lay.addWidget(self.canvas, 1)
        lay.addWidget(self.note)
        lay.addLayout(bottom)

        for b in project.buildings:
            if any(not w.courtyard for w in building_walls(b.polygon)):
                self.building.addItem(b.name or f"Building {b.id}", b.id)
        bid, k = self._start_wall(building_id, wall_index)
        if bid is not None:
            self.building.setCurrentIndex(max(0, self.building.findData(bid)))
        self._fill_walls()
        if k is not None:
            self.wall.setCurrentIndex(max(0, self.wall.findData(k)))
        self.building.currentIndexChanged.connect(self._building_changed)
        self.wall.currentIndexChanged.connect(self._refresh)
        self.canvas.cornersChanged.connect(self._refresh)
        self._refresh()

    # ---- walls
    def _wall_counts(self, bid) -> dict:
        if bid not in self._counts:
            b = self.project.building(bid)
            self._counts[bid] = {w.index: len(wall_stickers(self.project, bid, w.index))
                                 for w in building_walls(b.polygon) if not w.courtyard}
        return self._counts[bid]

    def _start_wall(self, building_id, wall_index):
        ids = [self.building.itemData(i) for i in range(self.building.count())]
        if building_id in ids:
            counts = self._wall_counts(building_id)
            return building_id, (wall_index if wall_index in counts else None)
        for bid in ids:
            for k, n in self._wall_counts(bid).items():
                if n:
                    return bid, k
        return (ids[0], None) if ids else (None, None)

    def _fill_walls(self):
        self.wall.blockSignals(True)
        self.wall.clear()
        bid = self.building.currentData()
        if bid is not None:
            names = {w.index: w.name for w in building_walls(self.project.building(bid).polygon)}
            counts = self._wall_counts(bid)
            first = None
            for k, n in counts.items():
                text = f"{names[k]} ({n} sticker{'s' if n != 1 else ''})" if n else f"{names[k]} (no stickers)"
                self.wall.addItem(text, k)
                if n and first is None:
                    first = self.wall.count() - 1
            self.wall.setCurrentIndex(first or 0)
        self.wall.blockSignals(False)

    def _building_changed(self, *_):
        self._fill_walls()
        self._refresh()

    def _picture(self):
        """The chosen wall's sticker picture (None when it has none)."""
        bid, k = self.building.currentData(), self.wall.currentData()
        if bid is None or k is None:
            return None
        key = (bid, k)
        if key not in self._pictures:
            has = self._wall_counts(bid).get(k, 0) > 0
            self._pictures[key] = wall_sticker_image(self.project, bid, k, max_px=WALL_PX) if has else None
        return self._pictures[key]

    # ---- the photo
    def choose_photo(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Open a photo of the building", "", PHOTO_FILTER)
        if path:
            self.load_photo(path)

    def load_photo(self, path):
        from PIL import Image, ImageOps

        with Image.open(path) as im:
            img = ImageOps.exif_transpose(im).convert("RGB")  # phone photos stand the way they were taken
        if max(img.size) > MAX_SIDE:
            img.thumbnail((MAX_SIDE, MAX_SIDE), Image.LANCZOS)
        self._path = Path(path)
        self._photo = self._base = img
        self._placed = 0
        self._new_base()
        self.canvas.set_corners(_middle(self.canvas._size))
        self._refresh()

    def _new_base(self):
        from PIL import Image

        small = self._base.copy()
        if max(small.size) > PREVIEW_SIDE:
            small.thumbnail((PREVIEW_SIDE, PREVIEW_SIDE), Image.BILINEAR)
        self._preview_base = small
        self.canvas.set_photo(_qimage(small), QtCore.QSize(*self._base.size))

    def _corners_px(self, scale: float = 1.0) -> list:
        return [(p.x() * scale, p.y() * scale) for p in self.canvas.corners()]

    def result(self):
        """The photo with every added wall and the chosen one on it (PIL RGB), or None before a photo."""
        if self._base is None:
            return None
        pic = self._picture()
        return self._base.copy() if pic is None else place_on_photo(self._base, pic, self._corners_px())

    def add_wall(self):
        """Keep the chosen wall on the photo; the handles go back to the middle for the next wall."""
        if self._base is None or self._picture() is None:
            return
        self._base = self.result()
        self._placed += 1
        self._new_base()
        self.canvas.set_corners(_middle(self.canvas._size))
        self._refresh()
        n = self._placed
        self.note.setText(ADDED.format(n=n, s="s" if n != 1 else ""))

    def save(self, path):
        img = self.result()
        if img is None:
            raise ValueError("Open a photo first.")
        if Path(path).suffix.lower() in (".jpg", ".jpeg"):
            img.convert("RGB").save(path, quality=92)
        else:
            img.save(path)

    def save_dialog(self):
        stem = self._path.stem if self._path is not None else "photo"
        path, chosen = QtWidgets.QFileDialog.getSaveFileName(
            self, "Save picture", str(Path.home() / f"{stem} with stickers.jpg"),
            "JPEG picture (*.jpg);;PNG picture (*.png)")
        if not path:
            return
        if Path(path).suffix.lower() not in (".jpg", ".jpeg", ".png"):
            path += ".png" if "png" in chosen.lower() else ".jpg"
        try:
            self.save(path)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Save picture", f"Couldn't save the picture:\n{e}")
            return
        self.note.setText(f"Saved {Path(path).name}.")

    # ---- what the window shows
    def _refresh(self, *_):
        pic = self._picture() if self.building.count() else None
        has_photo = self._base is not None
        self.add_btn.setEnabled(has_photo and pic is not None)
        self.save_btn.setEnabled(has_photo and (pic is not None or self._placed > 0))
        if not self.building.count():
            self.note.setText("There are no buildings to put stickers on yet.")
        elif pic is None:
            self.note.setText(NO_STICKERS)
        elif not has_photo:
            self.note.setText(NO_PHOTO)
        elif self._placed:
            n = self._placed
            self.note.setText(ADDED.format(n=n, s="s" if n != 1 else ""))
        else:
            name = self.wall.currentText().split(" (")[0]
            self.note.setText(PLACE.format(wall=name.lower() if name.endswith("wall") else name))
        if not has_photo:
            return
        if pic is None:
            self.canvas.set_photo(_qimage(self._preview_base), QtCore.QSize(*self._base.size))
            return
        k = self._preview_base.size[0] / self._base.size[0]
        shown = place_on_photo(self._preview_base, pic, self._corners_px(k))
        self.canvas.set_photo(_qimage(shown), QtCore.QSize(*self._base.size))
