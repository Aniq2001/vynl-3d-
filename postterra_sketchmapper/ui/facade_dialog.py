"""The Facade from photos window: a photo of a real building's facade, straightened and picked apart, shown before
anything is put on the model.

Left, the photos (one per wall). In the middle, the photo with the facade's four corners as round handles, found by
themselves and dragged into place by hand when they are off. Right, the facade straightened to the wall's real size,
with the windows, doors, signboards and balconies picked out as coloured boxes: drag a box to move it, drag its
corner to resize it, drag on an empty spot to add one, Delete removes it. Under them, the wall each photo goes on
and how: each detail as its own sticker (the wall keeps its colour), the whole facade as one picture, or both.

Nothing changes until "Put on the wall"; the window then hands back the placements (facade.Placement), which the
main window puts on the model in one Undo step.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import facade as fc

KIND_COLORS = {"window": "#2f80ed", "door": "#a259ff", "sign": "#eb5757", "balcony": "#27ae60"}
PHOTO_FILTER = "Pictures (*.jpg *.jpeg *.png *.bmp *.tif *.tiff *.webp)"
HANDLE = 9  # px: radius of a corner handle
GRAB = 14  # px: how near the mouse must be to grab a handle
PREVIEW_SIDE = 900  # px: longest side of the straightened preview (the real one is made on "Put on the wall")
MODE_TEXT = {"details": "Each detail as its own sticker (the wall keeps its colour)",
             "whole": "The whole facade as one picture on the wall",
             "both": "Both: the facade picture, with the details as stickers on top"}


def qimage(img: np.ndarray) -> QtGui.QImage:
    img = np.ascontiguousarray(img)
    h, w = img.shape[:2]
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, axis=2)
    if img.shape[2] == 3:
        img = np.ascontiguousarray(np.dstack([img, np.full((h, w), 255, np.uint8)]))
    return QtGui.QImage(img.data, w, h, 4 * w, QtGui.QImage.Format_RGBA8888).copy()


def _thumb(img: np.ndarray, size: int = 72) -> QtGui.QIcon:
    pm = QtGui.QPixmap.fromImage(qimage(img)).scaled(size, size, Qt.KeepAspectRatio, Qt.SmoothTransformation)
    canvas = QtGui.QPixmap(size, size)
    canvas.fill(Qt.transparent)
    p = QtGui.QPainter(canvas)
    p.drawPixmap((size - pm.width()) // 2, (size - pm.height()) // 2, pm)
    p.end()
    return QtGui.QIcon(canvas)


# ================================================================================================ picture views
class _PictureView(QtWidgets.QWidget):
    """A picture fitted into the widget (keeping its shape), with conversions between widget and picture points."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self._pixmap: QtGui.QPixmap | None = None
        self._size = (1, 1)
        self.setMinimumSize(320, 260)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def set_picture(self, img: np.ndarray | None):
        self._pixmap = None if img is None else QtGui.QPixmap.fromImage(qimage(img))
        self._size = (1, 1) if img is None else (img.shape[1], img.shape[0])
        self.update()

    def fit_rect(self) -> QtCore.QRectF:
        w, h = self._size
        r = QtCore.QRectF(self.rect()).adjusted(HANDLE + 2, HANDLE + 2, -HANDLE - 2, -HANDLE - 2)
        s = min(r.width() / w, r.height() / h)
        return QtCore.QRectF(r.center().x() - w * s / 2, r.center().y() - h * s / 2, w * s, h * s)

    def to_widget(self, x: float, y: float) -> QtCore.QPointF:
        r = self.fit_rect()
        return QtCore.QPointF(r.left() + x * r.width() / self._size[0], r.top() + y * r.height() / self._size[1])

    def to_picture(self, pos) -> tuple:
        r = self.fit_rect()
        return ((pos.x() - r.left()) * self._size[0] / max(r.width(), 1e-9),
                (pos.y() - r.top()) * self._size[1] / max(r.height(), 1e-9))

    def _paint_picture(self, p: QtGui.QPainter):
        p.fillRect(self.rect(), self.palette().color(QtGui.QPalette.Base))
        if self._pixmap is not None:
            p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
            p.drawPixmap(self.fit_rect(), self._pixmap, QtCore.QRectF(self._pixmap.rect()))
        else:
            p.setPen(self.palette().color(QtGui.QPalette.PlaceholderText))
            p.drawText(self.rect(), Qt.AlignCenter, "Add a photo of the facade")


class CornerView(_PictureView):
    """The photo with the facade's four corners (top-left, top-right, bottom-right, bottom-left) to drag."""
    cornersChanged = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("FacadeCorners")
        self.corners = np.zeros((4, 2))
        self._grab: int | None = None

    def set_corners(self, corners):
        self.corners = np.asarray(corners, float).copy()
        self.update()

    def handle_at(self, pos) -> int | None:
        best = None
        for i, (x, y) in enumerate(self.corners):
            q = self.to_widget(x, y)
            d = float(np.hypot(q.x() - pos.x(), q.y() - pos.y()))
            if d <= GRAB and (best is None or d < best[0]):
                best = (d, i)
        return None if best is None else best[1]

    def move_corner(self, i: int, x: float, y: float):
        w, h = self._size
        self.corners[i] = (min(max(x, 0.0), w), min(max(y, 0.0), h))
        self.update()

    def mousePressEvent(self, e):
        self._grab = self.handle_at(e.position()) if e.button() == Qt.LeftButton else None
        if self._grab is not None:
            self.setCursor(Qt.ClosedHandCursor)

    def mouseMoveEvent(self, e):
        if self._grab is not None:
            self.move_corner(self._grab, *self.to_picture(e.position()))
        else:
            self.setCursor(Qt.OpenHandCursor if self.handle_at(e.position()) is not None else Qt.ArrowCursor)

    def mouseReleaseEvent(self, e):
        if self._grab is not None:
            self._grab = None
            self.unsetCursor()
            self.cornersChanged.emit()

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            self._paint_picture(p)
            if self._pixmap is None:
                return
            pts = [self.to_widget(x, y) for x, y in self.corners]
            quad = QtGui.QPolygonF(pts)
            shade = QtGui.QPainterPath()
            shade.addRect(self.fit_rect())
            inner = QtGui.QPainterPath()
            inner.addPolygon(quad)
            p.fillPath(shade.subtracted(inner), QtGui.QColor(0, 0, 0, 110))  # dim what is not the facade
            p.setPen(QtGui.QPen(QtGui.QColor("#ffd166"), 2))
            p.setBrush(Qt.NoBrush)
            p.drawPolygon(quad)
            for i, q in enumerate(pts):
                p.setPen(QtGui.QPen(QtGui.QColor(20, 20, 20), 1.5))
                p.setBrush(QtGui.QColor("#ffd166") if i != self._grab else QtGui.QColor("#ffffff"))
                p.drawEllipse(q, HANDLE, HANDLE)
        finally:
            p.end()


class DetailView(_PictureView):
    """The straightened facade with its details as coloured boxes: click to pick, drag to move, drag a corner to
    resize, drag on an empty spot to add a box, Delete to remove the picked one."""
    detailsChanged = QtCore.Signal()  # boxes moved, added or removed by hand
    selectionChanged = QtCore.Signal(int)  # -1 for none

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setObjectName("FacadeDetails")
        self.details: list[fc.Detail] = []
        self.selected: int | None = None
        self.new_kind = "window"
        self._drag = None  # ("move" | "corner" | "new", index, start picture point, start box, corner)

    def set_details(self, details, selected=None):
        self.details = list(details)
        self.selected = selected if selected is not None and 0 <= selected < len(self.details) else None
        self.update()

    def select(self, i: int | None):
        i = i if i is not None and 0 <= i < len(self.details) else None
        if i != self.selected:
            self.selected = i
            self.update()
            self.selectionChanged.emit(-1 if i is None else i)

    def _box_rect(self, d: fc.Detail) -> QtCore.QRectF:
        w, h = self._size
        x0, y0, x1, y1 = d.box
        return QtCore.QRectF(self.to_widget(x0 * w, y0 * h), self.to_widget(x1 * w, y1 * h))

    def _corner_at(self, pos) -> int | None:
        if self.selected is None:
            return None
        r = self._box_rect(self.details[self.selected])
        for k, q in enumerate((r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft())):
            if np.hypot(q.x() - pos.x(), q.y() - pos.y()) <= GRAB:
                return k
        return None

    def _box_at(self, pos) -> int | None:
        hits = [i for i, d in enumerate(self.details) if self._box_rect(d).contains(pos)]
        if not hits:
            return None
        return min(hits, key=lambda i: self._box_rect(self.details[i]).width() * self._box_rect(self.details[i]).height())

    def _frac(self, pos) -> tuple:
        x, y = self.to_picture(pos)
        return min(max(x / self._size[0], 0.0), 1.0), min(max(y / self._size[1], 0.0), 1.0)

    def mousePressEvent(self, e):
        if e.button() != Qt.LeftButton or self._pixmap is None:
            return
        self.setFocus()
        pos = e.position()
        corner = self._corner_at(pos)
        if corner is not None:
            self._drag = ("corner", self.selected, self._frac(pos), self.details[self.selected].box, corner)
            return
        i = self._box_at(pos)
        if i is not None:
            self.select(i)
            self._drag = ("move", i, self._frac(pos), self.details[i].box, None)
            return
        self.select(None)
        u, v = self._frac(pos)
        self.details.append(fc.Detail(self.new_kind, (u, v, u, v)))
        self._drag = ("new", len(self.details) - 1, (u, v), (u, v, u, v), None)

    def mouseMoveEvent(self, e):
        if self._drag is None:
            self.setCursor(Qt.SizeFDiagCursor if self._corner_at(e.position()) is not None else
                           Qt.SizeAllCursor if self._box_at(e.position()) is not None else Qt.CrossCursor)
            return
        kind, i, (u0, v0), box, corner = self._drag
        u, v = self._frac(e.position())
        x0, y0, x1, y1 = box
        if kind == "move":
            du = min(max(u - u0, -x0), 1.0 - x1)
            dv = min(max(v - v0, -y0), 1.0 - y1)
            new = (x0 + du, y0 + dv, x1 + du, y1 + dv)
        elif kind == "corner":
            xs, ys = [x0, x1], [y0, y1]
            xs[0 if corner in (0, 3) else 1] = u
            ys[0 if corner in (0, 1) else 1] = v
            new = (min(xs), min(ys), max(xs), max(ys))
        else:
            new = (min(u0, u), min(v0, v), max(u0, u), max(v0, v))
        self.details[i].box = new
        self.update()

    def mouseReleaseEvent(self, e):
        if self._drag is None:
            return
        kind, i, *_ = self._drag
        self._drag = None
        d = self.details[i]
        r = self._box_rect(d)
        if kind == "new" and (r.width() < 6 or r.height() < 6):  # a click on an empty spot, not a drag
            self.details.pop(i)
            self.update()
            return
        if kind == "new":
            self.select(i)
        self.detailsChanged.emit()

    def keyPressEvent(self, e):
        if e.key() in (Qt.Key_Delete, Qt.Key_Backspace) and self.selected is not None:
            self.details.pop(self.selected)
            self.selected = None
            self.update()
            self.selectionChanged.emit(-1)
            self.detailsChanged.emit()
        else:
            super().keyPressEvent(e)

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            self._paint_picture(p)
            if self._pixmap is None:
                return
            names = {}
            for i, d in enumerate(self.details):
                names[d.kind] = names.get(d.kind, 0) + 1
                col = QtGui.QColor(KIND_COLORS.get(d.kind, "#ffffff"))
                r = self._box_rect(d)
                fill = QtGui.QColor(col)
                fill.setAlpha(45 if d.keep else 12)
                pen = QtGui.QPen(col, 3 if i == self.selected else 2)
                if not d.keep:
                    pen.setStyle(Qt.DashLine)
                p.setPen(pen)
                p.setBrush(fill)
                p.drawRect(r)
                label = f"{fc.KIND_LABELS[d.kind]} {names[d.kind]}"
                fm = p.fontMetrics()
                tag = QtCore.QRectF(r.left(), r.top() - fm.height() - 2, fm.horizontalAdvance(label) + 8,
                                    fm.height() + 2)
                if tag.top() < 0:
                    tag.moveTop(r.top() + 1)
                p.fillRect(tag, col)
                p.setPen(Qt.white)
                p.drawText(tag, Qt.AlignCenter, label)
                if i == self.selected:
                    p.setPen(QtGui.QPen(QtGui.QColor(20, 20, 20), 1))
                    p.setBrush(Qt.white)
                    for q in (r.topLeft(), r.topRight(), r.bottomRight(), r.bottomLeft()):
                        p.drawEllipse(q, 5, 5)
        finally:
            p.end()


# ================================================================================================ the window
@dataclass
class PhotoJob:
    """One photo and what the window found or was told about it."""
    name: str
    image: np.ndarray
    corners: np.ndarray
    wall_index: int
    details: list = field(default_factory=list)
    edited: bool = False  # details changed by hand: they are not looked for again when the corners move
    preview: np.ndarray | None = None  # the straightened facade, small


class FacadeDialog(QtWidgets.QDialog):
    def __init__(self, project, building_id: int, wall_index: int | None = None, photos=(), parent=None):
        super().__init__(parent)
        self.project = project
        self.building = project.building(building_id)
        if self.building is None:
            raise ValueError(f"There is no building #{building_id}")
        self.walls = fc.facade_walls(self.building)
        if not self.walls:
            raise ValueError("This building has no walls to put a facade on.")
        self.first_wall = wall_index if any(w.index == wall_index for w in self.walls) else \
            max(self.walls, key=lambda w: w.length).index
        self.jobs: list[PhotoJob] = []
        self.errors: list[str] = []
        name = self.building.name or f"Building #{self.building.id}"
        self.setWindowTitle(f"Facade from photos · {name}")
        self.setObjectName("FacadeDialog")
        self.setMinimumSize(1100, 660)
        self._busy = False
        self._timer = QtCore.QTimer(self, singleShot=True, interval=120, timeout=self._redo_preview)

        # photos
        self.photo_list = QtWidgets.QListWidget()
        self.photo_list.setObjectName("FacadePhotos")
        self.photo_list.setIconSize(QtCore.QSize(72, 72))
        self.photo_list.setFixedWidth(170)
        self.photo_list.currentRowChanged.connect(self._job_changed)
        add_btn = QtWidgets.QPushButton("Add photos…")
        add_btn.clicked.connect(self.add_photos_dialog)
        sample_btn = QtWidgets.QPushButton("Sample photo")
        sample_btn.setToolTip("A shophouse facade to try the tool with")
        sample_btn.clicked.connect(self.add_sample)
        self.remove_btn = QtWidgets.QPushButton("Remove")
        self.remove_btn.clicked.connect(self.remove_photo)
        left = QtWidgets.QVBoxLayout()
        left.addWidget(self._step("Photos", "One photo for each wall"))
        left.addWidget(self.photo_list, 1)
        for b in (add_btn, sample_btn, self.remove_btn):
            left.addWidget(b)

        # 1 · corners
        self.corner_view = CornerView()
        self.corner_view.cornersChanged.connect(self._corners_dragged)
        find_btn = QtWidgets.QPushButton("Find the corners")
        find_btn.setToolTip("Look for the facade's edges again")
        find_btn.clicked.connect(self.find_corners)
        whole_btn = QtWidgets.QPushButton("Whole photo")
        whole_btn.setToolTip("The facade fills the whole photo")
        whole_btn.clicked.connect(self.use_whole_photo)
        row = QtWidgets.QHBoxLayout()
        row.addWidget(find_btn)
        row.addWidget(whole_btn)
        row.addStretch(1)
        mid = QtWidgets.QVBoxLayout()
        mid.addWidget(self._step("1 · Corners", "Drag the round handles onto the facade's four corners"))
        mid.addWidget(self.corner_view, 1)
        mid.addLayout(row)

        # 2 · details
        self.detail_view = DetailView()
        self.detail_view.detailsChanged.connect(self._details_edited)
        self.detail_view.selectionChanged.connect(self._view_picked)
        self.detail_list = QtWidgets.QListWidget()
        self.detail_list.setObjectName("FacadeDetailList")
        self.detail_list.setMaximumHeight(130)
        self.detail_list.currentRowChanged.connect(self._list_picked)
        self.detail_list.itemChanged.connect(self._item_ticked)
        self.kind_box = QtWidgets.QComboBox()
        for k in fc.DETAIL_KINDS:
            self.kind_box.addItem(fc.KIND_LABELS[k], k)
        self.kind_box.setToolTip("What the picked box is; new boxes you draw are this too")
        self.kind_box.currentIndexChanged.connect(self._kind_chosen)
        again_btn = QtWidgets.QPushButton("Find details again")
        again_btn.clicked.connect(self.find_details)
        del_btn = QtWidgets.QPushButton("Delete box")
        del_btn.clicked.connect(self.delete_detail)
        row2 = QtWidgets.QHBoxLayout()
        row2.addWidget(QtWidgets.QLabel("Kind"))
        row2.addWidget(self.kind_box)
        row2.addWidget(del_btn)
        row2.addStretch(1)
        row2.addWidget(again_btn)
        self.detail_note = QtWidgets.QLabel()
        self.detail_note.setObjectName("FacadeDetailNote")
        right = QtWidgets.QVBoxLayout()
        right.addWidget(self._step("2 · Details", "Drag to move or resize · drag on the wall to add · Delete removes"))
        right.addWidget(self.detail_view, 1)
        right.addWidget(self.detail_note)
        right.addWidget(self.detail_list)
        right.addLayout(row2)

        # 3 · where and how
        self.wall_box = QtWidgets.QComboBox()
        self.wall_box.setObjectName("FacadeWall")
        for w in self.walls:
            self.wall_box.addItem(f"{w.name} · {w.length:.1f} × {w.height:.1f} m", w.index)
        self.wall_box.currentIndexChanged.connect(self._wall_chosen)
        self.wall_box.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToContents)
        self.mode_buttons = {}
        modes = QtWidgets.QVBoxLayout()
        modes.setSpacing(2)
        for key in fc.MODES:
            rb = QtWidgets.QRadioButton(MODE_TEXT[key])
            rb.setChecked(key == "details")
            self.mode_buttons[key] = rb
            modes.addWidget(rb)
        self.replace_box = QtWidgets.QCheckBox("Take off the facade stickers I put on this wall before")
        self.replace_box.setChecked(True)
        self.wall_note = QtWidgets.QLabel()
        self.wall_note.setObjectName("FacadeWallNote")
        self.wall_note.setWordWrap(True)
        where = QtWidgets.QGridLayout()
        where.addWidget(self._step("3 · On the model", ""), 0, 0, 1, 2)
        where.addWidget(QtWidgets.QLabel("This photo goes on"), 1, 0)
        where.addWidget(self.wall_box, 1, 1)
        where.addLayout(modes, 2, 0, 1, 2)
        where.addWidget(self.replace_box, 3, 0, 1, 2)
        where.addWidget(self.wall_note, 4, 0, 1, 2)
        where.setColumnStretch(2, 1)  # the wall box stays as wide as its words

        self.buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.ok_btn = self.buttons.addButton("Put on the wall", QtWidgets.QDialogButtonBox.AcceptRole)
        self.ok_btn.setDefault(True)
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)

        top = QtWidgets.QHBoxLayout()
        top.addLayout(left)
        top.addLayout(mid, 5)
        top.addLayout(right, 5)
        bottom = QtWidgets.QHBoxLayout()
        bottom.addLayout(where, 1)
        bottom.addWidget(self.buttons, 0, Qt.AlignBottom)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(top, 1)
        lay.addLayout(bottom)

        for path in photos:
            self.add_photo(path)
        self._sync()

    @staticmethod
    def _step(title: str, text: str) -> QtWidgets.QLabel:
        lbl = QtWidgets.QLabel(f"<b>{title}</b>" + (f"&nbsp;&nbsp;<span style='color:#8a8f98'>{text}</span>"
                                                    if text else ""))
        lbl.setObjectName("FacadeStep")
        return lbl

    # ------------------------------------------------------------------ photos
    @property
    def job(self) -> PhotoJob | None:
        i = self.photo_list.currentRow()
        return self.jobs[i] if 0 <= i < len(self.jobs) else None

    def wall(self, index: int) -> fc.FacadeWall:
        return next(w for w in self.walls if w.index == index)

    def _free_wall(self) -> int:
        """The wall for a new photo: the chosen wall first, then the longest walls without a photo."""
        used = {j.wall_index for j in self.jobs}
        if self.first_wall not in used:
            return self.first_wall
        free = [w for w in sorted(self.walls, key=lambda w: -w.length) if w.index not in used]
        return free[0].index if free else self.first_wall

    def add_photo(self, path_or_image, name: str | None = None) -> PhotoJob | None:
        if isinstance(path_or_image, np.ndarray):
            img, name = fc._rgb(path_or_image), name or "Photo"
        else:
            try:
                img = fc.load_photo(path_or_image)
            except (OSError, ValueError) as e:
                self.errors.append(f"{Path(path_or_image).name}: {e}")
                self.wall_note.setText(f"Could not read {Path(path_or_image).name}.")
                return None
            name = name or Path(path_or_image).name
        job = PhotoJob(name, img, fc.find_corners(img), self._free_wall())
        self.jobs.append(job)
        item = QtWidgets.QListWidgetItem(_thumb(img), name)
        item.setToolTip(name)
        self.photo_list.addItem(item)
        self._refresh_preview(job)
        self.photo_list.setCurrentRow(len(self.jobs) - 1)
        return job

    def add_sample(self):
        return self.add_photo(fc.sample_photo(), "Sample shophouse")

    def add_photos_dialog(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Photos of the facade", "", PHOTO_FILTER)
        for p in paths:
            self.add_photo(p)

    def remove_photo(self):
        i = self.photo_list.currentRow()
        if 0 <= i < len(self.jobs):
            self.jobs.pop(i)
            self.photo_list.takeItem(i)
            self._sync()

    def _job_changed(self, _row):
        self.detail_view.selected = None
        self._sync()

    # ------------------------------------------------------------------ corners
    def find_corners(self):
        job = self.job
        if job is not None:
            job.corners = fc.find_corners(job.image)
            self.corner_view.set_corners(job.corners)
            self._corners_changed()

    def use_whole_photo(self):
        job = self.job
        if job is not None:
            job.corners = fc.whole_photo(job.image)
            self.corner_view.set_corners(job.corners)
            self._corners_changed()

    def set_corners(self, corners):
        """Corners typed in (tests, or a later 'paste corners'): as if they were dragged there."""
        if self.job is not None:
            self.corner_view.set_corners(corners)
            self._corners_dragged()

    def _corners_dragged(self):
        job = self.job
        if job is not None:
            job.corners = self.corner_view.corners.copy()
            self._corners_changed()

    def _corners_changed(self):
        self._timer.start()

    def _redo_preview(self):
        job = self.job
        if job is not None:
            self._refresh_preview(job)
            self._sync()

    def flush(self):
        """Do the waiting preview now (tests, and before the placements are made)."""
        if self._timer.isActive():
            self._timer.stop()
            self._redo_preview()

    # ------------------------------------------------------------------ the straightened facade and details
    def _refresh_preview(self, job: PhotoJob, find: bool | None = None):
        wall = self.wall(job.wall_index)
        job.preview = fc.straighten(job.image, job.corners, fc.facade_size(job.corners, wall.aspect, PREVIEW_SIDE))
        if find is None:
            find = not job.edited  # boxes moved by hand stay where they were put
        if find:
            job.details = fc.find_details(job.preview, wall.length, wall.height)

    def find_details(self):
        job = self.job
        if job is not None:
            job.edited = False
            self._refresh_preview(job, find=True)
            self._sync()

    def _details_edited(self):
        job = self.job
        if job is not None:
            job.edited = True
            job.details = self.detail_view.details
            self._fill_detail_list()

    def delete_detail(self):
        i = self.detail_view.selected
        if self.job is not None and i is not None:
            self.detail_view.details.pop(i)
            self.detail_view.select(None)
            self.detail_view.update()
            self._details_edited()

    def _kind_chosen(self, _i):
        kind = self.kind_box.currentData()
        self.detail_view.new_kind = kind
        i = self.detail_view.selected
        if self.job is not None and i is not None and self.detail_view.details[i].kind != kind:
            self.detail_view.details[i].kind = kind
            self.detail_view.update()
            self._details_edited()

    def _view_picked(self, i):
        self.detail_list.blockSignals(True)
        self.detail_list.setCurrentRow(i)
        self.detail_list.blockSignals(False)
        if i >= 0:
            self.kind_box.blockSignals(True)
            self.kind_box.setCurrentIndex(fc.DETAIL_KINDS.index(self.detail_view.details[i].kind))
            self.kind_box.blockSignals(False)
            self.detail_view.new_kind = self.kind_box.currentData()

    def _list_picked(self, i):
        self.detail_view.select(i if i >= 0 else None)
        self._view_picked(i)

    def _item_ticked(self, item):
        i = self.detail_list.row(item)
        job = self.job
        if job is not None and 0 <= i < len(job.details):
            keep = item.checkState() == Qt.Checked
            if job.details[i].keep != keep:
                job.details[i].keep = keep
                job.edited = True
                self.detail_view.update()
                self._fill_detail_note()

    def _fill_detail_list(self):
        job = self.job
        self.detail_list.blockSignals(True)
        self.detail_list.clear()
        if job is not None:
            wall = self.wall(job.wall_index)
            seen = {}
            for d in job.details:
                seen[d.kind] = seen.get(d.kind, 0) + 1
                w, h = d.size(wall)
                item = QtWidgets.QListWidgetItem(f"{fc.KIND_LABELS[d.kind]} {seen[d.kind]} · {w:.2f} × {h:.2f} m")
                item.setFlags(item.flags() | Qt.ItemIsUserCheckable)
                item.setCheckState(Qt.Checked if d.keep else Qt.Unchecked)
                item.setForeground(QtGui.QColor(KIND_COLORS[d.kind]))
                self.detail_list.addItem(item)
            sel = self.detail_view.selected
            if sel is not None:
                self.detail_list.setCurrentRow(sel)
        self.detail_list.blockSignals(False)
        self._fill_detail_note()

    def _fill_detail_note(self):
        job = self.job
        if job is None:
            self.detail_note.setText("")
            return
        counts = {}
        for d in job.details:
            if d.keep:
                counts[d.kind] = counts.get(d.kind, 0) + 1
        parts = [f"{n} {fc.KIND_LABELS[k].lower()}{'s' if n != 1 else ''}" for k, n in counts.items()]
        self.detail_note.setText("Found: " + (", ".join(parts) if parts else "no details yet: drag on the wall "
                                                                             "to add one"))

    # ------------------------------------------------------------------ wall and mode
    def _wall_chosen(self, _i):
        job = self.job
        index = self.wall_box.currentData()
        if job is not None and index is not None and index != job.wall_index:
            job.wall_index = int(index)
            self._refresh_preview(job)
            self._sync()

    def set_wall(self, index: int):
        self.wall_box.setCurrentIndex(self.wall_box.findData(index))

    @property
    def mode(self) -> str:
        return next(k for k, b in self.mode_buttons.items() if b.isChecked())

    def set_mode(self, mode: str):
        self.mode_buttons[mode].setChecked(True)

    @property
    def replace_old(self) -> bool:
        return self.replace_box.isChecked()

    def _sync(self):
        """Show the current photo, its corners, facade, details and wall."""
        job = self.job
        has = job is not None
        self.remove_btn.setEnabled(has)
        self.ok_btn.setEnabled(bool(self.jobs))
        self.corner_view.set_picture(job.image if has else None)
        if has:
            self.corner_view.set_corners(job.corners)
        self.detail_view.set_picture(job.preview if has else None)
        self.detail_view.set_details(job.details if has else [], self.detail_view.selected)
        self.wall_box.blockSignals(True)
        if has:
            self.wall_box.setCurrentIndex(self.wall_box.findData(job.wall_index))
        self.wall_box.blockSignals(False)
        self.wall_box.setEnabled(has)
        self._fill_detail_list()
        self._fill_wall_note()

    def _fill_wall_note(self):
        by_wall = {}
        for j in self.jobs:
            by_wall.setdefault(j.wall_index, []).append(j.name)
        twice = [self.wall(i).name for i, names in by_wall.items() if len(names) > 1]
        old = sum(len(fc.facade_stickers_on(self.project, self.wall(i))) for i in by_wall)
        notes = []
        if twice:
            notes.append(f"Two photos are on the {', '.join(twice)}: only the last one is used.")
        if old:
            notes.append(f"{old} facade sticker{'s' if old != 1 else ''} from before on "
                         f"{'these walls' if len(by_wall) > 1 else 'this wall'}.")
        self.wall_note.setText(" ".join(notes))

    # ------------------------------------------------------------------ the result
    def placements(self) -> list[fc.Placement]:
        """Each photo's facade at full size, ready for facade.apply_facades (one photo a wall: the last one)."""
        self.flush()
        mode = self.mode
        last = {j.wall_index: j for j in self.jobs}
        out = []
        for j in last.values():
            wall = self.wall(j.wall_index)
            picture = fc.straighten(j.image, j.corners, fc.facade_size(j.corners, wall.aspect))
            out.append(fc.Placement(wall, picture, [d for d in j.details], mode))
        return out
