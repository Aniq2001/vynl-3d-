"""The "Ornament from a photo" window: a photo of a rose window, a grille, a carved or pierced panel or a railing,
traced and cleaned up by itself (ornament.py), shown before anything goes on the model.

Left, the photo straightened, with what was traced drawn over it. Right, the clean piece seen from the front: its
frame, its tracery and its glass, in the photo's colours. Under them, what was found in plain words, and the few
things to choose: its size, how deep its bars are, the clean-up (Repeats, Mirrored, Bars thinner / thicker; Auto
finds them), glass in the openings, and where it goes (pushed into a wall, hung on a wall, or stood on the
ground). "Place it" closes the window; the main window then asks for the click (ui/ornamenttools.py).
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import ornament as orn
from .facade_dialog import PHOTO_FILTER, qimage

TRACE_COLOUR = QtGui.QColor(0, 200, 255)
FRAME_COLOUR = QtGui.QColor(255, 150, 40)


def _path(geom, to_widget) -> QtGui.QPainterPath:
    """A painter path of a shapely (Multi)Polygon, holes included (odd-even fill)."""
    path = QtGui.QPainterPath()
    path.setFillRule(Qt.OddEvenFill)
    for poly in orn._polys(geom):
        for ring in [poly.exterior, *poly.interiors]:
            pts = [to_widget(x, y) for x, y in np.asarray(ring.coords)]
            path.addPolygon(QtGui.QPolygonF(pts))
            path.closeSubpath()
    return path


class _View(QtWidgets.QWidget):
    """A square-ish view of field units fitted into the widget (y up)."""

    def __init__(self, title: str, parent=None):
        super().__init__(parent)
        self.title = title
        self.trace: orn.Trace | None = None
        self.setMinimumSize(300, 300)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Expanding)

    def set_trace(self, tr):
        self.trace = tr
        self.update()

    def half(self) -> tuple:
        return self.trace.extent if self.trace is not None else (1.0, 1.0)

    def fit(self) -> QtCore.QRectF:
        eu, ev = self.half()
        r = QtCore.QRectF(self.rect()).adjusted(8, 26, -8, -8)
        s = min(r.width() / (2 * eu), r.height() / (2 * ev))
        return QtCore.QRectF(r.center().x() - eu * s, r.center().y() - ev * s, 2 * eu * s, 2 * ev * s)

    def to_widget(self, u: float, v: float) -> QtCore.QPointF:
        eu, ev = self.half()
        r = self.fit()
        return QtCore.QPointF(r.left() + (u + eu) / (2 * eu) * r.width(), r.top() + (ev - v) / (2 * ev) * r.height())

    def paint_title(self, p: QtGui.QPainter):
        p.setPen(self.palette().color(QtGui.QPalette.WindowText))
        f = p.font()
        f.setBold(True)
        p.setFont(f)
        p.drawText(QtCore.QRectF(8, 2, self.width() - 16, 22), Qt.AlignLeft | Qt.AlignVCenter, self.title)
        f.setBold(False)
        p.setFont(f)


class TraceView(_View):
    """The photo, straightened, with the traced openings (blue) and the frame's steps (orange) over it."""

    def __init__(self, parent=None):
        super().__init__("From the photo", parent)
        self.setObjectName("OrnamentTraceView")
        self._pixmap = None

    def set_trace(self, tr):
        self._pixmap = None if tr is None or tr.straight is None else QtGui.QPixmap.fromImage(qimage(tr.straight))
        super().set_trace(tr)

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setRenderHint(QtGui.QPainter.SmoothPixmapTransform)
        self.paint_title(p)
        tr = self.trace
        if tr is None or self._pixmap is None:
            p.end()
            return
        p.drawPixmap(self.fit(), self._pixmap, QtCore.QRectF(self._pixmap.rect()))
        pen = QtGui.QPen(FRAME_COLOUR, 1.6, Qt.DashLine)
        p.setPen(pen)
        p.setBrush(Qt.NoBrush)
        for a, b, _f in tr.rings:
            for off in {a, b}:
                p.drawPath(_path(tr.field_polygon(off), self.to_widget))
        p.setPen(QtGui.QPen(TRACE_COLOUR, 1.8))
        p.drawPath(_path(tr.openings, self.to_widget))
        p.end()


class PieceView(_View):
    """The clean piece from the front, in the photo's colours: the frame's steps shaded by how far forward they
    stand, the tracery, the glass behind (or the wall, when the openings are left open)."""

    def __init__(self, parent=None):
        super().__init__("The clean piece", parent)
        self.setObjectName("OrnamentPieceView")
        self.glass = True
        self.caption = ""

    def half(self) -> tuple:
        if self.trace is None:
            return (1.0, 1.0)
        ou, ov = self.trace.outer
        return (ou * 1.06, ov * 1.06)

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        self.paint_title(p)
        tr = self.trace
        if tr is None:
            p.end()
            return
        wall = QtGui.QColor(206, 202, 194)
        p.fillRect(self.fit(), wall)
        edge = QtGui.QPen(QtGui.QColor(0, 0, 0, 70), 0.8)
        fc = np.asarray(tr.frame_colour, float)
        for a, b, front in tr.rings:
            shade = 0.82 + 0.18 * float(front)
            p.setPen(edge)
            p.setBrush(QtGui.QColor(*np.clip(fc * shade, 0, 255).astype(int)))
            p.drawPath(_path(orn._ring(tr, a, b), self.to_widget))
        p.setPen(Qt.NoPen)
        p.setBrush(QtGui.QColor(*tr.glass_colour) if self.glass else QtGui.QColor(70, 68, 64))
        p.drawPath(_path(tr.field_polygon(), self.to_widget))
        p.setPen(edge)
        p.setBrush(QtGui.QColor(*tr.solid_colour))
        p.drawPath(_path(tr.solid(), self.to_widget))
        if self.caption:
            p.setPen(self.palette().color(QtGui.QPalette.WindowText))
            r = self.fit()
            p.drawText(QtCore.QRectF(r.left(), r.bottom() - 22, r.width(), 20), Qt.AlignCenter, self.caption)
        p.end()


class OrnamentDialog(QtWidgets.QDialog):
    """Pick a photo; see the trace and the clean piece; choose its size and where it goes; Place it."""

    def __init__(self, photo=None, name: str = "", parent=None, textured: bool = True):
        super().__init__(parent)
        self.setObjectName("OrnamentDialog")
        self.setWindowTitle("Ornament from a photo")
        self.photo = None if photo is None else np.asarray(photo)
        self.photo_name = name
        self.trace: orn.Trace | None = None
        self.error = ""
        self._busy = False
        self._sized_for = None  # the trace the size boxes were last set for (its shape)

        lay = QtWidgets.QVBoxLayout(self)
        intro = QtWidgets.QLabel("A photo of a rose window, a grille, a carved or pierced panel or a railing becomes a "
                                 "clean 3D piece: the solid parts and the openings are traced, the photo is "
                                 "straightened, and its repeats are found so one clean piece is copied all round.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        lay.addWidget(intro)
        views = QtWidgets.QHBoxLayout()
        self.trace_view = TraceView()
        self.piece_view = PieceView()
        views.addWidget(self.trace_view, 1)
        views.addWidget(self.piece_view, 1)
        lay.addLayout(views, 1)
        self.found = QtWidgets.QLabel()
        self.found.setObjectName("OrnamentFound")
        f = self.found.font()
        f.setBold(True)
        self.found.setFont(f)
        self.found.setWordWrap(True)
        lay.addWidget(self.found)
        self.notes = QtWidgets.QLabel()
        self.notes.setObjectName("OrnamentNotes")
        self.notes.setWordWrap(True)
        self.notes.setProperty("muted", True)
        lay.addWidget(self.notes)

        grid = QtWidgets.QGridLayout()
        grid.setHorizontalSpacing(14)
        self.size_box = QtWidgets.QDoubleSpinBox()
        self.size_box.setObjectName("OrnamentSize")
        self.size_box.setRange(0.1, 50.0)
        self.size_box.setDecimals(2)
        self.size_box.setSingleStep(0.1)
        self.size_box.setSuffix(" m")
        self.size_box.setToolTip("Across the outside of its frame (a photo has no scale: type the real size)")
        self.depth_box = QtWidgets.QDoubleSpinBox()
        self.depth_box.setObjectName("OrnamentDepth")
        self.depth_box.setRange(0.005, 2.0)
        self.depth_box.setDecimals(3)
        self.depth_box.setSingleStep(0.01)
        self.depth_box.setSuffix(" m")
        self.depth_box.setToolTip("How deep the tracery or bars are")
        self.repeats = QtWidgets.QSpinBox()
        self.repeats.setObjectName("OrnamentRepeats")
        self.repeats.setRange(0, orn.MAX_FOLD)
        self.repeats.setSpecialValueText("Auto")
        self.repeats.setToolTip("How many times it turns round (a rose's petals) or repeats across (a railing's "
                                "bars); Auto finds it, 1 traces it as it is")
        self.mirror = QtWidgets.QCheckBox("Mirrored")
        self.mirror.setObjectName("OrnamentMirror")
        self.mirror.setTristate(True)
        self.mirror.setCheckState(Qt.PartiallyChecked)
        self.mirror.setToolTip("Each piece the same both sides (a half-tick: found by itself)")
        self.bars = QtWidgets.QSlider(Qt.Horizontal)
        self.bars.setObjectName("OrnamentBars")
        self.bars.setRange(-10, 10)
        self.bars.setValue(0)
        self.bars.setToolTip("Move it if the traced bars are thinner or thicker than in the photo")
        bars_row = QtWidgets.QHBoxLayout()
        for w in (QtWidgets.QLabel("thinner"), self.bars, QtWidgets.QLabel("thicker")):
            bars_row.addWidget(w)
        self.glass = QtWidgets.QCheckBox("Glass in the openings")
        self.glass.setObjectName("OrnamentGlass")
        self.glass.setChecked(True)
        self.real = QtWidgets.QCheckBox("Real textures: stone, metal, glass")
        self.real.setObjectName("OrnamentRealTextures")
        self.real.setChecked(bool(textured))
        self.place_buttons = {}
        place_row = QtWidgets.QHBoxLayout()
        group = QtWidgets.QButtonGroup(self)
        for key in orn.PLACES:
            b = QtWidgets.QRadioButton(orn.PLACE_WORDS[key])
            b.setObjectName(f"OrnamentPlace_{key}")
            group.addButton(b)
            place_row.addWidget(b)
            self.place_buttons[key] = b
        place_row.addStretch(1)
        self.place_buttons["wall"].setToolTip("Its outline is drawn on the wall and pushed in, the piece put in the "
                                              "recess (like the Designs library's windows)")
        self.place_buttons["facade"].setToolTip("On the wall's face, nothing cut (a panel or a grille fixed on it)")
        self.place_buttons["ground"].setToolTip("Upright on the ground or a floor (a railing, a gate, a screen)")
        grid.addWidget(QtWidgets.QLabel("Size across"), 0, 0)
        grid.addWidget(self.size_box, 0, 1)
        grid.addWidget(QtWidgets.QLabel("Bar depth"), 0, 2)
        grid.addWidget(self.depth_box, 0, 3)
        grid.addWidget(QtWidgets.QLabel("Repeats"), 1, 0)
        grid.addWidget(self.repeats, 1, 1)
        grid.addWidget(self.mirror, 1, 2, 1, 2)
        grid.addWidget(QtWidgets.QLabel("Bars"), 2, 0)
        grid.addLayout(bars_row, 2, 1, 1, 3)
        grid.addWidget(self.glass, 3, 0, 1, 2)
        grid.addWidget(self.real, 3, 2, 1, 2)
        grid.addWidget(QtWidgets.QLabel("Where it goes"), 4, 0)
        grid.addLayout(place_row, 4, 1, 1, 3)
        lay.addLayout(grid)

        buttons = QtWidgets.QHBoxLayout()
        self.other = QtWidgets.QPushButton("Other photo…")
        self.other.setObjectName("OrnamentOtherPhoto")
        self.other.clicked.connect(self.choose_photo)
        buttons.addWidget(self.other)
        buttons.addStretch(1)
        cancel = QtWidgets.QPushButton("Cancel")
        cancel.clicked.connect(self.reject)
        self.ok = QtWidgets.QPushButton("Place it")
        self.ok.setObjectName("OrnamentPlaceIt")
        self.ok.setDefault(True)
        self.ok.clicked.connect(self.accept)
        buttons.addWidget(cancel)
        buttons.addWidget(self.ok)
        lay.addLayout(buttons)

        self._timer = QtCore.QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(250)
        self._timer.timeout.connect(self.retrace)
        for sig in (self.repeats.valueChanged, self.bars.valueChanged, self.mirror.stateChanged):
            sig.connect(lambda *_: self._timer.start())
        for sig in (self.size_box.valueChanged, self.depth_box.valueChanged, self.glass.toggled):
            sig.connect(self._update_piece)
        self.resize(1040, 820)
        if self.photo is not None:
            self.retrace()
        else:
            self._show_nothing()

    # ------------------------------------------------------------------ the photo and its trace
    def choose_photo(self) -> bool:
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "A photo of the ornament", "", PHOTO_FILTER)
        if not path:
            return False
        return self.set_photo(path)

    def set_photo(self, photo, name: str = "") -> bool:
        """A new photo (a path or an RGB array): traced afresh, with everything found by itself."""
        from pathlib import Path

        try:
            if isinstance(photo, (str, Path)):
                name = name or Path(photo).name
                photo = orn.load_photo(photo)
        except OSError as e:
            QtWidgets.QMessageBox.warning(self, "Ornament from a photo", f"That photo can't be opened: {e}")
            return False
        self.photo = np.asarray(photo)
        self.photo_name = name
        self._sized_for = None
        for w, v in ((self.repeats, 0), (self.bars, 0)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.mirror.blockSignals(True)
        self.mirror.setCheckState(Qt.PartiallyChecked)
        self.mirror.blockSignals(False)
        self.retrace()
        return self.trace is not None

    def options(self) -> dict:
        """The clean-up the boxes ask for (None: find it)."""
        st = self.mirror.checkState()
        return {"fold": self.repeats.value() or None, "bars": self.bars.value() / 10.0,
                "mirror": None if st == Qt.PartiallyChecked else st == Qt.Checked}

    def retrace(self):
        if self.photo is None or self._busy:
            return
        self._busy = True
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            self.trace = orn.trace(self.photo, **self.options())
            self.error = ""
        except ValueError as e:
            self.trace, self.error = None, str(e)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
            self._busy = False
        self._show_trace()

    def _show_nothing(self):
        self.found.setText("Choose a photo of the ornament (Other photo…)")
        self.notes.setText("")
        self.ok.setEnabled(False)

    def _show_found(self, tr):
        """While a box is left on Auto, it says what was found ("Auto (16)", "Mirrored (found: yes)")."""
        self.repeats.setSpecialValueText(f"Auto ({tr.fold})" if tr is not None and tr.fold > 1 else "Auto")
        if self.mirror.checkState() == Qt.PartiallyChecked and tr is not None:
            found = "yes" if tr.mirror else "no"
            self.mirror.setText(f"Mirrored (found: {found})")
            self.mirror.setToolTip(f"Each piece the same both sides: found {found} (tick or untick to choose)")
        else:
            self.mirror.setText("Mirrored")
            self.mirror.setToolTip("Each piece the same both sides (a half-tick: found by itself)")

    def _show_trace(self):
        tr = self.trace
        self.trace_view.set_trace(tr)
        self.piece_view.set_trace(tr)
        self._show_found(tr)
        if tr is None:
            self.found.setText(self.error or "Nothing was traced")
            self.notes.setText("Use a close, straight-on photo with the openings showing dark (glass) or light "
                               "(sky) through it.")
            self.ok.setEnabled(False)
            return
        self.ok.setEnabled(True)
        self.found.setText(tr.summary())
        self.notes.setText(" · ".join(tr.notes))
        self._show_found(tr)
        if self._sized_for != tr.shape:  # a new kind of piece: its usual size, depth and place
            self._sized_for = tr.shape
            for box, v in ((self.size_box, orn.default_size(tr)), (self.depth_box, orn.default_thickness(tr))):
                box.blockSignals(True)
                box.setValue(v)
                box.blockSignals(False)
            place = "wall" if tr.shape == "round" else ("ground" if tr.name == "Railing" else "facade")
            self.place_buttons[place].setChecked(True)
        self._update_piece()

    def _update_piece(self, *_):
        tr = self.trace
        self.piece_view.glass = self.glass.isChecked()
        if tr is not None:
            L = orn.layout(tr, self.size_box.value(), self.depth_box.value(), self.place())
            self.piece_view.caption = f"{L.width:.2f} × {L.height:.2f} m"
        self.piece_view.update()

    # ------------------------------------------------------------------ what was chosen
    def place(self) -> str:
        return next((k for k, b in self.place_buttons.items() if b.isChecked()), "wall")

    def settings(self) -> dict:
        """What the main window needs to place it: place, size, thickness, glass, textured."""
        return {"place": self.place(), "size": float(self.size_box.value()), "thickness": float(self.depth_box.value()),
                "glass": self.glass.isChecked(), "textured": self.real.isChecked()}
