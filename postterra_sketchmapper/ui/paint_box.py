"""The Paint on a surface window: the picture of one face, sticker or model part with the face's outline on it, a brush
and an eraser, and moving, turning and sizing the picture on the face (surface_paint.py does the work)."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import surface_paint as sp
from .material_boxes import ColourBox, swatch

Qt = QtCore.Qt

HOW = {"brush": "Drag to paint. Alt+click picks a colour up from the picture.",
       "eraser": "Drag to bring back what was there before you painted.",
       "move": "Drag the picture to where it belongs on the face (the dashed line), or type below."}
MORE = " Wheel: closer or further; right button: slide the paper. Ctrl+Z undoes a stroke."


class PaintView(QtWidgets.QWidget):
    """Shows the canvas; tells in picture pixels where the mouse is."""

    pressed = QtCore.Signal(float, float, bool)  # x, y, Alt held
    dragged = QtCore.Signal(float, float)
    released = QtCore.Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMinimumSize(420, 320)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)
        self.image, self.lines = np.full((8, 8, 3), 255, np.uint8), []
        self.ring = 10.0  # the brush's width in picture pixels, 0: none shown
        self.zoom, self.shift = 1.0, QtCore.QPointF(0, 0)
        self._at = self._slide = None

    def show_picture(self, image, lines, fit: bool = False):
        self.image = np.ascontiguousarray(image)
        self.lines = lines
        if fit:
            self.zoom, self.shift = 1.0, QtCore.QPointF(0, 0)
        self.update()

    def scale(self) -> float:
        h, w = self.image.shape[:2]
        return max(1e-6, min((self.width() - 24) / w, (self.height() - 24) / h)) * self.zoom

    def corner(self) -> QtCore.QPointF:
        h, w = self.image.shape[:2]
        k = self.scale()
        return QtCore.QPointF((self.width() - w * k) / 2, (self.height() - h * k) / 2) + self.shift

    def place(self, p) -> tuple:
        q = (QtCore.QPointF(p) - self.corner()) / self.scale()
        return q.x(), q.y()

    def paintEvent(self, _e):
        g = QtGui.QPainter(self)
        g.fillRect(self.rect(), self.palette().color(QtGui.QPalette.Mid))
        h, w, c = self.image.shape
        k, at = self.scale(), self.corner()
        where = QtCore.QRectF(at.x(), at.y(), w * k, h * k)
        if c == 4:
            g.fillRect(where, QtGui.QBrush(QtGui.QColor(200, 200, 200)))
            g.fillRect(where, QtGui.QBrush(QtGui.QColor(245, 245, 245), Qt.Dense4Pattern))
        fmt = QtGui.QImage.Format_RGBA8888 if c == 4 else QtGui.QImage.Format_RGB888
        g.setRenderHint(QtGui.QPainter.SmoothPixmapTransform, k < 1)
        g.drawImage(where, QtGui.QImage(self.image.data, w, h, w * c, fmt))
        g.setRenderHint(QtGui.QPainter.Antialiasing)
        g.translate(at)
        g.scale(k, k)
        for colour, style in ((QtGui.QColor(255, 255, 255), Qt.SolidLine), (QtGui.QColor(220, 40, 40), Qt.DashLine)):
            pen = QtGui.QPen(colour, 1.6, style)
            pen.setCosmetic(True)
            g.setPen(pen)
            for line in self.lines:
                pts = [QtCore.QPointF(float(x), float(y)) for x, y in line]
                g.drawLine(*pts) if len(pts) == 2 else g.drawPolygon(pts)
        if self.ring and self._at is not None:
            for colour in (QtGui.QColor(255, 255, 255), QtGui.QColor(0, 0, 0)):
                pen = QtGui.QPen(colour, 1.0 if colour.red() == 0 else 2.5)
                pen.setCosmetic(True)
                g.setPen(pen)
                g.drawEllipse(QtCore.QPointF(*self.place(self._at)), self.ring / 2, self.ring / 2)
        g.end()

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.pressed.emit(*self.place(e.position()), bool(e.modifiers() & Qt.AltModifier))
        elif e.button() in (Qt.RightButton, Qt.MiddleButton):
            self._slide = e.position()

    def mouseMoveEvent(self, e):
        self._at = e.position()
        if self._slide is not None:
            self.shift += e.position() - self._slide
            self._slide = e.position()
        elif e.buttons() & Qt.LeftButton:
            self.dragged.emit(*self.place(e.position()))
        self.update()

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton:
            self.released.emit()
        else:
            self._slide = None

    def leaveEvent(self, _e):
        self._at = None
        self.update()

    def wheelEvent(self, e):
        before = self.place(e.position())
        self.zoom = min(40.0, max(0.3, self.zoom * 1.2 ** (e.angleDelta().y() / 120)))
        self.shift += e.position() - (self.corner() + QtCore.QPointF(*before) * self.scale())
        self.update()


class PaintBox(QtWidgets.QDialog):
    """*choices*: [(label, loader of the Surface)]. *put(surface, picture, uv)* gives a painted one to the design; it
    raises ValueError."""

    def __init__(self, parent, choices, put):
        super().__init__(parent)
        self.setWindowTitle("Paint on a surface")
        self.resize(960, 640)
        self.choices, self.put = choices, put
        self.surface = self.canvas = None
        self.dirty = False  # something to put on the design
        self._stale = False  # painted since the picture was last laid
        self._from = None  # where a drag of the picture started
        self.colour = (200, 30, 30)
        self.view = PaintView()
        self.which = QtWidgets.QComboBox()
        self.which.addItems([label for label, _f in choices])
        self.tools = QtWidgets.QButtonGroup(self)
        tools = QtWidgets.QHBoxLayout()
        self.tool = {}
        for k, label in (("brush", "Brush"), ("eraser", "Eraser"), ("move", "Move picture")):
            b = self.tool[k] = QtWidgets.QPushButton(label, checkable=True, autoDefault=False)
            self.tools.addButton(b)
            tools.addWidget(b)
            b.toggled.connect(lambda on: on and self._tool_changed())
        self.size_ = self._spin(0.1, 5000, " cm", 30, self._ring)
        self.soft = self._spin(0, 100, " %", 30)
        self.opacity = self._spin(1, 100, " %", 100)
        self.paint = QtWidgets.QPushButton("Colour…", autoDefault=False)
        self.paint.clicked.connect(lambda: self._pick_colour())
        ral = QtWidgets.QPushButton("RAL or typed…", autoDefault=False)
        ral.clicked.connect(lambda: self._pick_ral())
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.paint)
        row.addWidget(ral)
        self.across, self.up = (self._spin(-1000, 1000, " m", 0, self._moved, 3, 0.05) for _ in range(2))
        self.turn = self._spin(-360, 360, "°", 0, self._moved, 1, 5)
        self.bigger = self._spin(1, 10000, " %", 100, self._moved, 1, 5)
        self.moves = (self.across, self.up, self.turn, self.bigger)
        form = QtWidgets.QFormLayout()
        form.addRow("Surface", self.which)
        form.addRow(tools)
        for label, w in (("Brush width", self.size_), ("Softness", self.soft), ("Opacity", self.opacity)):
            form.addRow(label, w)
        form.addRow("Colour", row)
        for label, w in (("Picture right", self.across), ("Picture up", self.up), ("Picture turned", self.turn),
                         ("Picture size", self.bigger)):
            form.addRow(label, w)
        self.undo_, self.redo_ = (QtWidgets.QPushButton(t, autoDefault=False) for t in ("Undo", "Redo"))
        self.undo_.clicked.connect(lambda: self.step(False))
        self.redo_.clicked.connect(lambda: self.step(True))
        for keys, again in (("Ctrl+Z", False), ("Ctrl+Y", True)):
            QtGui.QShortcut(QtGui.QKeySequence(keys), self, lambda a=again: self.step(a))
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.undo_)
        row.addWidget(self.redo_)
        form.addRow(row)
        self.said = QtWidgets.QLabel()
        self.said.setWordWrap(True)
        self.said.setProperty("muted", True)
        form.addRow(self.said)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Apply
                                          | QtWidgets.QDialogButtonBox.Cancel)
        btns.button(btns.StandardButton.Ok).setText("Put it on")
        btns.accepted.connect(self._ok)
        btns.rejected.connect(self.reject)
        btns.button(btns.StandardButton.Apply).clicked.connect(lambda: self.apply())
        side = QtWidgets.QWidget()
        side.setFixedWidth(310)
        v = QtWidgets.QVBoxLayout(side)
        v.addLayout(form)
        v.addStretch(1)
        v.addWidget(btns)
        lay = QtWidgets.QHBoxLayout(self)
        lay.addWidget(self.view, 1)
        lay.addWidget(side)
        self.view.pressed.connect(self._press)
        self.view.dragged.connect(self._drag)
        self.view.released.connect(self._release)
        self._show_colour()
        self.tool["brush"].setChecked(True)
        self._row = -1
        self.load(0)
        self.which.currentIndexChanged.connect(self._other)

    def _spin(self, lo, hi, suffix, value, changed=None, digits=0, step=1.0):
        w = QtWidgets.QDoubleSpinBox()
        w.setDecimals(digits if digits or lo >= 1 or lo <= 0 else 1)
        w.setRange(lo, hi)
        w.setSuffix(suffix)
        w.setSingleStep(step)
        w.setValue(value)
        w.setKeyboardTracking(False)
        if changed is not None:
            w.valueChanged.connect(lambda *_: changed())
        return w

    # ------------------------------------------------------------------ which surface
    def load(self, row: int) -> bool:
        try:
            s = self.choices[row][1]()
        except (ValueError, IndexError) as e:
            self.said.setText(str(e))
            return False
        self.surface, self.canvas, self.dirty, self._stale, self._row = s, sp.Canvas(s.image), False, False, row
        self.uv = s.uv
        self._zero()
        can = s.kind != "sticker"
        self.tool["move"].setEnabled(can)
        self.tool["move"].setToolTip("" if can else "Move, turn and size a sticker in the 3D view")
        if not can and self.tool["move"].isChecked():
            self.tool["brush"].setChecked(True)
        self.size_.setValue(max(1.0, round(100 * max(s.size) * 0.05)))
        self._tool_changed()
        self.view.show_picture(self.canvas.image, s.outline, fit=True)
        self._buttons()
        return True

    def _other(self, row: int) -> None:
        if row == self._row:
            return
        if self.dirty and not self.apply():  # what was painted stays
            self.which.setCurrentIndex(self._row)
            return
        if not self.load(row):
            self.which.setCurrentIndex(self._row)

    def _zero(self) -> None:
        for w, v in zip(self.moves, (0, 0, 0, 100)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)

    # ------------------------------------------------------------------ brush
    @property
    def mode(self) -> str:
        return next((k for k, b in self.tool.items() if b.isChecked()), "brush")

    def _tool_changed(self) -> None:
        self.said.setText(HOW[self.mode] + MORE)
        for w in self.moves:
            w.setEnabled(self.tool["move"].isEnabled())
        self._ring()

    def _ring(self) -> None:
        if self.surface is not None:
            self.view.ring = self.pixels() if self.mode != "move" else 0.0
            self.view.update()

    def pixels(self) -> float:
        return self.size_.value() / 100 * self.surface.pixels_per_metre

    def _show_colour(self) -> None:
        self.paint.setIcon(swatch(np.full((8, 8, 3), self.colour, np.uint8), 18))

    def _pick_colour(self) -> None:
        c = QtWidgets.QColorDialog.getColor(QtGui.QColor(*self.colour), self, "Brush colour")
        if c.isValid():
            self.colour = (c.red(), c.green(), c.blue())
            self._show_colour()

    def _pick_ral(self) -> None:
        dlg = ColourBox(self, "Brush colour")
        if dlg.exec() == QtWidgets.QDialog.Accepted and dlg.choice() is not None:
            self.colour = tuple(dlg.choice()[1])
            self._show_colour()

    def _press(self, x, y, alt) -> None:
        if self.surface is None:
            return
        if self.mode == "move":
            self._from = (x, y, self.across.value(), self.up.value())
            return
        if alt:
            h, w = self.canvas.image.shape[:2]
            if 0 <= x < w and 0 <= y < h:
                self.colour = tuple(int(c) for c in self.canvas.image[int(y), int(x), :3])
                self._show_colour()
            return
        self.canvas.start(x, y, self.pixels(), self.colour, self.soft.value() / 100, self.opacity.value() / 100,
                          erase=self.mode == "eraser")
        self.view.update()

    def _drag(self, x, y) -> None:
        if self.mode == "move":
            if self._from is not None:
                x0, y0, a, u = self._from
                k = self.surface.pixels_per_metre
                for w, v in ((self.across, a + (x - x0) / k), (self.up, u - (y - y0) / k)):
                    w.blockSignals(True)
                    w.setValue(v)
                    w.blockSignals(False)
                self._moved(done=False)
            return
        self.canvas.to(x, y)
        self.view.update()

    def _release(self) -> None:
        if self.mode == "move":
            if self._from is not None:
                self._from = None
                self._moved()
        elif self.canvas is not None and self.canvas.finish():
            self.dirty = self._stale = True
        self._buttons()

    # ------------------------------------------------------------------ moving the picture
    def _moved(self, done: bool = True) -> None:
        s = self.surface
        if s is None or s.kind == "sticker":
            return
        how = (self.across.value(), self.up.value(), self.turn.value(), self.bigger.value() / 100)
        if s.kind == "part":
            self.uv = s.moved_uv(how[0] / s.size[0], how[1] / s.size[1], how[2], how[3])
            self.view.lines = sp.part_outline(self.uv, s.mesh[0], s.image.shape, s.mesh[1])
            self.dirty = True
            self.view.update()
            return
        if self._stale:  # painted since: the strokes come along
            self._kept = self.canvas.clean.copy()
            s.lay(self.canvas.image)
            self._stale = False
            self._clean_moves = True
        image = s.placed(*how)
        if done:
            clean = None
            if getattr(self, "_clean_moves", False):
                was = s.source
                s.lay(self._kept)
                clean = s.placed(*how)
                s.source = was
            self.canvas.replace(image, clean)
            self.dirty = True
            self._buttons()
        self.view.show_picture(self.canvas.image if done else image, s.outline)

    def step(self, again: bool) -> None:
        """Undo (or redo) a stroke or a move of the picture."""
        if self.canvas is None or not (self.canvas.redo() if again else self.canvas.undo()):
            return
        self.dirty = self._stale = True
        self._zero()
        self.uv = self.surface.uv
        if self.surface.kind == "part":
            self._moved()
        self.view.show_picture(self.canvas.image, self.view.lines)
        self._buttons()

    def _buttons(self) -> None:
        self.undo_.setEnabled(self.canvas is not None and self.canvas.can_undo)
        self.redo_.setEnabled(self.canvas is not None and self.canvas.can_redo)

    # ------------------------------------------------------------------ to the design
    def apply(self) -> bool:
        if self.surface is None or not self.dirty:
            return True
        self.canvas.finish()
        try:
            self.put(self.surface, self.canvas.image, self.uv)
        except ValueError as e:
            self.said.setText(str(e))
            return False
        self.dirty = False
        return True

    def _ok(self) -> None:
        if self.apply():
            self.accept()

    def reject(self) -> None:
        if self.dirty and not self.sure():
            return
        super().reject()

    def sure(self) -> bool:
        return QtWidgets.QMessageBox.question(self, "Paint on a surface", "Throw away what you painted since it was "
                                              "last put on?") == QtWidgets.QMessageBox.Yes
