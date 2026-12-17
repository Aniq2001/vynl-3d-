"""The Shapes panel (in the panel tray, and the Shapes button on the tool rail): ready building shapes, like Canva's
shapes. Click a tile and the shape follows the mouse until a click on the ground drops it, or drag the tile onto the
3D view. Size, turn and height are set above the tiles. Every shape is drawn counter-clockwise (courtyards
clockwise), so its walls always face outwards, and a new shape takes the colours and textures new buildings get."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from ..modeling import SHAPES, preset_shape

SHAPE_MIME = "application/x-postterra-shape"
COLUMNS = 3
ICON = 40  # px, the drawing on a tile


def shape_pixmap(key: str, fill: str, line: str, size: int = ICON, dpr: float = 2.0) -> QtGui.QPixmap:
    """The shape's footprint seen from above, filled, on a clear background (courtyards stay clear)."""
    poly = preset_shape(key, 1.0, per_turn=48)  # centred, one unit across its longer side
    pm = QtGui.QPixmap(int(size * dpr), int(size * dpr))
    pm.setDevicePixelRatio(dpr)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    margin = size * 0.08
    span = size - 2 * margin
    path = QtGui.QPainterPath()
    path.setFillRule(Qt.OddEvenFill)
    for ring in [poly.exterior, *poly.interiors]:
        pts = [QtCore.QPointF(margin + (x + 0.5) * span, margin + (0.5 - y) * span) for x, y in ring.coords]
        path.addPolygon(QtGui.QPolygonF(pts))
        path.closeSubpath()
    p.fillPath(path, QtGui.QColor(fill))
    pen = QtGui.QPen(QtGui.QColor(line), 1.6)
    pen.setJoinStyle(Qt.RoundJoin)
    p.setPen(pen)
    p.drawPath(path)
    p.end()
    return pm


class ShapeTile(QtWidgets.QToolButton):
    """One shape: a click picks it, a drag carries it onto the 3D view."""

    def __init__(self, key: str, name: str, parent=None):
        super().__init__(parent)
        self.key, self.name = key, name
        self.setObjectName("ShapeTile")
        self.setText(name)
        self.setToolButtonStyle(Qt.ToolButtonTextUnderIcon)
        self.setIconSize(QtCore.QSize(ICON, ICON))
        self.setAutoRaise(True)
        self.setCursor(Qt.PointingHandCursor)
        self.setSizePolicy(QtWidgets.QSizePolicy.Expanding, QtWidgets.QSizePolicy.Fixed)
        self.setToolTip(f"{name}: click it, then click the ground · or drag it onto the 3D view")
        self._press = None

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._press = e.position().toPoint()
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if (self._press is not None and e.buttons() & Qt.LeftButton
                and (e.position().toPoint() - self._press).manhattanLength() >= QtWidgets.QApplication.startDragDistance()):
            self._press = None
            self.setDown(False)
            mime = QtCore.QMimeData()
            mime.setData(SHAPE_MIME, QtCore.QByteArray(self.key.encode("utf-8")))
            drag = QtGui.QDrag(self)
            drag.setMimeData(mime)
            drag.setPixmap(self.icon().pixmap(ICON, ICON))
            drag.setHotSpot(QtCore.QPoint(ICON // 2, ICON // 2))
            drag.exec(Qt.CopyAction)
            return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        self._press = None
        super().mouseReleaseEvent(e)


class ShapesPanel(QtWidgets.QWidget):
    """Search, size / turn / height, then the tiles in groups (Basic, Round and curved, Building plans)."""

    chosen = QtCore.Signal(str)  # the key of the shape clicked

    def __init__(self, height_source: QtWidgets.QDoubleSpinBox | None = None, parent=None):
        super().__init__(parent)
        self.setObjectName("ShapesPanel")
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(6)
        intro = QtWidgets.QLabel("Click a shape, then click the ground. Or drag it onto the 3D view.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        lay.addWidget(intro)
        self.search = QtWidgets.QLineEdit()
        self.search.setPlaceholderText("Search shapes")
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self.filter)
        lay.addWidget(self.search)

        form = QtWidgets.QFormLayout()
        form.setContentsMargins(0, 0, 0, 0)
        form.setSpacing(4)
        self.size_box = QtWidgets.QDoubleSpinBox()
        self.size_box.setRange(1.0, 500.0)
        self.size_box.setDecimals(1)
        self.size_box.setSingleStep(1.0)
        self.size_box.setValue(12.0)
        self.size_box.setSuffix(" m")
        self.size_box.setToolTip("How wide the shape is across its longer side")
        form.addRow("Size", self.size_box)
        self.turn = QtWidgets.QDoubleSpinBox()
        self.turn.setRange(-360.0, 360.0)
        self.turn.setDecimals(0)
        self.turn.setSingleStep(15.0)
        self.turn.setWrapping(True)
        self.turn.setSuffix("°")
        self.turn.setToolTip("Turn the shape before you place it (15° a step)")
        form.addRow("Turn", self.turn)
        self.height_box = QtWidgets.QDoubleSpinBox()
        self.height_box.setRange(0.0, 500.0)
        self.height_box.setDecimals(1)
        self.height_box.setSingleStep(0.5)
        self.height_box.setSuffix(" m")
        self.height_box.setToolTip("Flat: Push/Pull (P) pulls it up · or how tall the new building is (the same as "
                                   "New height)")
        self.height_box.setSpecialValueText("Flat")
        form.addRow("Height", self.height_box)
        lay.addLayout(form)
        if height_source is not None:  # one value: this box and New height move together
            self.height_box.setValue(height_source.value())
            self.height_box.valueChanged.connect(
                lambda v: height_source.setValue(v) if abs(height_source.value() - v) > 1e-9 else None)
            height_source.valueChanged.connect(
                lambda v: self.height_box.setValue(v) if abs(self.height_box.value() - v) > 1e-9 else None)
        else:
            self.height_box.setValue(6.0)

        self.tiles: list[ShapeTile] = []
        self._groups: list[tuple[QtWidgets.QLabel, QtWidgets.QGridLayout, list[ShapeTile]]] = []
        for group in dict.fromkeys(g for _k, _n, g in SHAPES):
            title = QtWidgets.QLabel(group)
            title.setObjectName("ShapeGroup")
            title.setProperty("muted", True)
            lay.addWidget(title)
            grid = QtWidgets.QGridLayout()
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setSpacing(2)
            tiles = []
            for i, (key, name, _g) in enumerate(s for s in SHAPES if s[2] == group):
                tile = ShapeTile(key, name)
                tile.clicked.connect(lambda _=False, k=key: self.chosen.emit(k))
                grid.addWidget(tile, i // COLUMNS, i % COLUMNS)
                tiles.append(tile)
            for c in range(COLUMNS):
                grid.setColumnStretch(c, 1)
            lay.addLayout(grid)
            self.tiles += tiles
            self._groups.append((title, grid, tiles))
        self.none = QtWidgets.QLabel("No shape has that name")
        self.none.setProperty("muted", True)
        self.none.hide()
        lay.addWidget(self.none)
        self.retint("#E6F1FB", "#185FA5")

    def size_turn(self) -> tuple[float, float]:
        return float(self.size_box.value()), float(self.turn.value())

    def retint(self, fill: str, line: str):
        """Draw the tiles in the theme's colours."""
        for tile in self.tiles:
            tile.setIcon(QtGui.QIcon(shape_pixmap(tile.key, fill, line)))

    def filter(self, text: str = ""):
        """Show only the shapes whose name has *text* in it (the search box)."""
        words = text.strip().lower().split()
        shown = 0
        for title, grid, tiles in self._groups:
            keep = [t for t in tiles if all(w in f"{t.name} {t.key}".lower() for w in words)]
            for tile in tiles:  # the matches close up, in their order, with no gaps between them
                grid.removeWidget(tile)
                tile.setVisible(tile in keep)
            for i, tile in enumerate(keep):
                grid.addWidget(tile, i // COLUMNS, i % COLUMNS)
            title.setVisible(bool(keep))
            shown += len(keep)
        self.none.setVisible(shown == 0)
        return shown
