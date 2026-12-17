"""The window shown before a DXF drawing is imported: which of its layers to take, how tall to make outlines the
drawing gives no height, which unit it is drawn in, and how many buildings that makes.

Every layer the drawing uses is listed with its colour and what is on it. Layers with closed outlines that are on in
the drawing start ticked (or, when none has closed outlines, the layers with lines that may close shapes together).
The count under the list follows the choices, with the size the outlines cover, so a drawing in the wrong unit shows
up before it is imported.
"""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import dxf_import
from .cadtools import UNITS

SWATCH = 12  # px
INTRO_BUILDINGS = ("Closed outlines on the ticked layers become buildings, each on a layer of the same name. Outlines "
                   "inside another outline are courtyards.")
INTRO_DRAWN = ("What is on the ticked layers comes in as it is drawn: lines as free lines, faces and meshes as models, "
               "blocks as components, texts as labels, each on a tag with the layer's name and colour.")


def _swatch(rgb) -> QtGui.QIcon:
    pm = QtGui.QPixmap(SWATCH, SWATCH)
    pm.fill(Qt.transparent)
    p = QtGui.QPainter(pm)
    try:
        p.setRenderHint(QtGui.QPainter.Antialiasing)
        p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 70), 1))
        p.setBrush(QtGui.QColor(*rgb))
        p.drawRoundedRect(QtCore.QRectF(0.5, 0.5, SWATCH - 1, SWATCH - 1), 3, 3)
    finally:
        p.end()
    return QtGui.QIcon(pm)


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def _size_text(w: float, h: float) -> str:
    if max(w, h) >= 1000:
        return f"{w / 1000:.1f} × {h / 1000:.1f} km"
    if max(w, h) >= 10:
        return f"{w:.0f} × {h:.0f} m"
    return f"{w:.1f} × {h:.1f} m"


class DxfImportDialog(QtWidgets.QDialog):
    def __init__(self, drawing: dxf_import.DxfDrawing, height: float = 6.0, parent=None):
        super().__init__(parent)
        self.drawing = drawing
        self.setWindowTitle(f"Import {Path(drawing.path).name}")
        self.setMinimumWidth(420)

        self.as_buildings = QtWidgets.QRadioButton("Buildings from outlines")
        self.as_buildings.setChecked(True)
        self.as_drawn = QtWidgets.QRadioButton("Everything as drawn")
        self.as_drawn.setToolTip("Lines, curves, faces and meshes at their own heights, blocks as components, texts "
                                 "as labels")
        self.as_drawn.setEnabled(getattr(drawing, "doc", None) is not None)
        ways = QtWidgets.QHBoxLayout()
        ways.addWidget(self.as_buildings)
        ways.addWidget(self.as_drawn)
        ways.addStretch(1)
        intro = self.intro = QtWidgets.QLabel(INTRO_BUILDINGS)
        intro.setWordWrap(True)

        self.layer_list = QtWidgets.QListWidget()
        self.layer_list.setObjectName("DxfLayers")
        self.layer_list.setIconSize(QtCore.QSize(SWATCH, SWATCH))
        self.layer_list.setMinimumHeight(160)
        self._fill_layers()
        all_btn = QtWidgets.QPushButton("All")
        none_btn = QtWidgets.QPushButton("None")
        for b in (all_btn, none_btn):
            b.setProperty("flat", True)
            b.setCursor(Qt.PointingHandCursor)
        all_btn.clicked.connect(self.select_all)
        none_btn.clicked.connect(self.select_none)
        picks = QtWidgets.QHBoxLayout()
        picks.addWidget(QtWidgets.QLabel("Layers"))
        picks.addStretch(1)
        picks.addWidget(all_btn)
        picks.addWidget(none_btn)

        self.height_box = QtWidgets.QDoubleSpinBox()
        self.height_box.setRange(0.5, 1000.0)
        self.height_box.setDecimals(1)
        self.height_box.setSingleStep(0.5)
        self.height_box.setSuffix(" m")
        self.height_box.setValue(float(height))
        self.height_box.setToolTip("Outlines with a thickness, or drawn as a roof over a base, keep their own height.")
        self.units = QtWidgets.QComboBox()
        for label, scale in UNITS:
            self.units.addItem(self._auto_label() if scale is None else label, scale)
        self.units.setToolTip("The unit the drawing is in; it is converted to metres.")
        self.min_area = QtWidgets.QDoubleSpinBox()
        self.min_area.setRange(0.0, 10000.0)
        self.min_area.setDecimals(1)
        self.min_area.setSuffix(" m²")
        self.min_area.setValue(1.0)
        self.min_area.setToolTip("Smaller outlines (symbols, text boxes, hatching) are left out.")
        form = QtWidgets.QFormLayout()
        form.addRow("Height", self.height_box)
        form.addRow("Drawing unit", self.units)
        form.addRow("Leave out under", self.min_area)

        self.summary = QtWidgets.QLabel()
        self.summary.setObjectName("DxfSummary")
        self.summary.setWordWrap(True)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.ok_button = btns.button(QtWidgets.QDialogButtonBox.Ok)
        self.ok_button.setDefault(True)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(ways)
        lay.addWidget(intro)
        lay.addLayout(picks)
        lay.addWidget(self.layer_list, 1)
        lay.addLayout(form)
        lay.addWidget(self.summary)
        lay.addWidget(btns)

        self._timer = QtCore.QTimer(self, singleShot=True, interval=120)  # big drawings: count once ticking stops
        self._timer.timeout.connect(self.refresh)
        self.layer_list.itemChanged.connect(lambda _i: self._timer.start())
        self.units.currentIndexChanged.connect(lambda _i: self._timer.start())
        self.min_area.valueChanged.connect(lambda _v: self._timer.start())
        self._other_ticks = {n: bool(i.shapes or i.lines or i.others) for n, i in drawing.layers.items()}
        self.as_drawn.toggled.connect(self._way_changed)
        self.refresh()

    # ------------------------------------------------------------------ the layer list
    def _auto_label(self) -> str:
        d = self.drawing
        if d.unit_scale is None:
            return "Auto (the file doesn't say: metres)"
        return f"Auto (the file says {d.unit_name or 'metres'})"

    def _fill_layers(self):
        layers = sorted(self.drawing.layers.values(), key=lambda lay: lay.name.lower())
        with_outlines = [lay for lay in layers if lay.visible and lay.shapes]
        ticked = with_outlines or [lay for lay in layers if lay.visible and lay.lines]
        for lay in layers:
            bits = []
            if lay.shapes:
                bits.append(_plural(lay.shapes, "outline"))
            if lay.lines:
                bits.append(_plural(lay.lines, "line"))
            if lay.others:
                bits.append(f"{_plural(lay.others, 'other thing')}")
            if not bits:
                bits.append("nothing to import")
            if not lay.visible:
                bits.append("off in the drawing")
            item = QtWidgets.QListWidgetItem(_swatch(lay.color), f"{lay.name}   ·  {', '.join(bits)}")
            item.setData(Qt.UserRole, lay.name)
            item.setFlags(Qt.ItemIsEnabled | Qt.ItemIsUserCheckable)
            item.setCheckState(Qt.Checked if any(lay is t for t in ticked) else Qt.Unchecked)
            self.layer_list.addItem(item)

    def _items(self):
        return [self.layer_list.item(i) for i in range(self.layer_list.count())]

    def _tick_all(self, state):
        self.layer_list.blockSignals(True)
        for item in self._items():
            item.setCheckState(state)
        self.layer_list.blockSignals(False)
        self._timer.start()

    def select_all(self):
        self._tick_all(Qt.Checked)

    def select_none(self):
        self._tick_all(Qt.Unchecked)

    # ------------------------------------------------------------------ buildings, or everything as drawn
    def everything(self) -> bool:
        return self.as_drawn.isChecked()

    def _way_changed(self, drawn: bool):
        """Each way keeps its own ticks; heights and smallest areas are for buildings only."""
        now = {it.data(Qt.UserRole): it.checkState() == Qt.Checked for it in self._items()}
        self.layer_list.blockSignals(True)
        for it in self._items():
            it.setCheckState(Qt.Checked if self._other_ticks.get(it.data(Qt.UserRole)) else Qt.Unchecked)
        self.layer_list.blockSignals(False)
        self._other_ticks = now
        self.height_box.setEnabled(not drawn)
        self.min_area.setEnabled(not drawn)
        self.intro.setText(INTRO_DRAWN if drawn else INTRO_BUILDINGS)
        self.refresh()

    def _refresh_drawn(self):
        layers = [self.drawing.layers[n] for n in self.chosen_layers()]
        n = sum(i.shapes + i.lines + i.others for i in layers)
        self.summary.setText(f"{_plural(n, 'thing')} on {_plural(len(layers), 'layer')}. Layers that are off in the "
                             "drawing come in as hidden tags." if n else "Tick the layers to bring in.")
        self.ok_button.setEnabled(n > 0)
        self.ok_button.setText("Import as drawn")

    # ------------------------------------------------------------------ what was chosen
    def chosen_layers(self) -> list[str]:
        return [it.data(Qt.UserRole) for it in self._items() if it.checkState() == Qt.Checked]

    def unit_scale(self) -> float:
        scale = self.units.currentData()
        return float(scale) if scale is not None else float(self.drawing.unit_scale or 1.0)

    def choices(self) -> dict:
        """What Project.import_dxf needs: layers, unit_scale, height, min_area."""
        return {"layers": self.chosen_layers(), "unit_scale": self.unit_scale(),
                "height": float(self.height_box.value()), "min_area": float(self.min_area.value())}

    def refresh(self):
        """Count the buildings the choices make, and say so under the list and on the button."""
        self._timer.stop()
        if self.everything():
            return self._refresh_drawn()
        layers = self.chosen_layers()
        if not layers:
            fps = []
            text = "Tick the layers with the buildings on them."
        else:
            try:
                fps = dxf_import.footprints(self.drawing, layers, self.unit_scale(), float(self.min_area.value()))
            except Exception as e:  # a broken outline must not close the window
                fps, text = [], f"Couldn't read the outlines: {e}"
            else:
                if fps:
                    x0 = min(fp.polygon.bounds[0] for fp in fps)
                    y0 = min(fp.polygon.bounds[1] for fp in fps)
                    x1 = max(fp.polygon.bounds[2] for fp in fps)
                    y1 = max(fp.polygon.bounds[3] for fp in fps)
                    text = (f"{_plural(len(fps), 'building')} from {_plural(len(layers), 'layer')}, "
                            f"covering {_size_text(x1 - x0, y1 - y0)}.")
                else:
                    text = "No closed outlines on these layers (open lines, text and dimensions are left out)."
        self.summary.setText(text)
        self.ok_button.setEnabled(bool(fps))
        self.ok_button.setText(f"Import {_plural(len(fps), 'building')}" if fps else "Import")
