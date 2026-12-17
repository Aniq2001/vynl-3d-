"""☰ Tools › Materials and pictures › Spread a picture over the selection… and Wrap a texture round the walls…
(picture_spread.py does the work). A part of ui/more_materials.py."""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtCore, QtWidgets

from .. import picture_spread as ps
from .material_boxes import load_picture

PICTURES = "Pictures (*.png *.jpg *.jpeg *.bmp *.tif *.tiff *.webp);;All files (*)"
FIXED = ("Pictures on buildings stay where they are in the world: place the buildings first, then do this (moving one "
         "afterwards slides it under its picture).")


class _PictureBox(QtWidgets.QDialog):
    """A box with a picture chooser on top; ``picture`` and ``name`` are what was chosen."""

    def __init__(self, parent, title):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setMinimumWidth(400)
        self.picture, self.name = None, ""
        self.shown = QtWidgets.QLabel("No picture yet")
        self.pick = QtWidgets.QPushButton("Choose a picture…")
        self.pick.clicked.connect(lambda: self.choose())
        self.form = QtWidgets.QFormLayout()
        row = QtWidgets.QHBoxLayout()
        row.addWidget(self.shown, 1)
        row.addWidget(self.pick)
        self.form.addRow("Picture", row)
        self.note = QtWidgets.QLabel(FIXED)
        self.note.setWordWrap(True)
        self.note.setProperty("muted", True)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.ok = btns.button(btns.StandardButton.Ok)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addLayout(self.form)
        lay.addWidget(self.note)
        lay.addWidget(btns)

    def choose(self, path=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Choose a picture", "", PICTURES)
        if not path:
            return
        try:
            self.use(load_picture(path), Path(path).stem)
        except (ValueError, OSError) as e:
            self.shown.setText(str(e))

    def use(self, image, name):
        self.picture, self.name = image, name
        self.shown.setText(f"{name}  ({image.shape[1]} × {image.shape[0]})")
        self.ok.setEnabled(True)


class SpreadBox(_PictureBox):
    def __init__(self, parent):
        super().__init__(parent, "Spread a picture over the selection")
        self.view, self.fit = QtWidgets.QComboBox(), QtWidgets.QComboBox()
        for box, rows in ((self.view, ps.VIEWS), (self.fit, ps.FITS)):
            for k, label in rows.items():
                box.addItem(label, k)
        self.every = QtWidgets.QCheckBox("Also the faces that look away (it goes right through)")
        self.form.addRow("Seen from", self.view)
        self.form.addRow("Fit", self.fit)
        self.form.addRow("", self.every)
        self.ok.setText("Spread it")
        self.ok.setEnabled(False)

    def choices(self) -> dict:
        return {"image": self.picture, "name": self.name, "view": self.view.currentData(),
                "fit": self.fit.currentData(), "every": self.every.isChecked()}


class WrapBox(_PictureBox):
    def __init__(self, parent, now):
        super().__init__(parent, "Wrap a texture round the walls")
        self.now = now
        self.w, self.h, self.storey = (QtWidgets.QDoubleSpinBox() for _ in range(3))
        for box, v in ((self.w, now.tile_w if now else 2.0), (self.h, now.tile_h if now else 2.0), (self.storey, 3.0)):
            box.setRange(0.05, 1000.0)
            box.setSuffix(" m")
            box.setValue(v)
        self.close_up = QtWidgets.QCheckBox("A whole number of pictures goes round (no seam)")
        self.close_up.setChecked(True)
        self.by_storey = QtWidgets.QCheckBox("Fit the picture to the storeys")
        self.rows = QtWidgets.QSpinBox()
        self.rows.setRange(1, 100)
        for box in (self.storey, self.rows):
            box.setEnabled(False)
            self.by_storey.toggled.connect(box.setEnabled)
        self.by_storey.toggled.connect(lambda on: self.h.setEnabled(not on))
        self.form.addRow("Picture width", self.w)
        self.form.addRow("Picture height", self.h)
        self.form.addRow("", self.close_up)
        self.form.addRow("", self.by_storey)
        self.form.addRow("Storey height", self.storey)
        self.form.addRow("Pictures in a storey", self.rows)
        self.ok.setText("Wrap it")
        if now is not None:
            self.use(now.image, now.name or "What is on the walls now")
        else:
            self.ok.setEnabled(False)

    def choices(self) -> dict:
        return {"image": self.picture, "name": self.name, "tile": (self.w.value(), self.h.value()),
                "close": self.close_up.isChecked(), "storey": self.storey.value() if self.by_storey.isChecked() else None,
                "rows": self.rows.value()}


class PictureTools:
    """Main window mixin: the ps_* methods."""

    def _ps_install(self, item, command, sub) -> None:
        """The menu entries and commands (*item*, *command*: see ui/more_materials.py)."""
        sub.addSeparator()
        item(sub, "Spread a picture over the selection…", "One picture across the selected buildings and models, from "
             "the front, a side, the top or as you see them now", lambda: self.ps_spread())
        item(sub, "Wrap a texture round the walls…", "The picture runs on round the corners of the selected buildings, "
             "and can fit their storeys", lambda: self.ps_wrap())
        command("spreadpicture", "projectpicture", "Spread one picture over the selected buildings and models, from the "
                "front, a side, the top or the view now. Type front, back, left, right, top or view after it.",
                "Spread a picture", self._ps_typed)
        command("wrapwalls", "wraptexture", "Run the walls' texture on round the corners of the selected buildings.",
                "Wrap a texture round the walls", lambda a="": self.ps_wrap())

    def _ps_typed(self, arg: str = "") -> None:
        word = str(arg or "").strip().lower()
        if word and word not in ps.VIEWS:
            return self.error("Type front, back, left, right, top or view after it.")
        self.ps_spread(start=word or None)

    def _ps_look(self, view: str):
        if view != "view":
            return ps.look_from(view)
        cam = self.plotter.camera
        return ps.look_of_camera(cam.position, cam.focal_point, cam.up, bool(cam.parallel_projection))

    def ps_spread(self, image=None, view: str = "front", fit: str = "stretch", every: bool = False, name: str = "Picture",
                  start: str | None = None) -> bool:
        """Spread a picture over the selected buildings and models (*image*: without the box)."""
        bids, mids = list(self._selected_building_ids()), sorted(self.selected_models)
        if not bids and not mids:
            self._hint("Select the buildings or models the picture goes on first")
            return False
        if image is None:
            dlg = SpreadBox(self)
            if start:
                dlg.view.setCurrentIndex(dlg.view.findData(start))
            if dlg.exec() != QtWidgets.QDialog.Accepted or dlg.picture is None:
                return False
            c = dlg.choices()
            image, view, fit, every, name = c["image"], c["view"], c["fit"], c["every"], c["name"]
        QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
        try:
            n = ps.spread(self.project, image, self._ps_look(view), bids, mids, fit, name, every)
        except ValueError as e:
            QtWidgets.QApplication.restoreOverrideCursor()
            self.error(str(e))
            return False
        QtWidgets.QApplication.restoreOverrideCursor()
        self._after_model_change()
        self._mt_say(f"Picture on {n:,} face{'' if n == 1 else 's'} (Ctrl+Z to undo)")
        return True

    def ps_wrap(self, **choices) -> bool:
        """Wrap a texture round the walls of the selected buildings (*choices*: without the box)."""
        bids = list(self._selected_building_ids())
        if not bids:
            self._hint("Select one or more buildings first")
            return False
        if not choices:
            dlg = WrapBox(self, ps.wall_texture(self.project, bids[0]))
            if dlg.exec() != QtWidgets.QDialog.Accepted or dlg.picture is None:
                return False
            choices = dlg.choices()
        try:
            n = ps.wrap_walls(self.project, bids, **choices)
        except ValueError as e:
            self.error(str(e))
            return False
        self._after_model_change()
        self._mt_say(f"Texture wrapped round {n:,} walls (Ctrl+Z to undo)")
        return True
