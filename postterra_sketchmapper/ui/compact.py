"""Make the model compact (File menu, Model Info and the COMPACT command): a smaller project file and a model light
enough for slower PCs, with the textures locked so they stay exactly as they are (compact.py does the work).

The box offers a level (Light, Medium, Strong or Custom: the share of triangles to aim for and how far the surface
may move at most), the texture lock (on by default; unlocked textures can be shrunk), leaving out unused components
and, for a copy, the link to the scan. Then either **Save compact copy…** (the open model stays as it is) or
**Compact this model** (one Ctrl+Z undoes it; later saves stay compact).
"""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from .. import compact
from ..compact import LEVELS, TEXTURE_SIZES, CompactOptions


class CompactDialog(QtWidgets.QDialog):
    """The Make the model compact box. After exec(), *choice* is "copy" or "here" (None: cancelled)."""

    def __init__(self, parent, triangles: int, models: int, textures: int, already: bool = False):
        super().__init__(parent)
        self.setWindowTitle("Make the model compact")
        self.setObjectName("CompactDialog")
        self.setMinimumWidth(460)
        self.choice = None
        v = QtWidgets.QVBoxLayout(self)
        head = QtWidgets.QLabel("Make the model compact")
        f = head.font()
        f.setPointSizeF(f.pointSizeF() + 2)
        f.setBold(True)
        head.setFont(f)
        v.addWidget(head)
        intro = QtWidgets.QLabel("A smaller file, and a model light enough to open and turn on slower PCs. "
                                 "With the textures locked, every texture stays exactly as it is.")
        intro.setWordWrap(True)
        intro.setProperty("muted", True)
        v.addWidget(intro)
        now = f"Now: {triangles:,} triangles in {models} model{'s' if models != 1 else ''}"
        if textures:
            now += f", {textures} texture{'s' if textures != 1 else ''}"
        if already:
            now += " · this model already saves compact"
        self.now_label = QtWidgets.QLabel(now)
        self.now_label.setWordWrap(True)
        v.addWidget(self.now_label)

        detail = QtWidgets.QGroupBox("Fewer triangles")
        g = QtWidgets.QFormLayout(detail)
        self.simplify = QtWidgets.QCheckBox("Simplify big models where it doesn't change their shape")
        self.simplify.setChecked(True)
        g.addRow(self.simplify)
        self.level = QtWidgets.QComboBox()
        for key, (name, keep, tol) in LEVELS.items():
            self.level.addItem(f"{name}: about {keep:.0%} of the triangles, shape within {tol * 100:g} cm", key)
        self.level.addItem("Custom", "custom")
        g.addRow("Level", self.level)
        self.keep = QtWidgets.QSpinBox(minimum=5, maximum=100, suffix=" %", singleStep=5)
        self.keep.setToolTip("The share of each big model's triangles to aim for (the shape limit below wins)")
        g.addRow("Keep about", self.keep)
        self.tolerance = QtWidgets.QDoubleSpinBox(minimum=0.1, maximum=50.0, decimals=1, suffix=" cm",
                                                  singleStep=0.5)
        self.tolerance.setToolTip("No surface moves further than this; points are only taken away, never moved")
        g.addRow("Shape within", self.tolerance)
        v.addWidget(detail)

        tex = QtWidgets.QGroupBox("Textures")
        t = QtWidgets.QVBoxLayout(tex)
        self.lock = QtWidgets.QCheckBox("Lock textures: keep every texture exactly as it is (recommended)")
        self.lock.setChecked(True)
        self.lock.setToolTip("Every texture picture is saved pixel for pixel, and simplifying never moves a point "
                             "or its place on the texture")
        t.addWidget(self.lock)
        row = QtWidgets.QHBoxLayout()
        self.size_label = QtWidgets.QLabel("Shrink textures to at most")
        self.texture_size = QtWidgets.QComboBox()
        for s in TEXTURE_SIZES:
            self.texture_size.addItem(f"{s} px", s)
        self.texture_size.setCurrentIndex(TEXTURE_SIZES.index(2048))
        row.addWidget(self.size_label)
        row.addWidget(self.texture_size)
        row.addStretch(1)
        t.addLayout(row)
        v.addWidget(tex)

        more = QtWidgets.QGroupBox("Also")
        m = QtWidgets.QVBoxLayout(more)
        self.purge = QtWidgets.QCheckBox("Leave out components that have no copy in the model")
        self.purge.setChecked(True)
        self.leave_scan = QtWidgets.QCheckBox("In a copy, leave out the link to the scan (it opens without "
                                              "the scan's points: lighter)")
        self.leave_scan.setChecked(True)
        m.addWidget(self.purge)
        m.addWidget(self.leave_scan)
        note = QtWidgets.QLabel("Points are always stored to half a millimetre, which you can't see.")
        note.setWordWrap(True)
        note.setProperty("muted", True)
        m.addWidget(note)
        v.addWidget(more)

        buttons = QtWidgets.QHBoxLayout()
        self.here_btn = QtWidgets.QPushButton("Compact this model")
        self.here_btn.setToolTip("Make the open model compact (Ctrl+Z undoes it; later saves stay compact)")
        self.copy_btn = QtWidgets.QPushButton("Save compact copy…")
        self.copy_btn.setToolTip("Write a compact copy; the open model stays as it is")
        self.copy_btn.setDefault(True)
        cancel = QtWidgets.QPushButton("Cancel")
        buttons.addStretch(1)
        for b in (self.here_btn, self.copy_btn, cancel):
            buttons.addWidget(b)
        self.copy_btn.clicked.connect(lambda: self._done("copy"))
        self.here_btn.clicked.connect(lambda: self._done("here"))
        cancel.clicked.connect(self.reject)
        v.addLayout(buttons)

        self.level.currentIndexChanged.connect(self._level_chosen)
        self.keep.valueChanged.connect(self._custom)
        self.tolerance.valueChanged.connect(self._custom)
        self.simplify.toggled.connect(self._sync)
        self.lock.toggled.connect(self._sync)
        self._setting = False
        self.level.setCurrentIndex(list(LEVELS).index("medium"))
        self._level_chosen()

    def _level_chosen(self, *_):
        key = self.level.currentData()
        if key in LEVELS:
            _name, keep, tol = LEVELS[key]
            self._setting = True
            self.keep.setValue(round(keep * 100))
            self.tolerance.setValue(tol * 100)
            self._setting = False
        self._sync()

    def _custom(self, *_):
        if self._setting:
            return
        for i in range(self.level.count()):
            key = self.level.itemData(i)
            if key in LEVELS:
                _name, keep, tol = LEVELS[key]
                if self.keep.value() == round(keep * 100) and abs(self.tolerance.value() - tol * 100) < 1e-6:
                    self.level.blockSignals(True)
                    self.level.setCurrentIndex(i)
                    self.level.blockSignals(False)
                    return
        self.level.blockSignals(True)
        self.level.setCurrentIndex(self.level.count() - 1)
        self.level.blockSignals(False)

    def _sync(self, *_):
        on = self.simplify.isChecked()
        for w in (self.level, self.keep, self.tolerance):
            w.setEnabled(on)
        unlocked = not self.lock.isChecked()  # the size only matters once the textures are unlocked
        self.size_label.setVisible(unlocked)
        self.texture_size.setVisible(unlocked)

    def _done(self, choice):
        self.choice = choice
        self.accept()

    def options(self) -> CompactOptions:
        return CompactOptions(simplify=self.simplify.isChecked(), keep=self.keep.value() / 100.0,
                              tolerance=self.tolerance.value() / 100.0, lock_textures=self.lock.isChecked(),
                              texture_size=int(self.texture_size.currentData()), purge=self.purge.isChecked(),
                              leave_scan=self.leave_scan.isChecked())


class CompactTools:
    """Window side of compact models (mixed into MainWindow)."""

    def _init_compact(self):
        self.compact_act = QtGui.QAction("Make the model compact…", self,
                                         toolTip="A smaller file and a lighter model for slower PCs, textures "
                                                 "locked")
        self.compact_act.triggered.connect(lambda: self.compact_dialog())
        file_menu = next((a.menu() for a in self.main_menu.actions()
                          if a.menu() is not None and a.text().replace("&", "") == "File"), None)
        if file_menu is None:
            return
        acts = file_menu.actions()
        save = next((i for i, a in enumerate(acts) if a.text().startswith("Save project")), None)
        if save is not None and save + 1 < len(acts):
            file_menu.insertAction(acts[save + 1], self.compact_act)  # straight under Save project…
        else:
            file_menu.addAction(self.compact_act)

    def compact_dialog(self) -> bool:
        prj = self.project
        tris = compact.model_triangles(prj)
        if not prj.models and not prj.definitions:
            self._hint("There is no imported model to make compact yet (Import 3D model… brings one in)")
            return False
        dlg = CompactDialog(self, tris, len(prj.models), compact.texture_count(prj), already=bool(prj.compact))
        if dlg.exec() != QtWidgets.QDialog.Accepted or dlg.choice is None:
            return False
        if dlg.choice == "copy":
            return self.save_compact_copy_as(dlg.options())
        return self.compact_here(dlg.options())

    def save_compact_copy_as(self, options: CompactOptions, path=None) -> bool:
        """Write a compact copy (asks where unless *path* is given); the open model stays as it is."""
        if path is None:
            path = self._save_path("Save compact copy", ".ptsm", "PostTerra SketchMapper project (*.ptsm)")
            if not path:
                return False
        prj = self.project

        def done(report):
            self.statusBar().showMessage(f"Saved a compact copy: {report.text(options.lock_textures)}")
            self.cmd_bar.log(f"Compact copy {path}: {report.text(options.lock_textures)}")
            self._remember_file(path)

        self.run_task("Making a compact copy…", lambda: compact.save_compact_copy(prj, path, options), done)
        return True

    def compact_here(self, options: CompactOptions) -> bool:
        """Make the open model compact (one undo step); its later saves stay compact."""
        prj = self.project

        def done(new):
            if self.project is not prj:  # another model was opened meanwhile
                return
            report = compact.apply(prj, options, new)
            self._after_model_change()
            self._refresh_tray()
            msg = f"The model is compact: {report.text(options.lock_textures)}"
            self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
            self.cmd_bar.log(msg)

        self.run_task("Making the model compact…", lambda: compact.plan(prj, options), done)
        return True

    def _suggest_compact(self):
        """After a model comes in: if the models are heavy, say how to make them lighter."""
        prj = self.project
        tris = compact.model_triangles(prj)
        if tris <= compact.HEAVY_TRIS or prj.compact:
            return
        msg = (f"Heavy model: {tris / 1e6:.1f} million triangles. File > Make the model compact… makes it "
               "lighter for slower PCs (textures stay locked).")
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg, 12000)

    def _cmd_compact(self):
        self.compact_dialog()
