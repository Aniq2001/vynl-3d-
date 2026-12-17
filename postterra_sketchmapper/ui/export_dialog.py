"""One Export window: tick the formats (OBJ, DAE, KMZ, GDB, SLPK, 3DML), pick a folder and a name, and they are all
written in one go. 3DML is made by Skyline's converter (TerraExplorer Pro): without it its box is off and says why.

The map formats need to know where the design is on Earth. When it isn't placed yet, the window says so itself (no
pop-up) and offers the Location window, to find the place on the map (this window carries on when it closes). Files
that are already there are listed before they are replaced. A geodatabase is a folder, so a .zip of it can come too, to
send: it unzips to one .gdb folder. The choice (formats, folder, options) is remembered for next time.
"""
from __future__ import annotations

import os
import re
import zipfile
from pathlib import Path

from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from ..loaders import collada_available
from . import store

EXPORT_KINDS = (".obj", ".dae", ".kmz", ".gdb", ".slpk", ".3dml")
MAP_KINDS = {".kmz", ".gdb", ".slpk", ".3dml"}
NEEDS_COLLADA = {".dae", ".kmz"}
LABELS = {  # extension: (name, what it is for)
    ".obj": ("OBJ", "3D model with its textures, for most 3D programs"),
    ".dae": ("DAE (Collada)", "3D model for SketchUp, Blender and Google Earth"),
    ".kmz": ("KMZ", "Google Earth: the model placed on the globe"),
    ".gdb": ("GDB", "Esri File Geodatabase: footprints and 3D buildings for ArcGIS and QGIS"),
    ".slpk": ("SLPK", "Esri Scene Layer Package: the textured model for ArcGIS scenes"),
    ".3dml": ("3DML", "Skyline 3D mesh layer: the textured model for TerraExplorer"),
}


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def default_name(project) -> str:
    base = Path(project.source).stem if project.source else (project.title or "design")
    return re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", base).strip(" .") or "design"


def targets_for(choice: dict) -> list:
    """The files and folders *choice* writes, in the order they are written."""
    folder, name = Path(choice["folder"]), str(choice["name"])
    out = []
    for ext in EXPORT_KINDS:
        if ext in choice["kinds"]:
            out.append(folder / f"{name}{ext}")
            if ext == ".gdb" and choice.get("zip_gdb"):
                out.append(folder / f"{name}.gdb.zip")
    return out


def _zip_folder(folder: Path, path: Path) -> None:
    """*folder* zipped with itself at the top (it unzips to one folder); written aside first, then swapped in."""
    part = path.with_name(path.name + ".part")
    with zipfile.ZipFile(part, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, f"{folder.name}/{f.relative_to(folder).as_posix()}")
    os.replace(part, path)


def write_exports(project, choice: dict) -> list:
    """Write every format in *choice* (see ExportDialog.choice), replacing what is there; stops at the first error,
    naming the format. Returns the paths written."""
    folder, name = Path(choice["folder"]), str(choice["name"])
    written = []
    for ext in EXPORT_KINDS:
        if ext not in choice["kinds"]:
            continue
        path = folder / f"{name}{ext}"
        label = LABELS[ext][0]
        try:
            if ext in MAP_KINDS:
                project.export_map(path, overwrite=True)
            else:
                project.export_3d(path, georeferenced=bool(choice.get("real_coords")))
        except Exception as e:
            raise ValueError(f"{label} could not be written: {e}") from e
        written.append(path)
        if ext == ".gdb" and choice.get("zip_gdb"):
            zpath = folder / f"{name}.gdb.zip"
            try:
                _zip_folder(path, zpath)
            except Exception as e:
                raise ValueError(f"The zipped GDB could not be written: {e}") from e
            written.append(zpath)
    return written


class ExportDialog(QtWidgets.QDialog):
    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.project = project
        self.setWindowTitle("Export")
        self.setMinimumWidth(480)
        saved = store.export_choice()
        collada = collada_available()

        intro = QtWidgets.QLabel("Tick the formats you need: they are written in one go, into one folder.")
        intro.setWordWrap(True)

        self.formats = {}
        box = QtWidgets.QVBoxLayout()
        box.setSpacing(4)
        for ext in EXPORT_KINDS:
            label, what = LABELS[ext]
            cb = QtWidgets.QCheckBox(f"{label}  ·  {what}")
            cb.setChecked(ext in saved["kinds"] and (collada or ext not in NEEDS_COLLADA))
            if ext in NEEDS_COLLADA and not collada:
                cb.setEnabled(False)
                cb.setToolTip("Needs the pycollada package:  python -m pip install pycollada")
            if ext == ".3dml":
                from ..skyline3dml import status as skyline_status

                ready, why = skyline_status()
                if not ready:
                    cb.setChecked(False)
                    cb.setEnabled(False)
                    cb.setToolTip(why)
            cb.toggled.connect(lambda _on: self.refresh())
            self.formats[ext] = cb
            box.addWidget(cb)
            if ext == ".gdb":
                self.zip_gdb = QtWidgets.QCheckBox("and a .zip of it, to send (a .gdb is a folder)")
                self.zip_gdb.setChecked(bool(saved["zip_gdb"]))
                self.zip_gdb.toggled.connect(lambda _on: self.refresh())
                row = QtWidgets.QHBoxLayout()
                row.addSpacing(26)
                row.addWidget(self.zip_gdb)
                box.addLayout(row)
        self.real_coords = QtWidgets.QCheckBox("OBJ and DAE in real-world coordinates")
        self.real_coords.setToolTip("Otherwise they are centred near 0,0 (most 3D programs like that better)")
        self.real_coords.setChecked(bool(saved["real_coords"]))
        self.real_coords.setVisible(bool(any(abs(float(v)) > 0 for v in project.offset[:2])))
        box.addWidget(self.real_coords)
        self.only_selected = QtWidgets.QCheckBox("Only what is selected")
        selected = getattr(parent, "_has_selection", None)
        self.only_selected.setVisible(bool(selected is not None and selected()))
        box.addWidget(self.only_selected)

        self.folder = QtWidgets.QLineEdit(saved["folder"] or QtCore.QStandardPaths.writableLocation(
            QtCore.QStandardPaths.DocumentsLocation))
        self.choose_btn = QtWidgets.QPushButton("Folder…")
        self.choose_btn.clicked.connect(self.choose_folder)
        where = QtWidgets.QHBoxLayout()
        where.addWidget(self.folder, 1)
        where.addWidget(self.choose_btn)
        self.name = QtWidgets.QLineEdit(default_name(project))
        form = QtWidgets.QFormLayout()
        form.addRow("Folder", where)
        form.addRow("Name", self.name)
        self.folder.textChanged.connect(lambda _t: self.refresh())
        self.name.textChanged.connect(lambda _t: self.refresh())

        self.place_note = QtWidgets.QLabel("KMZ, GDB, SLPK and 3DML need to know where the design is on Earth.")
        self.place_note.setWordWrap(True)
        self.place_btn = QtWidgets.QPushButton("Find it on the map…")
        self.place_btn.setToolTip("The Location window: find the place and put the design on the map (or type the "
                                  "coordinate system); this window carries on when it closes")
        self.place_btn.clicked.connect(self._find_place)
        place_row = QtWidgets.QHBoxLayout()
        place_row.addWidget(self.place_btn)
        place_row.addStretch(1)

        self.replace_note = QtWidgets.QLabel()
        self.replace_note.setWordWrap(True)
        self.replace_note.setProperty("muted", True)

        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.export_btn = btns.addButton("Export", QtWidgets.QDialogButtonBox.AcceptRole)
        self.export_btn.setDefault(True)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)

        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(intro)
        lay.addLayout(box)
        lay.addSpacing(6)
        lay.addLayout(form)
        lay.addWidget(self.place_note)
        lay.addLayout(place_row)
        lay.addWidget(self.replace_note)
        lay.addWidget(btns)
        self.refresh()

    # ------------------------------------------------------------------ what was chosen
    def choice(self) -> dict:
        """What write_exports needs: kinds, folder, name, zip_gdb, real_coords."""
        return {"kinds": [e for e in EXPORT_KINDS if self.formats[e].isChecked()],
                "folder": self.folder.text().strip(), "name": self.name.text().strip(),
                "zip_gdb": self.zip_gdb.isChecked(),
                "real_coords": self.real_coords.isChecked() and not self.real_coords.isHidden(),
                "only_selected": self.only_selected.isChecked() and not self.only_selected.isHidden()}

    def targets(self) -> list:
        return targets_for(self.choice())

    def remember(self) -> None:
        store.set_export_choice(self.choice())

    def refresh(self):
        c = self.choice()
        needs_place = bool(MAP_KINDS & set(c["kinds"])) and not self.project.location.is_set
        for w in (self.place_note, self.place_btn):
            w.setVisible(needs_place)
        self.zip_gdb.setEnabled(".gdb" in c["kinds"])
        targets = self.targets() if c["name"] else []
        there = [t for t in targets if t.exists()]
        self.replace_note.setVisible(bool(there))
        self.replace_note.setText(("Already there, will be replaced: " + ", ".join(t.name for t in there))
                                  if there else "")
        folder_ok = bool(c["folder"]) and Path(c["folder"]).is_dir()
        self.export_btn.setEnabled(bool(targets) and folder_ok and not needs_place)
        n = _plural(len(targets), "file")
        self.export_btn.setText(("Replace and export " if there else "Export ") + n if targets else "Export")

    # ------------------------------------------------------------------ buttons
    def choose_folder(self):
        path = QtWidgets.QFileDialog.getExistingDirectory(self, "Export to which folder?", self.folder.text())
        if path:
            self.folder.setText(path)

    def _find_place(self):
        ask = getattr(self.parent(), "ask_location", None)
        if ask is not None:
            ask()
        self.refresh()

    def accept(self):
        self.remember()
        super().accept()
