"""More files (a part of the main window): IFC, FBX and web page export, the section cut as a drawing, SVG import.

File › Export other formats has the four exports; File › Import SVG drawing… is with the other imports; Edit › Element
type (IFC)… says what the selected things are in the IFC file. Each is a command too: ``ifc``, ``ifctype``, ``fbx``,
``webpage``, ``sectioncut``, ``svgin``; a file name after the command saves or opens that file straight away.
"""
from __future__ import annotations

from pathlib import Path

from PySide6 import QtGui, QtWidgets

from .. import svg_import as svg

SECTION_KINDS = {  # the line in "Save as type": (extension, unit of the drawing's numbers)
    "SVG drawing in millimetres (*.svg)": (".svg", "mm"),
    "DXF drawing in millimetres (*.dxf)": (".dxf", "mm"),
    "SVG drawing in metres (*.svg)": (".svg", "m"),
    "DXF drawing in metres (*.dxf)": (".dxf", "m"),
}


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


def ifc_summary(counts: dict) -> str:
    """"2 x Wall, 1 x Roof": what is in an IFC file, the most first."""
    from ..ifc_export import TYPES

    rows = sorted(counts.items(), key=lambda r: (-r[1], r[0]))
    return ", ".join(f"{n:,} × {TYPES.get(k, k)}" for k, n in rows)


class IfcExportDialog(QtWidgets.QDialog):
    """Before an IFC is saved: what its things will be, and how plain blocks are written."""

    def __init__(self, project, parent=None):
        super().__init__(parent)
        from .. import ifc_export

        self.setWindowTitle("Export IFC")
        self.setMinimumWidth(440)
        counts: dict = {}
        hb, hm = project.hidden_items()
        for kind, rows, hidden in (("building", project.buildings, hb), ("model", project.models, hm)):
            for x in rows:
                if x.id not in hidden:
                    t = ifc_export.type_of(project, (kind, x.id), x, x.name)
                    counts[t] = counts.get(t, 0) + 1
        self.summary = QtWidgets.QLabel(f"Buildings and models: {ifc_summary(counts)}." if counts else
                                        "There are no buildings or models to export.")
        self.summary.setWordWrap(True)
        hint = QtWidgets.QLabel("To change what something is, select it and choose Edit › Element type (IFC)… first."
                                + ("" if project.location.is_set else
                                   " The design has no place on Earth yet (Map › Location on Earth…); the file works "
                                   "without one."))
        hint.setWordWrap(True)
        hint.setProperty("muted", True)
        self.keep_colours = QtWidgets.QCheckBox("Keep the roof colour of plain blocks")
        self.keep_colours.setToolTip("Off: a plain block is one solid in the colour of its walls, easy to change in "
                                     "BIM programs.\nOn: it is a mesh, with the walls and the roof in their own "
                                     "colours.")
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        btns.addButton("Save as…", QtWidgets.QDialogButtonBox.AcceptRole).setDefault(True)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        for w in (self.summary, hint, self.keep_colours, btns):
            lay.addWidget(w)


class ElementTypeDialog(QtWidgets.QDialog):
    """What the selected things are in an IFC file."""

    def __init__(self, project, keys, parent=None):
        super().__init__(parent)
        from .. import ifc_export

        self.setWindowTitle("Element type (IFC)")
        items = [(k, project.building(k[1]) if k[0] == "building" else project.model(k[1])) for k in keys]
        guesses = {ifc_export.guess_type(k, x, getattr(x, "name", "")) for k, x in items}
        auto = f"Automatic ({ifc_export.TYPES[guesses.pop()]})" if len(guesses) == 1 else "Automatic (by name and shape)"
        types = getattr(project, "ifc_types", None) or {}
        now = {types.get(k) for k in keys}
        self.box = QtWidgets.QComboBox()
        self.box.addItem(auto, None)
        for cls, label in ifc_export.TYPES.items():
            self.box.addItem(f"{label}  ·  {cls}", cls)
        chosen = now.pop() if len(now) == 1 else None
        self.box.setCurrentIndex(max(0, self.box.findData(chosen)) if chosen else 0)
        text = QtWidgets.QLabel(f"What {'is this' if len(keys) == 1 else f'are these {len(keys):,} things'} in a BIM "
                                "program? It is used when you export an IFC file.")
        text.setWordWrap(True)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        for w in (text, self.box, btns):
            lay.addWidget(w)

    def choice(self) -> str | None:
        return self.box.currentData()


UNIT_CHOICES = (("m", 1.0), ("cm", 0.01), ("mm", 0.001), ("ft", 0.3048), ("in", 0.0254))


def suggested_size(drawing) -> tuple:
    """("paper", 100) the drawing is on paper at 1:100; ("unit", 1.0) one of its units is a metre; ("width", 20.0) it
    doesn't say, so it becomes 20 m wide."""
    w, h = drawing.size()
    if drawing.real_size:
        return ("paper", 1.0) if max(w, h) * svg.PX >= 3.0 else ("paper", 100.0)
    units = max(w, h) / max(drawing.unit_px, 1e-12)
    return ("unit", 1.0) if 2.0 <= units <= 200.0 else ("width", 20.0)


class SvgImportDialog(QtWidgets.QDialog):
    """How big the drawing is, how tall its shapes get, and whether shapes inside shapes are holes."""

    def __init__(self, drawing, height: float = 3.0, parent=None):
        super().__init__(parent)
        self.drawing = drawing
        self.setWindowTitle("Import SVG drawing")
        self.setMinimumWidth(440)

        def number(value, low, high, places, suffix=""):
            box = QtWidgets.QDoubleSpinBox()
            box.setDecimals(places)
            box.setRange(low, high)
            box.setSuffix(suffix)
            box.setValue(value)
            return box

        self.by_width = QtWidgets.QRadioButton("Make the drawing this wide")
        self.by_unit = QtWidgets.QRadioButton("One unit of the drawing is")
        self.by_paper = QtWidgets.QRadioButton("It is drawn on paper at 1 :")
        self.width_m = number(20.0, 0.01, 100_000.0, 2, " m")
        self.unit_size = number(1.0, 0.0001, 100_000.0, 4)
        self.unit_name = QtWidgets.QComboBox()
        for name, metres in UNIT_CHOICES:
            self.unit_name.addItem(name, metres)
        self.paper = number(100.0, 0.01, 1_000_000.0, 2)
        how, value = suggested_size(drawing)
        if how == "paper":
            self.paper.setValue(value)
        {"paper": self.by_paper, "unit": self.by_unit, "width": self.by_width}[how].setChecked(True)

        grid = QtWidgets.QGridLayout()
        for r, (radio, *boxes) in enumerate(((self.by_width, self.width_m),
                                             (self.by_unit, self.unit_size, self.unit_name),
                                             (self.by_paper, self.paper))):
            grid.addWidget(radio, r, 0)
            for c, box in enumerate(boxes, 1):
                grid.addWidget(box, r, c)
                changed = box.currentIndexChanged if box is self.unit_name else box.valueChanged
                changed.connect(lambda _v: self.refresh())
            radio.toggled.connect(lambda _on: self.refresh())
        size = QtWidgets.QGroupBox("How big is it?")
        size.setLayout(grid)

        self.height_m = number(float(height), 0.01, 1000.0, 2, " m")
        self.height_m.setToolTip("Every shape gets this height; change one later with Push/Pull (P).")
        self.nest = QtWidgets.QCheckBox("A shape inside another one is a hole")
        self.nest.setChecked(svg.suggest_nest(drawing))
        self.nest.setToolTip("For line drawings. The holes of a single shape, like the middle of an O, are always kept.")
        self.nest.toggled.connect(lambda _on: self.refresh())
        form = QtWidgets.QFormLayout()
        form.addRow("Height", self.height_m)
        form.addRow("", self.nest)
        self.summary = QtWidgets.QLabel()
        self.summary.setWordWrap(True)
        btns = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        self.ok_button = btns.button(QtWidgets.QDialogButtonBox.Ok)
        self.ok_button.setText("Import")
        btns.accepted.connect(self.accept)
        btns.rejected.connect(self.reject)
        lay = QtWidgets.QVBoxLayout(self)
        lay.addWidget(size)
        lay.addLayout(form)
        lay.addWidget(self.summary)
        lay.addWidget(btns)
        self._shapes = None  # the footprints at 1 m a pixel, for (nest): the scale only makes them bigger
        self.refresh()

    def scale(self) -> float:
        """Metres for one page pixel."""
        if self.by_paper.isChecked():
            return svg.PX * self.paper.value()
        if self.by_unit.isChecked():
            return self.unit_size.value() * float(self.unit_name.currentData()) / max(self.drawing.unit_px, 1e-12)
        return self.width_m.value() / max(self.drawing.size()[0], 1e-9)

    def refresh(self):
        for radio, *boxes in ((self.by_width, self.width_m), (self.by_unit, self.unit_size, self.unit_name),
                              (self.by_paper, self.paper)):
            for box in boxes:
                box.setEnabled(radio.isChecked())
        if self._shapes is None or self._shapes[0] != self.nest.isChecked():
            self._shapes = (self.nest.isChecked(), len(svg.footprints(self.drawing, 1.0, self.nest.isChecked())))
        n, k = self._shapes[1], self.scale()
        w, h = self.drawing.size()
        text = (f"{_plural(n, 'shape')}, {w * k:,.2f} × {h * k:,.2f} m together." if n else
                "There are no closed shapes in this drawing.")
        if self.drawing.left_out:
            text += " Left out: " + ", ".join(f"{c:,} {what}" for what, c in sorted(self.drawing.left_out.items())) + "."
        self.summary.setText(text)
        self.ok_button.setEnabled(n > 0)

    def choices(self) -> dict:
        return {"scale": self.scale(), "nest": self.nest.isChecked(), "height": self.height_m.value()}


class MoreFiles:
    """Main window mixin; call _install_more_files() once the menus are there."""

    def _install_more_files(self) -> tuple:
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        file, edit = menus.get("File"), menus.get("Edit")

        def action(text, tip, fn):
            act = QtGui.QAction(text, self, toolTip=tip)
            act.triggered.connect(lambda *_: fn())
            return act

        def after(menu, starts):
            """The action that comes after the one starting with *starts* (None: the end of the menu)."""
            acts = menu.actions()
            at = next((i for i, a in enumerate(acts) if a.text().startswith(starts)), len(acts))
            return acts[at + 1] if at + 1 < len(acts) else None

        if file is not None:
            file.insertAction(after(file, "Import DXF"), action(
                "Import SVG drawing…", "The closed shapes of an SVG drawing become footprints to push and pull",
                self.morefiles_import_svg))
            sub = QtWidgets.QMenu("Export other formats", self)
            sub.addAction(action("IFC… (BIM programs)", "Every building and model as a wall, slab, door …, with its "
                                                        "sizes", self.morefiles_export_ifc))
            sub.addAction(action("FBX… (3D and game programs)", "Meshes with their names, colours and pictures",
                                 self.morefiles_export_fbx))
            sub.addAction(action("Web page… (one file anyone can open)", "A page with the model to turn round in a "
                                                                         "browser", self.morefiles_export_web))
            sub.addSeparator()
            sub.addAction(action("Section cut as a drawing… (SVG, DXF)", "The cut faces of the section plane at true "
                                                                        "size", self.morefiles_export_section))
            file.insertMenu(after(file, "Export 3D model"), sub)
            self._morefiles_menu = sub
        if edit is not None:
            edit.addSeparator()
            edit.addAction(action("Element type (IFC)…", "Say what the selected things are in an IFC file: a wall, a "
                                                         "slab, a door …", self.morefiles_element_type))
        specs = [
            ("ifc", "exportifc", "Save the design as an IFC file for BIM programs. Type a file name after it to save "
                                 "straight away.", "Export IFC"),
            ("ifctype", "elementtype", "Say what the selected things are in an IFC file: type wall, slab, roof, "
                                       "column … or auto after it.", "Element type (IFC)"),
            ("fbx", "exportfbx", "Save the design as an FBX file for 3D and game programs.", "Export FBX"),
            ("webpage", "html", "Save the design as one web page anyone can open and turn round.", "Export web page"),
            ("sectioncut", "cutdrawing", "Save the cut of the section plane as an SVG or DXF drawing at true size.",
             "Section cut as a drawing"),
            ("svgin", "importsvg", "Bring in the closed shapes of an SVG drawing as footprints.", "Import SVG drawing"),
        ]
        runs = {"ifc": lambda a="": self.morefiles_export_ifc(_path(a)), "ifctype": self._morefiles_type_command,
                "fbx": lambda a="": self.morefiles_export_fbx(_path(a)),
                "webpage": lambda a="": self.morefiles_export_web(_path(a)),
                "sectioncut": lambda a="": self.morefiles_export_section(_path(a)),
                "svgin": lambda a="": self.morefiles_import_svg(_path(a))}
        return specs, runs

    # ------------------------------------------------------------------ exports
    def _morefiles_nothing(self) -> bool:
        """Says so when there is nothing to export."""
        p = self.project
        if p.buildings or p.models or p.rooms or p.is_mesh:
            return False
        self.error("There is nothing to export yet: draw a building or place a model first.")
        return True

    def _morefiles_save(self, title, suffix, filt, path, work, said) -> None:
        """Ask for the file (unless *path* is given), write it in the background and say what was saved."""
        if path is None:
            path = self._save_path(title, suffix, filt)
        if not path:
            return
        path = str(path)
        if not path.lower().endswith(suffix):
            path += suffix

        def done(result):
            msg = f"Saved {Path(path).name}" + said(result)
            self.cmd_bar.log(msg)
            self.statusBar().showMessage(msg)
            if hasattr(self, "_pet_react"):
                self._pet_react("export")

        self.run_task(f"Saving {Path(path).name}…", lambda: work(path), done)

    def morefiles_export_ifc(self, path=None, keep_colours: bool = False) -> None:
        from ..ifc_export import export_ifc

        if self._morefiles_nothing():
            return
        if path is None:
            dlg = IfcExportDialog(self.project, self)
            if dlg.exec() != QtWidgets.QDialog.Accepted:
                return
            keep_colours = dlg.keep_colours.isChecked()
        self._morefiles_save("Export IFC", ".ifc", "IFC4 (*.ifc)", path,
                             lambda p: export_ifc(self.project, p, keep_colours), lambda r: f": {ifc_summary(r)}")

    def morefiles_export_fbx(self, path=None) -> None:
        from ..fbx_export import export_fbx

        if not self._morefiles_nothing():
            self._morefiles_save("Export FBX", ".fbx", "FBX (*.fbx)", path, lambda p: export_fbx(self.project, p),
                                 lambda n: f": {_plural(n, 'object')}")

    def morefiles_export_web(self, path=None) -> None:
        from ..web_export import export_html

        if not self._morefiles_nothing():
            self._morefiles_save("Export web page", ".html", "Web page (*.html)", path,
                                 lambda p: export_html(self.project, p),
                                 lambda size: f" ({size / 1e6:,.1f} MB): send it or open it in a browser")

    def morefiles_export_section(self, path=None, unit: str = "mm") -> None:
        from .. import section_export

        plane = self._current_section_plane()
        if plane is None:
            return self.error(section_export.NO_SECTION)
        if path is None:
            name = "".join(c if c.isalnum() or c in " -_" else "_" for c in str(plane.get("name") or "Section")).strip()
            path, kind = QtWidgets.QFileDialog.getSaveFileName(self, "Save the section cut", (name or "Section"),
                                                               ";;".join(SECTION_KINDS))
            if not path:
                return
            ext, unit = SECTION_KINDS.get(kind, (".svg", "mm"))
        else:
            ext = ".svg"
        typed = Path(path).suffix.lower()
        ext = typed if typed in (".svg", ".dxf") else ext
        prj = self.project
        self._morefiles_save("Save the section cut", ext, "", str(path),
                             lambda p: section_export.export_section(prj, p, unit, plane),
                             lambda d: f": {_plural(len(d.faces), 'cut face')} of {d.name}, in "
                                       f"{'millimetres' if unit == 'mm' else 'metres'}")

    # ------------------------------------------------------------------ element types
    def _morefiles_selected(self) -> list:
        bids, mids = self._selection()
        return [("building", int(i)) for i in bids] + [("model", int(i)) for i in mids]

    def morefiles_element_type(self) -> None:
        keys = self._morefiles_selected()
        if not keys:
            return self.error("Select a building or a model first, then choose Element type (IFC)….")
        dlg = ElementTypeDialog(self.project, keys, self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self._morefiles_set_type(keys, dlg.choice())

    def _morefiles_set_type(self, keys, ifc_type) -> None:
        from ..ifc_export import TYPES, set_types

        types = getattr(self.project, "ifc_types", None) or {}
        if all(types.get(k) == ifc_type for k in keys):
            return
        self.project.checkpoint()
        n = set_types(self.project, keys, ifc_type)
        what = TYPES[ifc_type] if ifc_type else "Automatic"
        msg = f"Element type of {_plural(n, 'thing')}: {what}"
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)

    def _morefiles_type_command(self, arg: str = "") -> None:
        from ..ifc_export import TYPES

        word = " ".join(str(arg).lower().split())
        if not word:
            return self.morefiles_element_type()
        keys = self._morefiles_selected()
        if not keys:
            return self.error("Select a building or a model first.")
        if word in ("auto", "automatic"):
            return self._morefiles_set_type(keys, None)
        for cls, label in TYPES.items():
            if word in (cls.lower(), cls[3:].lower(), label.lower(), label.lower().split()[0]):
                return self._morefiles_set_type(keys, cls)
        self.error(f"There is no element type “{word}”. Use wall, slab, roof, column, beam, door, window, stair … or "
                   "auto.")

    # ------------------------------------------------------------------ SVG import
    def morefiles_import_svg(self, path=None) -> None:
        """Pick an SVG, ask how big it is, and bring in its closed shapes as footprints (one undo step)."""
        if self.is_presenting:
            self.leave_present()
        if path is None:
            paths = self._ask_open_paths("Import SVG drawing", "SVG drawings (*.svg *.svgz);;All files (*)")
            if len(paths) > 1:
                return self.open_many(paths, self.morefiles_import_svg)
            path = paths[0] if paths else ""
        if not path:
            return
        path = str(path)
        self.cancel_command(quiet=True)
        self.run_task(f"Reading {Path(path).name}…", lambda: svg.read_svg(path),
                      lambda drawing: self._morefiles_svg_read(drawing, path))

    def _morefiles_svg_read(self, drawing, path) -> None:
        if not drawing.shapes:
            return self.error(f"{Path(path).name} has no closed shapes to bring in (open lines, text and pictures are "
                              "left out).")
        dlg = SvgImportDialog(drawing, self.new_h.value() or 6.0, self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self._morefiles_svg_add(drawing, path, **dlg.choices())

    def _morefiles_svg_add(self, drawing, path, scale, nest, height) -> None:
        try:
            new = svg.add_to_project(self.project, svg.footprints(drawing, scale, nest), height)
        except ValueError as e:
            return self.error(str(e))
        self._remember_file(path)
        self._after_model_change(select=[b.id for b in new])
        self.reset_view()
        self.go_to_step(1)
        msg = f"Imported {_plural(len(new), 'shape')} from {Path(path).name}"
        self.cmd_bar.log(msg + " · Push/Pull (P) a top to change its height")
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")


def _path(arg) -> str | None:
    """A file name typed after a command, without the quotes Windows puts round a copied path."""
    return str(arg or "").strip().strip('"').strip() or None
