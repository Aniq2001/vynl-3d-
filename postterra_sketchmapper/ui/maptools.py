"""Maps and GIS for the main window: where the design is on Earth (Location…), export to Google Earth (.kmz), File
Geodatabase (.gdb) and Scene Layer Package (.slpk), and setting up SketchUp files (.skp) with Trimble's SDK.

A mixin like CadTools / SketchTools: it uses the window's project, run_task, error, statusBar, cmd_bar and _save_path.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import skp
from ..geo import LocationError
from . import store

MAP_FORMATS = {  # extension: (button text, file dialog filter, what it is for)
    ".kmz": ("Google Earth, KMZ…", "Google Earth (*.kmz)", "the model placed on the globe, footprints in a folder"),
    ".gdb": ("File Geodatabase, GDB…", "Esri File Geodatabase (*.gdb)",
             "footprints, 3D buildings (MultiPatch) and 3D outlines for ArcGIS and QGIS"),
    ".slpk": ("Scene Layer Package, SLPK…", "Esri Scene Layer Package (*.slpk)",
              "the textured model for ArcGIS Pro, ArcGIS Earth and ArcGIS Online scenes"),
}


class MapTools:
    # ------------------------------------------------------------------ the Export page card
    def _map_export_card(self):
        """Title, where the design is, Location…, and one button per map format (a list of widgets for card())."""
        title = QtWidgets.QLabel("Maps and GIS (placed on Earth)", wordWrap=True)
        title.setStyleSheet("font-weight: 600; margin-top: 4px;")
        self.location_label = QtWidgets.QLabel(wordWrap=True)
        self.location_label.setProperty("muted", True)
        loc_btn = QtWidgets.QPushButton("Location on Earth…")
        loc_btn.setToolTip("Where the design is: the coordinate system of the scan (EPSG code), or the latitude "
                           "and longitude of the drawing's origin")
        loc_btn.clicked.connect(lambda: self.ask_location())
        parts = [title, self.location_label, loc_btn]
        self.map_buttons = {}
        for ext, (text, _filt, tip) in MAP_FORMATS.items():
            b = QtWidgets.QPushButton(text)
            b.setToolTip(tip[0].upper() + tip[1:])
            b.clicked.connect(lambda _=False, e=ext: self.export_map(e))
            self.map_buttons[ext] = b
            parts.append(b)
        self._refresh_location_label()
        return parts

    def _refresh_location_label(self):
        if not hasattr(self, "location_label"):
            return
        loc = self.project.location
        text = loc.describe() if loc.is_set else "Not placed yet: choose Location on Earth first."
        self.location_label.setText(f"Location: {text}")

    # ------------------------------------------------------------------ Location dialog
    def _has_real_world_coordinates(self) -> bool:
        return bool(np.any(np.abs(np.asarray(self.project.offset, float)) > 1.0))

    def location_dialog(self) -> QtWidgets.QDialog:
        """The dialog (not shown): the caller runs exec(); OK keeps the Location in the project."""
        prj = self.project
        loc = prj.location
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Location on Earth")
        v = QtWidgets.QVBoxLayout(dlg)
        intro = QtWidgets.QLabel("Map formats need to know where the design is. Choose one:", wordWrap=True)
        v.addWidget(intro)

        dlg.by_epsg = QtWidgets.QRadioButton("The scan's coordinate system (EPSG code)")
        dlg.epsg = QtWidgets.QLineEdit(str(loc.epsg) if loc.epsg else "")
        dlg.epsg.setPlaceholderText("for example 32633 (UTM 33N) or 27700 (British National Grid)")
        epsg_name = QtWidgets.QLabel(wordWrap=True)
        epsg_name.setProperty("muted", True)
        epsg_note = QtWidgets.QLabel(
            "Use this when the scan has real-world coordinates in metres." if self._has_real_world_coordinates()
            else "This design has no real-world coordinates (drawn by hand or a scan near 0,0): use latitude "
                 "and longitude instead.", wordWrap=True)
        epsg_note.setProperty("muted", True)

        dlg.by_lat_lon = QtWidgets.QRadioButton("The latitude and longitude of the drawing's origin (0, 0)")
        lat0 = loc.lat if loc.lat is not None else (self.sun_lat.value() if hasattr(self, "sun_lat") else 0.0)

        def spin(lo, hi, value, decimals, suffix, tip):
            s = QtWidgets.QDoubleSpinBox(minimum=lo, maximum=hi, decimals=decimals, value=value, suffix=suffix)
            s.setToolTip(tip)
            s.setMinimumWidth(110)
            return s

        dlg.lat = spin(-85, 85, float(lat0), 7, "°", "North positive, south negative")
        dlg.lon = spin(-180, 180, float(loc.lon or 0.0), 7, "°", "East positive, west negative")
        dlg.elevation = spin(-500, 9000, float(loc.elevation or 0.0), 2, " m",
                             "Height of the ground above sea level (the design stands on it)")
        form = QtWidgets.QFormLayout()
        form.setContentsMargins(22, 0, 0, 0)
        form.addRow("Latitude", dlg.lat)
        form.addRow("Longitude", dlg.lon)
        form.addRow("Ground", dlg.elevation)
        hint = QtWidgets.QLabel("X points east and Y points north. Tip: right-click a place in Google Maps to "
                                "copy its latitude and longitude.", wordWrap=True)
        hint.setProperty("muted", True)
        epsg_box = QtWidgets.QVBoxLayout()
        epsg_box.setContentsMargins(22, 0, 0, 0)
        for w in (dlg.epsg, epsg_name, epsg_note):
            epsg_box.addWidget(w)
        v.addWidget(dlg.by_epsg)
        v.addLayout(epsg_box)
        v.addWidget(dlg.by_lat_lon)
        v.addLayout(form)
        v.addWidget(hint)
        dlg.problem = QtWidgets.QLabel(wordWrap=True)
        dlg.problem.setStyleSheet("color: #c0392b;")
        dlg.problem.hide()
        v.addWidget(dlg.problem)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        v.addWidget(buttons)

        use_epsg = loc.epsg is not None or (not loc.is_set and self._has_real_world_coordinates())
        (dlg.by_epsg if use_epsg else dlg.by_lat_lon).setChecked(True)

        def sync():
            on = dlg.by_epsg.isChecked()
            for w in (dlg.epsg, epsg_name, epsg_note):
                w.setEnabled(on)
            for w in (dlg.lat, dlg.lon, dlg.elevation):
                w.setEnabled(not on)

        def name_epsg():
            text = dlg.epsg.text().strip()
            if not text:
                epsg_name.setText("")
                return
            try:
                from ..geo import Location, check_epsg

                epsg_name.setText(Location(epsg=check_epsg(text)).describe())
            except LocationError as e:
                epsg_name.setText(str(e))

        def accept():
            try:
                self.apply_location_dialog(dlg)
            except (LocationError, ValueError) as e:
                dlg.problem.setText(str(e))
                dlg.problem.show()
                return
            dlg.accept()

        dlg.by_epsg.toggled.connect(sync)
        dlg.epsg.textChanged.connect(name_epsg)
        buttons.accepted.connect(accept)
        buttons.rejected.connect(dlg.reject)
        sync()
        name_epsg()
        dlg.setMinimumWidth(440)
        return dlg

    def apply_location_dialog(self, dlg):
        """Keep what the dialog says (raises LocationError with a sentence for the user if it is not usable)."""
        if dlg.by_epsg.isChecked():
            if not dlg.epsg.text().strip():
                raise LocationError("Type the EPSG code of the scan's coordinate system, or use latitude and "
                                    "longitude.")
            loc = self.project.set_location(epsg=dlg.epsg.text())
        else:
            loc = self.project.set_location(lat=dlg.lat.value(), lon=dlg.lon.value(),
                                            elevation=dlg.elevation.value())
        self._refresh_location_label()
        self.cmd_bar.log(f"Location: {loc.describe()}")
        return loc

    def ask_location(self) -> bool:
        """Show the Location dialog; True when a location was kept."""
        return self.location_dialog().exec() == QtWidgets.QDialog.Accepted

    # ------------------------------------------------------------------ exporting
    def export_map(self, ext, path=None):
        """Save the design as a map format (.kmz, .gdb or .slpk); asks for the Location first if it is not set."""
        prj = self.project
        if not prj.buildings and not prj.models and not prj.stickers:
            return self.error("There is nothing to put on the map yet: draw buildings, find them in a scan, or "
                              "import a model.")
        if not prj.location.is_set and (self.synchronous or not self.ask_location()):
            if self.synchronous:
                raise LocationError("Choose Location on Earth first.")
            return
        _text, filt, _tip = MAP_FORMATS[ext]
        overwrite = False
        if path is None:
            base = Path(prj.source).stem if prj.source else "design"
            # a geodatabase is a folder: this dialog can't confirm replacing it, so that is asked below
            extra = {"options": QtWidgets.QFileDialog.DontConfirmOverwrite} if ext == ".gdb" else {}
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, f"Export {filt.split(' (')[0]}", base + ext,
                                                            filt, **extra)
            if not path:
                return
            if not path.lower().endswith(ext):
                path += ext
            if ext == ".gdb" and Path(path).exists():
                answer = QtWidgets.QMessageBox.question(
                    self, "Replace the geodatabase?",
                    f"{Path(path).name} already exists. Replace it with this design?")
                if answer != QtWidgets.QMessageBox.Yes:
                    return
                overwrite = True
        else:
            overwrite = True

        def done(result):
            what = {".gdb": lambda r: f"layers {', '.join(r)}", ".slpk": lambda r: f"{r - 1} objects"}
            extra = f" ({what[ext](result)})" if ext in what and result else ""
            self.statusBar().showMessage(f"Saved {path}{extra}")
            self.cmd_bar.log(f"Exported {Path(path).name}{extra}")

        self.run_task("Exporting for maps…", lambda: prj.export_map(path, overwrite=overwrite), done)

    # ------------------------------------------------------------------ SketchUp set-up
    def sketchup_setup_dialog(self, reason: str = "") -> QtWidgets.QDialog:
        """Explain how SketchUp files are switched on, and let the user point at the SDK (not shown: exec() it)."""
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("SketchUp files (.skp)")
        v = QtWidgets.QVBoxLayout(dlg)
        if reason:
            why = QtWidgets.QLabel(reason, wordWrap=True)
            why.setStyleSheet("color: #c0392b;")
            v.addWidget(why)
        steps = QtWidgets.QLabel(
            "Files from <b>SketchUp 2021 and newer</b> open straight away with the built-in reader (textures come "
            "in as their colour). Files from SketchUp 2020 or older, and saving .skp files, need Trimble's free "
            "SketchUp C SDK, which can't be shipped with this app:<ol style='margin-left:-20px'>"
            "<li>Open the SDK page and sign in with your Trimble ID.</li>"
            "<li>Download the <b>SketchUp C API SDK for Windows</b>.</li>"
            "<li>Unzip it into the SketchUp SDK folder (button below), or choose the folder where you unzipped "
            "it.</li></ol>Then Import 3D model opens every .skp file (with textures) and Export 3D model saves "
            "them.", wordWrap=True)
        steps.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(steps)
        dlg.state = QtWidgets.QLabel(wordWrap=True)
        dlg.state.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        v.addWidget(dlg.state)

        def refresh():
            ready, message = skp.status()
            dlg.state.setText(("✔ " if ready else "Not set up yet. ") + message)
            dlg.state.setStyleSheet("color: #2e7d32;" if ready else "")

        def open_page():
            QtGui.QDesktopServices.openUrl(QtCore.QUrl(skp.SDK_PAGE))

        def open_folder():
            folder = skp.sdk_folder()
            folder.mkdir(parents=True, exist_ok=True)
            QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(str(folder)))

        def choose():
            folder = QtWidgets.QFileDialog.getExistingDirectory(dlg, "The unzipped SketchUp SDK folder")
            if folder:
                store.set_sketchup_sdk(folder)
                refresh()

        row = QtWidgets.QGridLayout()
        for i, (text, fn) in enumerate((("Open the SDK page", open_page),
                                        ("Open the SketchUp SDK folder", open_folder),
                                        ("Choose the SDK folder…", choose), ("Check again", refresh))):
            b = QtWidgets.QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b, i // 2, i % 2)
        v.addLayout(row)
        close = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        close.rejected.connect(dlg.reject)
        v.addWidget(close)
        refresh()
        dlg.setMinimumWidth(460)
        return dlg

    def show_sketchup_setup(self, reason: str = ""):
        if self.synchronous:
            raise skp.SketchUpUnavailable(reason or skp.status()[1])
        self.sketchup_setup_dialog(reason).exec()

    def sketchup_ready_or_explain(self) -> bool:
        """True when .skp files work; otherwise shows the set-up dialog."""
        ready, message = skp.status()
        if not ready:
            self.show_sketchup_setup(message)
        return ready
