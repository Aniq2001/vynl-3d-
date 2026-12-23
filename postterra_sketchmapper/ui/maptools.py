"""Maps and GIS for the main window: where the design is on Earth (Location…), export to Google Earth (.kmz), File
Geodatabase (.gdb) and Scene Layer Package (.slpk), and setting up SketchUp files (.skp) with Trimble's SDK.

A mixin like CadTools / SketchTools: it uses the window's project, run_task, error, statusBar, cmd_bar and _save_path.
"""
from __future__ import annotations

import math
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
    ".3dml": ("Skyline 3DML…", "Skyline 3D mesh layer (*.3dml)",
              "the textured model for Skyline TerraExplorer (made by TerraExplorer Pro's converter on this computer)"),
}


def _hull(xy):
    """The outline around points seen from above (an (N, 2) ring), or None."""
    if xy is None or len(xy) < 3:
        return None
    from shapely.geometry import MultiPoint

    hull = MultiPoint(np.asarray(xy, float)[:, :2]).convex_hull
    return np.asarray(hull.exterior.coords)[:, :2] if hull.geom_type == "Polygon" and hull.area > 0 else None


def _data_xy(data, most: int = 20000):
    """Up to *most* points (x, y) of the opened scan or mesh, in the drawing's metres, or None."""
    pts = []
    cloud = data if hasattr(data, "points") else getattr(data, "cloud", None)
    if cloud is not None and getattr(cloud, "points", None) is not None and len(cloud.points):
        pts.append(np.asarray(cloud.points))
    mesh = data if hasattr(data, "parts") else getattr(data, "mesh", None)
    for part in getattr(mesh, "parts", None) or []:
        if len(part.vertices):
            pts.append(np.asarray(part.vertices))
    if not pts:
        return None
    total = sum(len(q) for q in pts)
    step = max(1, total // most)  # thin out first: a big scan is never copied whole
    return np.vstack([q[::step, :2] for q in pts])


class MapTools:
    # ------------------------------------------------------------------ the Export page card
    def _map_export_card(self):
        """Title, where the design is, Location…, and one button per map format (a list of widgets for card())."""
        title = QtWidgets.QLabel("Maps and GIS (placed on Earth)", wordWrap=True)
        title.setStyleSheet("font-weight: 600; margin-top: 4px;")
        self.location_label = QtWidgets.QLabel(wordWrap=True)
        self.location_label.setProperty("muted", True)
        loc_btn = QtWidgets.QPushButton("Location on Earth…")
        loc_btn.setToolTip("Where the design is on Earth: find the place and put the design on the map (a scan "
                           "with real-world coordinates is placed by its coordinate system)")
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
        loc = self.project.location
        if hasattr(self, "location_label"):
            text = loc.describe() if loc.is_set else "Not placed yet: choose Location on Earth first."
            self.location_label.setText(f"Location: {text}")
        self._sun_follows_location()
        self._tell_file_place()

    def _say(self, text: str):
        """In the command log now, and in the status bar once the window's own message for the same step is out."""
        self.cmd_bar.log(text)
        if hasattr(self, "statusBar"):
            if isinstance(self, QtCore.QObject):
                QtCore.QTimer.singleShot(0, self, lambda: self.statusBar().showMessage(text, 20000))
            else:
                QtCore.QTimer.singleShot(0, lambda: self.statusBar().showMessage(text, 20000))

    def _tell_file_place(self):
        """Say what an opened or imported file told about its place; for real-world coordinates with no system
        named, show the map with the systems that fit, to confirm."""
        prj = self.project
        note = getattr(prj, "location_note", "")
        if note:
            prj.location_note = ""
            where = self.design_lat_lon() if prj.location.epsg is not None else None
            if where is not None:  # a coordinate system alone says little: where on Earth that is
                note += f" · {abs(where[0]):.4f}° {'N' if where[0] >= 0 else 'S'}, " \
                        f"{abs(where[1]):.4f}° {'E' if where[1] >= 0 else 'W'}"
            self._say(note)
        offer = getattr(prj, "location_offer", None)
        if offer:  # a placemark pin for a design already on the map: never moved without asking
            prj.location_offer = None
            self._say(f"{offer['what']} has the placemark '{offer['pin']}': check the new place on the map; OK moves "
                      "the design there (Location on Earth).")
            if not getattr(self, "synchronous", False):
                if isinstance(self, QtCore.QObject):
                    QtCore.QTimer.singleShot(150, self, lambda o=offer: self._confirm_location_offer(o))
                else:
                    QtCore.QTimer.singleShot(150, lambda o=offer: self._confirm_location_offer(o))
        guess = getattr(prj, "location_guess", None)
        if guess:
            prj.location_guess = None
            if prj.location.is_set:
                return
            self._say(f"{guess.get('what', 'The file')} has real-world coordinates but doesn't say which coordinate "
                      "system: check where it is on the map (Location on Earth).")
            if not getattr(self, "synchronous", False):
                if isinstance(self, QtCore.QObject):
                    QtCore.QTimer.singleShot(150, self, self._confirm_location_guess)
                else:
                    QtCore.QTimer.singleShot(150, self._confirm_location_guess)

    def _guess_hint(self):
        """Where to look for systems that fit: the design's own place, else where the user last worked."""
        loc = self.project.location
        if loc.lat is not None and loc.lon is not None:
            return loc.lat, loc.lon
        from ..geodetect import hint_place

        return hint_place(store.settings())

    def _confirm_location_guess(self):
        dlg = self.location_dialog()
        dlg.run_guess(self._guess_hint())
        dlg.open()
        return dlg

    def _confirm_location_offer(self, offer):
        dlg = self.location_dialog()
        dlg.offer_place(offer["location"], f"Moved to the placemark '{offer['pin']}' from {offer['what']}. OK keeps "
                                           "the new place; Cancel leaves the design where it was.")
        dlg.open()
        return dlg

    # ------------------------------------------------------------------ Google Earth files in
    def import_kmz_dialog(self, path=None):
        """Bring in a Google Earth KMZ / KML: its 3D models where the file says, its outlines as buildings, and a
        placemark pin as the design's place."""
        from ..kmz_import import KMZ_FILTER

        if getattr(self, "is_presenting", False):
            self.leave_present()
        if path is None:  # several can be picked (Ctrl+A picks all): each comes in turn
            paths = self._ask_open_paths("Import from Google Earth", f"{KMZ_FILTER};;All files (*)")
            if len(paths) > 1:
                return self.open_many(paths, self.import_kmz_dialog)
            path = paths[0] if paths else ""
            if not path:
                return
        path = str(path)
        if hasattr(self, "cancel_command"):
            self.cancel_command(quiet=True)
        spin = getattr(self, "new_h", None)  # outlines with no height in the file get the drawing height
        height = (float(spin.value()) if spin is not None else 0.0) or 6.0
        prj = self.project

        def work():
            try:
                return prj.import_kmz(path, height=height), None
            except Exception as e:  # reported on the main thread
                return None, e

        def done(result):
            res, err = result
            if err is not None:
                self.statusBar().clearMessage()
                return self.error(f"Couldn't import {Path(path).name}: {err}")
            self._kmz_imported(res, path)

        self.run_task(f"Reading {Path(path).name}…", work, done)

    # ------------------------------------------------------------------ Esri File Geodatabases in
    def import_gdb_dialog(self, path=None):
        """Bring in an Esri File Geodatabase (the .gdb folder, a file in it, or a .zip of it): its outlines as
        buildings and its 3D shapes (MultiPatch) as models, each at its place on the map."""
        if getattr(self, "is_presenting", False):
            self.leave_present()
        if path is None:  # a geodatabase is a folder
            path = QtWidgets.QFileDialog.getExistingDirectory(
                self, "Import a File Geodatabase: choose the .gdb folder (a zipped one opens with ☰ File → Open)")
            if not path:
                return
        path = str(path)
        if hasattr(self, "cancel_command"):
            self.cancel_command(quiet=True)
        spin = getattr(self, "new_h", None)  # outlines with no height in the file get the drawing height
        height = (float(spin.value()) if spin is not None else 0.0) or 6.0
        prj = self.project

        def work():
            try:
                return prj.import_gdb(path, height=height), None
            except Exception as e:  # reported on the main thread
                return None, e

        def done(result):
            res, err = result
            if err is not None:
                self.statusBar().clearMessage()
                return self.error(f"Couldn't import {Path(path).name}: {err}")
            self._kmz_imported(res, path)  # the same report as Google Earth files: what came in, notes, the place

        self.run_task(f"Reading {Path(path).name}…", work, done)

    def _kmz_imported(self, res, path):
        name = Path(path).name
        if hasattr(self, "_remember_file"):
            self._remember_file(path)
        got = [f"{n:,} {w}{'' if n == 1 else 's'}" for n, w in ((len(res.models), "3D model"),
                                                               (len(res.buildings), "building")) if n]
        msg = f"Imported {' and '.join(got)} from {name}" if got else f"Read {name}"
        self.cmd_bar.log(msg + (" · Ctrl+Z to undo" if got else ""))
        for n in res.notes:
            self.cmd_bar.log(f"{name}: {n}")
        self.statusBar().showMessage(msg + (" (Ctrl+Z to undo)" if got else ""))
        if not got:  # a placemark pin: only the place changed (or is offered)
            self._update_info()
            return
        self._after_model_change(select=[b.id for b in res.buildings] or None)  # also says where it was placed
        if res.models:
            self.selected_models = {m.id for m in res.models}
            self._model_selection_changed()
        self.reset_view()
        self.go_to_step(1)

    # ------------------------------------------------------------------ where the design is
    def _has_real_world_coordinates(self) -> bool:
        return bool(np.any(np.abs(np.asarray(self.project.offset, float)) > 1.0))

    def _plan_footprints(self, most: int = 2000) -> list:
        """The design seen from above, for the map: [[exterior ring, hole rings...], ...] in the drawing's metres.
        Buildings as drawn, each model's outline, else the outline of the scan."""
        prj = self.project
        out = []
        for b in prj.buildings[:most]:
            for g in getattr(b.polygon, "geoms", [b.polygon]):
                if not g.is_empty and g.area > 0:
                    out.append([np.asarray(g.exterior.coords)[:, :2]]
                               + [np.asarray(r.coords)[:, :2] for r in g.interiors])
        for m in prj.models:
            pts = [np.asarray(p.vertices, float)[:: max(1, len(p.vertices) // 4000)] for p in m.parts
                   if len(p.vertices)]
            ring = _hull(m._to_world(np.vstack(pts))[:, :2]) if pts else None
            if ring is not None:
                out.append([ring])
        if not out and prj.data is not None:
            ring = _hull(_data_xy(prj.data))
            if ring is not None:
                out.append([ring])
        return out

    def _design_middle(self):
        """The middle of the design in the drawing's metres (x, y), or None."""
        bounds = self.project.scene_bounds()
        if bounds is not None:
            lo, hi = bounds
            return (lo[:2] + hi[:2]) / 2.0
        xy = _data_xy(self.project.data) if self.project.data is not None else None
        return None if xy is None or not len(xy) else (xy.min(axis=0) + xy.max(axis=0)) / 2.0

    def design_lat_lon(self):
        """(latitude, longitude) of the design's middle when it is placed on Earth, else None."""
        loc = self.project.location
        if not loc.is_set:
            return None
        try:
            mid = self._design_middle()
            if loc.epsg is None and mid is None:
                return float(loc.lat), float(loc.lon)
            mid = np.zeros(2) if mid is None else mid
            from ..geo import GeoFrame  # no ground height needed (that would study a whole scan)

            lon, lat, _h = GeoFrame(loc, self.project.offset).lonlat([[mid[0], mid[1], 0.0]])[0]
            return (float(lat), float(lon)) if np.isfinite(lat) and np.isfinite(lon) else None
        except (LocationError, ValueError, RuntimeError):
            return None

    def _sun_follows_location(self):
        """When the place on Earth changes (Location dialog, a scan that names its system, a SketchUp file placed
        with Add Location), the sun's latitude follows it, so shadows are right without setting it twice."""
        key = repr(self.project.location.to_dict())
        if key == getattr(self, "_sun_location_key", repr(None)):
            return
        self._sun_location_key = key
        spin = getattr(self, "sun_lat", None)
        where = self.design_lat_lon()
        if where is not None:  # a hint for guessing the system of the next file with real-world coordinates
            store.settings().setValue("map/last_place", f"{where[0]:.6f},{where[1]:.6f}")
        if spin is not None and where is not None:
            spin.setValue(round(where[0], 2))
        if getattr(self, "sun_on", None) is not None and self.sun_on.isChecked():
            self.apply_sun()  # its Turn can have changed alone

    def _footprints_lonlat(self, epsg: int, footprints):
        """The footprints at their real place, as longitude / latitude, when the scan's coordinates are in *epsg*
        (None when they don't land on Earth)."""
        from ..geo import GeoFrame, Location

        rings = [r for rings in footprints for r in rings]
        if not rings:
            return []
        frame = GeoFrame(Location(epsg=epsg), offset=self.project.offset)
        allp = np.vstack(rings)
        ll = frame.lonlat(np.column_stack([allp, np.zeros(len(allp))]))[:, :2]
        if not np.all(np.isfinite(ll)) or np.any(np.abs(ll[:, 1]) > 85.0):
            return None
        out, i = [], 0
        for rr in footprints:
            fp = []
            for r in rr:
                fp.append(ll[i:i + len(r)])
                i += len(r)
            out.append(fp)
        return out

    # ------------------------------------------------------------------ Location dialog
    def location_dialog(self) -> QtWidgets.QDialog:
        """The dialog (not shown): the caller runs exec(); OK keeps the Location in the project.

        Search for the place (or paste coordinates / a Google Maps link), click the map to put the design there,
        drag it to move it and its round handle to turn it. A scan with real-world coordinates is shown at its real
        place from its coordinate system (Advanced)."""
        from ..geo import Location, check_epsg, utm_epsg
        from ..geodetect import location_putting
        from .mappicker import (SOURCES, MapPicker, address_url, elevation_url, km_between, parse_address,
                                parse_coordinates, parse_elevation, parse_places, polite_get, search_url)

        prj = self.project
        loc = prj.location
        settings = store.settings()
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Location on Earth")
        dlg.resize(1100, 720)
        # as the main window: the map fills the window (round corners in the theme's colour field) and the controls
        # float over it on liquid glass, a card down the left side and a bar at the top right
        dlg.setProperty("glass", "backdrop")
        outer = QtWidgets.QVBoxLayout(dlg)
        outer.setContentsMargins(8, 8, 8, 8)

        def muted(text=""):
            lab = QtWidgets.QLabel(text, wordWrap=True)
            lab.setProperty("muted", True)
            return lab

        # ---- left: find the place, where it is, advanced
        side = QtWidgets.QWidget()
        v = QtWidgets.QVBoxLayout(side)
        v.setContentsMargins(0, 0, 6, 0)
        heading = QtWidgets.QLabel("Where is the design?")
        heading.setStyleSheet("font-weight: 600; font-size: 15px;")
        v.addWidget(heading)
        v.addWidget(muted("Search for the place, then click the map where the design goes. Drag it to move it; "
                          "drag its round handle to turn it."))
        dlg.banner = QtWidgets.QFrame()
        dlg.banner.setObjectName("systemBanner")
        dlg.banner.setStyleSheet("#systemBanner { border: 1px solid rgba(214, 84, 0, 150); border-radius: 8px; "
                                 "background: rgba(255, 122, 26, 26); }")
        bl = QtWidgets.QVBoxLayout(dlg.banner)
        bl.setContentsMargins(10, 8, 10, 8)
        dlg.banner_text = QtWidgets.QLabel(wordWrap=True)
        dlg.guesses = QtWidgets.QComboBox()
        dlg.guesses.setToolTip("Coordinate systems that put the file near here, best first: the map shows the one "
                               "picked")
        dlg.guesses.hide()
        dlg.find_system = QtWidgets.QPushButton("Find the system here")
        dlg.find_system.setAutoDefault(False)
        dlg.find_system.setToolTip("Try every coordinate system used around the middle of the map")
        for w in (dlg.banner_text, dlg.guesses, dlg.find_system):
            bl.addWidget(w)
        v.addWidget(dlg.banner)
        dlg.where_note = QtWidgets.QLabel(wordWrap=True)  # Find location: where the model is, its street address
        dlg.where_note.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        dlg.where_note.hide()
        v.addWidget(dlg.where_note)
        row = QtWidgets.QHBoxLayout()
        dlg.search = QtWidgets.QLineEdit()
        dlg.search.setPlaceholderText("Building, road, place, coordinates or a Google Maps link")
        dlg.search.setClearButtonEnabled(True)
        dlg.find = QtWidgets.QPushButton("Find")
        dlg.find.setAutoDefault(False)
        row.addWidget(dlg.search, 1)
        row.addWidget(dlg.find)
        v.addLayout(row)
        dlg.search_note = muted()
        dlg.search_note.hide()
        v.addWidget(dlg.search_note)
        dlg.results = QtWidgets.QListWidget()
        dlg.results.setMaximumHeight(150)
        dlg.results.setWordWrap(True)
        dlg.results.hide()
        v.addWidget(dlg.results)
        dlg.move_here = QtWidgets.QPushButton("Move it there")
        dlg.move_here.setAutoDefault(False)
        dlg.move_here.setToolTip("Put the design at the place picked in the list (it is then placed by latitude and "
                                 "longitude); Cancel leaves it where its file put it")
        dlg.move_here.hide()
        v.addWidget(dlg.move_here)

        def spin(lo, hi, value, decimals, suffix, tip):
            s = QtWidgets.QDoubleSpinBox(minimum=lo, maximum=hi, decimals=decimals, value=value, suffix=suffix)
            s.setToolTip(tip)
            s.setMinimumWidth(130)
            s.setKeyboardTracking(False)
            return s

        dlg.lat = spin(-85, 85, float(loc.lat if loc.lat is not None else 0.0), 7, "°",
                       "Latitude of the drawing's origin (0, 0): north positive, south negative")
        dlg.lon = spin(-180, 180, float(loc.lon if loc.lon is not None else 0.0), 7, "°",
                       "Longitude of the drawing's origin (0, 0): east positive, west negative")
        dlg.north = spin(-180, 180, float(loc.north or 0.0), 1, "°",
                         "Turn: where the drawing's Y axis points, in degrees clockwise from north (0 = Y points "
                         "north). Or drag the round handle on the map.")
        dlg.north.setWrapping(True)
        dlg.elevation = spin(-500, 9000, float(loc.elevation or 0.0), 1, " m",
                             "Height of the ground above sea level (the design stands on it)")
        dlg.lookup = QtWidgets.QPushButton("Look up")
        dlg.lookup.setAutoDefault(False)
        dlg.lookup.setToolTip("Ask a public terrain service (OpenTopoData) for the ground height at this place")
        ground = QtWidgets.QHBoxLayout()
        ground.addWidget(dlg.elevation, 1)
        ground.addWidget(dlg.lookup)
        form = QtWidgets.QFormLayout()
        form.addRow("Latitude", dlg.lat)
        form.addRow("Longitude", dlg.lon)
        form.addRow("Turn", dlg.north)
        form.addRow("Ground", ground)
        dlg.map_size = spin(0.0, 10.0, float(getattr(prj, "map_size", 0.0) or 0.0) / 1000.0, 1, " km",
                            "How much ground the satellite map under the design covers: a square this wide round the "
                            "design (the dashed square), set before you model. The map still grows if the design "
                            "grows past it. Lowest: just round the design")
        dlg.map_size.setSingleStep(0.5)
        dlg.map_size.setSpecialValueText("Round the design")
        dlg.map_size_start = dlg.map_size.value()  # while unchanged, the square shows where the map really is
        form.addRow("Map size", dlg.map_size)
        v.addSpacing(6)
        v.addLayout(form)
        dlg.ground_note = muted()
        dlg.ground_note.hide()
        v.addWidget(dlg.ground_note)

        dlg.advanced = QtWidgets.QToolButton()
        dlg.advanced.setText("Advanced: coordinate system (EPSG)")
        dlg.advanced.setCheckable(True)
        dlg.advanced.setToolButtonStyle(QtCore.Qt.ToolButtonTextBesideIcon)
        dlg.advanced.setStyleSheet("QToolButton { border: none; padding: 2px 0; font-weight: 600; }")
        v.addSpacing(8)
        v.addWidget(dlg.advanced)
        adv = QtWidgets.QWidget()
        a = QtWidgets.QVBoxLayout(adv)
        a.setContentsMargins(14, 0, 0, 0)
        dlg.by_lat_lon = QtWidgets.QRadioButton("Place it on the map (latitude and longitude)")
        dlg.by_epsg = QtWidgets.QRadioButton("Use the scan's own coordinates, in this system:")
        dlg.epsg = QtWidgets.QLineEdit(str(loc.epsg) if loc.epsg else "")
        dlg.epsg.setPlaceholderText("EPSG code, e.g. 32649 (UTM 49N)")
        epsg_name = muted()
        dlg.utm = QtWidgets.QPushButton("Use the UTM zone of the map's middle")
        dlg.utm.setAutoDefault(False)
        epsg_note = muted("For a scan that has real-world coordinates in metres: it is shown at its real place "
                          "and can't be moved." if self._has_real_world_coordinates() else
                          "This design has no real-world coordinates (drawn by hand, or a scan near 0, 0): place "
                          "it on the map instead.")
        for w in (dlg.by_lat_lon, dlg.by_epsg, dlg.epsg, epsg_name, dlg.utm, epsg_note):
            a.addWidget(w)
        v.addWidget(adv)
        v.addStretch(1)

        # ---- the map, with its style and "Show the design" on a bar at the top right
        bar_card = QtWidgets.QWidget()
        bar = QtWidgets.QHBoxLayout(bar_card)
        bar.setContentsMargins(8, 7, 8, 7)
        bar.setSpacing(6)
        dlg.sources = {}
        group = QtWidgets.QButtonGroup(dlg)
        for key, info in SOURCES.items():
            b = QtWidgets.QPushButton(info["name"])
            b.setCheckable(True)
            b.setAutoDefault(False)
            group.addButton(b)
            dlg.sources[key] = b
            bar.addWidget(b)
        bar.addSpacing(6)
        dlg.fit = QtWidgets.QPushButton("Show the design")
        dlg.fit.setAutoDefault(False)
        dlg.fit.setToolTip("Zoom the map to the design")
        bar.addWidget(dlg.fit)
        dlg.map = MapPicker(dlg, fetcher=getattr(self, "map_fetcher", None))
        dlg.map.corner_radius = 14.0
        outer.addWidget(dlg.map, 1)

        # ---- the card: finding the place, where it is, advanced (scrolls when tall), the hint, OK / Cancel
        card = QtWidgets.QWidget()
        card.setObjectName("LocationCard")
        card.setFixedWidth(376)
        c = QtWidgets.QVBoxLayout(card)
        c.setContentsMargins(16, 16, 12, 14)
        c.setSpacing(8)
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QtWidgets.QFrame.NoFrame)
        scroll.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
        scroll.setWidget(side)
        c.addWidget(scroll, 1)
        dlg.map_hint = muted()
        c.addWidget(dlg.map_hint)
        dlg.problem = QtWidgets.QLabel(wordWrap=True)
        dlg.problem.setStyleSheet("color: #e5484d;")
        dlg.problem.hide()
        c.addWidget(dlg.problem)
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        c.addWidget(buttons)
        dlg.map.add_card(card, "left", 18.0)
        dlg.map.add_card(bar_card, "top-right", 16.0)

        # ---- what it starts with
        footprints = self._plan_footprints()
        dlg.map.set_design(footprints)
        source = str(settings.value("map/source", "streets"))
        dlg.map.set_source(source if source in SOURCES else "streets")
        dlg.sources[dlg.map.source].setChecked(True)
        use_epsg = loc.epsg is not None or (not loc.is_set and self._has_real_world_coordinates())
        (dlg.by_epsg if use_epsg else dlg.by_lat_lon).setChecked(True)
        dlg.advanced.setChecked(use_epsg)
        adv.setVisible(use_epsg)
        if loc.lat is not None and loc.lon is not None:
            dlg.map.set_place(loc.lat, loc.lon)
            dlg.map.set_north(loc.north)
        else:
            try:
                lat, lon, zoom = (float(x) for x in str(settings.value("map/view", "20,0,2")).split(","))
                dlg.map.center_on(lat, lon, int(zoom))
            except ValueError:
                pass

        def show_note(label, text):
            label.setText(text)
            label.setVisible(bool(text))

        def set_spins(lat, lon):
            for s, val in ((dlg.lat, lat), (dlg.lon, lon)):
                s.blockSignals(True)
                s.setValue(val)
                s.blockSignals(False)

        def set_turn(angle):
            dlg.north.blockSignals(True)
            dlg.north.setValue(angle)
            dlg.north.blockSignals(False)

        def placed_on_map(lat, lon):
            set_spins(lat, lon)
            dlg.problem.hide()

        def typed_place():
            dlg.map.set_place(dlg.lat.value(), dlg.lon.value())
            dlg.problem.hide()

        def code_typed():
            text = dlg.epsg.text().strip()
            if not text:
                return None
            try:
                code = check_epsg(text)
            except LocationError as e:
                epsg_name.setText(str(e))
                return None
            epsg_name.setText(Location(epsg=code).describe())
            return code

        def show_scan(fit=True):
            """Coordinate-system mode: the scan where its coordinates say; else back to placing it by hand."""
            if not dlg.by_epsg.isChecked():
                dlg.map.set_fixed(None)
                show_area()
                return
            code = code_typed()
            fixed = None
            if code is not None:
                try:
                    fixed = self._footprints_lonlat(code, footprints)
                except (LocationError, ValueError, RuntimeError):
                    fixed = None
                if fixed is None:
                    epsg_name.setText(f"The scan's coordinates don't land on Earth in EPSG:{code}: is it the right "
                                      "system?")
            dlg.map.set_fixed(fixed or [])
            if fixed and fit:
                dlg.map.request_fit()
                box = dlg.map.design_box()
                if box:
                    set_spins((box[0] + box[1]) / 2.0, (box[2] + box[3]) / 2.0)
            show_area()

        def design_xy():
            """The design's (xmin, ymin, xmax, ymax) as the map under it sees it (the window's, else the plan's)."""
            if hasattr(self, "_design_xy"):
                return self._design_xy()
            rings = [r for rr in footprints for r in rr]
            if not rings:
                return 0.0, 0.0, 0.0, 0.0
            allp = np.vstack(rings)[:, :2]
            return (*allp.min(axis=0).tolist(), *allp.max(axis=0).tolist())

        def show_area(fit=False):
            """The Map size as a dashed square on the map: the ground the map under the design will cover (also at
            Round the design, so there is always a square whose corners can be dragged)."""
            from ..osm import map_area

            shown = getattr(self, "map_area_shown", None)  # the map under the design (the main window has one)
            shown = shown() if shown is not None and dlg.map_size.value() == dlg.map_size_start else None
            x0, y0, x1, y1 = shown or map_area(design_xy(), dlg.map_size.value() * 1000.0)
            if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):  # a broken model (points not numbers): no square
                dlg.map.set_area(None)
                return
            ring = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
            if dlg.by_epsg.isChecked():  # the scan at its real place: the square goes through its system too
                ll = None
                try:  # read quietly: the label under the code keeps what show_scan said (a warning, maybe)
                    text = dlg.epsg.text().strip()
                    ll = self._footprints_lonlat(check_epsg(text), [[ring]]) if text else None
                except (LocationError, ValueError, RuntimeError):
                    ll = None
                dlg.map.set_area(None, ll[0][0] if ll else None)
            else:
                dlg.map.set_area(ring)
            box = dlg.map.area_box() if fit else None
            if box:
                dlg.map.show_box(*box, fill=0.8)
                dlg.map._want_fit = False  # the user looks at the square now: resizing the window keeps it

        dlg.sizing = False  # True while a corner of the square is dragged: the view stays still then

        def dragged_size(metres):
            dlg.sizing = True
            try:  # at least 0.1 km: dragging never goes back to Round the design by accident
                dlg.map_size.setValue(min(max(metres / 1000.0, 0.1), dlg.map_size.maximum()))
            finally:
                dlg.sizing = False

        def mode_changed():
            on = dlg.by_epsg.isChecked()
            for w in (dlg.epsg, epsg_name, dlg.utm):
                w.setEnabled(on)
            for w in (dlg.lat, dlg.lon, dlg.north, dlg.elevation, dlg.lookup):
                w.setEnabled(not on)
            dlg.map_hint.setText("Shown where the scan's coordinates say; to place it by hand instead, choose Place "
                                 "it on the map (Advanced)  ·  drag a corner of the square: map size  ·  scroll: zoom"
                                 if on else
                                 "Click: put the design there  ·  drag it: move  ·  drag the round handle: turn "
                                 "(Shift: 15° steps)  ·  drag a corner of the square: map size  ·  scroll: zoom")
            if not on and dlg.map.place() is not None:
                set_spins(*dlg.map.place())
            show_scan()

        def use_utm():
            lat, lon = dlg.map.center()
            dlg.epsg.setText(str(utm_epsg(lat, lon)))

        dlg.anchor_xy = None  # the drawing point a place found goes to (None: the drawing's origin, 0, 0)

        def go_to(lat, lon, box=None):
            if box and (box[1] - box[0] > 1e-4 or box[3] - box[2] > 1e-4):
                dlg.map.show_box(*box, fill=0.8, most=18)
            else:
                dlg.map.center_on(lat, lon, 18)
            if dlg.map.movable:  # placing by hand: the design goes to the place found
                if dlg.anchor_xy is not None:  # the model looked for, not the drawing's origin, goes there
                    try:
                        put = location_putting(dlg.anchor_xy, lon, lat, dlg.north.value())
                        lat, lon = put.lat, put.lon
                    except (LocationError, ValueError):
                        pass
                dlg.map.set_place(lat, lon)
                placed_on_map(lat, lon)

        def here():
            """(lat, lon) of what is looked for (the model, else the design's middle) where the project puts it."""
            if not prj.location.is_set:
                return None
            return self._xy_lat_lon(dlg.anchor_xy) if dlg.anchor_xy is not None else self.design_lat_lon()

        def far(km):
            return f"{km * 1000:.0f} m" if km < 1 else f"{km:.1f} km" if km < 100 else f"{km:,.0f} km"

        def find_named(names, why="", found=None):
            """Search *names* one after another (the first that finds anything wins), near the design or where the
            user last worked. A design placed by hand goes to the best match; one its file put on the map stays
            there: the note says how far the match is, and Move it there moves it. *found* (a function of the best
            place) replaces both."""
            names = [str(n).strip() for n in names if str(n).strip()]
            if not names:
                return
            near = self._search_near(dlg.map)
            dlg.move_here.hide()
            dlg.find.setEnabled(False)
            step = {"i": 0}

            def ask():
                q = names[step["i"]]
                dlg.search.setText(q)
                show_note(dlg.search_note, f"Searching for “{q}”…" if why or len(names) > 1 else "Searching…")
                polite_get(dlg.map.fetcher, search_url(q, near=near), got)

            def got(data, offline):
                q = names[step["i"]]
                places = parse_places(data) if data else []
                if not places and not offline and step["i"] + 1 < len(names):
                    step["i"] += 1  # not on the map by that name: a shorter one
                    return ask()
                dlg.find.setEnabled(True)
                dlg.results.clear()
                if not places:
                    dlg.results.hide()
                    show_note(dlg.search_note,
                              "No internet: the place search needs it. Type the latitude and longitude instead, or "
                              "paste a Google Maps link." if offline else
                              f"Nothing found for “{q}”. Try a street and town, or paste coordinates."
                              if len(names) == 1 and not why else
                              f"Nothing on the map is called “{names[0]}”. Type a building, road or place name, or "
                              "click the map where it goes.")
                    return
                dlg.results.blockSignals(True)
                for pl in places:
                    item = QtWidgets.QListWidgetItem(pl["name"])
                    item.setData(QtCore.Qt.UserRole, pl)
                    item.setToolTip(pl["name"])
                    dlg.results.addItem(item)
                dlg.results.blockSignals(False)
                rows = sum(max(dlg.results.sizeHintForRow(i), 18) for i in range(dlg.results.count()))
                dlg.results.setFixedHeight(min(150, rows + 2 * dlg.results.frameWidth() + 6))  # no empty space
                dlg.results.show()
                best = places[0]
                s, n, w, e = best["box"] or (best["lat"],) * 2 + (best["lon"],) * 2
                wide = km_between(s, w, n, e) > 1.5
                if found is not None:
                    dlg.results.setCurrentRow(0)
                    found(best)
                    return
                if dlg.map.movable:
                    dlg.results.setCurrentRow(0)  # the best match is used straight away; another is a click away
                    note = (f"Found “{q}” ({why}): check it on the map. Not right? Pick another, or type a "
                            "building or road name." if why else
                            "Not the right one? Pick another:" if len(places) > 1 else "")
                    if wide:
                        note += " That is a wide area: click the map on the exact spot."
                    show_note(dlg.search_note, note.strip())
                    return
                # the file put the design on the map: it stays there unless the user moves it
                where = here()
                km = km_between(where[0], where[1], best["lat"], best["lon"]) if where is not None else None
                if km is not None and km < (2.0 if wide else 0.3):
                    show_note(dlg.search_note, f"Its place on the map matches “{q}” ({far(km)} away).")
                    return
                dlg.move_here.show()
                show_note(dlg.search_note,
                          (f"Its file puts it {far(km)} from “{q}” on the map. " if km is not None else
                           f"Found “{q}”. ") +
                          "Pick the right place below and press Move it there, or keep the file's place.")

            ask()

        def find():
            text = dlg.search.text().strip()
            if not text:
                return
            where = parse_coordinates(text)
            if where is not None:
                dlg.results.hide()
                dlg.move_here.hide()
                show_note(dlg.search_note, f"Coordinates {where[0]:.6f}, {where[1]:.6f}")
                go_to(*where)
                return
            find_named([text])

        def move_here():
            item = dlg.results.currentItem() or dlg.results.item(0)
            pl = item.data(QtCore.Qt.UserRole) if item is not None else None
            if not pl:
                return
            dlg.by_lat_lon.setChecked(True)  # placed by latitude and longitude from now on: the map can move it
            dlg.advanced.setChecked(False)
            dlg.north.setValue(0.0)
            go_to(pl["lat"], pl["lon"], pl["box"])
            dlg.move_here.hide()
            show_note(dlg.search_note, f"Moved to {pl['name'].split(',')[0]}: drag it onto the exact spot if "
                                       "needed. OK keeps it; Cancel leaves it where its file put it.")

        def tell_address(what):
            """Say where *what* is: latitude / longitude, then the street address there (asked for on the web)."""
            where = here()
            if where is None:
                return
            ll = (f"{abs(where[0]):.5f}° {'N' if where[0] >= 0 else 'S'}, "
                  f"{abs(where[1]):.5f}° {'E' if where[1] >= 0 else 'W'}")
            show_note(dlg.where_note, f"{what} is at {ll}")

            def got(data, offline):
                address = parse_address(data) if data else None
                text = (f"{what} is at {ll}: {address}" if address else
                        f"{what} is at {ll} (no internet for the street address)" if offline else
                        f"{what} is at {ll}")
                show_note(dlg.where_note, text)
                self.cmd_bar.log(text)

            polite_get(dlg.map.fetcher, address_url(*where), got)

        def picked(item):
            pl = item.data(QtCore.Qt.UserRole) if item is not None else None
            if pl:
                go_to(pl["lat"], pl["lon"], pl["box"])

        def look_up():
            where = dlg.map.place()
            if where is None:
                show_note(dlg.ground_note, "Put the design on the map first.")
                return
            dlg.lookup.setEnabled(False)
            show_note(dlg.ground_note, "Looking up the ground height…")

            def got(data, offline):
                dlg.lookup.setEnabled(True)
                height = parse_elevation(data) if data else None
                if height is None:
                    show_note(dlg.ground_note, "No internet: type the ground height if you know it (0 is fine for "
                              "most uses)." if offline else "No height known there: type it if you know it.")
                    return
                dlg.elevation.setValue(round(height, 1))
                show_note(dlg.ground_note, f"About {height:.0f} m above sea level here (terrain data, a few metres "
                                           "either way).")

            polite_get(dlg.map.fetcher, elevation_url(*where), got)

        def source_picked(key):
            dlg.map.set_source(key)
            settings.setValue("map/source", key)

        def fit():
            if not dlg.map.fit_design():
                show_note(dlg.search_note, "Nothing placed yet: search for the place, or click the map.")

        def run_guess(near):
            """Fill the list of systems that put the file near *near* (lat, lon) and show the best one."""
            from ..geodetect import guess_systems

            dlg.banner.show()
            mid = self._design_middle()
            if mid is None or near is None:
                dlg.banner_text.setText("The file has real-world coordinates but doesn't say which coordinate "
                                        "system. Search for roughly where it is, then press Find the system here.")
                return []
            real = np.asarray(mid, float)[:2] + np.asarray(prj.offset, float)[:2]
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.WaitCursor)
            try:
                found = guess_systems(real[0], real[1], near)
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
            dlg.guesses.blockSignals(True)
            dlg.guesses.clear()
            for i, g in enumerate(found):  # the distance only when it says something (the box is narrow)
                dlg.guesses.addItem(g.describe() if g.km < 1 else f"{g.describe()} · {g.km:.0f} km off", g.epsg)
                dlg.guesses.setItemData(i, f"Puts the file {g.km:.1f} km from {near[0]:.4f}, {near[1]:.4f}",
                                        QtCore.Qt.ToolTipRole)
            view = dlg.guesses.view()  # the open list is as wide as its longest name
            view.setMinimumWidth(view.sizeHintForColumn(0) + 32)
            dlg.guesses.blockSignals(False)
            dlg.guesses.setVisible(bool(found))
            if not found:
                dlg.banner_text.setText("No coordinate system used around here puts the file nearby. Search for "
                                        "roughly where it is, then press Find the system here.")
                return found
            dlg.banner_text.setText("The file doesn't say which coordinate system it uses. These fit, best first; "
                                    "the map shows where the one picked puts it. Check it, pick another if it's "
                                    "wrong, and OK keeps it.")
            guess_picked(0)
            return found

        def guess_picked(i):
            code = dlg.guesses.itemData(i)
            if code:
                dlg.advanced.setChecked(True)
                dlg.by_epsg.setChecked(True)
                dlg.epsg.setText(str(code))

        def find_system_here():
            lat, lon = dlg.map.center()
            run_guess((lat, lon) if dlg.map.zoom >= 5 else self._guess_hint())

        def offer_place(new, text):
            """Show *new* (a latitude / longitude Location from a file) on the map, for OK to keep."""
            dlg.banner.show()
            dlg.banner_text.setText(text)
            dlg.guesses.hide()
            dlg.find_system.hide()
            dlg.by_lat_lon.setChecked(True)
            dlg.north.setValue(float(new.north or 0.0))
            dlg.elevation.setValue(float(new.elevation or 0.0))
            dlg.lat.setValue(float(new.lat))
            dlg.lon.setValue(float(new.lon))
            dlg.map.request_fit()

        dlg.run_guess = run_guess
        dlg.offer_place = offer_place
        dlg.find_named = find_named
        dlg.tell_address = tell_address
        dlg.move_here.clicked.connect(move_here)
        dlg.banner.setVisible(self._has_real_world_coordinates() and loc.epsg is None)
        dlg.banner_text.setText("The file has real-world coordinates. If you know roughly where it is, find that "
                                "place on the map, then press Find the system here.")

        def accept():
            try:
                self.apply_location_dialog(dlg)
            except (LocationError, ValueError) as e:
                dlg.problem.setText(str(e))
                dlg.problem.show()
                return
            dlg.accept()

        def closing(_result):
            lat, lon = dlg.map.center()
            settings.setValue("map/view", f"{lat:.6f},{lon:.6f},{dlg.map.zoom}")
            dlg.map.stop()

        dlg.map.placeChanged.connect(placed_on_map)
        dlg.map.northChanged.connect(set_turn)
        dlg.lat.valueChanged.connect(typed_place)
        dlg.lon.valueChanged.connect(typed_place)
        dlg.north.valueChanged.connect(dlg.map.set_north)
        dlg.map_size.valueChanged.connect(lambda _v: show_area(fit=not dlg.sizing))
        dlg.map.areaResized.connect(dragged_size)
        dlg.search.returnPressed.connect(find)
        dlg.find.clicked.connect(find)
        dlg.results.currentItemChanged.connect(lambda cur, _prev: picked(cur))
        dlg.lookup.clicked.connect(look_up)
        dlg.advanced.toggled.connect(adv.setVisible)
        dlg.advanced.toggled.connect(lambda on: dlg.advanced.setArrowType(QtCore.Qt.DownArrow if on
                                                                          else QtCore.Qt.RightArrow))
        dlg.by_epsg.toggled.connect(mode_changed)
        dlg.epsg.textChanged.connect(lambda _t: show_scan())
        dlg.utm.clicked.connect(use_utm)
        for key, b in dlg.sources.items():
            b.clicked.connect(lambda _=False, k=key: source_picked(k))
        dlg.fit.clicked.connect(fit)
        dlg.guesses.currentIndexChanged.connect(guess_picked)
        dlg.find_system.clicked.connect(find_system_here)
        buttons.accepted.connect(accept)
        buttons.rejected.connect(dlg.reject)
        dlg.finished.connect(closing)
        dlg.advanced.setArrowType(QtCore.Qt.DownArrow if use_epsg else QtCore.Qt.RightArrow)
        mode_changed()
        if not use_epsg:
            dlg.map.request_fit()
        dlg.search.setFocus()
        return dlg

    def apply_location_dialog(self, dlg):
        """Keep what the dialog says (raises LocationError with a sentence for the user if it is not usable)."""
        if dlg.by_epsg.isChecked():
            if not dlg.epsg.text().strip():
                raise LocationError("Type the EPSG code of the scan's coordinate system, or place the design on the "
                                    "map.")
            loc = self.project.set_location(epsg=dlg.epsg.text())
        else:
            if dlg.map.place() is None:
                raise LocationError("Put the design on the map first: search for the place, or click the map where "
                                    "it goes.")
            loc = self.project.set_location(lat=dlg.lat.value(), lon=dlg.lon.value(),
                                            elevation=dlg.elevation.value(), north=dlg.north.value())
        if hasattr(dlg, "map_size"):
            self.project.map_size = dlg.map_size.value() * 1000.0  # the map under the design follows it below
        self._refresh_location_label()
        self._sun_follows_location()
        self.cmd_bar.log(f"Location: {loc.describe()}")
        if hasattr(self, "map_follow"):
            self.map_follow(now=True)  # the satellite map comes under the design straight away
        return loc

    def ask_location(self) -> bool:
        """Show the Location dialog; True when a location was kept."""
        dlg = self.location_dialog()
        try:
            return dlg.exec() == QtWidgets.QDialog.Accepted
        finally:
            dlg.deleteLater()  # else it stays a hidden child of the window, with its map

    # ------------------------------------------------------------------ Find location (button, LOCATE command)
    def find_location(self, text: str = "", models=None) -> QtWidgets.QDialog:
        """Where is the model (the selected ones, else the design) on Earth? The Location dialog, already at work:

        * a building, road or place name typed (LOCATE Jalan Padungan): that place is found and the model goes there;
        * the design is on the map (its file named the place, or it was placed before): the map shows the model with
          its latitude / longitude and street address, and its name is looked up too. A file can put a model where
          an export left it (the 100 Testing geodatabases sit in a grid in Kuching), so when the name is found
          elsewhere the dialog says how far, and Move it there moves it (never without the user);
        * real-world coordinates with no system named: the name's place is where the systems that fit are looked for;
        * nothing known: the model's and file's names are looked up ("101_Segi_College_With_LAS" finds Segi
          College), near where the user last worked, and the design goes to the best match for OK to keep.

        Web requests (place search, street address) go only because the user asked: this button or command."""
        from ..geodetect import place_names

        prj = self.project
        if getattr(self, "is_presenting", False):
            self.leave_present()
        if models is None:
            models = [prj.model(i) for i in sorted(getattr(self, "selected_models", None) or ())]
            if not models and len(prj.models) == 1 and not prj.buildings:  # the design is that one model
                models = list(prj.models)
        models = [m for m in models if m is not None]
        dlg = self.location_dialog()
        dlg.anchor_xy = self._models_middle(models)
        what = models[0].name if len(models) == 1 else f"{len(models)} models" if models else "The design"
        text = (text or "").strip()
        names, why = ([text], "") if text else (place_names(*self._names_of(models)), "from its name")
        if prj.location.is_set:
            where = self._xy_lat_lon(dlg.anchor_xy)
            if where is not None and models and len(models) < len(prj.models):
                dlg.map.center_on(where[0], where[1], 18)  # the model, not the whole design
                dlg.map._want_fit = False  # and not refitted to the design when the map gets its size
            dlg.tell_address(what)
            dlg.find_named(names, why)
        elif self._has_real_world_coordinates():  # no system named: look for systems that fit around the name
            dlg.run_guess(self._guess_hint())
            dlg.find_named(names, why, found=lambda pl: dlg.run_guess((pl["lat"], pl["lon"])))
        elif names:
            dlg.find_named(names, why)
        else:
            dlg.search_note.setText(f"{what} has no place and no name to look up: type a building, road or place "
                                    "name and press Find, or click the map where it goes.")
            dlg.search_note.show()
        dlg.search.setFocus()
        dlg.search.selectAll()
        self._find_location_dialog = dlg
        if not getattr(self, "synchronous", False):
            dlg.finished.connect(dlg.deleteLater)
            dlg.open()
        return dlg

    def _cmd_locate(self, text: str = ""):
        self.find_location(text)

    def _names_of(self, models) -> list[str]:
        """Names that may say where the models are: their own, their files' (and those files' folders when the file
        name says nothing, like model.glb), the design's name and file."""
        prj = self.project
        out = [m.name for m in models[:3]]
        for src in [m.source for m in models[:3] if m.source] + ([prj.source] if prj.source else []):
            p = Path(str(src))
            out.append(p.name)
            if p.parent.name:
                out.append(p.parent.name)
        if not models:
            out += [m.name for m in prj.models[:3]] + [Path(str(m.source)).name for m in prj.models[:3] if m.source]
        return [prj.title] + out if prj.title.strip() else out

    def _models_middle(self, models):
        """The middle of *models* in the drawing's metres (x, y), else of the design (None when empty)."""
        boxes = [m.bounds() for m in models]
        if not boxes:
            return self._design_middle()
        lo = np.min([np.asarray(b[0], float)[:2] for b in boxes], axis=0)
        hi = np.max([np.asarray(b[1], float)[:2] for b in boxes], axis=0)
        return (lo + hi) / 2.0

    def _xy_lat_lon(self, xy):
        """(latitude, longitude) of the drawing's point *xy* where the project's place puts it, else None."""
        loc = self.project.location
        if xy is None or not loc.is_set:
            return None
        try:
            from ..geo import GeoFrame

            lon, lat, _h = GeoFrame(loc, self.project.offset).lonlat([[float(xy[0]), float(xy[1]), 0.0]])[0]
            return (float(lat), float(lon)) if np.isfinite(lat) and np.isfinite(lon) else None
        except (LocationError, ValueError, RuntimeError):
            return None

    def _search_near(self, picker=None):
        """Where to look first for a place by name: the design's place, else where the user last worked, else the
        map's view when it shows a region."""
        where = self.design_lat_lon()
        if where is None:
            where = self._guess_hint()
        if where is None and picker is not None and picker.zoom >= 8:
            where = picker.center()
        return where

    # ------------------------------------------------------------------ exporting
    def export_map(self, ext, path=None):
        """Save the design as a map format (.kmz, .gdb or .slpk); asks for the Location first if it is not set."""
        prj = self.project
        if not prj.buildings and not prj.models and not prj.stickers:
            return self.error("There is nothing to put on the map yet: draw buildings, find them in a scan, or "
                              "import a model.")
        if ext == ".3dml":  # Skyline's converter is needed: said before the place or a file name is asked
            from .. import skyline3dml

            ready, why = skyline3dml.status()
            if not ready:
                return self.error(why)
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
            what = {".gdb": lambda r: f"layers {', '.join(r)}", ".slpk": lambda r: f"{r - 1} objects",
                    ".3dml": lambda r: f"{r} tile{'' if r == 1 else 's'}, through Skyline's converter"}
            extra = f" ({what[ext](result)})" if ext in what and result else ""
            self.statusBar().showMessage(f"Saved {path}{extra}")
            self.cmd_bar.log(f"Exported {Path(path).name}{extra}")
            if hasattr(self, "_pet_react"):
                self._pet_react("export")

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
        from .. import features
        skp_open = features.enabled("skp_open")
        if skp_open:
            intro = ("SketchUp files of every version open with the built-in reader, and Save as SKP writes SketchUp "
                     "2017 files. Trimble's SketchUp C SDK is <b>not needed any more</b>. It is optional: when it is "
                     "set up, Save as SKP uses it, and it gets a last try at a file the built-in reader can't open. "
                     "To set it up:")
            outro = ""
        else:
            intro = ("Files from <b>SketchUp 2021 and newer</b> open straight away with the built-in reader "
                     "(textures come in as their colour). Files from SketchUp 2020 or older, and saving .skp files, "
                     "need Trimble's free SketchUp C SDK, which can't be shipped with this app:")
            outro = ("Then Import 3D model opens every .skp file (with textures) and Export 3D model saves "
                     "them.")
        steps = QtWidgets.QLabel(
            intro + "<ol style='margin-left:-20px'>"
            "<li>Open the SDK page and sign in with your Trimble ID.</li>"
            "<li>Download the <b>SketchUp C API SDK for Windows</b>.</li>"
            "<li>Click <b>Install the downloaded SDK</b>: it finds the zip in Downloads and sets it up (or unzip "
            "it into the SketchUp SDK folder yourself, or choose the folder where you unzipped it).</li></ol>" + outro,
            wordWrap=True)
        steps.setTextFormat(QtCore.Qt.RichText)
        v.addWidget(steps)
        dlg.state = QtWidgets.QLabel(wordWrap=True)
        dlg.state.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        v.addWidget(dlg.state)

        def refresh():
            ready, message = skp.status()
            zips = [] if ready else skp.downloaded_sdk_zips()
            found = f"{zips[0].name} is in Downloads: click Install the downloaded SDK." if zips else ""
            if skp_open and not ready:  # a file that could not be opened is not told that everything works
                lines = ["Optional, not set up." + ("" if reason else " Everything works without it."), found]
                dlg.state.setText("\n".join(line for line in lines if line))
            else:
                message = f"{found} {message}" if found else message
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

        def install(zip_path=None):
            """The SDK zip from Trimble's page into the SketchUp SDK folder: the newest one in Downloads, else the
            one picked."""
            if zip_path is None:
                found = skp.downloaded_sdk_zips()
                start = str(found[0] if found else Path.home() / "Downloads")
                zip_path, _ = QtWidgets.QFileDialog.getOpenFileName(dlg, "The SketchUp C SDK zip you downloaded",
                                                                    start, "SketchUp SDK zip (*.zip)")
                if not zip_path:
                    return None
            try:
                dll = skp.install_sdk_zip(zip_path)
            except skp.SketchUpUnavailable as e:
                dlg.state.setText(str(e))
                dlg.state.setStyleSheet("color: #c0392b;")
                return None
            refresh()
            self.cmd_bar.log(f"SketchUp SDK installed from {Path(zip_path).name}: {dll.parent}")
            return dll

        dlg.install = install
        row = QtWidgets.QGridLayout()
        for i, (text, fn) in enumerate((("Open the SDK page", open_page),
                                        ("Install the downloaded SDK…", lambda: install()),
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
        """True when .skp files work; otherwise shows the set-up dialog. With the "skp_open" feature on they always
        do: saving needs no SDK."""
        from .. import features
        if features.enabled("skp_open"):
            return True
        ready, message = skp.status()
        if not ready:
            self.show_sketchup_setup(message)
        return ready
