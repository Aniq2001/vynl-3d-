"""Survey in the window (☰ Tools › Survey, ☰ File › Import survey points…): a mixin of the main window.

Only while ``features.enabled("survey")``: the menus, the import window and the tools. The survey items themselves
(project.survey_points / contours, plain dicts, survey/model.py) are drawn always, so a saved design shows them.

* **Survey points…**: a text point file (CSV, TXT…) read with survey/points_io.py; a window shows the first rows with
  the separator, header, E/N order and each column's role guessed, OK imports them as one Survey points item on the
  Survey layer. File coordinates go into the design's like other georeferenced imports; an empty design takes the
  points' place (offset = their rounded middle).
* **Make ground from points**: a terrain (Sandbox) through the points, longest triangle side optional.
* **Ground from heights (DEM)…**: a one-band GeoTIFF or ESRI ASCII grid as a terrain, thinned to the graphics budget; the
  map photo under the design can be laid on it.
* **Contours…**: contour lines of a terrain, one item per terrain (made again: replaced).
* **Profile path** / **Profiles…**: ui/profile_window.py (start_profile_path(win) / open_profiles(win)) when present.
* **Show point codes**: the labels give each point's code too.

Survey points snap: drawing tools (as Endpoints), Dimension and path clicks, and the Measure tool.
Select: a click on a survey point picks its point list (Shift or Ctrl adds); a box or Lasso picks the points inside
it. Make ground uses the picked points, all shown ones when none are picked.
"""
from __future__ import annotations

import numpy as np

from .. import features
from ..survey import model as sm
from . import profile_window
from .profile_window import ProfileTools

LABEL_LIMIT = 2000  # points per item that get a label (thousands of labels make the view slow)
POINT_COLOUR = "#c0392b"
CONTOUR_COLOUR = "#8a5a2b"
SNAP_PIXELS = 10
FAR_METRES = 100_000.0  # points placed further than this from the design get a warning
DRAPED_LAYER = "Map photo (draped)"  # where a flat map photo goes, hidden, once it is laid on a ground
ROLE_NAMES = {"id": "Point ID", "e": "Easting", "n": "Northing", "z": "Height", "code": "Code", "skip": "Skip"}
SEP_NAMES = {",": "Comma", ";": "Semicolon", "\t": "Tab", "whitespace": "Spaces"}
POINT_FILTER = "Survey point files (*.csv *.txt *.pnts *.xyz *.pts *.dat);;All files (*)"
HEIGHT_MAP_FILTER = "Height maps (*.tif *.tiff *.asc)"


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


# ---------------------------------------------------------------------------------------------- import window
def make_import_dialog(path, parent=None):
    """The import window for point file *path*: .guess() and .epsg() after exec()."""
    from pathlib import Path

    from PySide6 import QtWidgets

    from ..survey import points_io as pio

    lines = pio.clean_lines(pio.read_text(path).splitlines())
    guess = pio.sniff(lines)

    class _Dialog(QtWidgets.QDialog):
        def __init__(self):
            super().__init__(parent)
            self.setWindowTitle(f"Import survey points: {Path(path).name}")
            self.setMinimumWidth(640)
            self._lines = lines[:20]
            v = QtWidgets.QVBoxLayout(self)
            intro = QtWidgets.QLabel("Check how the file is read: the first rows are shown below. Choose each "
                                     "column's meaning in the top row.")
            intro.setWordWrap(True)
            v.addWidget(intro)
            form = QtWidgets.QFormLayout()
            self.sep = QtWidgets.QComboBox()
            for key, text in SEP_NAMES.items():
                self.sep.addItem(text, key)
            self.sep.setCurrentIndex(max(0, self.sep.findData(guess.sep)))
            self.header = QtWidgets.QCheckBox("The first row is a header")
            self.header.setChecked(bool(guess.header))
            self.order = QtWidgets.QComboBox()
            self.order.addItem("Easting, then Northing", "EN")
            self.order.addItem("Northing, then Easting", "NE")
            self.order.setCurrentIndex(0 if guess.order == "EN" else 1)
            self.epsg_box = QtWidgets.QLineEdit()
            self.epsg_box.setPlaceholderText("blank: the design's own coordinates")
            self.epsg_box.setToolTip("The coordinate system's EPSG number, e.g. 32633, when it differs from the "
                                     "design's")
            form.addRow("Separator", self.sep)
            form.addRow("", self.header)
            form.addRow("Plan columns", self.order)
            form.addRow("EPSG (optional)", self.epsg_box)
            v.addLayout(form)
            self.table = QtWidgets.QTableWidget()
            self.table.verticalHeader().setVisible(False)
            v.addWidget(self.table, 1)
            buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
            buttons.button(QtWidgets.QDialogButtonBox.Ok).setText("Import")
            buttons.accepted.connect(self.accept)
            buttons.rejected.connect(self.reject)
            v.addWidget(buttons)
            self._roles = dict(guess.roles)
            self._fill()
            self.sep.currentIndexChanged.connect(self._fill)
            self.order.currentIndexChanged.connect(self._swap_order)

        def _rows(self):
            sep = self.sep.currentData()
            return [pio.split_line(line, sep) for line in self._lines]

        def _fill(self, *_):
            rows = self._rows()
            width = max((len(r) for r in rows), default=0)
            self.table.clear()
            self.table.setColumnCount(width)
            self.table.setRowCount(len(rows) + 1)
            self.table.setHorizontalHeaderLabels([str(j + 1) for j in range(width)])
            self._combos = []
            for j in range(width):
                c = QtWidgets.QComboBox()
                for key, text in ROLE_NAMES.items():
                    c.addItem(text, key)
                c.setCurrentIndex(max(0, c.findData(self._roles.get(j, "skip"))))
                self.table.setCellWidget(0, j, c)
                self._combos.append(c)
            for i, r in enumerate(rows, start=1):
                for j, cell in enumerate(r):
                    self.table.setItem(i, j, QtWidgets.QTableWidgetItem(cell))

        def _swap_order(self, *_):
            for c in self._combos:
                k = c.currentData()
                if k in ("e", "n"):
                    c.setCurrentIndex(c.findData("n" if k == "e" else "e"))

        def guess(self):
            roles = {j: c.currentData() for j, c in enumerate(self._combos) if c.currentData() != "skip"}
            return pio.Guess(sep=self.sep.currentData(), header=self.header.isChecked(), roles=roles,
                             order=self.order.currentData())

        def epsg(self):
            t = self.epsg_box.text().strip().upper().replace("EPSG:", "").strip()
            return int(t) if t.isdigit() else None

    return _Dialog()


# ---------------------------------------------------------------------------------------------- the mixin
class SurveyTools(ProfileTools):  # the Profile path tool's hooks (ui/profile_window.py)
    def _init_survey_tools(self):
        self._survey_names = []  # actors in the view
        self._survey_snap_cache = (None, None)
        self.survey_selection = {}  # picked survey points: item id -> set of point indices (Make ground uses them)
        self.survey_menu = None
        if not features.enabled("survey"):
            return
        try:  # survey points, contours and the Long profile view on drawing sheets (only with Survey on)
            from ..survey import sheet_views

            sheet_views.register()
        except Exception:  # sheets missing or broken in this copy: the window still opens
            pass
        from PySide6 import QtGui

        self.survey_codes_act = QtGui.QAction("Show point codes", self, checkable=True,
                                              toolTip="The labels give each point's code too")
        self.survey_codes_act.toggled.connect(lambda on: self.set_show_point_codes(on))
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        tools = menus.get("Tools")
        if tools is not None:
            self.survey_menu = self._survey_menu(tools)
            sandbox = next((a for a in tools.actions() if a.menu() is not None
                            and a.menu().title().replace("&", "") == "Sandbox"), None)
            after = None
            if sandbox is not None:
                acts = tools.actions()
                k = acts.index(sandbox)
                after = acts[k + 1] if k + 1 < len(acts) else None
            tools.insertMenu(after, self.survey_menu) if after is not None else tools.addMenu(self.survey_menu)
        file_menu = menus.get("File")
        if file_menu is not None:
            acts = file_menu.actions()
            k = next((i for i, a in enumerate(acts) if a.text().replace("&", "").startswith("Import DXF")), None)
            before = acts[k + 1] if k is not None and k + 1 < len(acts) else None
            for text, fn in (("Import survey points…", self.import_survey_points_dialog),
                             ("Import ground heights (DEM)…", self.height_map_dialog)):
                a = QtGui.QAction(text, self)
                a.triggered.connect(lambda _=False, f=fn: f())
                file_menu.insertAction(before, a) if before is not None else file_menu.addAction(a)

    def _survey_menu(self, parent):
        from PySide6 import QtWidgets

        m = QtWidgets.QMenu("Survey", parent)
        m.setToolTipsVisible(True)
        m.addAction("Survey points…", lambda: self.import_survey_points_dialog()).setToolTip(
            "Import a surveyed point list (CSV or text: ID, easting, northing, height, code)")
        m.addSeparator()
        m.addAction("Make ground from points", lambda: self.make_ground_dialog()).setToolTip(
            "A terrain through the survey points")
        m.addAction("Ground from heights (DEM)…", lambda: self.height_map_dialog()).setToolTip(
            "A GeoTIFF or ASCII grid height map as a terrain")
        m.addAction("Contours…", lambda: self.contours_dialog()).setToolTip("Contour lines of a terrain")
        m.addSeparator()
        m.addAction("Profile path", lambda: self.start_profile_path() if hasattr(self, "start_profile_path")
                    else None).setToolTip("Click a path over the ground for a long profile")
        m.addAction("Profiles…", lambda: self.open_profiles() if hasattr(self, "open_profiles") else None
                    ).setToolTip("The long profiles of this design")
        m.addSeparator()
        m.addAction(self.survey_codes_act)
        return m

    # ------------------------------------------------------------------ Task 6: long profiles (ui/profile_window.py)
    def start_profile_path(self):
        return profile_window.start_profile_path(self)

    def open_profiles(self, profile_id=None):
        return profile_window.open_profiles(self, profile_id)

    # ------------------------------------------------------------------ items
    def survey_items(self) -> list:
        return sm.survey_points_from_dicts(self.project.survey_points)

    def contour_items(self) -> list:
        return sm.contours_from_dicts(self.project.contours)

    def _layer_shown(self, name) -> bool:
        lay = next((x for x in self.project.layers if x.name == name), None)
        return lay is None or bool(lay.visible)

    def _survey_points_xyz(self, only_selected=False) -> np.ndarray:
        """The points of the survey items on shown layers (*only_selected*: the picked ones, when any are)."""
        items = [s for s in self.survey_items() if self._layer_shown(s.layer)]
        L = [np.asarray(s.xyz, float).reshape(-1, 3) for s in items]
        if only_selected:
            sel = self._survey_selection_now()
            picked = [np.asarray(s.xyz, float).reshape(-1, 3)[sorted(sel[s.id])] for s in items if s.id in sel]
            picked = [a for a in picked if len(a)]
            L = picked or L
        return np.vstack(L) if L else np.zeros((0, 3))

    # ------------------------------------------------------------------ picking survey points (Select tool)
    def _survey_selection_now(self) -> dict:
        """The picked points, without items or indices that are gone (an undo, an open). Another design (open, new
        scene, undo: the survey list is another list object) starts with nothing picked."""
        sel = getattr(self, "survey_selection", None) or {}
        if getattr(self, "_survey_sel_list", None) is not self.project.survey_points:
            self._survey_sel_list = self.project.survey_points  # held, so its id is never reused
            sel = self.survey_selection = {}
        sizes = {s.id: len(s.xyz) for s in self.survey_items() if self._layer_shown(s.layer)}
        out = {i: {k for k in ks if 0 <= k < sizes[i]} for i, ks in sel.items() if i in sizes}
        out = {i: ks for i, ks in out.items() if ks}
        if out != sel:
            self.survey_selection = out
        return out

    def _survey_screen(self, ren=None):
        """[(item id, (N, 2) display pixels, (N,) in front)] of the survey items on shown layers."""
        from .sketchup_extras import project_to_display

        ren = ren or self.plotter.renderer
        out = []
        for s in self.survey_items():
            if self._layer_shown(s.layer) and len(s.xyz):
                xy, front = project_to_display(ren, np.asarray(s.xyz, float))
                out.append((s.id, xy, front))
        return out

    def survey_point_at(self, x, y, pixels: float = SNAP_PIXELS):
        """(item id, point index) of the survey point drawn within *pixels* of display point (x, y), else None."""
        if not self.project.survey_points:
            return None
        ren = self._renderer_at(x, y) if hasattr(self, "_renderer_at") else self.plotter.renderer
        best = None
        for iid, xy, front in self._survey_screen(ren):
            d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
            d[~front] = np.inf
            k = int(np.argmin(d))
            if d[k] <= pixels and (best is None or d[k] < best[0]):
                best = (float(d[k]), iid, k)
        return None if best is None else best[1:]

    def _modifiers_held(self) -> bool:
        try:
            iren = self.plotter.iren.interactor
            return bool(iren.GetShiftKey() or iren.GetControlKey())
        except AttributeError:
            return False

    def select_survey_at(self, x, y, add=None) -> bool:
        """The Select tool's click: on a survey point it picks that point list (*add*: Shift or Ctrl held, added to
        the picked ones). Anywhere else a plain click lets the picked points go and returns False."""
        add = self._modifiers_held() if add is None else bool(add)
        hit = self.survey_point_at(x, y)
        if hit is None:
            if not add and self.survey_selection:
                self.survey_selection = {}
                self.render_survey()
            return False
        iid = hit[0]
        item = next(s for s in self.survey_items() if s.id == iid)
        sel = dict(self._survey_selection_now()) if add else {}
        sel[iid] = set(range(len(item.xyz)))
        self.survey_selection = sel
        self._survey_sel_list = self.project.survey_points
        if not add:
            self._set_selection(set(), set())
        self.render_survey()
        n = sum(len(v) for v in sel.values())
        self.statusBar().showMessage(f"{item.name}: {_plural(n, 'survey point')} picked · Make ground uses them")
        return True

    def select_label_at(self, x, y, toggle: bool = False) -> bool:
        """gui.click_at in Select: a survey point picks its list first (ui/labelpick.py's labels next)."""
        if features.enabled("survey") and self.select_survey_at(x, y):
            return True
        return super().select_label_at(x, y, toggle=toggle)

    def items_in_box(self, ren, rect, crossing: bool) -> tuple:
        """A selection box or Lasso (ui/sketchup_extras.py) also picks the survey points inside it."""
        got = super().items_in_box(ren, rect, crossing)
        if not self.project.survey_points or not features.enabled("survey"):
            return got
        from shapely.geometry import MultiPoint, box

        shape = rect if hasattr(rect, "covers") else box(*rect)
        inside = {}
        for iid, xy, front in self._survey_screen(ren):
            if not front.any():
                continue
            idx = np.flatnonzero(front)
            mp = MultiPoint(xy[idx])
            hits = [int(idx[j]) for j, g in enumerate(mp.geoms) if shape.covers(g)]
            if hits:
                inside[iid] = set(hits)
        add = self._modifiers_held()
        sel = dict(self._survey_selection_now()) if add else {}
        for iid, ks in inside.items():
            sel[iid] = sel.get(iid, set()) | ks
        if sel != self.survey_selection:
            self.survey_selection = sel
            self._survey_sel_list = self.project.survey_points
            self.render_survey(render=False)
        return got

    @staticmethod
    def _next_id(dicts) -> int:
        ids = [d.get("id") for d in dicts if isinstance(d, dict) and isinstance(d.get("id"), int)]
        return max(ids, default=0) + 1

    def _survey_to_design(self, xyz, epsg=None, name="survey") -> np.ndarray:
        """(N, 3) in the file's CRS (EPSG *epsg*, or the design's own real-world numbers when None) as design
        coordinates. An empty design not on the map takes the points' place first."""
        from ..geodetect import has_real_coordinates
        from ..loaders import _recentre_offset

        prj = self.project
        self._survey_place_note = ""
        xyz = np.asarray(xyz, float).reshape(-1, 3)
        before = prj.scene_bounds()
        if epsg is None and prj.location.is_set and prj.location.epsg is None and len(xyz) \
                and float(np.abs(xyz[:, :2]).max()) > 1e4:
            # a design placed by latitude and longitude, and map numbers with no system named: the design's own
            # UTM zone (as the Location window works in), heights shifted as the Location says
            epsg = int(prj.geo_frame().epsg)
            self._survey_place_note = (f"The file names no coordinate system: its numbers were read as EPSG:{epsg} "
                                       "(the UTM zone of the design's location).")
        empty = (before is None and prj.data is None and not prj.survey_points
                 and not prj.location.is_set and not has_real_coordinates(prj.offset))
        if empty and epsg is None:
            prj.offset = _recentre_offset(xyz)
        xy = prj._photo_local(xyz[:, :2], epsg, name)  # the GeoTIFF / photo placement rules
        if epsg is not None and prj.location.is_set:
            z = prj.geo_frame().to_local(xyz, crs=f"EPSG:{int(epsg)}")[:, 2]
        else:
            z = xyz[:, 2] - float(np.asarray(prj.offset, float)[2])
        out = np.column_stack([xy, z])
        ref = np.zeros(2) if before is None else (np.asarray(before[0], float)[:2] + np.asarray(before[1], float)[:2]) / 2
        far = float(np.linalg.norm(out[:, :2].mean(axis=0) - ref)) if len(out) else 0.0
        if far > FAR_METRES:
            warn = (f"Warning: these points are about {far / 1000:,.0f} km from the design. Check the coordinate "
                    "system (EPSG) of the file and the design's location.")
            self._survey_place_note = (self._survey_place_note + "\n" + warn).strip()
        return out

    # ------------------------------------------------------------------ Survey points
    def import_survey_points_dialog(self, path=None):
        from PySide6 import QtWidgets

        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Import survey points", "", POINT_FILTER)
            if not path:
                return None
        try:
            dlg = make_import_dialog(path, self)
        except Exception as e:
            return self.error(f"Could not read {path}: {e}")
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return None
        try:
            report = self.import_survey_points(path, dlg.guess(), dlg.epsg())
        except Exception as e:
            return self.error(f"Could not import the survey points: {e}")
        if not getattr(self, "synchronous", False):
            QtWidgets.QMessageBox.information(self, "Survey points", report)
        return report

    def import_survey_points(self, path, guess=None, epsg=None) -> str:
        """Read point file *path* (guessed when *guess* is None) into one Survey points item on the Survey layer (one
        undo step). Returns the report."""
        from pathlib import Path

        from ..survey import points_io as pio

        path = Path(path)
        got = pio.read_points(path, guess, epsg)  # no guess: sniffed, E/N checked on every row
        if not len(got.xyz):
            raise ValueError(f"No points could be read from {path.name}.")
        prj = self.project
        prj.checkpoint()
        xyz = self._survey_to_design(got.xyz, epsg, path.name)
        lay = sm.survey_layer(prj)
        item = sm.SurveyPoints(self._next_id(prj.survey_points), path.stem, list(got.ids), xyz, list(got.codes),
                               layer=lay.name)
        prj.survey_points.append(item.to_dict())
        self._after_model_change()
        lines = [f"{_plural(len(got.ids), 'point')} imported from {path.name} on the {lay.name} layer."]
        if got.duplicates:
            shown = ", ".join(got.duplicates[:20]) + (" …" if len(got.duplicates) > 20 else "")
            lines.append(f"Repeated IDs (the last values kept): {shown}")
        if got.skipped_rows:
            lines.append(f"Skipped: {_plural(got.skipped_rows, 'row')} without usable numbers.")
        if self._survey_place_note:
            lines.append(self._survey_place_note)
        report = "\n".join(lines)
        self.statusBar().showMessage(lines[0])
        return report

    def set_show_point_codes(self, on: bool):
        """Every Survey points item's labels with or without codes (one undo step)."""
        prj = self.project
        on = bool(on)
        if not prj.survey_points or all(bool(d.get("show_codes")) == on for d in prj.survey_points):
            return
        prj.checkpoint()
        for d in prj.survey_points:
            d["show_codes"] = on
        self.render_survey()

    # ------------------------------------------------------------------ drawing
    def render_survey(self, render=True):
        """The survey points (markers, "ID height" labels) and contours, on layers that are shown."""
        import pyvista as pv

        pl = self.plotter
        for name in getattr(self, "_survey_names", []):
            pl.remove_actor(name, render=False)
        self._survey_names = names = []
        prj = self.project
        colours = {lay.name: lay.color for lay in prj.layers}
        act = getattr(self, "survey_codes_act", None)
        if act is not None:  # after an undo or an open: the tick as the design has it
            act.blockSignals(True)
            act.setChecked(any(bool(d.get("show_codes")) for d in prj.survey_points if isinstance(d, dict)))
            act.blockSignals(False)
        for s in self.survey_items():
            if not self._layer_shown(s.layer) or not len(s.xyz):
                continue
            xyz = np.asarray(s.xyz, float)
            colour = POINT_COLOUR
            name = f"survey_pts_{s.id}"
            pl.add_points(pv.PolyData(xyz), color=colour, point_size=7, render_points_as_spheres=True,
                          name=name, pickable=False, reset_camera=False)
            names.append(name)
            k = min(len(xyz), LABEL_LIMIT)
            labels = []
            for i in range(k):
                t = f"{s.ids[i]} {xyz[i, 2]:.2f}"
                if s.show_codes and s.codes[i]:
                    t += f" {s.codes[i]}"
                labels.append(t)
            name = f"survey_lbl_{s.id}"
            pl.add_point_labels(xyz[:k] + [0.0, 0.0, 0.15], labels, name=name, font_size=10, text_color="black",
                                shape_opacity=0.0, show_points=False, always_visible=False, reset_camera=False)
            names.append(name)
        sel = self._survey_selection_now()
        if sel:
            picked = [np.asarray(s.xyz, float)[sorted(sel[s.id])] for s in self.survey_items() if s.id in sel]
            name = "survey_selected"
            hl = getattr(getattr(self, "view_style", None), "highlight", None) or "#ffcc00"
            pl.add_points(pv.PolyData(np.vstack(picked)), color=hl, point_size=12, render_points_as_spheres=True,
                          name=name, pickable=False, reset_camera=False)
            names.append(name)
        for c in self.contour_items():
            if not self._layer_shown(c.layer) or not c.lines:
                continue
            from ..survey.contours import is_index_level

            groups = {False: [], True: []}
            for lv, pts in c.lines:
                groups[is_index_level(lv, c.interval, c.index_every)].append((lv, np.asarray(pts, float)))
            rgb = colours.get(c.layer)
            colour = CONTOUR_COLOUR if rgb is None else tuple(v / 255 for v in rgb)
            for index, lines in groups.items():
                if not lines:
                    continue
                P, cells, base = [], [], 0
                for _lv, pts in lines:
                    P.append(pts)
                    cells.append(np.concatenate([[len(pts)], np.arange(base, base + len(pts))]))
                    base += len(pts)
                mesh = pv.PolyData(np.vstack(P), lines=np.concatenate(cells))
                name = f"survey_ct{'i' if index else ''}_{c.id}"
                pl.add_mesh(mesh, color=colour, line_width=3 if index else 1, name=name, pickable=False,
                            reset_camera=False, lighting=False)
                names.append(name)
            if groups[True]:
                at = np.array([pts[len(pts) // 2] for _lv, pts in groups[True]]) + [0.0, 0.0, 0.1]
                name = f"survey_ctl_{c.id}"
                pl.add_point_labels(at, [f"{lv:g}" for lv, _p in groups[True]], name=name, font_size=10,
                                    text_color="black", shape_opacity=0.0, show_points=False, reset_camera=False)
                names.append(name)
        profile_window.after_redraw(self)  # the Profile window follows undo, open and terrain edits
        if render:
            pl.render()

    # ------------------------------------------------------------------ snapping
    def _survey_snap_xyz(self) -> np.ndarray:
        return self._survey_points_xyz()

    def _snap_geometry(self):
        """Object snap's edges and centres (ui/cadtools.py) with the survey points as Endpoints."""
        base = super()._snap_geometry()
        if not getattr(self, "project", None) or not self.project.survey_points:
            return base
        if getattr(self, "_survey_snap_cache", (None,))[0] is not base:
            P = self._survey_snap_xyz()[:, :2]
            segs = np.vstack([np.asarray(base[0], float).reshape(-1, 4), np.column_stack([P, P])])
            self._survey_snap_cache = (base, (segs, base[1]))
        return self._survey_snap_cache[1]

    def _ext_snap_points(self, p, reach: float) -> tuple:
        """Dimension and path snapping (ui/extension_tools.py): the survey points are corners too."""
        corners, middles = super()._ext_snap_points(p, reach)
        if not self.project.survey_points:
            return corners, middles
        S = self._survey_snap_xyz()
        S = S[np.linalg.norm(S - np.asarray(p, float), axis=1) <= reach]
        if len(S):
            corners = np.vstack([np.asarray(corners, float).reshape(-1, 3), S])
        return corners, middles

    def _survey_snap(self, p, x, y, pixels: float = SNAP_PIXELS):
        """The Measure tool: a point within *pixels* of a survey point on the screen goes onto it."""
        if p is None or not self.project.survey_points:
            return p
        from .sketchup_extras import project_to_display

        S = self._survey_snap_xyz()
        if not len(S):
            return p
        ren = self._renderer_at(x, y) if hasattr(self, "_renderer_at") else self.plotter.renderer
        xy, front = project_to_display(ren, S)
        d = np.hypot(xy[:, 0] - x, xy[:, 1] - y)
        d[~front] = np.inf
        k = int(np.argmin(d))
        return np.asarray(S[k], float) if d[k] <= pixels else p

    # ------------------------------------------------------------------ ground from points
    def make_ground_dialog(self):
        from PySide6 import QtWidgets

        from .. import cad

        if not len(self._survey_points_xyz(True)):
            return self._hint("Make ground: import survey points first (☰ Tools › Survey › Survey points…)")
        text, ok = QtWidgets.QInputDialog.getText(self, "Make ground from points",
                                                  "Longest triangle side in metres (blank: no limit):")
        if not ok:
            return None
        max_edge = None
        if text.strip():
            try:
                max_edge = cad.parse_length(text)
            except Exception:
                return self.error(f"{text!r} is not a length.")
            if max_edge <= 0:
                return self.error("The longest side must be more than 0.")
        try:
            return self.make_ground_from_points(max_edge)
        except Exception as e:
            return self.error(f"Could not make the ground: {e}")

    def make_ground_from_points(self, max_edge=None):
        """A terrain through the picked survey points (all when none are picked), one undo step."""
        from ..survey.ground import ground_from_points

        xyz = self._survey_points_xyz(True)
        if len(xyz) < 3:
            self._hint("Make ground: it needs at least three survey points")
            return None
        V, F = ground_from_points(xyz, max_edge)
        if not len(F):
            self._hint("Make ground: those points give no triangles (in a line, or the longest side is too short)")
            return None
        m = self._add_terrain(V, F, "Ground from points")
        self.statusBar().showMessage(f"Ground from {_plural(len(xyz), 'point')} ({len(F):,} triangles)")
        return m

    # ------------------------------------------------------------------ height map
    def height_map_dialog(self, path=None):
        from PySide6 import QtWidgets

        if path is None:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Ground from heights", "", HEIGHT_MAP_FILTER)
            if not path:
                return None
        try:
            return self.height_map_ground(path)
        except Exception as e:
            return self.error(f"Could not make ground from {path}: {e}")

    def _photo_grounds(self) -> list:
        hidden = set(getattr(self, "hidden_models", set())) | set(self.project.hidden_items()[1])
        return [m for m in self.project.models if m.id not in hidden and len(m.parts) == 1
                and m.parts[0].name == "photo" and m.parts[0].image is not None]

    def height_map_ground(self, path, drape=None):
        """A height map (one-band GeoTIFF or ESRI ASCII grid) as a terrain (one undo step), placed by the GeoTIFF
        rules. *drape*: lay the design's map photo on it (None: ask when there is one)."""
        from pathlib import Path

        from ..survey.ground import budget_for_level, dem_ground, is_height_map, read_dem

        path = Path(path)
        if not is_height_map(path):
            raise ValueError(f"{path.name} is not a height map (one band of heights).")
        dem = read_dem(path)
        V, F = dem_ground(dem, budget_for_level("auto"), self._dem_centre(dem, path.name))
        if not len(F):
            self._hint("Height map: the map has no heights to make ground from")
            return None
        from dataclasses import replace as _replace

        prj = self.project
        kept = (np.array(prj.offset, float), _replace(prj.location), prj.location_note)
        try:
            V = self._survey_to_design(V, dem.epsg, path.name)
            m = self._add_terrain(V, F, f"Ground from {path.stem}")
        except Exception:
            prj.offset, prj.location, prj.location_note = kept
            raise
        photos = self._photo_grounds()
        if photos and drape is None and not getattr(self, "synchronous", False):
            from PySide6 import QtWidgets

            drape = QtWidgets.QMessageBox.question(self, "Ground from heights", "Lay the map photo on the new "
                                                   "ground?") == QtWidgets.QMessageBox.Yes
        if photos and drape:
            self._drape_photo(m, photos)
        note = self._survey_place_note
        self.statusBar().showMessage(f"Ground from {path.name} ({len(F):,} triangles)" + (f" · {note}" if note else ""))
        if "Warning" in note and not getattr(self, "synchronous", False):
            from PySide6 import QtWidgets

            QtWidgets.QMessageBox.warning(self, "Ground from heights", note)
        return m

    def _dem_centre(self, dem, name):
        """The middle of the design in the height map's own coordinates (its finest detail goes there), or None
        (the map's middle) for an empty design or when it cannot be worked out."""
        from dataclasses import replace as _replace

        prj = self.project
        sb = prj.scene_bounds()
        if sb is None:
            return None
        mid = (np.asarray(sb[0], float)[:2] + np.asarray(sb[1], float)[:2]) / 2
        x0, dx, y0, dy = dem.transform
        rows, cols = np.asarray(dem.z).shape[:2]
        src = np.array([[x0, y0], [x0 + (cols - 1) * dx, y0], [x0, y0 + (rows - 1) * dy],
                        [x0 + (cols - 1) * dx, y0 + (rows - 1) * dy]], float)
        kept = (np.array(prj.offset, float), _replace(prj.location), prj.location_note)
        try:  # map the map's corners into the design, then undo that mapping for the design's middle (affine fit)
            dst = np.asarray(prj._photo_local(src, dem.epsg, name), float)
            A = np.column_stack([dst, np.ones(len(dst))])
            coef, *_ = np.linalg.lstsq(A, src, rcond=None)
            return tuple(np.array([mid[0], mid[1], 1.0]) @ coef)
        except Exception:
            return None
        finally:
            prj.offset, prj.location, prj.location_note = kept

    def _drape_photo(self, terrain, photos) -> bool:
        """The map photo laid on *terrain* as its picture (part of the step that made it)."""
        from dataclasses import replace

        lo, hi = (np.asarray(v, float) for v in terrain.bounds())
        best = None
        for ph in photos:
            W = np.asarray(ph.world_parts()[0][1], float)
            a, b = W[:, :2].min(0), W[:, :2].max(0)
            overlap = np.prod(np.clip(np.minimum(b, hi[:2]) - np.maximum(a, lo[:2]), 0, None))
            if overlap > 0 and (best is None or overlap > best[0]):
                best = (overlap, ph, W)
        if best is None:
            return False
        _o, ph, W = best
        origin, eu, ev = W[3, :2], W[2, :2] - W[3, :2], W[0, :2] - W[3, :2]  # LL, LL→LR, LL→UL
        M = np.column_stack([eu, ev])
        if abs(np.linalg.det(M)) < 1e-12:
            return False
        inv = np.linalg.inv(M)
        image = ph.parts[0].image
        parts = []
        for p, (_n, Vw, *_r) in zip(terrain.parts, terrain.world_parts()):
            uv = (np.asarray(Vw, float)[:, :2] - origin) @ inv.T
            parts.append(replace(p, uv=np.clip(uv, 0.0, 1.0), image=image))
        terrain.parts = parts
        terrain._bounds_cache = None
        prj = self.project  # the flat photo goes onto a hidden layer (same undo step as the new ground)
        lay = next((x for x in prj.layers if x.name == DRAPED_LAYER), None)
        if lay is None:
            from ..project import Layer

            lay = Layer(DRAPED_LAYER, prj._next_layer_color(), visible=False)
            prj.layers.append(lay)
        lay.visible = False
        ph.layer = lay.name
        self._after_model_change()
        return True

    # ------------------------------------------------------------------ contours
    def _contour_terrain(self, ask=True):
        """The selected terrain, else the only one, else the one the user picks (None: none, or cancelled)."""
        from .sandbox_tools import is_terrain

        _bids, mids = self._selection()
        sel = [self.project.model(i) for i in mids]
        sel = [m for m in sel if m is not None and is_terrain(m)]
        if sel:
            return sel[0]
        ts = self.terrains()
        if len(ts) == 1:
            return ts[0]
        if not ts or not ask:
            return None
        from PySide6 import QtWidgets

        names = [f"{m.name} (#{m.id})" for m in ts]
        name, ok = QtWidgets.QInputDialog.getItem(self, "Contours", "Which terrain?", names, 0, False)
        return ts[names.index(name)] if ok else None

    def contours_dialog(self):
        from PySide6 import QtWidgets

        m = self._contour_terrain()
        if m is None:
            if not self.terrains():
                self._hint("Contours: make a ground first (☰ Tools › Survey or Sandbox)")
            return None
        old = next((c for c in self.contour_items() if c.terrain_id == m.id), None)
        d = QtWidgets.QDialog(self)
        d.setWindowTitle(f"Contours of {m.name}")
        f = QtWidgets.QFormLayout(d)
        interval = QtWidgets.QDoubleSpinBox(decimals=2, minimum=0.01, maximum=1000.0, suffix=" m")
        interval.setValue(old.interval if old else 1.0)
        every = QtWidgets.QSpinBox(minimum=1, maximum=100)
        every.setValue(old.index_every if old else 5)
        f.addRow("Interval", interval)
        f.addRow("Index line every", every)
        b = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        b.accepted.connect(d.accept)
        b.rejected.connect(d.reject)
        f.addRow(b)
        if d.exec() != QtWidgets.QDialog.Accepted:
            return None
        try:
            return self.make_contours(m.id, interval.value(), every.value())
        except Exception as e:
            return self.error(f"Could not make the contours: {e}")

    def make_contours(self, terrain_id, interval=1.0, index_every=5):
        """Contour lines of terrain *terrain_id* as one Contours item (replacing that terrain's earlier one), one
        undo step."""
        from ..survey.contours import contour_lines

        m = self.project.model(terrain_id)
        if m is None:
            return None
        V, F = self._model_mesh(m)
        got = contour_lines(V, F, float(interval), int(index_every))
        if not got:
            self._hint("Contours: no contour level crosses that terrain at this interval")
            return None
        prj = self.project
        prj.checkpoint()
        lay = sm.survey_layer(prj)
        cid = self._next_id(prj.contours)
        prj.contours = [d for d in prj.contours if not (isinstance(d, dict) and d.get("terrain_id") == m.id)]
        c = sm.Contours(cid, f"Contours of {m.name}", m.id, float(interval), int(index_every),
                        [(lv, pts) for lv, _ix, pts in got], layer=lay.name)
        prj.contours.append(c.to_dict())
        self._after_model_change()
        self.statusBar().showMessage(f"{_plural(len(got), 'contour line')} every {float(interval):g} m")
        return c
