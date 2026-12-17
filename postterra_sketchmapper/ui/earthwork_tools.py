"""Cut and fill, and the ground with break lines: the last items of Tools › Scan (a part of ui/scan_tools.py's mixin).

* **Cut and fill…** (``cutfill``): the earth to take away and to bring between two grounds, or a ground and a level,
  inside the selected outlines (none: wherever there is ground). Exact, see earthwork.py. The depth shows in colours
  over the ground until **Back to normal colours** (``cutfill off``); nothing in the design changes.
* **Ground with break lines…** (``breaklines``): a terrain through the survey points whose triangles keep to lines:
  runs of points with one code, and selected outlines. An ordinary terrain, one undo step."""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

from .. import breaklines, cad, earthwork
from ..survey.ground import ground_from_points
from . import scan_dialogs as sd

VIEW = "scantool_depths"
DEPTH_LEGEND = "Cut (+) and fill (-), m"


class EarthworkTools:
    _scantool_depths = None  # {"project", "place"} while the colours of a cut and fill show

    def _install_earthwork(self, action) -> tuple:
        action("Cut and fill…", "How much earth to take away and to bring, between two grounds or to a level",
               self.scantool_cutfill_dialog)
        action("Ground with break lines…", "A terrain through the survey points that keeps kerbs, banks and drains "
                                           "sharp", self.scantool_breaklines_dialog)
        specs = [
            ("cutfill", "earthwork", "Earth to take away and to bring inside the selected outlines: type the level you "
                                     "want, or nothing for the window, or off.", "Cut and fill"),
            ("breaklines", "breakline", "A ground through the survey points with break lines: type the codes of the "
                                        "lines (KERB1,BANK2), or nothing for the window.", "Ground with break lines"),
        ]
        return specs, {"cutfill": self._scantool_cutfill_command, "breaklines": self._scantool_breaklines_command}

    # ------------------------------------------------------------------ cut and fill
    def scantool_surfaces(self) -> list:
        """The grounds there are: [(key, name)]."""
        out = [(("terrain", m.id), m.name) for m in self.terrains()]
        if len(self._survey_points_xyz(True)) >= 3:
            out.append((("survey", 0), "The survey points"))
        if self.project.points_data is not None:
            out.append((("scan", 0), "The ground in the main scan"))
        if self.project.map_terrain and getattr(self, "_map_drawn", None) is not None:
            out.append((("map", 0), "The hills of the map (rough: one height every 30 m or so)"))
        return out

    def _scantool_surface(self, key, bounds=None) -> tuple:
        """(V, F) of a ground of scantool_surfaces(); of a scan only the part in *bounds* (x0, y0, x1, y1)."""
        kind, mid = key
        if kind == "terrain":
            m = self.project.model(mid)
            if m is None:
                raise ValueError("That terrain is not in the design any more.")
            return self._model_mesh(m)
        if kind == "survey":
            return ground_from_points(self._survey_points_xyz(True))
        if kind == "scan":
            self.project.base_ground_z()  # makes the scan's ground when it is not there yet
            g = self.project._ground
            Z, o, c = g.dtm, g.grid.origin, g.grid.cell
            a, b = np.zeros(2, int), np.array(Z.shape)
            if bounds is not None:
                a = np.clip(np.floor((np.array(bounds[:2]) - o) / c).astype(int) - 2, 0, b)
                b = np.clip(np.ceil((np.array(bounds[2:]) - o) / c).astype(int) + 2, 0, b)
            if (b - a).min() < 2:
                raise ValueError("The scan does not reach the outline.")
            return earthwork.grid_ground(o + a * c, c, Z[a[0]:b[0], a[1]:b[1]])
        import pyvista as pv

        mesh = pv.wrap(self._map_drawn[0]).triangulate()
        return np.asarray(mesh.points, float), np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]

    def _scantool_where(self) -> tuple:
        """(the selected outlines as one shape, or None; in words)"""
        import shapely

        bids, _mids = self._selection()
        rows = [b for b in map(self.project.building, bids) if b is not None and b.polygon is not None]
        if not rows:
            return None, "everywhere (select a drawn outline first to look at a part only)"
        area = shapely.union_all([shapely.make_valid(b.polygon) for b in rows])
        name = f"inside {rows[0].name}" if len(rows) == 1 else f"inside {len(rows)} outlines"
        return area, f"{name}, {area.area:,.1f} m²"

    def scantool_cutfill_dialog(self):
        names = self.scantool_surfaces()
        if not names:
            return self._scantool_say("There is no ground yet: open a scan, import survey points (Tools › Survey), or "
                                      "make a terrain (Tools › Sandbox).")
        area, where = self._scantool_where()
        at = None if area is None else np.array(area.representative_point().coords[0])
        level = float(self.project.base_ground_z(at))
        dlg = sd.CutFillDialog(names, level, where, self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self._scantool_try(self.scantool_cutfill, *dlg.choice())

    def scantool_cutfill(self, now, want=None, level=0.0):
        """Cut and fill from ground *now* (a key of scantool_surfaces()) to ground *want*, or (None) to *level*."""
        names = dict(self.scantool_surfaces())
        if now not in names or (want is not None and want not in names):
            raise ValueError("That ground is not in the design any more.")
        if now == want:
            raise ValueError("The two grounds are the same one. Choose another, or a level.")
        area, where = self._scantool_where()
        bounds = None if area is None else area.bounds
        A = self._scantool_surface(now, bounds)
        B = float(level) if want is None else self._scantool_surface(want, bounds)
        told = f"level {level:,.3f} m" if want is None else names[want]

        def work():
            try:
                return earthwork.work_out(A, B, area)
            except ValueError as e:
                return e

        def put(r):
            if isinstance(r, ValueError):
                return self._scantool_say(str(r))
            f = r.figures
            self._scantool_show_depths(r)
            self._scantool_say(f"Cut {f['cut']:,.1f} m³, fill {f['fill']:,.1f} m³, on {f['area']:,.1f} m²")
            text = earthwork.report(r, names[now], told, where.split(" (")[0], self.project.display_title)
            if "scan" in (now[0], (want or ("",))[0]):
                text += (f"\nThe scan's ground is worked out from its lowest points, one height every "
                         f"{self.project._ground.grid.cell:g} m.")
            self._scantool_report_shows("Cut and fill", text, [
                ("Save report…", lambda: self.scantool_save_report(text)),
                ("Save squares as CSV…", lambda: self.scantool_save_cutfill_csv(r)),
                ("Back to normal colours", self.scantool_cutfill_off)])
        self.run_task("Working out cut and fill…", work, put)

    def scantool_save_cutfill_csv(self, r, path=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the 5 m squares", "cut and fill.csv",
                                                            "CSV (*.csv)")
        if path:
            self._scantool_write(path, lambda p: earthwork.save_csv(r, p, self.project.offset))

    def _scantool_place(self) -> tuple:
        """What the colours' place rests on: turned or moved, they would lie wrong."""
        prj = self.project
        turned = getattr(prj.points_data, "turned", None)
        return (id(prj), tuple(np.asarray(prj.offset, float)), None if turned is None else np.asarray(turned).tobytes())

    def _scantool_show_depths(self, r):
        import pyvista as pv

        from .scan_tools import ramp

        self._scantool_drop_depths()
        d = (r.now - r.want).ravel()
        limit = max(float(np.abs(d).max()), 0.01)
        z = np.maximum(r.now, r.want).ravel() + 0.02  # on top of both, so that neither hides it
        V = np.column_stack([r.triangles.reshape(-1, 2), z])
        mesh = pv.PolyData.from_regular_faces(V, np.arange(len(V)).reshape(-1, 3))
        mesh["depth"] = d
        v = np.linspace(-limit, limit, 255)
        table = pv.LookupTable(values=np.column_stack([ramp(v, limit), np.full(len(v), 255, np.uint8)]),
                               scalar_range=(-limit, limit))
        self.plotter.add_mesh(mesh, scalars="depth", cmap=table, lighting=False, pickable=False, name=VIEW,
                              show_scalar_bar=False, reset_camera=False, interpolate_before_map=True, render=False)
        self._scantool_bar(DEPTH_LEGEND, -limit, limit, limit)
        self._scantool_depths = {"place": self._scantool_place()}
        self.plotter.render()

    def _scantool_drop_depths(self) -> bool:
        had, self._scantool_depths = self._scantool_depths, None
        self.plotter.remove_actor(VIEW, render=False)
        if DEPTH_LEGEND in self.plotter.scalar_bars.keys():
            self.plotter.remove_scalar_bar(DEPTH_LEGEND, render=False)
        return had is not None

    def scantool_cutfill_off(self):
        """The colours of the cut and fill go away."""
        had = self._scantool_drop_depths()
        if had:
            self._scantool_close_report()
            self.plotter.render()
        self._scantool_say("The colours of the cut and fill are gone" if had else "There is no cut and fill to end")

    def _scantool_cutfill_command(self, text=""):
        t = text.strip().lower()
        if not t:
            return self.scantool_cutfill_dialog()
        if t in ("off", "end", "clear"):
            return self.scantool_cutfill_off()

        def go():
            level = float(cad.parse_length(t))
            names = self.scantool_surfaces()
            if not names:
                return self.scantool_cutfill_dialog()  # says what to do
            picked = [("terrain", i) for i in self._selection()[1]]
            now = next((k for k, _n in names if k in picked), names[0][0])  # a selected terrain, else the first ground
            return self.scantool_cutfill(now, None, level)
        return self._scantool_try(go)

    # ------------------------------------------------------------------ the ground with break lines
    def _scantool_survey_lists(self) -> list:
        return [s for s in self.survey_items() if self._layer_shown(s.layer)]

    def _scantool_codes(self) -> list:
        """[(code, how many points have it)] of the survey points that show, where there are two or more."""
        from collections import Counter

        n = Counter(str(c).strip() for s in self._scantool_survey_lists() for c in s.codes if str(c).strip())
        return sorted((c, k) for c, k in n.items() if k > 1)

    def _scantool_outline_lines(self) -> list:
        """The rings of the selected outlines, each at its foot: [(M, 3)]."""
        out = []
        for b in map(self.project.building, self._selection()[0]):
            if b is None or b.polygon is None:
                continue
            for part in getattr(b.polygon, "geoms", [b.polygon]):
                for ring in (part.exterior, *part.interiors):
                    xy = np.asarray(ring.coords, float)[:, :2]
                    out.append(np.column_stack([xy, np.full(len(xy), float(b.base_z))]))
        return out

    def scantool_breaklines_dialog(self):
        if len(self._survey_points_xyz()) < 3:
            return self._scantool_say("Import survey points first (Tools › Survey › Survey points…).")
        dlg = sd.BreakLinesDialog(self._scantool_codes(), len(self._scantool_outline_lines()), self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self._scantool_try(self.scantool_breaklines, *dlg.choice())

    def scantool_breaklines(self, codes=(), outlines=True, longest=None):
        """A terrain through all the survey points that show, with the points of each of *codes* (and the selected
        outlines) as break lines. One undo step. Returns the terrain, or None."""
        items = self._scantool_survey_lists()
        points = self._survey_points_xyz()
        if len(points) < 3:
            raise ValueError("Import survey points first (Tools › Survey › Survey points…).")
        known = {c.lower(): c for c, _n in self._scantool_codes()}
        unknown = [c for c in codes if c.lower() not in known]
        if unknown:
            raise ValueError(f"No two survey points have the code {unknown[0]}." +
                             (f" There are: {', '.join(list(known.values())[:12])}" if known else " They have no codes."))
        lines = breaklines.coded_lines(items, [known[c.lower()] for c in codes], longest)
        lines += self._scantool_outline_lines() if outlines else []
        if not lines:
            raise ValueError("There is no break line: tick a code, or select a drawn outline. Without break lines, use "
                             "Tools › Survey › Make ground from points.")

        def work():
            try:
                return breaklines.ground(points, lines, longest)
            except ValueError as e:
                return e
        prj = self.project

        def put(got):
            if isinstance(got, ValueError):
                return self._scantool_say(str(got))
            if self.project is not prj:
                return None  # another design was opened meanwhile
            V, F, added = got
            m = self._add_terrain(V, F, "Ground with break lines")
            self._scantool_say(f"Ground from {len(points):,} points and {len(lines)} break line"
                               f"{'' if len(lines) == 1 else 's'} ({len(F):,} triangles" +
                               (f", {added:,} points put in along the lines)" if added else ")"))
            return m
        self.run_task("Making the ground…", work, put)

    def _scantool_breaklines_command(self, text=""):
        codes = [c for c in text.replace(",", " ").split() if c]
        return self._scantool_try(self.scantool_breaklines, codes) if codes else self.scantool_breaklines_dialog()
