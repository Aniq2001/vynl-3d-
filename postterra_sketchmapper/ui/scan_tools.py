"""Scans in the window (a part of the main window): Tools › Scan.

* **Snap to scan points** (``scansnap``): while a drawing, measuring or guide tool is in use, the scan point under the
  mouse is offered as "Scan Point" (scan_pick.py finds it; the scan is got ready once, on a helper thread).
* **Scan box…** (``scanbox``), **Slice…** (``scanslice``), **Show all points** (``scanall``): which points show. Only the
  view: outlines, the ground and everything else still work from the whole scan.
* **Scans…** (``scans``), **Add a scan…** (``scanadd``): more than one scan (scans.py).
* **Check the model against the scan…** (``checkscan``); **Back to normal colours** ends it (``checkscan off``).
* **Cut and fill…**, **Ground with break lines…**: ui/earthwork_tools.py.

render_points() is handed on to the window's own while there is one scan without a box or check, so a plain scan is
drawn as before. Otherwise all the scans that show are drawn as one cloud with a colour for each point."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from .. import cad, scan_box, scan_check, scans
from ..pinpoint3d import PinpointHit
from ..scan_pick import PointPicker
from . import graphics, store
from . import scan_dialogs as sd
from .cadtools import _Ask
from .earthwork_tools import EarthworkTools

SNAP_PX = 8  # screen pixels (logical) within which a scan point is offered
SNAP_COLOUR = "#f59e0b"
GREY = (176, 180, 186)  # points that were not compared
LEGEND = "Distance (m)"
# tools that move, paint or shape things: the points of a scan are no place for them to jump to
NO_SNAP_MODES = frozenset({"select", "movebld", "rotatebld", "scalebld", "pushpull", "eraser", "paint", "place", "move",
                           "section", "curve", "cut", "roof", "offset", "orbit", "pan", "zoom", "zoomwin", "look", "walk",
                           "present", "shape", "design", "warehouse", "freehand", "smoove", "stamp", "adddetail",
                           "flipedge"})
STRONG = frozenset({"endpoint", "midpoint", "intersection", "center", "guide", "on_edge"})  # the model's own come first


def ramp(distance, limit: float) -> np.ndarray:
    """(N, 3) colours: blue at -*limit*, green at 0, red at +*limit* and beyond."""
    t = np.clip(np.asarray(distance, float) / max(float(limit), 1e-9), -1.0, 1.0)[:, None]
    blue, green, red = np.array([35.0, 80, 225]), np.array([60.0, 185, 80]), np.array([222.0, 40, 40])
    return np.where(t < 0, green + (blue - green) * -t, green + (red - green) * t).round().astype(np.uint8)


def sizes(text: str) -> list:
    """The lengths in "10, 8, 6", "10 x 8 x 6" or "1.2 0.1" in metres; units as everywhere (cad.parse_length)."""
    parts = [p for p in str(text).lower().replace("×", "x").replace("x", " ").replace(",", " ").split() if p]
    return [float(cad.parse_length(p)) for p in parts]


def _plural(n: int, word: str) -> str:
    return f"{n:,} {word}{'' if n == 1 else 's'}"


class ScanTools(EarthworkTools):
    """Main window mixin; _install_more_scan() is called once the menus are there."""

    # before _install_more_scan has run (the window draws while it is being built)
    _scantool_region = None  # scan_box.Region: the points that show
    _scantool_check = None  # {"check", "limit", "arrays", "keys"}
    _scantool_snap_on = False
    _scantool_pickers = None  # id(points) -> (points, PointPicker); a job under way: (points, None)
    _scantool_seen = (None, None)  # the project and data the box and the check belong to
    _scantool_last = None  # (key, hit) of the last look for a point
    _scantool_ground = None  # (x, y, PinpointHit): where _cad_xy went onto a scan point
    _scantool_next = None  # a command with questions, to start when the one that asked for it is finished
    _scantool_dialog = None

    def _install_more_scan(self) -> tuple:
        self._scantool_pickers = {}
        # gui.MainWindow has these two itself, so a part can't take them over: the window's own are kept and handed on to
        self._scantool_own = {n: getattr(self, n) for n in ("render_points", "_project_opened")}
        self.render_points, self._project_opened = self._scantool_render, self._scantool_opened
        self._scantool_snap_on = store.settings().value("scan_snap", True, type=bool)
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        tools = menus.get("Tools")
        m = self._scantool_menu = QtWidgets.QMenu("Scan", self)
        m.setToolTipsVisible(True)

        def action(text, tip, fn):
            a = QtGui.QAction(text, self, toolTip=tip)
            a.triggered.connect(lambda *_: fn())
            m.addAction(a)
            return a

        action("Scans…", "The scans of this design: show, colour, remove, and which is the main one",
               self.scantool_scans_dialog)
        action("Add a scan…", "Another scan beside the first one, in the same coordinates", self.scantool_add_dialog)
        m.addSeparator()
        self.scan_snap_act = QtGui.QAction("Snap to scan points", self, checkable=True, checked=self._scantool_snap_on,
                                           toolTip="Drawing, measuring and guide tools stop on the scan point under "
                                                   "the mouse")
        self.scan_snap_act.toggled.connect(self.scantool_set_snap)
        m.addAction(self.scan_snap_act)
        m.addSeparator()
        action("Scan box…", "Show only the points inside a box", self.scantool_box_dialog)
        action("Slice…", "Show a thin slice, level or upright, to trace over", self.scantool_slice_dialog)
        action("Show all points", "No box or slice any more", self.scantool_show_all)
        m.addSeparator()
        action("Check the model against the scan…", "How far the scan's points are from the model, in colours and "
                                                    "figures", self.scantool_check_dialog)
        m.addSeparator()
        specs, runs = self._install_earthwork(action)
        m.addSeparator()
        action("Back to normal colours", "Ends the colours of the check and of the cut and fill",
               self._scantool_colours_off)
        if tools is not None:
            tools.addMenu(m)
        specs = [
            ("scans", "scanlist", "The scans of this design: show, colour, remove, the main one.", "Scans"),
            ("scanadd", "addscan", "Another scan beside the first one. Type a file name after it to add it straight "
                                   "away.", "Add a scan"),
            ("scansnap", "", "Tools stop on the scan point under the mouse: on or off.", "Snap to scan points"),
            ("scanbox", "clipscan", "Show only the points in a box: sel (round the selection), or width,depth,height, or "
                                    "off.", "Scan box"),
            ("scanslice", "slicescan", "Show a thin slice: height,thickness (above the ground), or points,thickness to "
                                       "click two points for an upright one, or off.", "Scan slice"),
            ("scanall", "showscan", "Show all the scan's points again.", "Show all points"),
            ("checkscan", "deviation", "How far the scan is from the model: limit,reach in metres (0.05,0.5), or off.",
             "Check the model against the scan"),
            *specs,
        ]
        runs = {"scans": lambda a="": self.scantool_scans_dialog(),
                "scanadd": lambda a="": self.scantool_add(a.strip().strip('"')) if a.strip() else self.scantool_add_dialog(),
                "scansnap": self._scantool_snap_command, "scanbox": self._scantool_box_command,
                "scanslice": self._scantool_slice_command, "scanall": lambda a="": self.scantool_show_all(),
                "checkscan": self._scantool_check_command, **runs}
        return specs, runs

    # ------------------------------------------------------------------ small things
    def _scantool_say(self, text):
        self.statusBar().showMessage(text)
        if getattr(self, "cmd_bar", None) is not None:
            self.cmd_bar.log(text)

    def _scantool_try(self, fn, *args, **kw):
        """Run *fn*; a ValueError is a message for the user, not a fault."""
        try:
            return fn(*args, **kw)
        except (ValueError, cad.CadInputError) as e:
            self._scantool_say(str(e))
            if not self.synchronous and self.isVisible():
                QtWidgets.QMessageBox.information(self, "Scan", str(e))
            return None

    def _scantool_has_points(self) -> bool:
        if scans.shown(self.project):
            return True
        self._scantool_say("Open a scan first (☰ File › Open a scan, or Tools › Scan › Add a scan…)."
                           if self.project.points_data is None and not self.project.scan_clouds else
                           "No scan shows: tick one in Tools › Scan › Scans…")
        return False

    def _cmd_finished(self):
        super()._cmd_finished()
        wanted, self._scantool_next = self._scantool_next, None
        if wanted is not None:  # the slice through two points: asked one at a time, as Move and Copy ask theirs
            self._cmd, self._cmd_name = wanted
            self._cmd_step(None, first=True)

    # ------------------------------------------------------------------ drawing the scans
    def _scantool_follow(self):
        """A box or check belongs to the design it was made in."""
        prj = self.project
        if self._scantool_seen[0] is not prj or self._scantool_seen[1] is not prj.data:
            self._scantool_seen = (prj, prj.data)
            self._scantool_region = self._scantool_check = self._scantool_last = self._scantool_ground = None
        if self._scantool_depths is not None and self._scantool_depths["place"] != self._scantool_place():
            self._scantool_drop_depths()
        scans.follow_turn(prj)  # the other scans turn with the main one, undo and redo too
        c = self._scantool_check
        if c is not None:
            have = {k: pc.points for k, _n, pc, _c in scans.shown(prj)}
            if any(have.get(k) is not P for k, P in zip(c["keys"], c["arrays"])):
                self._scantool_check = None  # the scan was turned, hidden or removed: the colours would be wrong

    def _scantool_render(self):
        prj = self.project
        self._scantool_follow()
        if self._scantool_region is None and self._scantool_check is None and not prj.more_scans \
                and prj.scan_main["visible"] and prj.scan_main["color"] is None:
            self._scantool_legend(None)
            return self._scantool_own["render_points"]()
        from .lod import LIGHT_POINTS, light_points

        self.lod.forget("points")
        if self.points_actor is not None:
            self.plotter.remove_actor(self.points_actor, render=False)
            self.points_actor = None
        cloud = self._scantool_cloud()
        if cloud is not None:
            self.points_actor = self.plotter.add_mesh(cloud, scalars="rgb", rgb=True, style="points",
                                                      point_size=self.point_size.value(), pickable=False, name="points",
                                                      reset_camera=False)
            self.points_actor.SetVisibility(self.show_points.isChecked())
            self.points_actor.GetMapper().Update()  # its data is asked for before the next frame (the light copy)
            if cloud.n_points > LIGHT_POINTS:
                self.lod.register("points", self.points_actor, light_points)
        self._scantool_legend(self._scantool_check)
        self.plotter.render()

    def _scantool_cloud(self):
        """The points to draw, of every scan that shows, with their colours (None: nothing)."""
        import pyvista as pv

        from ..gui import MAX_DISPLAY_POINTS

        rows = scans.shown(self.project)
        most = min(MAX_DISPLAY_POINTS, graphics.current().max_points)
        P, C, check = [], [], self._scantool_check
        if check is not None:
            c = check["check"]
            k = slice(None, None, max(1, math.ceil(len(c.points) / most)))
            P.append(c.points[k])
            C.append(ramp(c.distance[k], check["limit"]))
            most = max(most - len(P[0]), most // 10)
        kept, total = [], 0
        for key, _name, pc, colour in rows:
            idx = None if self._scantool_region is None else np.flatnonzero(self._scantool_region.holds(pc.points))
            if check is not None and key in check["keys"]:  # those compared are drawn in their own colours already
                free = np.ones(len(pc.points), bool)
                free[c.index[c.scan == check["keys"].index(key)]] = False
                idx = np.flatnonzero(free) if idx is None else idx[free[idx]]
            kept.append((pc, colour, idx))
            total += len(pc.points) if idx is None else len(idx)
        step = max(1, math.ceil(total / max(most, 1)))
        low, high = self._scantool_heights(rows)
        for pc, colour, idx in kept:
            at = slice(None, None, step) if idx is None else idx[::step]
            pts = pc.points[at]
            if not len(pts):
                continue
            P.append(pts)
            C.append(np.tile(np.array(GREY, np.uint8), (len(pts), 1)) if check is not None else
                     self._scantool_colours(pc, at, pts, colour, low, high))
        if not sum(len(p) for p in P):
            return None
        cloud = pv.PolyData(np.vstack(P))
        cloud["rgb"] = np.vstack(C)
        return cloud

    @staticmethod
    def _scantool_heights(rows) -> tuple:
        z = [(float(np.nanmin(v)), float(np.nanmax(v))) for v in
             (pc.points[::max(1, len(pc.points) // 200_000), 2] for _k, _n, pc, _c in rows) if len(v)]
        return (min(a for a, _b in z), max(b for _a, b in z)) if z else (0.0, 1.0)

    def _scantool_colours(self, pc, at, pts, colour, low, high):
        from ..gui import CLASS_COLORS

        if colour is not None:
            return np.tile(np.array(colour, np.uint8), (len(pts), 1))
        mode = self.color_mode.currentText()
        if mode == "RGB" and pc.colors is not None:
            return np.asarray(pc.colors[at], np.uint8)
        if mode == "Classification" and pc.classification is not None:
            return np.asarray(CLASS_COLORS[pc.classification[at]], np.uint8)[:, :3]
        import matplotlib

        t = np.nan_to_num((pts[:, 2] - low) / max(high - low, 1e-9))
        return matplotlib.colormaps["terrain"](t, bytes=True)[:, :3]

    def _scantool_legend(self, check):
        """The colour bar of the check (None: taken away)."""
        if LEGEND in self.plotter.scalar_bars.keys():
            self.plotter.remove_scalar_bar(LEGEND, render=False)
        if check is not None:
            limit = check["limit"]
            self._scantool_bar(LEGEND, -limit if check["check"].signed.any() else 0.0, limit, limit)

    def _scantool_bar(self, title, low, high, limit):
        """A colour bar from *low* to *high* in the colours of ramp()."""
        import pyvista as pv

        v = np.linspace(low, high, 128)
        table = pv.LookupTable(values=np.column_stack([ramp(v, limit), np.full(len(v), 255, np.uint8)]),
                               scalar_range=(low, high))
        mapper = pv.DataSetMapper(pv.PolyData(np.zeros((1, 3))))
        mapper.lookup_table = table
        self.plotter.add_scalar_bar(title, mapper=mapper, n_labels=5, fmt="%.3f", vertical=True, position_x=0.90,
                                    position_y=0.25, width=0.06, height=0.5, color="black", fill=True,
                                    background_color="white", title_font_size=13, label_font_size=12, render=False)

    # ------------------------------------------------------------------ the box and the slice
    def scantool_set_region(self, region):
        """Show only the points *region* (scan_box.Region) holds; None: all."""
        if region is not None and not self._scantool_has_points():
            return False
        self._scantool_follow()
        self._scantool_region = region
        self._scantool_last = None
        if region is not None and not self.show_points.isChecked():
            self.show_points.setChecked(True)
        self.render_points()
        if region is None:
            self._scantool_say("All the scan's points show again")
            return True
        n = sum(int(region.holds(pc.points).sum()) for _k, _n, pc, _c in scans.shown(self.project))
        self._scantool_say(f"The scan shows {region.text}: {_plural(n, 'point')}. Tools › Scan › Show all points brings "
                           "the rest back" if n else
                           f"There are no scan points in {region.text}. Tools › Scan › Show all points brings them back")
        return True

    def scantool_show_all(self):
        self.scantool_set_region(None)

    def _scantool_selection_box(self):
        """(low corner, high corner) of what is selected, or None."""
        from .. import dimensions as dims

        bids, mids = self._selection()
        boxes = [dims.building_box(b) for b in map(self.project.building, bids) if b is not None]
        boxes += [m.bounds() for m in map(self.project.model, mids) if m is not None]
        if not boxes:
            return None
        return (np.min([np.asarray(b[0], float) for b in boxes], axis=0),
                np.max([np.asarray(b[1], float) for b in boxes], axis=0))

    def _scantool_middle(self, height=None) -> np.ndarray:
        """Where a box of a typed size goes: round the selection, else where the camera looks, on the ground."""
        sel = self._scantool_selection_box()
        if sel is not None:
            return (sel[0] + sel[1]) / 2
        c = np.array(self.main_view.renderer.GetActiveCamera().GetFocalPoint(), float)
        rows = scans.shown(self.project)
        if rows and not any(x0 <= c[0] <= x1 and y0 <= c[1] <= y1 for x0, y0, x1, y1 in
                            (pc.xy_bounds() for _k, _n, pc, _c in rows)):
            c[:2] = rows[0][2].xy_middle()
        if height is not None:
            c[2] = self._scantool_floor(c[:2]) + height / 2
        return c

    def _scantool_floor(self, xy) -> float:
        """The ground's height at *xy*: the main scan's, else the lowest of the other scans."""
        prj = self.project
        if prj.points_data is not None or not prj.scan_clouds:
            return prj.base_ground_z(xy)
        return min(float(np.nanpercentile(pc.points[::max(1, len(pc.points) // 100_000), 2], 2))
                   for _k, _n, pc, _c in scans.shown(prj))

    def scantool_box(self, size=None, margin=0.5, angle=0.0):
        """A box of *size* (width, depth, height), or (None) round the selection with *margin* more on each side."""
        if not self._scantool_has_points():
            return False
        if size is None:
            sel = self._scantool_selection_box()
            if sel is None:
                raise ValueError("Select a building or model first, or type the box's size: scanbox 10,8,6")
            return self.scantool_set_region(scan_box.around(*sel, margin))
        return self.scantool_set_region(scan_box.box(self._scantool_middle(size[2]), size, angle))

    def scantool_box_dialog(self):
        if not self._scantool_has_points():
            return
        sel = self._scantool_selection_box()
        dlg = sd.ScanBoxDialog((10.0, 10.0, 6.0) if sel is None else tuple(np.maximum(sel[1] - sel[0], 0.1) + 1.0),
                               sel is not None, self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self._scantool_try(self.scantool_box, **dlg.choice())

    def scantool_level_slice(self, height, thickness=0.1):
        """A level slice *height* metres above the ground."""
        if not self._scantool_has_points():
            return False
        ground = self._scantool_floor(self._scantool_middle()[:2])
        return self.scantool_set_region(scan_box.level_slice(ground + float(height), thickness))

    def scantool_slice_dialog(self):
        if not self._scantool_has_points():
            return
        dlg = sd.ScanSliceDialog(parent=self)
        if dlg.exec() != QtWidgets.QDialog.Accepted:
            return
        if dlg.upright.isChecked():
            self.run_command(f"scanslice points,{dlg.thick.value():g}")
        else:
            self._scantool_try(self.scantool_level_slice, dlg.height_m.value(), dlg.thick.value())

    def _scantool_box_command(self, text=""):
        t = text.strip().lower()
        if not t:
            return self.scantool_box_dialog()
        if t in ("off", "all", "none"):
            return self.scantool_show_all()

        def go():
            if t.startswith("sel"):
                rest = sizes(t.replace(",", " ").partition(" ")[2])
                return self.scantool_box(margin=rest[0] if rest else 0.5)
            s = sizes(t)
            if len(s) not in (3, 4):
                raise ValueError("Type the box's width, depth and height, like 10,8,6 (and degrees to turn it), or sel, "
                                 "or off")
            return self.scantool_box(size=s[:3], angle=s[3] if len(s) == 4 else 0.0)
        return self._scantool_try(go)

    def _scantool_slice_command(self, text=""):
        t = text.strip().lower()
        if not t:
            return self.scantool_slice_dialog()
        if t in ("off", "all", "none"):
            return self.scantool_show_all()

        def go():
            head = t.replace(",", " ").split()[0]
            if head in ("points", "point", "p"):
                if not self._scantool_has_points():
                    return False
                s = sizes(t[len(head):].strip(" ,"))
                self._scantool_next = (self._scantool_slice_steps(s[0] if s else 0.1), "Scan slice")
                return True
            s = sizes(t)
            if len(s) not in (1, 2):
                raise ValueError("Type the slice's height above the ground and its thickness, like 1.2,0.1; or points")
            return self.scantool_level_slice(s[0], s[1] if len(s) == 2 else 0.1)
        return self._scantool_try(go)

    def _scantool_slice_steps(self, thickness):
        a = yield _Ask("point", "First point of the slice")
        b = yield _Ask("point", "Second point of the slice", base=a)
        self.scantool_set_region(scan_box.upright_slice(a, b, thickness))

    # ------------------------------------------------------------------ snapping to the points
    def scantool_set_snap(self, on: bool):
        self._scantool_snap_on = bool(on)
        self._scantool_last = self._scantool_ground = None
        store.settings().setValue("scan_snap", bool(on))
        if self.scan_snap_act.isChecked() != bool(on):
            self.scan_snap_act.setChecked(bool(on))
        self.statusBar().showMessage("Tools snap to the scan's points" if on else
                                     "Tools no longer snap to the scan's points")

    def _scantool_snap_command(self, text=""):
        t = text.strip().lower()
        self.scantool_set_snap(t in ("on", "1", "yes") if t else not self._scantool_snap_on)
        self.cmd_bar.log(f"Snap to scan points: {'on' if self._scantool_snap_on else 'off'}")

    def _scantool_drop_pickers(self) -> list:
        """The points of the scans that show. The pickers of others (turned, hidden or removed) go, and so their
        points are freed."""
        rows, have = [pc.points for _k, _n, pc, _c in scans.shown(self.project)], self._scantool_pickers
        for k in [k for k, (P, _p) in (have or {}).items() if not any(P is q for q in rows)]:
            have.pop(k, None)
        return rows

    def _scantool_get_pickers(self, wait=False) -> list:
        """[(points, PointPicker)] of the scans that show. One that is not ready yet is made on a helper thread and
        left out until then (*wait*: made here and now, for work that is on a helper thread already)."""
        rows, have = self._scantool_drop_pickers(), self._scantool_pickers
        out = []
        for P in rows:
            got = have.get(id(P))
            if got is not None and got[1] is not None:
                out.append(got)
            elif wait or self.synchronous:
                have[id(P)] = (P, PointPicker(P))
                out.append(have[id(P)])
            elif got is None:
                self._scantool_start(P)
        return out

    def _scantool_start(self, P):
        from ..gui import _Task

        self._scantool_pickers[id(P)] = (P, None)
        task = _Task(lambda: PointPicker(P))
        jobs = self.__dict__.setdefault("_scantool_jobs", [])
        jobs.append(task)
        if len(P) > 1_000_000:
            self.statusBar().showMessage("Getting the scan ready for snapping…", 5000)

        def done(picker):
            jobs.remove(task)
            if (self._scantool_pickers.get(id(P)) or (None,))[0] is P:
                self._scantool_pickers[id(P)] = (P, picker)

        def failed(_msg):  # no memory for it: the tools work on without the scan's points
            jobs.remove(task)

        task.signals.done.connect(done)
        task.signals.failed.connect(failed)
        QtCore.QThreadPool.globalInstance().start(task)

    def _scantool_active(self) -> bool:
        if not self._scantool_snap_on or not getattr(self, "osnap_on", True) or getattr(self, "_drag", None) is not None:
            return False
        if not self.show_points.isChecked() or not scans.shown(self.project):
            return False
        return bool(self.command_running) or self.click_mode not in NO_SNAP_MODES

    def scantool_point_at(self, x, y, wall=None):
        """The scan point offered at display point (x, y) as a scan_pick.ScanHit, or None. *wall*: a point on the model
        under the mouse; scan points behind it are out of sight."""
        pickers = self._scantool_get_pickers()
        if not pickers:
            return None
        try:
            o, d = self._display_ray(x, y)
            px = SNAP_PX * max(1.0, float(self.plotter.interactor.devicePixelRatioF()))
            o2, d2 = self._display_ray(x + px, y)
        except Exception:  # a view that is not drawn yet
            return None
        depth = None if wall is None else float((np.asarray(wall, float)[:3] - o) @ d)
        key = (tuple(np.round(o, 9)), tuple(np.round(d, 12)), depth, id(self._scantool_region),
               tuple(id(p) for _P, p in pickers))
        if self._scantool_last is not None and self._scantool_last[0] == key:
            return self._scantool_last[1]
        reach0, reach1 = float(np.linalg.norm(o2 - o)), float(np.linalg.norm(d2 - d))
        keep = None if self._scantool_region is None else self._scantool_region.holds
        best = None
        for _P, picker in pickers:
            h = picker.pick(o, d, reach0, reach1, wall=depth, keep=keep)
            if h is None:
                continue
            near = picker.slack(reach0, reach1, h.depth if best is None else min(h.depth, best.depth))
            if best is None or h.depth < best.depth - near or (abs(h.depth - best.depth) <= near and h.off < best.off):
                best = h
        self._scantool_last = (key, best)
        return best

    @staticmethod
    def _scantool_as_snap(hit) -> PinpointHit:
        return PinpointHit(point=hit.point.copy(), kind="scan", label="Scan Point", color=SNAP_COLOUR,
                           screen_dist_px=float(hit.off * SNAP_PX))

    def pinpoint_pick_3d(self, x, y, *, base=None, hit=None, allow_face=True, px_tol=11.0, show=True):
        """The 3D snap (ui/pinpoint_tools.py), and after the model's own corners and edges the scan's points."""
        res = super().pinpoint_pick_3d(x, y, base=base, hit=hit, allow_face=allow_face, px_tol=px_tol, show=show)
        if not self._scantool_active():
            return res
        went = self._scantool_ground
        if went is not None and went[:2] == (x, y):  # a tool on the ground: the same point as it went to
            snap = went[2]
        elif res is not None and res.kind in STRONG:
            return res
        else:
            got = self.scantool_point_at(x, y, hit)
            snap = None if got is None else self._scantool_as_snap(got)
        if snap is None:
            return res
        self._pp_last = snap
        if show:
            self._pp_show_hit(snap, ren=self._renderer_at(x, y))
        return snap

    def _cad_xy(self, xy, base=None, screen=None):
        """Where a click on the ground goes: after the drawing's own corners and edges, under the scan point at the
        mouse. An arrow key's axis and Ortho still hold."""
        out, snap = super()._cad_xy(xy, base, screen)
        self._scantool_ground = None
        if screen is None or snap is not None or not self._scantool_active() \
                or getattr(self, "_infer_lock", None) is not None:
            return out, snap
        got = self.scantool_point_at(*screen, self._scantool_wall(*screen))
        if got is None:
            return out, snap
        p = got.point[:2].copy()
        lock = self._axis_lock_now(base) if base is not None and hasattr(self, "_axis_lock_now") else None
        if lock is not None:
            p = np.array(self._on_axis_line(base, p, lock), float)
        elif base is not None and self.ortho_on:
            p = np.array(self._ortho_xy(base, p), float)
        else:
            self._axis_hit = self._axis_held = None
        self._infer_result = None
        self._scantool_ground = (*screen, self._scantool_as_snap(got))
        return p, snap

    def _scantool_wall(self, x, y):
        """The point of the model under the mouse (None: none, or in the plan, which looks down on it)."""
        if not self.model_actors or self._in_plan(x, y):
            return None
        try:
            got = self._pick(x, y, self.model_actors)
        except Exception:
            return None
        return None if got is None else got[2]

    # ------------------------------------------------------------------ several scans
    def scantool_scans_dialog(self):
        if self._scantool_dialog is not None:
            self._scantool_dialog.raise_()
            return self._scantool_dialog
        dlg = self._scantool_dialog = sd.ScansDialog(self)
        dlg.finished.connect(self._scantool_dialog_closed)
        dlg.show()
        return dlg

    def _scantool_dialog_closed(self, *_):
        dlg, self._scantool_dialog = self._scantool_dialog, None
        if dlg is not None:
            dlg.deleteLater()

    def _scantool_changed(self, keep_view=True):
        """The list of scans is another one: draw, and tell what rests on it."""
        if self._scantool_seen[0] is self.project:  # another main scan is no new design: the box stays
            self._scantool_seen = (self.project, self.project.data)
        self._scantool_last = None
        self.render_points()
        self._sync_enabled()
        self._update_info()
        if self._scantool_dialog is not None:  # after the click in it is over: its buttons are made again
            QtCore.QTimer.singleShot(0, self._scantool_dialog, self._scantool_dialog.refresh)
        if not keep_view:
            self.reset_view()

    def scantool_add_dialog(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Add scans beside the first one", "", scans.SCAN_FILTER)
        for p in paths:
            self.scantool_add(p)

    def scantool_add(self, path):
        """Read scan file *path* (on a helper thread) and show it beside the others."""
        from ..loaders import load_file

        path = Path(str(path)).expanduser()
        if not path.is_file():
            return self._scantool_say(f"There is no file {path}")

        def read():
            try:
                return load_file(path)
            except Exception as e:  # said in plain words below, not as a fault of the app
                return e

        def put(data):
            if isinstance(data, Exception):
                return self._scantool_say(f"{path.name} can't be read as a scan: {data}")
            first = not scans.shown(self.project) and self.project.scene_bounds() is None
            got = self._scantool_try(scans.add, self.project, path, data)
            if got is None:
                return None
            row, note = got
            self.show_points.setChecked(True)
            self._scantool_changed(keep_view=not first)
            self._scantool_say(note or f"{row['name']} is added. Tools › Scan › Scans… shows or hides each scan")
            if note and not self.synchronous and self.isVisible():
                QtWidgets.QMessageBox.warning(self, "Add a scan", note)
            return row
        self.run_task(f"Loading {path.name}…", read, put)

    def scantool_show_scan(self, sid, on: bool):
        row = self.project.scan_main if sid == 0 else scans.entry(self.project, sid)
        row["visible"] = bool(on)
        self._scantool_changed()

    def scantool_colour(self, sid, colour):
        row = self.project.scan_main if sid == 0 else scans.entry(self.project, sid)
        row["color"] = None if colour is None else [int(v) for v in colour]
        self._scantool_changed()

    def scantool_remove(self, sid):
        row = scans.remove(self.project, sid)
        self._scantool_changed()
        self._scantool_say(f"{row['name']} is out of the design. Its file is still there")

    def scantool_make_main(self, sid):
        row = None if sid == 0 else self._scantool_try(scans.make_main, self.project, sid)
        self._scantool_changed()
        if row is not None:
            self._scantool_say(f"{row['name']} is the main scan now: outlines are found in it")

    def scantool_find_dialog(self, sid):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Where is this scan now?", "", scans.SCAN_FILTER)
        if path:
            self.scantool_find(sid, path)

    def scantool_find(self, sid, path):
        """The file of a scan that was not found on opening."""
        from ..loaders import load_file

        def read():
            try:
                return load_file(path)
            except Exception as e:
                return e

        def put(data):
            if isinstance(data, Exception):
                return self._scantool_say(f"{Path(path).name} can't be read as a scan: {data}")
            if sid == 0:
                self._scantool_try(scans.find_main, self.project, path, data)
            else:
                self._scantool_try(scans.find_again, self.project, sid, path, data)
            self.show_points.setChecked(True)
            self._scantool_changed()
        self.run_task(f"Loading {Path(path).name}…", read, put)

    def _scantool_opened(self, prj, path=None):
        self._scantool_own["_project_opened"](prj, path)
        from ..loaders import POINT_EXTS

        gone = [e["path"] for e in scans.missing(prj)]
        if prj.data is None and prj.source and Path(prj.source).suffix.lower() in POINT_EXTS:
            gone.insert(0, prj.source)
        if self._scantool_dialog is not None:
            self._scantool_dialog.refresh()
        if not gone:
            return
        text = (f"{_plural(len(gone), 'scan')} could not be found: {'; '.join(map(str, gone))}. The rest of the design is "
                "here. In Tools › Scan › Scans…, Find file… says where it is now")
        self._scantool_say(text)
        if not self.synchronous and self.isVisible():  # not waited for: opening goes on behind it
            box = QtWidgets.QMessageBox(QtWidgets.QMessageBox.Information, "Scans", text, parent=self)
            box.setAttribute(QtCore.Qt.WA_DeleteOnClose)
            box.open()

    # ------------------------------------------------------------------ the check
    def _scantool_to_check(self) -> tuple:
        """(buildings, models, what they are in words): the selected ones, else all that show (no grounds)."""
        from .sandbox_tools import is_terrain

        bids, mids = self._selection()
        if bids or mids:
            return list(bids), list(mids), f"what is selected ({len(bids) + len(mids)})"
        hb, hm = self._hidden_now()
        prj = self.project
        bids = [b.id for b in prj.buildings if b.id not in hb]
        mids = [m.id for m in prj.models if m.id not in hm and not is_terrain(m) and not self._is_ground_model(m)]
        return bids, mids, f"every building and model that shows ({len(bids) + len(mids)})"

    def scantool_check_dialog(self):
        if not self._scantool_has_points():
            return
        bids, mids, what = self._scantool_to_check()
        if not bids and not mids:
            return self._scantool_say("There is nothing to check yet: draw a building or import a model over the scan.")
        dlg = sd.CheckDialog(what, parent=self)
        if dlg.exec() == QtWidgets.QDialog.Accepted:
            self.scantool_check(dlg.limit.value(), dlg.reach.value(), dlg.skip.value())

    def scantool_check(self, limit=0.05, reach=0.5, skip_low=0.2):
        """Compare the scan with the selected things (else all): colours on the points, and a window with the figures."""
        if not self._scantool_has_points():
            return
        if not (limit > 0 and reach > 0):
            return self._scantool_say("The limit and the reach must be more than 0.")
        self._scantool_follow()
        prj, region = self.project, self._scantool_region
        bids, mids, _what = self._scantool_to_check()
        surfaces = scan_check.surfaces_of(prj, bids, mids)
        if not surfaces:
            return self._scantool_say("There is nothing to check yet: draw a building or import a model over the scan.")
        rows = scans.shown(prj)

        def work():
            by = {id(P): p for P, p in self._scantool_get_pickers(wait=True)}
            return scan_check.check(surfaces, [by[id(pc.points)] for _k, _n, pc, _c in rows], reach, skip_low,
                                    keep=None if region is None else region.holds)

        def put(c):
            if not c.figures.get("points"):
                self.scantool_check_off(quiet=True)
                return self._scantool_say(f"No scan points are within {reach:g} m of the model")
            if not self.show_points.isChecked():
                self.show_points.setChecked(True)
            self._scantool_check = {"check": c, "limit": float(limit), "keys": [k for k, *_ in rows],
                                    "arrays": [pc.points for _k, _n, pc, _c in rows]}
            self.render_points()
            f = c.figures
            self._scantool_say(f"{_plural(f['points'], 'point')} compared: 95 % within {f['95 % within'] * 1000:,.1f} mm, "
                               f"mean size {f['mean size'] * 1000:,.1f} mm")
            self._scantool_show_report(c, [n for _k, n, _p, _c in rows])
        self.run_task("Checking the model against the scan…", work, put)

    def _scantool_show_report(self, c, names):
        text = scan_check.report(c, self.project.display_title, names)
        self._scantool_report_shows("Model against scan", text, [
            ("Save report…", lambda: self.scantool_save_report(text)),
            ("Save points as CSV…", lambda: self.scantool_save_check_csv(c)),
            ("Back to normal colours", self.scantool_check_off)])

    def _scantool_report_shows(self, title, text, buttons):
        """A window with figures beside the work; a new one takes the place of the last."""
        self._scantool_close_report()
        dlg = self._scantool_report = sd.ReportDialog(title, text, buttons, self)
        dlg.finished.connect(lambda *_: setattr(self, "_scantool_report", None))
        dlg.show()

    def _scantool_close_report(self):
        dlg, self._scantool_report = self.__dict__.get("_scantool_report"), None
        if dlg is not None:
            dlg.close()

    def scantool_save_report(self, text, path=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the report", "report.txt", "Text (*.txt)")
        if path:
            self._scantool_write(path, lambda p: Path(p).write_text(text + "\n", encoding="utf-8"))

    def scantool_save_check_csv(self, c, path=None):
        if path is None:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Save the points", "scan check.csv", "CSV (*.csv)")
        if path:
            self._scantool_write(path, lambda p: scan_check.save_csv(c, p, self.project.offset))

    def _scantool_write(self, path, fn):
        try:
            fn(path)
        except OSError as e:
            return self._scantool_say(f"{Path(path).name} could not be saved ({e.strerror or e}). Is it open in another "
                                      "program?")
        self._scantool_say(f"Saved {path}")

    def scantool_check_off(self, quiet=False):
        """The scan in its normal colours again."""
        had, self._scantool_check = self._scantool_check, None
        if had is not None:
            self._scantool_close_report()
            self.render_points()
        if not quiet:
            self._scantool_say("The scan has its normal colours" if had is not None else "There is no check to end")

    def _scantool_colours_off(self):
        if self._scantool_depths is not None:
            self.scantool_cutfill_off()
        if self._scantool_check is not None or self._scantool_depths is None:
            self.scantool_check_off(quiet=self._scantool_check is None)

    def _scantool_check_command(self, text=""):
        t = text.strip().lower()
        if not t:
            return self.scantool_check_dialog()
        if t in ("off", "end", "clear"):
            return self.scantool_check_off()

        def go():
            s = sizes(t)
            if len(s) > 3:
                raise ValueError("Type the colours' limit and how far to look, in metres: checkscan 0.05,0.5")
            return self.scantool_check(*s)
        return self._scantool_try(go)
