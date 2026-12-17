"""☰ Tools › Measure and make: Generate Report, Measure Selection, Face Area, the Radius, Diameter and Angle
dimensions, Cut List and 3D Print Check. The sums are in model_report.py, round_dims.py, cut_list.py and
print_check.py; the windows are in measure_make_dialogs.py; this is the mouse, the menu and the typed commands.

Mixed into gui.MainWindow; _install_more_measuring() is called once at the end of its __init__.
"""
from __future__ import annotations

import functools

import numpy as np
from PySide6 import QtGui, QtWidgets

from .. import cad, dimension_style, dimensions as dims, model_report as mr, round_dims as rd, units

MODES = {  # tool mode -> (menu title, the hint in the 3D view)
    "mmradius": ("Radius", "Click a round edge: its radius stays in the model"),
    "mmdiameter": ("Diameter", "Click a round edge: its diameter stays in the model"),
    "mmangle": ("Angle", "Click the corner, then a point on each side: the angle stays in the model"),
    "mmface": ("Face Area", "Click a face to see its area"),
}
COMMANDS = (  # name, aliases, help, title
    ("report", "genreport", "List what is in the model with counts, areas, volumes and prices; save it as CSV.",
     "Generate Report"),
    ("measureselection", "msel volume", "Floor, wall and roof area and volume of the selection.", "Measure Selection"),
    ("facearea", "", "Click a face to see its area.", "Face Area"),
    ("radius", "dimradius", "Put a radius dimension on a round edge: click the edge.", "Radius Dimension"),
    ("diameter", "dia dimdiameter", "Put a diameter dimension on a round edge: click the edge.",
     "Diameter Dimension"),
    ("angledim", "dimangle", "Put an angle dimension in the model: click the corner, then each side.",
     "Angle Dimension"),
    ("cutlist", "", "List the boards in the selection and lay them out on sheets or lengths of stock.", "Cut List"),
    ("printcheck", "print3d", "Check the selection for 3D printing and save it in millimetres.", "3D Print Check"),
)
PICK_PIXELS = 30  # a round edge this near the mouse on the screen is taken


class MeasureMakeTools:
    def _install_more_measuring(self):
        """Put the menu in and return (command specs, {name: callable(text)})."""
        from .. import gui as _gui
        from . import tray as _tray

        _gui.STEP_HINTS.update({m: tip for m, (_t, tip) in MODES.items()})
        for mode, (title, tip) in MODES.items():
            _tray.INSTRUCTOR.setdefault(mode, (tip + ".", [tip + "."], ["Esc: back to Select"]))
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **{m: t for m, (t, _tip) in MODES.items()})
        self._mm_dialogs = {}
        self._mm_rings = None  # (what the rings were made from, the rings)
        tools = next((a.menu() for a in self.main_menu.actions()
                      if a.menu() is not None and a.menu().title().replace("&", "") == "Tools"), None)
        menu = self.measure_make_menu = QtWidgets.QMenu("Measure and make", self)
        menu.setToolTipsVisible(True)
        if tools is not None:
            tools.addMenu(menu)

        def item(text, fn, tip):
            act = menu.addAction(text, lambda: fn())
            act.setToolTip(tip)
            return act

        item("Generate Report…", self.mm_report, "What is in the model: counts, areas, volumes and prices")
        item("Measure Selection…", self.mm_measure, "Floor, wall and roof area and volume of what is selected")
        group = self.tool_actions["select"].actionGroup()

        def tool(mode, text):
            act = QtGui.QAction(text, self, checkable=True, toolTip=MODES[mode][1])
            act.triggered.connect(lambda _=False, m=mode: self.set_mode(m))
            if group is not None:
                group.addAction(act)
            self.tool_actions[mode] = act
            menu.addAction(act)

        tool("mmface", "Face Area")
        menu.addSeparator()
        tool("mmradius", "Radius Dimension")
        tool("mmdiameter", "Diameter Dimension")
        tool("mmangle", "Angle Dimension")
        menu.addSeparator()
        item("Cut List…", self.mm_cut_list, "The boards in the selection, and how to cut them from sheets")
        item("3D Print Check…", self.mm_print_check, "Closed? Fits the printer? Thin walls? Steep undersides?")
        # these tools take the window's clicks and mouse moves first; every other tool's go on as before
        self.click_at = functools.partial(self._mm_click_first, self.click_at)
        self._su_tools_move = functools.partial(self._mm_move_first, self._su_tools_move)
        table = {"report": self.mm_report, "measureselection": self.mm_measure, "cutlist": self.mm_cut_list,
                 "printcheck": self.mm_print_check}
        for name, mode in (("facearea", "mmface"), ("radius", "mmradius"), ("diameter", "mmdiameter"),
                           ("angledim", "mmangle")):
            table[name] = functools.partial(self.set_mode, mode)
        specs = [cad.CommandSpec(name, tuple(aliases.split()), title, text) for name, aliases, text, title in COMMANDS]
        return specs, {name: (lambda _arg="", fn=fn: fn()) for name, fn in table.items()}

    # ---- the windows
    def _mm_say(self, text):
        self.statusBar().showMessage(text)
        if hasattr(self, "cmd_bar"):
            self.cmd_bar.log(text)

    def _mm_open(self, name, make):
        old = self._mm_dialogs.pop(name, None)
        if old is not None:
            old.close()
            old.deleteLater()
        dlg = self._mm_dialogs[name] = make()
        dlg.show()
        dlg.raise_()
        return dlg

    def _mm_picked(self) -> tuple | None:
        """(building ids, model ids) selected, or None after saying to select something."""
        bids, mids = self._selection()
        if not bids and not mids:
            self._mm_say("Select a building or a model first, then try again")
            return None
        return set(bids), set(mids)

    def mm_report(self):
        """Generate Report: opens for the selection, or for everything shown when nothing is selected."""
        from .measure_make_dialogs import ReportDialog

        return self._mm_open("report", lambda: ReportDialog(self))

    def mm_measure(self):
        from .measure_make_dialogs import MeasureDialog

        picked = self._mm_picked()
        if picked is None:
            return None
        items = mr.measure_items(self.project, *picked)
        dlg = self._mm_open("measure", lambda: MeasureDialog(self, items))
        self._mm_say(dlg.summary())
        return dlg

    def mm_cut_list(self):
        from .measure_make_dialogs import CutListDialog

        picked = self._mm_picked()
        return None if picked is None else self._mm_open("cutlist", lambda: CutListDialog(self, *picked))

    def mm_print_check(self):
        from .measure_make_dialogs import PrintDialog

        picked = self._mm_picked()
        return None if picked is None else self._mm_open("print", lambda: PrintDialog(self, *picked))

    # ---- the tools' clicks and moves
    def _mm_click_first(self, others, x, y, *args, **kw):
        if self.click_mode in MODES:
            return self._mm_click(self.click_mode, x, y)
        return others(x, y, *args, **kw)

    def _mm_move_first(self, others, x, y):
        if self.click_mode in MODES:
            return self._mm_move(x, y)
        return others(x, y)

    def _mm_point(self, x, y):
        return self._ext_snap(self._tape_point(x, y), x, y)

    def _mm_click(self, mode, x, y) -> bool:
        if mode == "mmface":
            return self.mm_face_at(self._model_hit(x, y))
        if mode == "mmangle":
            return self.mm_angle_click(self._mm_point(x, y))
        hit = self._model_hit(x, y)
        thing = self._hit_thing(hit)  # the spot itself on a thing: a snap could jump to an edge further off
        p = self._tape_point(x, y) if thing is None else hit["pos"]
        return self.mm_round_click(mode, p, thing, self._mm_reach(x, y))

    def _mm_move(self, x, y) -> None:
        st = self._ext_state
        if self.click_mode != "mmangle" or st is None or st.get("mode") != "mmangle" or not st["pts"]:
            return
        p = self._mm_point(x, y)
        if p is None:
            return
        pts = st["pts"]
        try:
            d = dims.make_dimension(pts[0], p, (0, 0, 0)) if len(pts) == 1 else rd.make_angle(*pts, p)
        except ValueError:
            return
        self._dimension_preview(d)  # it goes with the Dimension tool's when the tool changes

    def _mm_reach(self, x, y) -> float:
        """PICK_PIXELS on the screen, in metres, at what is under the mouse."""
        p = self._tape_point(x, y)
        if p is None:
            return 0.5
        ren = self._renderer_at(x, y)
        cam = ren.GetActiveCamera()
        high = max(int(ren.GetSize()[1]), 1)
        if cam.GetParallelProjection():
            per = 2 * cam.GetParallelScale() / high
        else:
            away = float(np.linalg.norm(np.asarray(cam.GetPosition(), float) - np.asarray(p, float)))
            per = 2 * away * float(np.tan(np.radians(cam.GetViewAngle()) / 2)) / high
        return max(0.05, PICK_PIXELS * per)

    # ---- Face Area
    def mm_face_at(self, hit) -> bool:
        thing = self._hit_thing(hit)
        area = None if thing is None else mr.face_area(self.project, *thing, hit["pos"], hit["normal"])
        if area is None:
            self._mm_say("Click a face of a building or a model")
            return False
        unit = getattr(self.project, "display_unit", "m")
        self._mm_say(f"Face area {units.format_area(area, unit)}")
        return True

    # ---- Radius, Diameter
    def _mm_rings_of(self, kind, iid) -> list:
        key = (kind, iid, self.project._rev, id(self.project))
        if self._mm_rings is None or self._mm_rings[0] != key:
            self._mm_rings = (key, rd.rings_of(self.project, kind, iid))
        return self._mm_rings[1]

    def mm_round_click(self, mode, p, thing=None, reach: float = 0.5) -> bool:
        """The Radius or Diameter tool's click at world point *p* on *thing* ("building"/"model", id); None: the
        building with a round edge nearest to it."""
        if p is None:
            self._mm_say("Click a round edge of a building or a model")
            return False
        p = np.asarray(p, float)
        things = [thing] if thing is not None else []
        if not things:
            hidden = self._hidden_now()[0]
            for b in self.project.buildings:
                lo, hi = dims.building_box(b)
                if b.id not in hidden and np.all(p >= lo - reach) and np.all(p <= hi + reach):
                    things.append(("building", b.id))
        best = None
        try:
            for t in things:
                c = rd.round_edge_at(self._mm_rings_of(*t), p)
                if c is None:
                    continue
                away = rd._edge_distance(p, c["points"], c["whole"])
                n, out = c["normal"], p - c["centre"]
                side = abs(float(np.linalg.norm(out - np.dot(out, n) * n)) - c["radius"])
                if away > reach and side > max(0.02, 0.04 * c["radius"]):  # not the edge, nor the round wall by it
                    continue
                if best is None or away < best[0]:
                    best = (away, t, c)
        except ValueError as e:
            self._mm_say(str(e))
            return False
        if best is None:
            self._mm_say("That edge isn't round. Click the edge of a circle or an arc")
            return False
        _away, t, c = best
        corner = c["points"][int(np.argmin(np.linalg.norm(c["points"] - p, axis=1)))]
        make = rd.make_radius if mode == "mmradius" else rd.make_diameter
        self._mm_keep(make(c, corner, [t[0][0], t[1]]),
                      f" (the edge is round within {c['miss'] * 100:.0f} cm)" if c["miss"] > 0.005 else "")
        return True

    def _mm_keep(self, d, note=""):
        i = rd.add(self.project, d)
        self._ext_state = None
        if "dimension_preview" in self.plotter.actors:
            self.plotter.remove_actor("dimension_preview", render=False)
        if not self.show_dims_act.isChecked():
            self.show_dims_act.setChecked(True)  # a new dimension shows them again (and draws them)
        else:
            self.render_dimensions()
        self._mm_say(f"{dimension_style.text(self.project, self.project.dimensions[i])}{note} · Ctrl+Z to undo · the Eraser removes it")
        return i

    # ---- Angle
    def mm_angle_click(self, p) -> bool:
        """The Angle tool's click at world point *p*: the corner, the first side, the second side."""
        st = self._ext_state
        if st is None or st.get("mode") != "mmangle":
            st = self._ext_state = {"mode": "mmangle", "pts": []}
        if p is None:
            self._mm_say("Click the corner, then a point on each side")
            return False
        p = np.asarray(p, float)
        pts = st["pts"]
        if pts and np.linalg.norm(p - pts[0]) < 1e-6:
            self._mm_say("Click a point away from the corner")
            return False
        if len(pts) < 2:
            pts.append(p)
            self.statusBar().showMessage("Click a point on the first side" if len(pts) == 1 else
                                         "Click a point on the second side")
            return True
        try:
            d = rd.make_angle(*pts, p, owner=rd.angle_owner(self.project, *pts, p))
        except ValueError as e:
            self._mm_say(str(e))
            return False
        self._mm_keep(d)
        return True
