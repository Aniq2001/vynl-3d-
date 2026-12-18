"""GeoPath (a part of the main window): trace a road or a path over the base map, as IngeTrazo's GeoPath does.

Click the points of its centre line (the usual snaps; the line follows the mouse from the last point); a length typed
puts the next point that far on, the way the mouse points. Double-click or Enter ends it, Esc drops it, Backspace (or
Ctrl+Z while drawing) takes the last point back. A width typed before or while drawing (4w) is the strip's width (3 m
at first); typed right after the path is made, it makes the strip again that wide, still one undo step (as 12s does
for a circle). The strip is a face that lies on the ground, or over a terrain or a map with hills, with its centre line
(the geometry is geopath.py)."""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Qt

from .. import geopath
from .section_box_part import add_tool

MODE = "geopath"
LABEL = "GeoPath"
ICON = "geopath"
COLOUR = "#F59E0B"
HINT = ("GeoPath: click points along the road or path · type a length for the next point · 4w: 4 m wide · "
        "double-click or Enter: done · Backspace: the last point back · Esc: cancel")
STEPS = ("Trace a road or a path over the map.",
         ["Click the first point of the road's centre line.",
          "Click the next points (or type how far the next one is).",
          "Double-click or press Enter to finish."],
         ["Type 4w (before, while or right after drawing): the road is 4 m wide", "Backspace: the last point back",
          "Esc: cancel", "It lies on the terrain or the map's hills when there are any",
          "The road is a face: Push/Pull, Paint and the Eraser work on it"])
PREVIEW_LIFT = 0.01  # m: the preview lines over the ground they are drawn on


class _BackKey(QtCore.QObject):
    """Backspace over the 3D view while a path is under way: its last point goes."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        if (e.type() == QtCore.QEvent.KeyPress and e.key() == Qt.Key_Backspace
                and getattr(self.win, "click_mode", None) == MODE and self.win._gp is not None):
            self.win.geopath_back()
            return True
        return False


class GeoPathPart:
    _gp = None  # the path under way: {"project", "pts" [plan points], "heights", "z", "way", "click"}
    _gp_width = geopath.DEFAULT_WIDTH
    _gp_last = None  # the path just made, while a typed width can still make it again
    _gp_keys = None

    def _install_geopath(self) -> tuple:
        act = self._gp_tool = add_tool(self, MODE, LABEL, HINT, STEPS, ICON)
        tools = self._menu_named("Tools")
        if tools is not None:
            acts = tools.actions()
            after = next((self.tool_actions.get(k) for k in ("arc2", "arc3", "freehand")
                          if self.tool_actions.get(k) in acts), None)
            at = acts.index(after) + 1 if after is not None else len(acts)
            tools.insertAction(acts[at] if at < len(acts) else None, act)
        self._gp_keys = _BackKey(self)
        self.plotter.interactor.installEventFilter(self._gp_keys)

        def run(text=""):
            self._tool_chosen(MODE)
            if self.click_mode != MODE:
                return False
            return self._su_draw_typed(text) if str(text).strip() else True

        return [(MODE, "geop gpath roadpath", "Trace a road or path over the map: GEOPATH, then click the points "
                 "(GEOPATH 4w: 4 m wide).", LABEL)], {MODE: run}

    # ------------------------------------------------------------------ heights and points
    def _gp_heights(self):
        """heights(xy) of the terrains and the map's hills shown now (geopath.heights_of); None when there are none.
        Made again only when they change."""
        from . import maplayer
        from .sandbox_tools import is_terrain

        hidden = self._hidden_now()[1] if hasattr(self, "_hidden_now") else set()
        terrains = [m for m in self.project.models if m.id not in hidden and is_terrain(m)]
        drawn = getattr(self, "_map_drawn", None)
        hills = (drawn[0] if drawn is not None and getattr(self, "_map_hills", False)
                 and self.plotter.actors.get(maplayer.MAP_NAME) is not None else None)
        key = (tuple((m.id, tuple(id(p) for p in m.parts), m.matrix.tobytes()) for m in terrains), id(hills))
        kept = getattr(self, "_gp_kept", None)
        if kept is not None and kept[0] == key:
            return kept[1]
        surfaces = []
        for m in terrains:
            V, F = m.world_mesh()
            if len(F):
                surfaces.append(geopath.Surface(V, F))
        if hills is not None:
            mesh = hills.triangulate()
            F = np.asarray(mesh.faces).reshape(-1, 4)[:, 1:]
            if len(F):
                surfaces.append(geopath.Surface(np.asarray(mesh.points, float), F))
        heights = geopath.heights_of(surfaces)
        self._gp_kept = (key, heights, hills)  # (the map's mesh is held, so its id stays its own)
        return heights

    def _gp_z(self, xy) -> float:
        """Where the path is when there is no terrain under it: the ground (over a ground photo lying on it)."""
        return float(self._flat_z(xy)) if hasattr(self, "_flat_z") else float(self.project.ground_z(xy))

    def _gp_3d(self, st, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float))[:, :2]
        return np.column_stack([P, geopath.surface_z(st["heights"], st["z"], geopath.LIFT)(P)])

    def _gp_point(self, x, y, st=None):
        """The plan point under the mouse, with the usual snaps; on a terrain or the map's hills, where the mouse
        points at them. None off the ground."""
        base = None if st is None or not st["pts"] else self._gp_3d(st, st["pts"][-1])[0]
        heights = self._gp_heights() if st is None else st["heights"]
        p = None
        if heights is not None:
            hit = (self.pinpoint_pick_3d(x, y, base=base, allow_face=False)
                   if hasattr(self, "pinpoint_pick_3d") else None)
            if hit is not None and hit.kind not in ("on_face", "on_edge", "guide"):
                p = np.asarray(hit.point, float)  # an end, a middle ... of what is there
            else:
                p = heights.ray_hit(*self._display_ray(x, y))
        if p is None and hasattr(self, "_md_point"):
            got = self._md_point(x, y, base, ())
            p = None if got is None else got[0]
        elif p is None:
            p = self._ground_point(x, y)
        if p is None:
            return None
        p = np.asarray(p, float)[:2]
        if not np.all(np.isfinite(p)) or (base is not None and float(np.linalg.norm(p - base[:2])) > 1e5):
            return None
        return p

    def _gp_say(self, text, undo=False):
        text += " (Ctrl+Z to undo)" if undo else ""
        self.statusBar().showMessage(text)
        if getattr(self, "cmd_bar", None) is not None:
            self.cmd_bar.log(text)

    # ------------------------------------------------------------------ the preview
    def _gp_show(self, aim=None):
        """The path so far (and on to *aim*), its strip's outline and the last side's length."""
        st = self._gp
        if st is None:
            return
        pts = [np.asarray(p, float) for p in st["pts"]]
        if aim is not None and float(np.linalg.norm(aim - pts[-1])) >= geopath.SAME:
            pts.append(np.asarray(aim, float))
        if len(pts) < 2:
            at = self._gp_3d(st, pts[0])[0] + np.array([0.0, 0.0, PREVIEW_LIFT])
            self._show_preview([np.array([at, at])], [at], [f"{self._gp_width:g} m wide"], color=COLOUR)
            return
        lift = np.array([0.0, 0.0, PREVIEW_LIFT])
        lines = [self._gp_3d(st, pts) + lift]
        try:
            poly = geopath.strip_polygon(pts, self._gp_width)
            for ring in (poly.exterior, *poly.interiors):
                lines.append(self._gp_3d(st, np.asarray(ring.coords)) + lift)
        except ValueError:
            pass
        a, b = pts[-2], pts[-1]
        mid = self._gp_3d(st, (a + b) / 2.0)[0] + lift
        label = f"{float(np.linalg.norm(b - a)):.2f} m · {self._gp_width:g} m wide"
        self._show_preview(lines, [mid], [label], color=COLOUR)

    # ------------------------------------------------------------------ drawing
    def _gp_start(self, p):
        self._gp_last = None
        self._gp = {"project": self.project, "pts": [np.asarray(p, float)], "heights": self._gp_heights(),
                    "z": self._gp_z(p), "way": None, "click": None}
        self._hint("GeoPath: click the next point, or type how far it is · Enter or double-click: done · Esc: cancel")

    def _gp_add(self, p) -> bool:
        st = self._gp
        p = np.asarray(p, float)[:2]
        if float(np.linalg.norm(p - st["pts"][-1])) < geopath.SAME:
            return False
        st["pts"].append(p)
        st["way"] = None
        self._gp_show()
        total = geopath.path_length(st["pts"])
        self.statusBar().showMessage(f"GeoPath: {len(st['pts'])} points, {total:.2f} m · Enter or double-click: "
                                     "done · Backspace: the last point back")
        return True

    def geopath_back(self) -> bool:
        """The last point of the path under way goes (Backspace); the first one too drops the path."""
        st = self._gp
        if st is None or st["project"] is not self.project:
            return False
        st["pts"].pop()
        if not st["pts"]:
            self._gp = None
            self._cancel_drawing()
            self._hint(HINT)
            self.statusBar().showMessage("GeoPath: the first point was taken back")
            return True
        mouse = getattr(self, "_last_mouse", None)
        aim = self._gp_point(*mouse, st) if mouse is not None else None
        self._gp_show(aim)
        self.statusBar().showMessage(f"GeoPath: the last point was taken back · {len(st['pts'])} left")
        return True

    def geopath_finish(self) -> bool:
        """The path under way becomes its strip and centre line: one undo step."""
        st = self._gp
        if st is None:
            return False
        if st["project"] is not self.project:
            self._gp_drop()
            return False
        P = geopath.clean_path(st["pts"])
        if len(P) < 2:
            self._hint("GeoPath: click at least two points, then Enter or double-click")
            return False
        self._gp = None
        self._cancel_drawing()
        return self._gp_make(P, self._gp_width, st["heights"], self._gp_z(P.mean(axis=0)))

    def _gp_make(self, P, width, heights, z, again=None) -> bool:
        """The strip and its line; *again*: the ids of the ones they take the place of (no new undo step)."""
        prj = self.project
        before = (list(prj._undo), list(prj._redo), prj._rev, list(prj.models))
        try:
            s = geopath.make_strip(P, width, heights, z)  # first: what cannot be done changes nothing
        except ValueError as e:
            self._gp_say(str(e))
            return False
        if again is None:
            prj.checkpoint()
        else:
            prj.models = [m for m in prj.models if m.id not in set(again)]
            self.selected_models = set(getattr(self, "selected_models", set())) - set(again)
        try:
            face, line = geopath.add_strip(prj, s)
        except ValueError as e:
            prj._undo[:], prj._redo[:], prj._rev, prj.models = before
            self._gp_say(str(e))
            return False
        self._gp_last = {"project": prj, "pts": P, "heights": heights, "z": z, "ids": (face.id, line.id),
                         "undo_n": len(prj._undo), "undo_top": prj._undo[-1]}
        self._items_after_change([], {face.id, line.id})
        flat = "" if s["plane"] is not None else " on the terrain"
        text = (f"GeoPath {s['length']:.2f} m long, {width:g} m wide ({s['area']:,.1f} m²){flat}"
                f"{' made again' if again is not None else ''} · type 5w to make it wider · Push/Pull (P) raises it")
        self._hint(HINT)
        self._gp_say(text, undo=True)
        self.plotter.render()
        return True

    def _gp_remakeable(self) -> bool:
        last, prj = self._gp_last, self.project
        return bool(last is not None and last["project"] is prj and len(prj._undo) == last["undo_n"]
                    and prj._undo and prj._undo[-1] is last["undo_top"]
                    and all(prj.model(i) is not None for i in last["ids"]))

    def _gp_width_typed(self, w) -> bool:
        self._gp_width = float(w)
        if self._gp is not None:
            mouse = getattr(self, "_last_mouse", None)
            self._gp_show(self._gp_point(*mouse, self._gp) if mouse is not None else None)
            self._gp_say(f"GeoPath: {w:g} m wide")
        elif self._gp_remakeable():
            last = self._gp_last
            self._gp_make(last["pts"], float(w), last["heights"], last["z"], again=last["ids"])
        else:
            self._gp_say(f"GeoPath: the next road is {w:g} m wide")
        return True

    def _gp_length_typed(self, d) -> bool:
        st = self._gp
        if st is None:
            self._hint("GeoPath: click the first point, then type how far the next one is")
            return True
        if d <= 0:
            self._gp_say("Type a length of more than 0")
            return True
        if st["way"] is None:
            self._gp_say("Move the mouse to show which way, then type the length")
            return True
        p = st["pts"][-1] + st["way"] * float(d)
        if self._gp_add(p):
            st["way"] = None
        return True

    def _gp_drop(self):
        self._gp = None
        self._cancel_drawing()

    # ------------------------------------------------------------------ the window's hooks
    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._gp = None
        if mode != MODE:
            self._gp_last = None

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._gp is not None)

    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        if self.click_mode != MODE:
            return False
        if getattr(self, "_axes_pick", None) is not None or getattr(self, "_placing", None) is not None:
            return False
        self._last_mouse = (x, y)
        st = self._gp
        if st is not None and st["project"] is not self.project:
            self._gp_drop()
            st = None
        if st is not None and len(st["pts"]) >= 2 and self._clicked_again(st["click"], x, y):
            return self.geopath_finish() or True  # a double click
        p = self._gp_point(x, y, st)
        if p is None:
            self._hint("GeoPath: click on the ground or the map")
            return True
        if st is None:
            self._gp_start(p)
            self._gp_show()
        else:
            self._gp_add(p)
        self._gp["click"] = self._click_stamp(x, y)
        return True

    def _su_draw_move(self, x, y) -> bool:
        st = self._gp
        if self.click_mode != MODE or st is None:
            return super()._su_draw_move(x, y)
        self._last_mouse = (x, y)
        if st["project"] is not self.project:
            self._gp_drop()
            return True
        p = self._gp_point(x, y, st)
        if p is None:
            return True
        d = p - st["pts"][-1]
        n = float(np.linalg.norm(d))
        st["way"] = d / n if n >= geopath.SAME else st["way"]
        self._gp_show(p)
        return True

    def _su_draw_typed(self, text) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_typed(text)
        text = str(text).strip()
        try:
            w = geopath.parse_width(text)
        except ValueError as e:
            self._gp_say(str(e))
            return True
        if w is not None:
            return self._gp_width_typed(w)
        d = geopath.parse_length(text)
        if d is None:
            return False  # a command (MOVE) or something for another tool
        return self._gp_length_typed(d)

    def _ext_finish(self) -> bool:
        if super()._ext_finish():
            return True
        if self.click_mode != MODE or self._gp is None:
            return False
        self.geopath_finish()
        return True

    def _cut_interrupted(self) -> bool:
        """Undo or another project while a path is under way: Ctrl+Z takes its last point back, as in the Line tool."""
        if super()._cut_interrupted():
            return True
        st = self._gp
        if st is None:
            return False
        if st["project"] is not self.project:
            self._gp_drop()
            return False
        self.geopath_back()
        return True
