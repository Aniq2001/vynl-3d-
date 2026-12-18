"""GeoPath (a part of the main window): trace a road or a path over the base map, as IngeTrazo's GeoPath does.

Click the points of its centre line (the usual snaps; the line follows the mouse from the last point); a length typed
puts the next point that far on, the way the mouse points. Double-click or Enter ends it, Esc drops it, Backspace (or
Ctrl+Z while drawing) takes the last point back. A width typed before or while drawing (4w) is the strip's width (3 m
at first); typed right after the path is made, it makes the strip again that wide, still one undo step (as 12s does
for a circle). The strip is a face that lies on the ground, or over a terrain or a map with hills, with its centre line
(the geometry is geopath.py).

Loops: with three points or more, the mouse on the first point says "Close loop"; a click there closes the path into a
ring road (a face with a hole, and a closed centre line). Typed points: ``10,5`` puts the next point there, ``@5,0``
that far from the last one.

Node editing: with **Select**, a selected road (its face or its centre line) shows its points as white handles and a
green square in the middle of each side. Drag a handle: the road follows the mouse and is made again when the mouse
lets go (the same width, a loop stays one, on the terrain or the map's hills), one undo step. Press a green square to
add a point there and drag it. A click on a handle (or a square) picks it up: it follows the mouse until the next
click, or type where it goes (``12,8``, or ``@2,0`` from where it was); Delete then takes the point away (a road keeps
two, a loop three); Esc puts it back. Typed with a road selected, ``5w`` makes it that wide. What a road was made from
is kept in its models' source (geopath.py), so this works after the design is saved and opened again."""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyvista as pv
from PySide6 import QtCore
from PySide6.QtCore import Qt

from .. import geopath
from ..modeling import ray_plane_z
from .section_box_part import add_tool

MODE = "geopath"
LABEL = "GeoPath"
ICON = "geopath"
COLOUR = "#F59E0B"
HINT = ("GeoPath: click points along the road or path · type a length, or x,y, for the next point · 4w: 4 m wide · "
        "double-click or Enter: done · the first point again: a loop · Backspace: the last point back · Esc: cancel")
STEPS = ("Trace a road or a path over the map.",
         ["Click the first point of the road's centre line.",
          "Click the next points (or type how far the next one is).",
          "Double-click or press Enter to finish."],
         ["Type 4w (before, while or right after drawing): the road is 4 m wide",
          "Click the first point again: a loop (a ring road)", "Type 10,5 or @5,0: the next point exactly",
          "Select a road: drag its white points, or a green square to add one", "Backspace: the last point back",
          "Esc: cancel", "It lies on the terrain or the map's hills when there are any",
          "The road is a face: Push/Pull, Paint and the Eraser work on it"])
PREVIEW_LIFT = 0.01  # m: the preview lines over the ground they are drawn on
HANDLE_LIFT = 0.02  # m: the handles over the road
PICK_PX = 12  # how near a handle a press must be (screen pixels)
NODE_COLOUR, SIDE_COLOUR, HOT_COLOUR = "#FFFFFF", "#22C55E", "#FFD166"
HELD_HINT = ("GeoPath point picked up: click where it goes, or type x,y (or @dx,dy) · Delete: take it away · "
             "Esc: put it back")
HANDLE_ACTORS = ("gp_nodes", "gp_sides", "gp_hot", "gp_live")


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


def _line_cells(runs) -> pv.PolyData:
    """[(points, closed)] as one line mesh."""
    pts, cells, n = [], [], 0
    for P, closed in runs:
        P = np.asarray(P, float)
        idx = list(range(n, n + len(P))) + ([n] if closed else [])
        cells += [len(idx), *idx]
        pts.append(P)
        n += len(P)
    return pv.PolyData(np.vstack(pts), lines=np.array(cells))


class GeoPathPart:
    _gp = None  # the path under way: {"project", "pts" [plan points], "heights", "z", "way", "click", "closing"}
    _gp_width = geopath.DEFAULT_WIDTH
    _gp_last = None  # the path just made, while a typed width can still make it again
    _gp_keys = None
    _gpn = None  # a point of a selected road being moved: {"road", "base", "now", "i", "added", "press", "held", ...}
    _gpn_key = None  # what the handles show now
    _gpn_shown = None  # (the road's key, the press under way when its handles first showed)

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

    def _gp_near(self, p3, x, y) -> bool:
        """Is the world point *p3* within a handle's reach of display point (x, y)?"""
        px, py = self._label_display(p3)
        reach = PICK_PX * self.plotter.interactor.devicePixelRatioF()
        return max(abs(px - x), abs(py - y)) <= reach

    def _gp_near_first(self, st, x, y) -> bool:
        """The mouse on the first point of a path of three points or more: a click there closes the loop."""
        return len(st["pts"]) >= 3 and self._gp_near(self._gp_3d(st, st["pts"][0])[0], x, y)

    # ------------------------------------------------------------------ the preview
    def _gp_show(self, aim=None, closing=False):
        """The path so far (and on to *aim*, or round to its start when *closing*), its strip's outline and the last
        side's length."""
        st = self._gp
        if st is None:
            return
        pts = [np.asarray(p, float) for p in st["pts"]]
        if aim is not None and not closing and float(np.linalg.norm(aim - pts[-1])) >= geopath.SAME:
            pts.append(np.asarray(aim, float))
        lift = np.array([0.0, 0.0, PREVIEW_LIFT])
        if len(pts) < 2:
            at = self._gp_3d(st, pts[0])[0] + lift
            self._show_preview([np.array([at, at])], [at], [f"{self._gp_width:g} m wide"], color=COLOUR)
            return
        centre = self._gp_3d(st, pts + ([pts[0]] if closing else [])) + lift
        lines = [centre]
        try:
            poly = geopath.strip_polygon(pts, self._gp_width, closing)
            for ring in (poly.exterior, *poly.interiors):
                lines.append(self._gp_3d(st, np.asarray(ring.coords)) + lift)
        except ValueError:
            pass
        if closing:
            a, b = pts[-1], pts[0]
            label = f"Close loop · {geopath.path_length(pts, True):.2f} m round"
        else:
            a, b = pts[-2], pts[-1]
            label = f"{float(np.linalg.norm(b - a)):.2f} m · {self._gp_width:g} m wide"
        at = centre[0] if closing else self._gp_3d(st, (a + b) / 2.0)[0] + lift
        self._show_preview(lines, [at], [label], color=COLOUR)

    # ------------------------------------------------------------------ drawing
    def _gp_start(self, p):
        self._gp_last = None
        self._gp = {"project": self.project, "pts": [np.asarray(p, float)[:2]], "heights": self._gp_heights(),
                    "z": self._gp_z(p), "way": None, "click": None, "closing": False}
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
                                     "done · click the first point: a loop · Backspace: the last point back")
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

    def geopath_finish(self, closed: bool = False) -> bool:
        """The path under way becomes its strip and centre line (*closed*: a loop): one undo step."""
        st = self._gp
        if st is None:
            return False
        if st["project"] is not self.project:
            self._gp_drop()
            return False
        P = geopath.clean_path(st["pts"], closed)
        if len(P) < (3 if closed else 2):
            self._hint("GeoPath: a loop needs three points" if closed else
                       "GeoPath: click at least two points, then Enter or double-click")
            return False
        self._gp = None
        self._cancel_drawing()
        return self._gp_make(P, self._gp_width, st["heights"], self._gp_z(P.mean(axis=0)), closed)

    def _gp_make(self, P, width, heights, z, closed=False, again=None, step=True) -> bool:
        """The strip and its line (one undo step when *step*); *again*: the road (geopath.road_of) they take the
        place of, keeping its models' numbers, names, tags and paint."""
        prj = self.project
        old = {} if again is None else {k: again.get(k) for k in ("face", "line") if again.get(k) is not None}
        if set(old.values()) & set(prj.locked_items()[1]):
            self._gp_say("This road is on a locked tag: unlock it first")
            return False
        try:
            s = geopath.make_strip(P, width, heights, z, closed=closed)  # first: what cannot be done changes nothing
        except ValueError as e:
            self._gp_say(str(e))
            return False
        before = (list(prj._undo), list(prj._redo), prj._rev, list(prj.models))
        if step:
            prj.checkpoint()
        kept = {k: prj.model(i) for k, i in old.items()}
        if old:
            gone = set(old.values())
            prj.models = [m for m in prj.models if m.id not in gone]
            self.selected_models = set(getattr(self, "selected_models", set())) - gone
        try:
            face, line = geopath.add_strip(prj, s, key=None if again is None else again["key"])
        except ValueError as e:
            prj._undo[:], prj._redo[:], prj._rev, prj.models = before
            self._gp_say(str(e))
            return False
        for kind, new in (("face", face), ("line", line)):
            o = kept.get(kind)
            if o is not None:
                new.id, new.name, new.layer, new.color = o.id, o.name, o.layer, o.color
                if o.parts and o.parts[0].color is not None:
                    new.parts = [replace(p, color=o.parts[0].color) for p in new.parts]
        road = geopath.road_of(prj, [face.id])
        self._gp_last = {"project": prj, "road": road, "heights": heights, "undo_n": len(prj._undo),
                         "undo_top": prj._undo[-1] if prj._undo else None}
        self._items_after_change([], {face.id, line.id})
        what = "loop" if closed else "road"
        flat = "" if s["plane"] is not None else " on the terrain"
        if again is None:
            text = (f"GeoPath {what} {s['length']:.2f} m long, {width:g} m wide ({s['area']:,.1f} m²){flat} · "
                    "type 5w to make it wider · Push/Pull (P) raises it")
        else:
            text = f"GeoPath {what} made again: {s['length']:.2f} m long, {width:g} m wide{flat}"
        if self.click_mode == MODE:
            self._hint(HINT)
        self._gp_say(text, undo=True)
        self._gpn_draw()
        self.plotter.render()
        return True

    def _gp_remakeable(self) -> bool:
        last, prj = self._gp_last, self.project
        return bool(last is not None and last["project"] is prj and last["road"] is not None
                    and len(prj._undo) == last["undo_n"] and prj._undo and prj._undo[-1] is last["undo_top"]
                    and prj.model(last["road"]["face"]) is not None)

    def _gp_width_typed(self, w) -> bool:
        self._gp_width = float(w)
        if self._gp is not None:
            mouse = getattr(self, "_last_mouse", None)
            self._gp_show(self._gp_point(*mouse, self._gp) if mouse is not None else None)
            self._gp_say(f"GeoPath: {w:g} m wide")
        elif self._gp_remakeable():
            last = self._gp_last
            road = last["road"]
            self._gp_make(road["points"], float(w), last["heights"], road["z"], road["closed"], again=road,
                          step=False)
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

    def _gp_point_typed(self, x, y, rel) -> bool:
        st = self._gp
        if st is None:
            if rel:
                self._hint("GeoPath: click (or type x,y for) the first point, then @dx,dy for the next")
                return True
            p = np.array([x, y], float)
            self._gp_start(p)
            self._gp_show()
            return True
        p = st["pts"][-1] + np.array([x, y]) if rel else np.array([x, y], float)
        self._gp_add(p)
        return True

    def _gp_drop(self):
        self._gp = None
        self._cancel_drawing()

    # ------------------------------------------------------------------ node editing: the road shown
    def _gpn_road(self):
        """The one road selected in Select (geopath.road_of), else None."""
        prj = getattr(self, "project", None)
        if prj is None or getattr(self, "click_mode", None) != "select" or getattr(self, "plotter", None) is None:
            return None
        bids, mids = self._selection()
        if bids or not mids or len(mids) > 2:
            return None
        return geopath.road_of(prj, mids)

    def _gpn_3d(self, road, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, float))[:, :2]
        Z = geopath.surface_z(self._gp_heights(), road["z"], geopath.LIFT)(P)
        return np.column_stack([P, Z + HANDLE_LIFT])

    def _gpn_draw(self, force=False):
        """The selected road's handles: a white one on each point, a green square in the middle of each side; while
        a point moves, the road's outline follows it."""
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        d = self._gpn
        road = d["road"] if d is not None else self._gpn_road()
        P = None if road is None else (d["now"] if d is not None else road["points"])
        hot = None if d is None else d["i"]
        key = None if road is None else (tuple(np.round(np.asarray(P, float).ravel(), 6)), road["closed"],
                                         road["width"], hot, d is not None)
        if road is None:
            self._gpn_shown = None
        elif self._gpn_shown is None or self._gpn_shown[0] != road["key"]:
            # a press under way now is the click that selects the road: it must not take a handle too
            self._gpn_shown = (road["key"], getattr(self, "_press_pos", None))
        if key == self._gpn_key and not force and (key is None or "gp_nodes" in plotter.actors):
            return
        self._gpn_key = key
        for name in HANDLE_ACTORS:
            plotter.remove_actor(name, render=False)
        if key is None:
            return
        look = {"pickable": False, "render": False, "reset_camera": False, "lighting": False}
        dots = {"style": "points", "render_points_as_spheres": True}
        nodes = self._gpn_3d(road, P)
        rest = [k for k in range(len(nodes)) if k != hot]
        if rest:
            plotter.add_mesh(pv.PolyData(nodes[rest]), color=NODE_COLOUR, point_size=13, name="gp_nodes", **dots,
                             **look)
        if d is None:
            plotter.add_mesh(pv.PolyData(self._gpn_3d(road, geopath.sides(P, road["closed"]))), color=SIDE_COLOUR,
                             point_size=10, style="points", render_points_as_spheres=False, name="gp_sides", **look)
        else:
            plotter.add_mesh(pv.PolyData(nodes[[hot]]), color=HOT_COLOUR, point_size=17, name="gp_hot", **dots,
                             **look)
            runs = [(nodes, road["closed"])]
            try:
                poly = geopath.strip_polygon(P, road["width"], road["closed"])
                runs += [(self._gpn_3d(road, np.asarray(r.coords)[:-1]), True) for r in (poly.exterior,
                                                                                      *poly.interiors)]
            except ValueError:
                pass
            actor = plotter.add_mesh(_line_cells(runs), color=COLOUR, line_width=2.5, name="gp_live", **look)
            if hasattr(self, "_pull_line_in_front"):
                self._pull_line_in_front(actor)

    def _gpn_handle_at(self, road, x, y):
        """("node", i) or ("side", k) under display point (x, y), or None; a point wins a near tie."""
        best = None
        for kind, P in (("node", road["points"]), ("side", geopath.sides(road["points"], road["closed"]))):
            for k, p in enumerate(self._gpn_3d(road, P)):
                px, py = self._label_display(p)
                dist = max(abs(px - x), abs(py - y)) + (0.0 if kind == "node" else 3.0)
                if dist <= PICK_PX * self.plotter.interactor.devicePixelRatioF() and (best is None or dist < best[0]):
                    best = (dist, kind, k)
        return None if best is None else best[1:]

    # ------------------------------------------------------------------ node editing: moving a point
    def _gpn_take(self, road, handle, x=None, y=None, held=False):
        kind, k = handle
        P = np.asarray(road["points"], float)
        added = kind == "side"
        if added:
            P, k = geopath.insert_point(P, k, road["closed"])
        self._gpn = {"project": self.project, "road": road, "base": P, "now": P.copy(), "i": k, "added": added,
                     "press": None if x is None else (x, y), "held": held, "moved": False,
                     "from": road["points"][handle[1]] if not added else P[k].copy()}
        self._hint("GeoPath: drag the point · let go: the road is made again · Esc: back")
        self._gpn_draw()
        self.plotter.render()

    def _gpn_point(self, x, y):
        """The plan point under the mouse for a moved road point: on a terrain or the map's hills, else level with
        the road; on the grid when Snap is on."""
        d = self._gpn
        o, ray = self._display_ray(x, y)
        heights = self._gp_heights()
        p = None if heights is None else heights.ray_hit(o, ray)
        if p is None:
            p = ray_plane_z(o, ray, d["road"]["z"])
        if p is None:
            return None
        xy = np.asarray(p, float)[:2]
        step = self._snap_step()
        return np.round(xy / step) * step if step else xy

    def _gpn_to(self, x, y):
        d = self._gpn
        if d["press"] is not None and abs(x - d["press"][0]) + abs(y - d["press"][1]) > 4:
            d["moved"] = True
        xy = self._gpn_point(x, y)
        if xy is None:
            return
        d["now"] = geopath.move_point(d["base"], d["i"], xy)
        self.statusBar().showMessage(f"GeoPath point at {xy[0]:.2f}, {xy[1]:.2f} · "
                                     + ("click where it goes, or type x,y" if d["held"] else
                                        "let go to make the road again"))
        self._gpn_draw()
        self.plotter.render()

    def _gpn_drop(self) -> bool:
        """The point is put down where it is now: the road is made again (one undo step)."""
        d, self._gpn = self._gpn, None
        if d is None:
            return False
        road = d["road"]
        if d["project"] is not self.project:
            self._gpn_draw(force=True)
            return False
        if not d["added"] and np.allclose(d["now"], road["points"], atol=1e-9):
            self._gpn_draw(force=True)
            self.plotter.render()
            return False
        return self._gpn_commit(road, d["now"])

    def _gpn_commit(self, road, P, width=None) -> bool:
        P = geopath.clean_path(P, road["closed"])
        if len(P) < (3 if road["closed"] else 2):
            self._gp_say("GeoPath: a loop keeps three points in different places" if road["closed"] else
                         "GeoPath: a road keeps two points in different places")
            self._gpn_draw(force=True)
            return False
        done = self._gp_make(P, road["width"] if width is None else width, self._gp_heights(), road["z"],
                             road["closed"], again=road)
        self._gp_last = None
        self._gpn_draw(force=True)
        self.plotter.render()
        return done

    def _gpn_back(self):
        """Esc, another tool, undo: the point goes back where it was."""
        if self._gpn is not None:
            self._gpn = None
            self._hint("select")
        self._gpn_draw(force=True)

    def _gpn_typed(self, text) -> bool:
        """``x,y`` (or ``@dx,dy`` from where it was) while a point is picked up: it goes exactly there."""
        got = geopath.parse_point(text)
        if got is None:
            return False
        d, self._gpn = self._gpn, None
        x, y, rel = got
        xy = d["from"][:2] + np.array([x, y]) if rel else np.array([x, y], float)
        return self._gpn_commit(d["road"], geopath.move_point(d["base"], d["i"], xy)) or True

    def _gpn_delete(self) -> bool:
        """Delete while a point is picked up: that point goes."""
        d, self._gpn = self._gpn, None
        if d["added"]:  # a point just added on a side: nothing to take away
            self._gpn_draw(force=True)
            self.plotter.render()
            return True
        road = d["road"]
        try:
            P = geopath.remove_point(road["points"], d["i"], road["closed"])
        except ValueError as e:
            self._gp_say(f"GeoPath: {e}; nothing changed")
            self._gpn_draw(force=True)
            return True
        self._gpn_commit(road, P)
        return True

    # ------------------------------------------------------------------ the window's hooks
    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._gp = None
        if mode != MODE:
            self._gp_last = None
        self._gpn_back()

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._gp is not None or self._gpn is not None)

    def _model_selection_changed(self):
        super()._model_selection_changed()
        if self._gpn is not None and self._gpn["project"] is not getattr(self, "project", None):
            self._gpn = None
        self._gpn_draw()

    def _sync_model_box(self):
        """A design opened (or a new one): nothing under way belongs to it."""
        super()._sync_model_box()
        prj = getattr(self, "project", None)  # (it comes by after each change too: only another design counts)
        gone = False
        for name in ("_gp", "_gpn", "_gp_last"):
            st = getattr(self, name)
            if st is not None and st["project"] is not prj:
                setattr(self, name, None)
                gone = True
        if gone:
            self._gpn_draw(force=True)

    def _photo_place_press(self, x, y) -> bool:
        """The window asks this first on each press: in Select a press on a road's handle takes it (the view stays,
        and the road is not moved as a whole)."""
        d = self._gpn
        if d is not None and d["held"]:  # the click that puts a picked-up point down (on its release)
            d["drop"] = True
            return True
        if d is None and getattr(self, "click_mode", None) == "select":
            road = self._gpn_road()
            if road is not None and not self._gpn_ready(road):
                road = None  # selected by this very press: the handles work from the next one
            h = None if road is None else self._gpn_handle_at(road, x, y)
            if h is not None:
                self._gpn_take(road, h, x, y)
                return True
        return super()._photo_place_press(x, y)

    def _photo_place_move(self, x, y) -> bool:
        if self._gpn is not None:
            self._gpn_to(x, y)
            return True
        return super()._photo_place_move(x, y)

    def _photo_place_release(self, x, y) -> bool:
        d = self._gpn
        if d is None:
            return super()._photo_place_release(x, y)
        self._press_pos = None
        if not d["held"] and not d["moved"] and d["press"] is not None \
                and abs(x - d["press"][0]) + abs(y - d["press"][1]) <= 4:
            d["held"], d["press"] = True, None  # a click on the handle: it follows the mouse until the next click
            self._hint(HELD_HINT)
            return True
        self._gpn_to(x, y)
        self._gpn_drop()
        return True

    def _gpn_ready(self, road) -> bool:
        """Were the road's handles showing before this press began (SketchUp: the click that selects never takes a
        handle)?"""
        shown = self._gpn_shown
        if shown is None or shown[0] != road["key"]:
            return False
        return shown[1] is None or shown[1] is not getattr(self, "_press_pos", None)

    def delete_selected_label(self, *args, **kwargs):
        """The Delete key comes by here (gui.delete_selection): a picked-up point of a road goes."""
        if self._gpn is not None and not args and not kwargs:
            return self._gpn_delete()
        return super().delete_selected_label(*args, **kwargs)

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
        if st is not None and self._gp_near_first(st, x, y):
            return self.geopath_finish(closed=True) or True  # back on the first point: a loop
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
        if self._gp_near_first(st, x, y):
            st["closing"] = True
            self._gp_show(closing=True)
            self.statusBar().showMessage("GeoPath: click to close the loop")
            return True
        st["closing"] = False
        p = self._gp_point(x, y, st)
        if p is None:
            return True
        d = p - st["pts"][-1]
        n = float(np.linalg.norm(d))
        st["way"] = d / n if n >= geopath.SAME else st["way"]
        self._gp_show(p)
        return True

    def _su_draw_typed(self, text) -> bool:
        mode = self.click_mode
        if mode == "select" and self._gpn is not None:
            return self._gpn_typed(str(text).strip()) or super()._su_draw_typed(text)
        if mode == "select":
            try:
                w = geopath.parse_width(str(text).strip())
            except ValueError as e:
                road = self._gpn_road()
                if road is None:
                    return super()._su_draw_typed(text)
                self._gp_say(str(e))
                return True
            road = self._gpn_road() if w is not None else None
            if road is not None:
                return self._gpn_commit(road, road["points"], width=w) or True
            return super()._su_draw_typed(text)
        if mode != MODE:
            return super()._su_draw_typed(text)
        text = str(text).strip()
        try:
            w = geopath.parse_width(text)
        except ValueError as e:
            self._gp_say(str(e))
            return True
        if w is not None:
            return self._gp_width_typed(w)
        got = geopath.parse_point(text)
        if got is not None:
            return self._gp_point_typed(*got)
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
        """Undo or another project while a path is under way: Ctrl+Z takes its last point back, as in the Line tool;
        a road point being moved goes back (and the undo goes on)."""
        if super()._cut_interrupted():
            return True
        if self._gpn is not None:
            self._gpn_back()
        st = self._gp
        if st is None:
            return False
        if st["project"] is not self.project:
            self._gp_drop()
            return False
        self.geopath_back()
        return True
