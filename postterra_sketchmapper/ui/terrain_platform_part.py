"""Terrain platforms that stay editable (a part of the main window), as IngeTrazo's: a level pad cut and filled into a
terrain, with a sloping skirt back to the ground round it. Stamp flattens the ground once; a platform is remembered.

* **Platform** (☰ Tools › Sandbox, or the command PLATFORM): click a shape or a building standing on a terrain: the
  ground under it becomes level at the shape's height (type a level first, ``3``, to choose it), sloping back to the
  ground within the skirt (``2o``: 2 m; 1 m to start). A flat drawn shape becomes the platform itself (it goes); a
  building stays on its pad. With a shape or building selected, PLATFORM (or the menu entry) makes it at once.
* **Select** a platform: click the terrain on it. White corner handles: drag one to move that corner. A blue handle on
  a stem: drag it up or down for the level. Type a level (``3``) or a skirt (``2o``). Delete takes the platform away
  and gives the ground back. Each change is one undo step; the ground is laid again when the mouse lets go.

* **Select** a terrain (click it off its pads): its outline shows, white corners and a green square in the middle of
  each side (IngeTrazo's terrain outline). Drag a corner to reshape the terrain's edge; press a green square to add a
  corner there and drag it. A click on a corner (or a green square) picks it up: it follows the mouse until the next
  click, or type where it goes (``12,8``, or ``@2,0`` from where it was); Delete then takes the corner away; Esc puts
  it back. A right-click on a corner (a terrain's or a platform's) offers "Remove corner" first in the menu. When the mouse lets go the grid is laid again inside the new outline at the terrain's spacing, keeping the
  heights of the ground (off the old ground: the nearest old point's), and its platforms are pressed in again. An
  outline that would cross itself, or leave a platform outside the terrain, is refused (the status line says why).

The geometry and the record are in terrain_platform.py."""
from __future__ import annotations

import time

import numpy as np
import pyvista as pv
from PySide6 import QtGui

from .. import terrain_platform as tp
from ..modeling import line_ray_param, ray_plane_z
from .section_box_part import add_tool

MODE = "platform"
LABEL = "Platform"
HINT = ("Platform: click a shape or a building standing on a terrain: the ground under it becomes a level pad · "
        "type a level (3) or a skirt (2o) first")
STEPS = ("A level pad in hilly ground that you can change later (like Stamp, but it stays editable).",
         ["Draw a shape on the terrain, or use a building standing on it.",
          "Type a level if you want one (3), and a skirt if not 1 m (2o).",
          "Click the shape or the building."],
         ["Select, then click the pad: drag its white corners, or its blue handle up and down",
          "Type 3 for the level, 2o for the skirt", "Delete: the ground comes back"])
SELECTED_HINT = ("Platform: drag a white corner, or the blue handle up and down · type a level (3) or a skirt (2o) · "
                 "Delete takes it away")
WHITE, BLUE, ORANGE, HOT, GREEN = "#FFFFFF", "#2F7BE8", "#F37021", "#FFD166", "#3DBE6B"
PICK_PX = 12
LIFT = 0.05  # m the handles float over the pad
ACTORS = ("tp_pad", "tp_skirt", "tp_corners", "tp_stem", "tp_tip", "tp_hot")
RIM_ACTORS = ("tp_rim", "tp_rim_corners", "tp_rim_sides", "tp_rim_hot")
RIM_HINT = ("Terrain: drag a white corner to reshape its edge, or a green square to add a corner · click a corner to "
            "pick it up, then click, type x,y, or Delete it")
HELD_HINT = "Terrain corner: click where it goes, or type x,y (@dx,dy from where it was) · Delete takes it away · Esc: back"


class TerrainPlatformPart:
    _tp_sel = None  # the id of the platform whose handles show
    _tp_drag = None  # {"kind": "corner" | "level", "i", "rec" (as it was), "now", "press", "t0", "moved"}
    _tp_level = None  # the level typed for the next platform (None: the shape's own height), world
    _tp_skirt = tp.DEFAULT_SKIRT
    _tp_last = None  # (platform id, undo steps) right after the tool made one: a typed value changes it
    _tp_key = None
    _tp_press = None  # (x, y, time) of the last press in Select: a click there may pick a platform
    _tp_prj = None  # the design the record was read for
    _tp_rkey = None  # what the terrain's outline handles show now
    _tp_rimkept = None  # (model id, its parts, its outline): read off the rim once while it stays the same

    def _install_terrain_platform(self) -> tuple:
        act = add_tool(self, MODE, LABEL, HINT, STEPS, "terrain-platform")
        sandbox = getattr(self, "sandbox_menu", None)
        menu = sandbox if sandbox is not None else self._menu_named("Tools")
        acts = menu.actions()
        stamp = self.tool_actions.get("stamp")
        at = acts.index(stamp) + 1 if stamp in acts else len(acts)
        before = acts[at] if at < len(acts) else None
        self._tp_from_sel_act = QtGui.QAction("Platform from the selection", self,
                                              toolTip="The selected shape or building becomes a level pad in the "
                                                      "terrain under it, that stays editable")
        self._tp_from_sel_act.triggered.connect(lambda *_: self.make_platform())
        self._tp_remove_act = QtGui.QAction("Remove the platform", self,
                                            toolTip="Take the selected platform away: the ground comes back")
        self._tp_remove_act.triggered.connect(lambda *_: self.remove_platform())
        for a in (act, self._tp_from_sel_act, self._tp_remove_act):
            menu.insertAction(before, a)

        def run(text=""):
            word = text.strip().lower()
            if word in ("remove", "delete", "erase", "off"):
                return self.remove_platform()
            typed = tp.parse_typed(word) if word else {}
            if word and not typed:
                self._hint("PLATFORM: type a level (3), a skirt (2o), both (3 2o), or REMOVE")
                return False
            bids, mids = self._selection()
            if bids or [i for i in mids if not self._tp_is_terrain(i)]:
                return self.make_platform(level=typed.get("level"), skirt=typed.get("skirt")) is not None
            if self._tp_record() is not None and typed:
                return self._tp_change_typed(typed)
            self._tp_defaults(typed)
            self._tool_chosen(MODE)
            return self.click_mode == MODE

        return [(MODE, "pad terrainpad tplatform",
                 "A level pad in a terrain that stays editable (PLATFORM 3 2o: level 3, skirt 2 m; PLATFORM REMOVE).",
                 LABEL)], {MODE: run}

    # ------------------------------------------------------------------ the record
    def _tp_is_terrain(self, mid) -> bool:
        from .sandbox_tools import is_terrain

        m = self.project.model(mid)
        return m is not None and is_terrain(m)

    def terrain_platforms(self, mid=None) -> list:
        """The platforms of the design (of terrain *mid*), each {"id", "terrain", "outline", "level", "skirt"} in
        the terrain's own coordinates."""
        st = tp.get(self.project)
        plats = [p for p in st.get("platforms", ()) if self._tp_is_terrain(p["terrain"])]
        return plats if mid is None else [p for p in plats if p["terrain"] == int(mid)]

    def _tp_record(self, pid=None):
        pid = self._tp_sel if pid is None else pid
        rec = tp.find(tp.get(self.project), pid) if pid is not None else None
        return rec if rec is not None and self._tp_is_terrain(rec["terrain"]) else None

    @staticmethod
    def _tp_world(m, P) -> np.ndarray:
        M = np.asarray(m.matrix, float)
        return np.asarray(P, float).reshape(-1, 3) @ M[:3, :3].T + M[:3, 3]

    @staticmethod
    def _tp_local(m, P) -> np.ndarray:
        inv = np.linalg.inv(np.asarray(m.matrix, float))
        return np.asarray(P, float).reshape(-1, 3) @ inv[:3, :3].T + inv[:3, 3]

    @staticmethod
    def _tp_mesh(m):
        """(V, F) of a terrain in its own coordinates (all parts as one)."""
        V, F, base = [], [], 0
        for p in m.parts:
            V.append(np.asarray(p.vertices, float))
            F.append(np.asarray(p.faces, np.int64).reshape(-1, 3) + base)
            base += len(p.vertices)
        if not V:
            return np.zeros((0, 3)), np.zeros((0, 3), np.int64)
        return np.vstack(V), np.vstack(F)

    def _tp_heights(self, m):
        """f(plan points) -> the terrain's heights there (its own coordinates), kept while its parts stay the same
        (a drag asks on every move)."""
        kept = getattr(self, "_tp_hkept", None)  # (model id, its parts (held, so compared by identity), f)
        if (kept is None or kept[0] != m.id or len(kept[1]) != len(m.parts)
                or not all(a is b for a, b in zip(kept[1], m.parts))):
            kept = self._tp_hkept = (m.id, list(m.parts), tp._height_fn(*self._tp_mesh(m)))
        return kept[2]

    def platform_level(self, rec) -> float:
        """A platform's level in the design's heights (what is typed and shown)."""
        m = self.project.model(rec["terrain"])
        return float(self._tp_world(m, [*tp.middle(rec), rec["level"]])[0, 2])

    def _tp_local_level(self, rec, z_world) -> float:
        m = self.project.model(rec["terrain"])
        w = self._tp_world(m, [*tp.middle(rec), rec["level"]])[0]
        return float(self._tp_local(m, [w[0], w[1], float(z_world)])[0, 2])

    # ------------------------------------------------------------------ the ground laid again
    def _tp_set(self, mid, plats, checkpoint=True, message=None) -> bool:
        """Terrain *mid* with platforms *plats* (one undo step unless *checkpoint* is False)."""
        prj = self.project
        m = prj.model(mid)
        if m is None:
            return False
        st = tp.get(prj)
        V, F = self._tp_mesh(m)
        if not len(F):
            self._hint("That terrain has no ground to shape")
            return False
        try:
            V2, F2, base = tp.rebuild(V, F, tp.platforms_on(st, mid), tp.base_of(st, mid), plats)
        except Exception as e:  # noqa: BLE001 - a shape the ground can't take must not stop the window
            self._hint(f"Platform: the ground could not be laid again ({e})")
            return False
        if not len(F2):
            self._hint("Platform: that would leave no ground")
            return False
        return self._tp_write(m, V2, F2, plats, base, st, checkpoint, message)

    def _tp_write(self, m, V2, F2, plats, base, st, checkpoint=True, message=None) -> bool:
        """The terrain's new ground (its own coordinates) and its platforms' record: one undo step unless
        *checkpoint* is False."""
        from ..loaders import MeshPart
        from .sandbox_tools import TERRAIN_COLOUR

        prj = self.project
        if checkpoint:
            prj.checkpoint()
        colour = next((p.color for p in m.parts if p.color is not None), TERRAIN_COLOUR)
        m.parts = [MeshPart(vertices=np.asarray(V2, float), faces=np.asarray(F2, np.int64), color=colour,
                            name="terrain")]
        m._bounds_cache = None
        tp.put(prj, tp.with_terrain(st, m.id, plats, base), checkpoint=False)
        self._after_model_change()
        if message:
            self.statusBar().showMessage(message + " (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ make one
    def _tp_footprint(self, bid=None, mid=None):
        """(world polygon, its height, whether it is a flat drawn shape that becomes the platform) or None."""
        from shapely.geometry import MultiPoint, Polygon

        from .. import face_make

        if bid is not None:
            b = self.project.building(bid)
            if b is None:
                return None
            flat = b.height < 1e-3 and b.solid is None and b.roof is None
            return Polygon(b.polygon.exterior), float(b.base_z), flat
        m = self.project.model(mid)
        if m is None:
            return None
        if str(m.source).startswith(face_make.SOURCE):
            got = face_make.face_of(m)
            if got is not None and abs(float(got[0].n[2])) > 0.999:
                plane, poly = got
                ring = plane.world(np.asarray(poly.exterior.coords, float)[:-1])
                return Polygon(ring[:, :2]), float(ring[:, 2].mean()), True
        V, _F = m.world_mesh()
        if len(V) < 3:
            return None
        return MultiPoint(V[:, :2]).convex_hull, float(V[:, 2].min()), False

    def _tp_terrain_under(self, poly):
        """The terrain the footprint stands on most, or None."""
        from shapely.geometry import box

        best = None
        for t in self.terrains():
            lo, hi = t.bounds()
            area = box(lo[0], lo[1], hi[0], hi[1]).intersection(poly).area
            if area > 1e-6 and (best is None or area > best[0]):
                best = (area, t)
        return None if best is None else best[1]

    def make_platform(self, bid=None, mid=None, level=None, skirt=None):
        """A platform under a shape or a building (the selected one when none is given), in the terrain it stands
        on: level at *level* (the design's heights; None: the shape's own), skirt *skirt* metres. A flat drawn shape
        becomes the platform (it goes). One undo step. Returns the platform's id, or None."""
        if bid is None and mid is None:
            bids, mids = self._selection()
            mids = [i for i in mids if not self._tp_is_terrain(i)]
            if len(bids) + len(mids) != 1:
                self._hint("Platform: select one shape or building standing on a terrain first")
                return None
            bid, mid = (bids[0], None) if bids else (None, mids[0])
        foot = self._tp_footprint(bid, mid)
        if foot is None or foot[0].is_empty or foot[0].area < tp.MIN_AREA:
            self._hint("Platform: that has no outline to stand on")
            return None
        poly, z, flat = foot
        t = self._tp_terrain_under(poly)
        if t is None:
            self._hint("Platform: that is not standing on a terrain (☰ Tools › Sandbox › From Scratch makes one)")
            return None
        level = self._tp_level if level is None else level
        z = float(z if level is None else level)
        skirt = float(self._tp_skirt if skirt is None else skirt)
        ring = np.asarray(poly.exterior.coords, float)[:-1, :2]
        local = self._tp_local(t, np.column_stack([ring, np.full(len(ring), z)]))
        st = tp.get(self.project)
        rec = tp.make(tp.next_id(st), t.id, local[:, :2], float(local[:, 2].mean()), skirt)
        if rec is None:
            self._hint("Platform: that outline crosses itself")
            return None
        prj = self.project
        steps = len(prj._undo)
        if flat:  # the drawn shape becomes the platform: it goes, in the same undo step
            prj.remove_items([bid] if bid is not None else [], [mid] if mid is not None else [])
            self.hidden_models -= {mid}
        if not self._tp_set(t.id, [*tp.platforms_on(st, t.id), rec], checkpoint=len(prj._undo) == steps):
            if len(prj._undo) != steps:
                prj.undo()  # the shape comes back
                prj._redo.clear()
                self._after_model_change()
            return None
        self._tp_sel = rec["id"]
        self._tp_last = (rec["id"], len(prj._undo))
        self._set_selection(set(), {t.id})
        self.statusBar().showMessage(
            f"Platform at {self.platform_level(rec):.2f} m, skirt {rec['skirt']:g} m · Select it to drag its corners "
            "or level (Ctrl+Z to undo)")
        self._tp_draw(force=True)
        return rec["id"]

    # ------------------------------------------------------------------ change one
    def change_platform(self, pid=None, outline=None, level=None, skirt=None) -> bool:
        """Another outline (the terrain's own plan points), level (the design's heights) or skirt for a platform. One
        undo step."""
        rec = self._tp_record(pid)
        if rec is None:
            self._hint("Select a platform first: Select, then click the terrain on the pad")
            return False
        local = None if level is None else self._tp_local_level(rec, level)
        new = tp.changed(rec, outline=outline, level=local, skirt=skirt)
        if new is None:
            self._hint("Platform: that outline crosses itself")
            return False
        if new == rec:
            return False
        plats = [new if p["id"] == rec["id"] else p for p in tp.platforms_on(tp.get(self.project), rec["terrain"])]
        return self._tp_set(rec["terrain"], plats, message=f"Platform at {self.platform_level(new):.2f} m, "
                                                           f"skirt {new['skirt']:g} m")

    def remove_platform(self, pid=None) -> bool:
        """Take a platform away: the ground under it comes back. One undo step."""
        rec = self._tp_record(pid)
        if rec is None:
            self._hint("Select a platform first: Select, then click the terrain on the pad")
            return False
        plats = [p for p in tp.platforms_on(tp.get(self.project), rec["terrain"]) if p["id"] != rec["id"]]
        if self._tp_sel == rec["id"]:
            self._tp_sel = None
        done = self._tp_set(rec["terrain"], plats, message="The platform is gone; the ground is back")
        self._tp_draw(force=True)
        return done

    def _tp_defaults(self, typed) -> None:
        if "level" in typed:
            self._tp_level = typed["level"]
        if "skirt" in typed:
            self._tp_skirt = typed["skirt"]
        lv = "the shape's height" if self._tp_level is None else f"{self._tp_level:g} m"
        self.statusBar().showMessage(f"Platform: level {lv}, skirt {self._tp_skirt:g} m")

    def _tp_change_typed(self, typed) -> bool:
        return self.change_platform(level=typed.get("level"), skirt=typed.get("skirt")) or True

    # ------------------------------------------------------------------ handles
    def _tp_handles(self, rec):
        """World points: (corners (n, 3), stem foot, stem tip) of a platform."""
        m = self.project.model(rec["terrain"])
        C = tp.corners(rec)
        corners = self._tp_world(m, np.column_stack([C, np.full(len(C), rec["level"])])) + [0, 0, LIFT]
        foot = self._tp_world(m, [*tp.middle(rec), rec["level"]])[0] + [0, 0, LIFT]
        return corners, foot, foot + [0.0, 0.0, tp.stem(rec)]

    def _tp_shown(self) -> bool:
        return self._tp_sel is not None and getattr(self, "click_mode", None) in ("select", MODE)

    def _tp_draw(self, force=False):
        """The selected platform's outline, skirt and handles; nothing is made again while they stay the same."""
        plotter = getattr(self, "plotter", None)
        if plotter is None:
            return
        self._tp_draw_rim(force)
        d = self._tp_drag if self._tp_drag is not None and self._tp_drag["kind"] in ("corner", "level") else None
        rec = d["now"] if d is not None else (self._tp_record() if self._tp_shown() else None)
        key = None if rec is None else (repr(rec), None if d is None else (d["kind"], d["i"]))
        if key == self._tp_key and not force:
            return
        self._tp_key = key
        for name in ACTORS:
            plotter.remove_actor(name, render=False)
        if rec is None:
            return
        m = self.project.model(rec["terrain"])
        corners, foot, tip = self._tp_handles(rec)
        look = {"pickable": False, "render": False, "reset_camera": False, "lighting": False}
        n = len(corners)
        ring = np.vstack([corners, corners[:1]])
        pull = getattr(self, "_pull_line_in_front", lambda _a: None)
        a = plotter.add_mesh(pv.PolyData(ring, lines=np.array([n + 1, *range(n + 1)])), color=WHITE, line_width=3,
                             name="tp_pad", **look)
        pull(a)
        edge = tp._rings(tp.reach(rec))[0]  # where the skirt meets the ground
        h = self._tp_heights(m)(edge)
        pts = self._tp_world(m, np.column_stack([edge, np.where(np.isfinite(h), h, rec["level"])])) + [0, 0, LIFT]
        a = plotter.add_mesh(pv.PolyData(pts, lines=np.array([len(pts), *range(len(pts))])), color=ORANGE,
                             line_width=1.5, name="tp_skirt", **look)
        pull(a)
        a = plotter.add_mesh(pv.PolyData(np.array([foot, tip]), lines=np.array([2, 0, 1])), color=BLUE, line_width=3,
                             name="tp_stem", **look)
        pull(a)
        dots = {"style": "points", "render_points_as_spheres": True}
        hot = None if d is None else (corners[d["i"]] if d["kind"] == "corner" else tip)
        rest = [c for i, c in enumerate(corners) if d is None or d["kind"] != "corner" or i != d["i"]]
        if rest:
            plotter.add_mesh(pv.PolyData(np.array(rest)), color=WHITE, point_size=14, name="tp_corners", **dots, **look)
        if d is None or d["kind"] != "level":
            plotter.add_mesh(pv.PolyData(tip[None]), color=BLUE, point_size=16, name="tp_tip", **dots, **look)
        if hot is not None:
            plotter.add_mesh(pv.PolyData(np.asarray(hot, float)[None]), color=HOT, point_size=20, name="tp_hot",
                             **dots, **look)

    def _tp_handle_at(self, x, y):
        """("corner", i) or ("level", 0) under display point (x, y), or None."""
        rec = self._tp_record() if self._tp_shown() else None
        if rec is None:
            return None
        corners, foot, tip = self._tp_handles(rec)
        near = PICK_PX * self.plotter.interactor.devicePixelRatioF()
        best = None
        for kind, i, p in [*(("corner", i, c) for i, c in enumerate(corners)), ("level", 0, tip),
                           ("level", 0, (foot + tip) / 2)]:
            px, py = self._label_display(p)
            dist = max(abs(px - x), abs(py - y))
            if dist <= near and (best is None or dist < best[0]):
                best = (dist, kind, i)
        return None if best is None else (best[1], best[2])

    def _tp_take(self, kind, i, x, y):
        rec = self._tp_record()
        _corners, _foot, tip = self._tp_handles(rec)
        o, ray = self._display_ray(x, y)
        t0 = line_ray_param(tip, (0.0, 0.0, 1.0), o, ray) if kind == "level" else 0.0
        self._tp_drag = {"kind": kind, "i": i, "rec": rec, "now": rec, "press": (x, y), "t0": t0, "moved": False}
        self._tp_draw()

    def _tp_to(self, x, y):
        d = self._tp_drag
        if d["kind"] == "tcorner":
            return self._tp_rim_to(x, y)
        rec = d["rec"]
        m = self.project.model(rec["terrain"])
        if m is None:
            return
        if abs(x - d["press"][0]) + abs(y - d["press"][1]) > 4:
            d["moved"] = True
        o, ray = self._display_ray(x, y)
        step = self._snap_step()
        if d["kind"] == "corner":
            z = self.platform_level(rec)
            hit = ray_plane_z(o, ray, z)
            if hit is None:
                return
            xy = np.asarray(hit, float)[:2]
            if step:
                xy = np.round(xy / step) * step
            local = self._tp_local(m, [xy[0], xy[1], z])[0]
            new = tp.corner_moved(rec, d["i"], local[:2])
            if new is None:
                self.statusBar().showMessage("Platform: the outline would cross itself there")
                return
            d["now"] = new
            self.statusBar().showMessage(f"Platform corner at {xy[0]:.2f}, {xy[1]:.2f} · let go to lay the ground")
        else:
            _corners, _foot, tip = self._tp_handles(rec)
            t = line_ray_param(tip, (0.0, 0.0, 1.0), o, ray)
            if not (np.isfinite(t) and np.isfinite(d["t0"])):
                return
            dz = t - d["t0"]
            if step:
                dz = round(dz / 0.1) * 0.1
            d["now"] = tp.changed(rec, level=rec["level"] + dz) or rec
            self.statusBar().showMessage(f"Platform level {self.platform_level(d['now']):.2f} m ({dz:+.2f} m) · "
                                         "let go to lay the ground, or type the level")
        self._tp_draw()
        self.plotter.render()

    def _tp_drop(self) -> bool:
        d, self._tp_drag = self._tp_drag, None
        if d is None:
            return False
        if d["kind"] == "tcorner":
            return self._tp_rim_drop(d)
        if not d["moved"] or d["now"] == d["rec"]:
            self._tp_draw(force=True)
            self.plotter.render()
            self._hint(SELECTED_HINT)
            return False
        rec, new = d["rec"], d["now"]
        plats = [new if p["id"] == rec["id"] else p for p in tp.platforms_on(tp.get(self.project), rec["terrain"])]
        done = self._tp_set(rec["terrain"], plats, message=f"Platform at {self.platform_level(new):.2f} m")
        self._tp_draw(force=True)
        self.plotter.render()
        return done

    def _tp_back(self):
        if self._tp_drag is not None:
            self._tp_drag = None
            self._tp_draw(force=True)
            self.plotter.render()

    # ------------------------------------------------------------------ the terrain's outline
    def _tp_selected_terrain(self):
        """The terrain selected alone in Select, with no platform of it picked (its outline handles show), or None."""
        if getattr(self, "click_mode", None) != "select" or self._tp_sel is not None:
            return None
        mids = getattr(self, "selected_models", None) or set()
        if len(mids) != 1 or self._selected_building_ids():
            return None
        (mid,) = mids
        return self.project.model(mid) if self._tp_is_terrain(mid) else None

    def _tp_say(self, text):
        """Why an outline was refused: on the status chip and the status line."""
        self._hint(text)
        self.statusBar().showMessage(text)

    def _tp_rim(self, m):
        """The terrain's outline (its own plan points, counter-clockwise), or None; read off its rim once while its
        parts stay the same."""
        kept = self._tp_rimkept
        if (kept is None or kept[0] != m.id or len(kept[1]) != len(m.parts)
                or not all(a is b for a, b in zip(kept[1], m.parts))):
            kept = self._tp_rimkept = (m.id, list(m.parts), tp.rim(*self._tp_mesh(m)))
        return None if kept[2] is None else kept[2].copy()

    def terrain_outline(self, mid):
        """A terrain's outline as the design's plan points (n, 2), or None when its rim is too ragged to drag."""
        m = self.project.model(mid)
        C = None if m is None or not self._tp_is_terrain(mid) else self._tp_rim(m)
        return None if C is None else self._tp_rim_world(m, C)[:, :2]

    def _tp_rim_world(self, m, C, d=None) -> np.ndarray:
        """World points (n, 3) of outline *C* (the terrain's plan points) on its ground; the corner being moved at the
        height it was taken at."""
        C = np.asarray(C, float).reshape(-1, 2)
        z = self._tp_heights(m)(C)
        off = ~np.isfinite(z)
        if off.any():  # on the rim the ground may just miss: its nearest point's height
            V, _F = self._tp_mesh(m)
            near = np.argmin(((V[None, :, :2] - C[off][:, None, :]) ** 2).sum(axis=2), axis=1) if len(V) else []
            z[off] = V[near, 2] if len(V) else 0.0
        if d is not None:
            z[d["i"]] = d["zl"]
        return self._tp_world(m, np.column_stack([C, z]))

    def reshape_terrain(self, mid, outline) -> bool:
        """Give terrain *mid* the outline *outline* (the design's plan points): its grid laid again inside it, keeping
        the ground's heights, its platforms pressed in again. One undo step."""
        m = self.project.model(mid)
        if m is None or not self._tp_is_terrain(mid):
            self._tp_say("Terrain outline: that is not a terrain")
            return False
        P = np.asarray(outline, float).reshape(-1, 2)
        z = float(np.asarray(m.matrix, float)[2, 3])
        return self._tp_reshape(m, self._tp_local(m, np.column_stack([P, np.full(len(P), z)]))[:, :2])

    def _tp_reshape(self, m, C) -> bool:
        out, why = tp.outline_ok(C)
        if out is None:
            self._tp_say(f"Terrain outline: {why}; nothing changed")
            return False
        old = self._tp_rim(m)
        if old is not None and len(old) == len(out) and tp.polygon(old).equals(tp.polygon(out)):
            return False
        st = tp.get(self.project)
        plats = tp.platforms_on(st, m.id)
        left_out = tp.platforms_outside(plats, out)
        if left_out:
            self._tp_say(f"Terrain outline: {len(left_out)} platform(s) would be left outside the terrain; nothing "
                       "changed (move or remove the platform first)")
            return False
        V, F = self._tp_mesh(m)
        try:
            V2, F2, base = tp.reshape_terrain(V, F, out, plats, tp.base_of(st, m.id))
        except Exception as e:  # noqa: BLE001 - an outline the ground can't take must not stop the window
            self._tp_say(f"Terrain outline: the ground could not be laid again ({e})")
            return False
        if not len(F2):
            self._tp_say("Terrain outline: that would leave no ground")
            return False
        area = tp.polygon(out).area
        return self._tp_write(m, V2, F2, plats, base, st,
                              message=f"Terrain reshaped: {len(out)} corners, {area:,.0f} m²")

    def _tp_draw_rim(self, force=False):
        """The selected terrain's outline: white corners, a green square on each side; while a corner moves, the
        outline follows it."""
        plotter = self.plotter
        d = self._tp_drag if self._tp_drag is not None and self._tp_drag["kind"] == "tcorner" else None
        m = self.project.model(d["mid"]) if d is not None else self._tp_selected_terrain()
        C = None if m is None else (d["now"] if d is not None else self._tp_rim(m))
        key = None if C is None else (m.id, tuple(id(p) for p in m.parts), np.asarray(C).tobytes(),
                                      None if d is None else d["i"])
        if key == self._tp_rkey and not force:
            return
        was, self._tp_rkey = self._tp_rkey, key
        for name in RIM_ACTORS:
            plotter.remove_actor(name, render=False)
        if key is None:
            return
        if was is None and d is None:
            self._hint(RIM_HINT)
        W = self._tp_rim_world(m, C, d) + [0, 0, LIFT]
        n = len(W)
        look = {"pickable": False, "render": False, "reset_camera": False, "lighting": False}
        a = plotter.add_mesh(pv.PolyData(np.vstack([W, W[:1]]), lines=np.array([n + 1, *range(n + 1)])), color=WHITE,
                             line_width=2.5, name="tp_rim", **look)
        getattr(self, "_pull_line_in_front", lambda _a: None)(a)
        rest = [w for i, w in enumerate(W) if d is None or i != d["i"]]
        if rest:
            plotter.add_mesh(pv.PolyData(np.array(rest)), color=WHITE, point_size=13, name="tp_rim_corners",
                             style="points", render_points_as_spheres=True, **look)
        if d is None:
            plotter.add_mesh(pv.PolyData((W + np.roll(W, -1, axis=0)) / 2), color=GREEN, point_size=10,
                             name="tp_rim_sides", style="points", render_points_as_spheres=False, **look)
        else:
            plotter.add_mesh(pv.PolyData(W[d["i"]][None]), color=HOT, point_size=19, name="tp_rim_hot",
                             style="points", render_points_as_spheres=True, **look)

    def _tp_rim_handle_at(self, m, x, y):
        """("corner", i) or ("side", k) of terrain *m*'s outline under display point (x, y), or None; a corner wins
        a near tie."""
        C = self._tp_rim(m)
        if C is None:
            return None
        W = self._tp_rim_world(m, C) + [0, 0, LIFT]
        near = PICK_PX * self.plotter.interactor.devicePixelRatioF()
        best = None
        for kind, pts, bias in (("corner", W, 0.0), ("side", (W + np.roll(W, -1, axis=0)) / 2, 2.0)):
            for i, p in enumerate(pts):
                px, py = self._label_display(p)
                dist = max(abs(px - x), abs(py - y))
                if dist <= near and (best is None or dist + bias < best[0]):
                    best = (dist + bias, kind, i)
        return None if best is None else (best[1], best[2])

    def _tp_rim_take(self, m, h, x, y):
        """Take a corner of the outline (a side's square: a new corner there)."""
        kind, i = h
        old = self._tp_rim(m)
        C = old.copy()
        if kind == "side":
            i += 1
            C = np.insert(C, i, (old[i - 1] + old[i % len(old)]) / 2, axis=0)
        w = self._tp_rim_world(m, C)[i]
        zw, zl = float(w[2]), float(self._tp_local(m, w)[0, 2])
        self._tp_drag = {"kind": "tcorner", "i": i, "mid": m.id, "parts": list(m.parts), "old": old, "base": C,
                         "now": C.copy(), "zl": zl, "zw": zw, "press": (x, y), "moved": False, "held": False,
                         "drop": False, "added": kind == "side"}
        self._tp_draw()
        self.plotter.render()

    def _tp_rim_set(self, C, say=True) -> bool:
        """The moving outline becomes *C* when it is a simple polygon with every corner kept."""
        out, why = tp.outline_ok(C)
        if out is None:
            if say:
                self.statusBar().showMessage(f"Terrain outline: {why}")
            return False
        self._tp_drag["now"] = np.asarray(C, float)
        return True

    def _tp_rim_to(self, x, y):
        d = self._tp_drag
        m = self.project.model(d["mid"])
        if m is None:
            return
        if d["press"] is not None and abs(x - d["press"][0]) + abs(y - d["press"][1]) > 4:
            d["moved"] = True
        o, ray = self._display_ray(x, y)
        hit = ray_plane_z(o, ray, d["zw"])
        if hit is None:
            return
        xy = np.asarray(hit, float)[:2]
        step = self._snap_step()
        if step:
            xy = np.round(xy / step) * step
        C = d["base"].copy()
        C[d["i"]] = self._tp_local(m, [xy[0], xy[1], d["zw"]])[0, :2]
        if self._tp_rim_set(C):
            self.statusBar().showMessage(f"Terrain corner at {xy[0]:.2f}, {xy[1]:.2f} · "
                                         + ("click where it goes, or type x,y" if d["held"] else
                                            "let go to lay the ground again"))
        self._tp_draw()
        self.plotter.render()

    def _tp_rim_drop(self, d) -> bool:
        m = self.project.model(d["mid"])
        same = len(d["now"]) == len(d["old"]) and np.allclose(d["now"], d["old"], atol=1e-9)
        done = False if m is None or same else self._tp_reshape(m, d["now"])
        self._tp_draw(force=True)
        self.plotter.render()
        return done

    def _tp_rim_typed(self, text) -> bool:
        """``x,y`` (or ``@dx,dy``) while a corner of the outline is held: it goes exactly there."""
        d = self._tp_drag
        got = tp.parse_point(text)
        if got is None:
            return False
        m = self.project.model(d["mid"])
        if m is None:
            return False
        x, y, rel = got
        if rel:
            from_ = self._tp_world(m, [*d["base"][d["i"]], d["zl"]])[0]
            x, y = from_[0] + x, from_[1] + y
        C = d["base"].copy()
        C[d["i"]] = self._tp_local(m, [x, y, d["zw"]])[0, :2]
        self._tp_drag = None
        out, why = tp.outline_ok(C)
        if out is None:
            self._tp_say(f"Terrain outline: {why}; nothing changed")
            self._tp_draw(force=True)
            return True
        self._tp_reshape(m, C)
        self._tp_draw(force=True)
        return True

    def _tp_rim_delete(self) -> bool:
        """Delete while a corner of the outline is held: that corner goes."""
        d, self._tp_drag = self._tp_drag, None
        m = self.project.model(d["mid"])
        C = np.delete(d["base"], d["i"], axis=0)
        if m is None or d["added"]:  # a corner just added on a side: nothing to take away
            self._tp_draw(force=True)
            return True
        if len(C) < 3:
            self._tp_say("Terrain outline: a terrain needs three corners at least")
        else:
            self._tp_reshape(m, C)
        self._tp_draw(force=True)
        return True

    # ------------------------------------------------------------------ the window's hooks
    # Only hooks the window's own class leaves to its parts: what gui.MainWindow defines itself (click_at, undo,
    # delete_selection, _project_opened, _after_model_change) a part in more_tools.PARTS never sees.
    def _photo_place_press(self, x, y) -> bool:
        """The window asks this first on each press: a press on a platform's handle takes it (the view stays). In
        Select a press on the selected terrain picks the platform there; a click elsewhere on it waits for the
        selection (_model_selection_changed)."""
        d = self._tp_drag
        if d is not None and d.get("held"):  # the click that puts a picked-up corner down (on its release)
            d["drop"] = True
            return True
        if d is None and self._tp_shown():
            h = self._tp_handle_at(x, y)
            if h is not None:
                self._tp_take(h[0], h[1], x, y)
                return True
        if d is None and getattr(self, "project", None) is not None:
            m = self._tp_selected_terrain()
            h = None if m is None else self._tp_rim_handle_at(m, x, y)
            if h is not None:
                self._tp_rim_take(m, h, x, y)
                return True
        if getattr(self, "click_mode", None) == "select" and getattr(self, "project", None) is not None:
            self._tp_press = (x, y, time.monotonic())
            one = self._tp_one_terrain()
            if one is not None:
                self._tp_pick(one, x, y)
        return super()._photo_place_press(x, y)

    def _photo_place_move(self, x, y) -> bool:
        if self._tp_drag is not None:
            self._tp_to(x, y)
            return True
        pr = self._tp_press
        if pr is not None and abs(x - pr[0]) + abs(y - pr[1]) > 4:
            self._tp_press = None  # the view turns: no click
        return super()._photo_place_move(x, y)

    def _photo_place_release(self, x, y) -> bool:
        d = self._tp_drag
        if d is None:
            return super()._photo_place_release(x, y)
        self._press_pos = None
        if d["kind"] == "tcorner" and not d["held"] and abs(x - d["press"][0]) + abs(y - d["press"][1]) <= 4:
            d["held"], d["press"] = True, None  # a click on the corner: it follows the mouse until the next click
            self._hint(HELD_HINT)
            return True
        self._tp_to(x, y)
        self._tp_drop()
        return True

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._tp_drag is not None)

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._tp_back()
        if mode != MODE:
            self._tp_last = None
        if mode == MODE:
            lv = "the shape's height" if self._tp_level is None else f"{self._tp_level:g} m"
            self.statusBar().showMessage(f"Platform: level {lv}, skirt {self._tp_skirt:g} m")
        self._tp_draw()

    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        if self.click_mode != MODE:
            return False
        hit = self._model_hit(x, y)
        if hit is None or (hit.get("bid") is None and hit.get("mid") is None):
            self._hint("Platform: click a shape or a building standing on a terrain")
            return True
        if hit.get("mid") is not None and self._tp_is_terrain(hit["mid"]):
            self._hint("Platform: click the shape or the building, not the terrain (draw a shape on it first)")
            return True
        self.make_platform(hit.get("bid") if hit.get("mid") is None else None, hit.get("mid"))
        return True

    def _su_draw_typed(self, text) -> bool:
        mode = self.click_mode
        if mode not in ("select", MODE):
            return super()._su_draw_typed(text)
        d = self._tp_drag
        if d is not None and d["kind"] == "tcorner" and self._tp_rim_typed(text):
            return True
        typed = tp.parse_typed(text)
        if mode == MODE:
            if not typed:
                return super()._su_draw_typed(text)
            self._tp_defaults(typed)
            last = self._tp_last
            if last is not None and self._tp_record(last[0]) is not None and len(self.project._undo) == last[1]:
                self.change_platform(last[0], level=typed.get("level"), skirt=typed.get("skirt"))
                self._tp_last = (last[0], len(self.project._undo))
            return True
        if not typed or self._tp_record() is None:
            return super()._su_draw_typed(text)
        if self._tp_drag is not None:
            self._tp_back()
        return self._tp_change_typed(typed)

    def _tp_one_terrain(self):
        """The id of the one thing selected when it is a terrain with platforms, else None."""
        mids = getattr(self, "selected_models", None) or set()
        if len(mids) != 1 or self._selected_building_ids():
            return None
        (mid,) = mids
        return mid if self.terrain_platforms(mid) else None

    def _tp_pick(self, mid, x, y):
        """Select: the platform of terrain *mid* under display point (x, y) shows its handles (none: off a pad)."""
        hit = self._model_hit(x, y)
        pid = self._tp_platform_at(mid, hit["pos"]) if hit is not None and hit.get("mid") == mid else None
        if pid != self._tp_sel:
            self._tp_sel = pid
            self._tp_draw()
            self.plotter.render()
        if pid is not None:
            self._hint(SELECTED_HINT)

    def _tp_platform_at(self, mid, pos):
        """The platform of terrain *mid* at world point *pos* (on its pad first, else in its skirt), or None."""
        from shapely.geometry import Point

        m = self.project.model(mid)
        p = Point(*self._tp_local(m, pos)[0, :2])
        plats = self.terrain_platforms(mid)
        for test in (lambda r: tp.polygon(r["outline"]).buffer(1e-6), tp.reach):
            for rec in reversed(plats):  # the last pressed in is on top
                if test(rec).contains(p):
                    return rec["id"]
        return None

    def select_platform(self, pid) -> bool:
        """Select a platform (its terrain), so its handles show."""
        rec = self._tp_record(pid)
        if rec is None:
            return False
        self._tp_press = None
        self._set_selection(set(), {rec["terrain"]})
        self._tp_sel = rec["id"]
        self._tp_draw(force=True)
        return True

    def _model_selection_changed(self):
        """After each selection, change, undo and redo: the file's copy of the record follows, a click on a terrain
        picks the platform there, and the handles show for the selected platform only."""
        super()._model_selection_changed()
        prj = getattr(self, "project", None)
        if prj is None:
            return
        tp.sync_saved(prj)
        d = self._tp_drag
        if d is not None and d["kind"] != "tcorner" and tp.find(tp.get(prj), d["rec"]["id"]) != d["rec"]:
            self._tp_drag = None  # undone under the mouse
        elif d is not None and d["kind"] == "tcorner":
            m = prj.model(d["mid"])
            if (m is None or m.id not in (getattr(self, "selected_models", None) or set())
                    or len(m.parts) != len(d["parts"]) or not all(a is b for a, b in zip(m.parts, d["parts"]))):
                self._tp_drag = None  # the terrain changed (undone) or is no longer selected
        pr = self._tp_press
        if pr is not None and time.monotonic() - pr[2] > 2.0:
            pr = self._tp_press = None
        if pr is not None and getattr(self, "click_mode", None) == "select":
            one = self._tp_one_terrain()
            if one is not None:  # a click on a terrain with platforms: the one there, if any
                self._tp_press = None
                self._tp_pick(one, pr[0], pr[1])
        if self._tp_sel is not None:
            rec = self._tp_record()
            if rec is None or self._tp_one_terrain() != rec["terrain"]:
                self._tp_sel = None
        if hasattr(self, "_tp_remove_act"):
            self._tp_remove_act.setEnabled(self._tp_sel is not None)
        self._tp_draw()

    def _sync_model_box(self):
        """The window comes by here when a design opens (or a new one starts): the platforms its file holds are read
        before anything takes an undo step."""
        super()._sync_model_box()
        prj = getattr(self, "project", None)
        if prj is not None and prj is not self._tp_prj:
            self._tp_prj = prj
            tp.adopt(prj)
            self._tp_sel = self._tp_drag = self._tp_last = self._tp_press = None
            self._tp_draw(force=True)

    def delete_selected_label(self, *args, **kwargs):
        """The Delete key comes by here first (gui.delete_selection): a picked-up corner of a terrain's outline goes;
        else a selected label; else, with a platform selected (its terrain alone), the platform goes and the ground
        comes back."""
        d = self._tp_drag
        if d is not None and d["kind"] == "tcorner" and not args and not kwargs:
            return self._tp_rim_delete()
        if super().delete_selected_label(*args, **kwargs):
            return True
        rec = self._tp_record() if self._tp_sel is not None else None
        if rec is None or self._tp_one_terrain() != rec["terrain"]:
            return False
        self.remove_platform()
        return True  # the terrain itself stays, whatever happened

    def view_menu_at(self, x, y):
        """The right-click menu: on a corner handle of the selected terrain's outline (or of the selected platform),
        "Remove corner" comes first; anywhere else the menu is as it was."""
        self._tp_back()  # a corner picked up goes back first
        got = self._tp_corner_at(x, y)
        menu = super().view_menu_at(x, y)
        if got is not None:
            act = QtGui.QAction("Remove corner", menu)
            act.setToolTip("Take this corner away (a terrain or a platform keeps three at least)")
            act.triggered.connect(lambda *_: self._tp_remove_corner(*got))
            first = next(iter(menu.actions()), None)
            menu.insertAction(first, act)
            if first is not None:
                menu.insertSeparator(first)
        return menu

    def _tp_corner_at(self, x, y):
        """("platform", id, corner) or ("terrain", id, corner) of the corner handle under display point (x, y), the
        corner as the plan point it is (its number may change before the menu entry is chosen); None elsewhere."""
        if getattr(self, "project", None) is None:
            return None
        h = self._tp_handle_at(x, y) if self._tp_shown() else None
        if h is not None:
            return ("platform", self._tp_sel, tp.corners(self._tp_record())[h[1]]) if h[0] == "corner" else None
        m = self._tp_selected_terrain()
        h = None if m is None else self._tp_rim_handle_at(m, x, y)
        return ("terrain", m.id, self._tp_rim(m)[h[1]]) if h is not None and h[0] == "corner" else None

    def _tp_remove_corner(self, kind, ident, corner) -> bool:
        """Take a corner away from a terrain's outline or a platform's (one undo step); refusals on the status line."""
        what = "Terrain outline" if kind == "terrain" else "Platform"
        if kind == "terrain":
            m = self.project.model(ident)
            C = None if m is None else self._tp_rim(m)
        else:
            rec = self._tp_record(ident)
            C = None if rec is None else tp.corners(rec)
        at = None if C is None else np.flatnonzero(np.linalg.norm(C - np.asarray(corner, float), axis=1) < 1e-6)
        if at is None or not len(at):
            self._tp_say(f"{what}: that corner is not there any more")
            return False
        if len(C) <= 3:
            self._tp_say(f"{what}: it needs three corners at least")
            return False
        C = np.delete(C, int(at[0]), axis=0)
        if kind == "terrain":
            return self._tp_reshape(m, C)
        if tp.changed(rec, outline=C) is None:
            self._tp_say("Platform: without that corner the outline would cross itself; nothing changed")
            return False
        return self.change_platform(ident, outline=C)

    def delete_items(self, bids, mids):
        done = super().delete_items(bids, mids)
        prj = self.project
        st = tp.get(prj)
        left = tp.tidy(st, [m.id for m in prj.models])
        if left != st:  # a terrain went: its platforms go with it, in the same undo step
            tp.put(prj, left, checkpoint=False)
        return done
