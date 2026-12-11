"""The Room tool, room drawing and Wall pull in the window: a mixin of the main window.

Only while ``features.enabled("rooms")`` (postterra_sketchmapper/features.py): the Room tool (Shift+M, ☰ Tools and
Find a tool), the rooms drawn in the 3D view with their labels, Wall pull on room walls (in the Room tool and with
Push/Pull), and doors and windows from the Designs panel going into room walls. The logic of rooms lives in rooms.py,
wallpull.py and room_ops.py (ported from SketchCraft (MIT), see LICENSE-sketchcraft.txt); this file is the mouse,
the keys and the drawing.

* **Room tool**: press-drag-release, or click-click, on the ground or on the floor / roof clicked (its height). Over
  a room the box is added to it (combine); with **Alt** held it cuts a notch (subtract). While dragging, the outline
  the room would get is shown, or, in red, the box with the reason it can't be. Then type ``4,3.5``: a new room gets
  that inside size (what its label shows); added to or cut from a room, the box gets that size between wall centre
  lines.
* **Wall pull**: press on a room wall (Room tool or Push/Pull) and drag sideways. Walls joined to it follow, and the
  doors and windows in it move along. Type the exact distance after; Esc during the drag puts it back. One Undo.
* **Labels**: the name, the inside area and L × W (rectangular rooms), redrawn with the rooms on every change (undo,
  redo and open too).
* Doors and windows removed with walls that a Combine or Subtract takes away are named in the status bar.

gui.py calls in: ``_init_room_tool`` (setup), ``render_rooms`` (from render_model), ``_room_mode_changed``
(set_mode), ``_room_press`` (left press in the Room tool), ``_room_wall_press`` (Push/Pull press),
``_room_drag_to`` / ``_room_drag_end`` (drags with ``"room"`` set), ``_room_move`` (mouse move), ``_room_click``
(click_at); ui/cadtools.py calls ``_room_typed``; ui/designtools.py calls ``_room_design_click``.
"""
from __future__ import annotations

import math

import numpy as np

from .. import features
from .. import rooms as rm

ROOM_MODE = "room"
ROOM_LABEL = "Room"
ROOM_KEY = "Shift+M"
ROOM_HINT = ("Drag a box on the ground, a floor or a roof (or click two corners) for a room · over a room it is "
             "added on, Alt cuts a notch · drag a room wall sideways to pull it · then type the size (4,3.5) or "
             "distance · type one number first (3) to draw the next rooms at that height · Esc cancels")
ROOM_COLOUR = "#e9e4da"
WALL_TOP_COLOUR = "#6f675c"  # the wall tops, darker than the floors: the walls read from straight above
PREVIEW_OK = "#00e5ff"
PREVIEW_BAD = "#e53935"
CLICK_PIXELS = 4  # a press and release closer than this is a click, not a drag


def alt_held() -> bool:
    """Alt held now (Subtract). Tests replace this."""
    from PySide6 import QtWidgets
    from PySide6.QtCore import Qt

    return bool(QtWidgets.QApplication.queryKeyboardModifiers() & Qt.AltModifier)


def _first_upper(text: str) -> str:
    text = str(text)
    return text[:1].upper() + text[1:]


class RoomTools:
    # ------------------------------------------------------------------ setup
    def _init_room_tool(self):
        self._room_names = []  # actors in the view: the rooms' mesh and labels
        self._room_mesh_cache = (None, None)
        self._room_first = None  # click-click: (first corner xy, height)
        self._room_hover = None  # the mouse's point while the first corner waits
        self._room_last = None  # the last room made or wall pulled, for a typed exact value
        self.room_preview = None  # {"ok", "text", "colour"} of the preview shown, None without one
        self.room_label_texts = []  # the label texts drawn (tests read them)
        self.room_action = None
        self._room_height = None  # a typed height the next rooms stand at (None: as clicked)
        self.selected_rooms = set()  # ids of selected rooms; the Sheets window reads it (Select can't pick rooms yet)
        if not features.enabled("rooms"):
            return
        try:  # rooms on drawing sheets; never stops the window opening (room_sheets.start logs its own errors)
            from ..room_sheets import start as _room_sheets_start

            _room_sheets_start()
        except Exception as e:
            import sys

            print(f"PostTerra: rooms could not be added to drawing sheets: {e!r}", file=sys.stderr)
        from PySide6 import QtGui

        from .. import gui as _gui

        _gui.STEP_HINTS[ROOM_MODE] = ROOM_HINT
        self.tool_labels = dict(getattr(self, "tool_labels", {}), **{ROOM_MODE: ROOM_LABEL})
        act = QtGui.QAction(ROOM_LABEL, self, checkable=True, toolTip=f"{ROOM_LABEL} ({ROOM_KEY}) · {ROOM_HINT}")
        seq = QtGui.QKeySequence(ROOM_KEY)
        taken = any(seq in a.shortcuts() for a in list(self.actions()) + list(self.tool_actions.values()))
        if not taken:
            act.setShortcut(seq)
            self.addAction(act)
        act.triggered.connect(lambda _=False: self._tool_chosen(ROOM_MODE))
        group = self.tool_actions["select"].actionGroup()
        if group is not None:
            group.addAction(act)
        self.tool_actions[ROOM_MODE] = act
        self.room_action = act
        menus = {a.menu().title().replace("&", ""): a.menu() for a in self.main_menu.actions() if a.menu()}
        tools = menus.get("Tools")
        if tools is not None:  # right after Roof, else at the end
            acts = tools.actions()
            roof = self.tool_actions.get("roof")
            i = acts.index(roof) if roof in acts else -1
            if 0 <= i < len(acts) - 1:
                tools.insertAction(acts[i + 1], act)
            else:
                tools.addAction(act)

    def _rooms_on(self) -> bool:
        return features.enabled("rooms")

    # ------------------------------------------------------------------ layers
    def _room_layer(self, name):
        return next((x for x in self.project.layers if x.name == name), None)

    def _room_shown(self, room) -> bool:
        lay = self._room_layer(room.layer)
        return lay is None or bool(lay.visible)

    def _room_editable(self, room) -> bool:
        lay = self._room_layer(room.layer)
        return self._room_shown(room) and not (lay is not None and lay.locked)

    def shown_rooms(self) -> list:
        return [r for r in self.project.rooms if self._room_shown(r)]

    # ------------------------------------------------------------------ drawing
    def _rooms_mesh_now(self, rooms):
        from .. import room_ops

        prj = self.project
        designs = room_ops.wall_designs(prj)
        key = (tuple(rooms), tuple((g.id, k, np.asarray(g.matrix, float).tobytes(), repr(sorted(v.items())))
                                   for g, k, v in designs))
        cache = getattr(self, "_room_mesh_cache", (None, None))
        if cache[0] == key:
            return cache[1]
        mesh = room_ops.rooms_mesh(prj, rooms) if rooms else None
        self._room_mesh_cache = (key, mesh)
        return mesh

    @staticmethod
    def _room_coloured(mesh, rooms):
        """A copy of *mesh* with a cell colour "room_rgb": the wall tops darker than everything else."""
        import shapely
        from PySide6 import QtGui

        def rgb(name):
            c = QtGui.QColor(name)
            return np.array([c.red(), c.green(), c.blue()], np.uint8)

        mesh = mesh.copy()
        n = mesh.compute_normals(cell_normals=True, point_normals=False, auto_orient_normals=False,
                                 split_vertices=False)["Normals"]
        centres = mesh.cell_centers().points
        top = np.zeros(mesh.n_cells, bool)
        up = n[:, 2] > 0.9
        for r in rooms:
            z = r.base_z + r.height
            near = up & (np.abs(centres[:, 2] - z) < 1e-4)
            if near.any():
                band = rm.wall_band(r)
                top[near] |= shapely.contains_xy(band.buffer(1e-6), centres[near, 0], centres[near, 1])
        colours = np.tile(rgb(ROOM_COLOUR), (mesh.n_cells, 1))
        colours[top] = rgb(WALL_TOP_COLOUR)
        mesh.cell_data["room_rgb"] = colours
        return mesh

    def render_rooms(self, render=True):
        """The rooms on shown layers (walls with their doors and windows cut through, floors) and their labels."""
        pl = self.plotter
        for name in getattr(self, "_room_names", []):
            pl.remove_actor(name, render=False)
        self._room_names = names = []
        self.room_label_texts = []
        if not features.enabled("rooms") or not getattr(self.project, "rooms", None):
            if render:
                pl.render()
            return
        rooms = self.shown_rooms()
        try:
            mesh = self._rooms_mesh_now(rooms)
        except Exception as e:  # a room the solid code can't make must not stop the rest of the view
            mesh = None
            self.statusBar().showMessage(f"The rooms could not be drawn: {e}")
        if mesh is not None and mesh.n_points:
            try:
                mesh = self._room_coloured(mesh, rooms)
                pl.add_mesh(mesh, scalars="room_rgb", rgb=True, name="rooms_mesh", pickable=False,
                            reset_camera=False, smooth_shading=False, render=False)
            except Exception:  # plain, as before
                pl.add_mesh(mesh, color=ROOM_COLOUR, name="rooms_mesh", pickable=False, reset_camera=False,
                            smooth_shading=False, render=False)
            names.append("rooms_mesh")
        if rooms:
            pts, texts = [], []
            for r in rooms:
                try:  # a room whose label can't be worked out goes without one; the view still draws
                    name, area, size = rm.labels(r)
                    p = rm.label_point(r)
                except Exception:
                    continue
                pts.append((p[0], p[1], r.base_z + 0.1))
                texts.append("\n".join(t for t in (name, area, size) if t))
            self.room_label_texts = list(texts)
            if texts:
                try:
                    pl.add_point_labels(np.asarray(pts, float), texts, name="rooms_labels", font_size=12,
                                        text_color="black", shape_color="white", shape_opacity=0.75,
                                        show_points=False, always_visible=True, reset_camera=False, render=False)
                    names.append("rooms_labels")
                except Exception as e:
                    self.statusBar().showMessage(f"The room labels could not be drawn: {e}")
        if render:
            pl.render()

    # ------------------------------------------------------------------ the preview
    def _room_clear_preview(self):
        for name in ("room_preview", "room_preview_label"):
            self.plotter.remove_actor(name, render=False)
        self.room_preview = None

    def _room_angle(self) -> float:
        return float((self.project.axes or {}).get("angle", 0.0) or 0.0)

    def _room_box(self, a, b, z) -> np.ndarray:
        """The dragged box's corners in the world (closed), at height *z*."""
        ang = self._room_angle()
        fa, fb = rm.to_frame(a, ang), rm.to_frame(b, ang)
        x0, x1 = sorted((fa[0], fb[0]))
        y0, y1 = sorted((fa[1], fb[1]))
        pts = [rm.from_frame(p, ang) for p in ((x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0))]
        return np.array([(p[0], p[1], z) for p in pts], float)

    def _room_mode_now(self) -> str:
        return "subtract" if alt_held() else "combine"

    def _room_show_preview(self, a, b, z):
        """The outline the room would get, or the box in red with the reason it can't be."""
        import pyvista as pv

        mode = self._room_mode_now()
        try:
            from .. import room_ops

            plan = room_ops.plan_room(self.project, a, b, mode, z, rm.DEFAULT_THICKNESS, self._room_angle())
        except rm.RoomError as e:
            ok, text = False, _first_upper(e)
            line = self._room_box(a, b, z + 0.05)
        else:
            ok = True
            name, area, size = rm.labels(plan.room)
            verb = {"new": "New", "combine": "Add to", "subtract": "Cut out of"}[plan.mode]
            text = f"{verb} {name} · {area}" + (f" · {size}" if size else "")
            w = plan.room.world_outline()
            line = np.array([(p[0], p[1], z + 0.05) for p in w + w[:1]], float)
        colour = PREVIEW_OK if ok else PREVIEW_BAD
        n = len(line)
        mesh = pv.PolyData(line, lines=np.concatenate([[n], np.arange(n)]))
        self.plotter.add_mesh(mesh, color=colour, line_width=3, pickable=False, name="room_preview",
                              reset_camera=False, lighting=False, render=False)
        at = line[:-1].mean(axis=0) + [0.0, 0.0, 0.1]
        self.plotter.add_point_labels(np.asarray([at]), [text], name="room_preview_label", font_size=13,
                                      text_color="white", shape_color=colour, shape_opacity=0.85, show_points=False,
                                      always_visible=True, reset_camera=False, render=False)
        self.room_preview = {"ok": ok, "text": text, "colour": colour, "mode": mode}
        self.statusBar().showMessage(text if ok else f"Can't make that room: {text}")
        self.plotter.render()

    # ------------------------------------------------------------------ where the mouse is
    def _room_ray(self, x, y):
        o, d = self._display_ray(x, y)
        return np.asarray(o, float), np.asarray(d, float)

    def _room_on_plane(self, x, y, z):
        from ..modeling import ray_plane_z

        o, d = self._room_ray(x, y)
        p = ray_plane_z(o, d, z)
        if p is None:
            return None
        snap = getattr(self, "_snap_xy", None)
        xy = np.asarray(snap(p[:2]) if snap is not None else p[:2], float)
        return (float(xy[0]), float(xy[1]))

    def _room_surface_t(self, x, y, o):
        """How far along the ray the nearest building or model face under the mouse is (inf: none)."""
        if not getattr(self, "model_actors", None):
            return math.inf, None
        try:
            hit = self._surface_hit(x, y)
        except Exception:
            hit = None
        if hit is None:
            return math.inf, None
        return float(np.linalg.norm(np.asarray(hit[0], float) - o)), hit

    def _room_floor_hit(self, o, d):
        """(t, height) of the nearest shown room floor the ray meets, or None."""
        from shapely.geometry import Point, Polygon

        best = None
        if abs(d[2]) < 1e-12:
            return None
        for r in self.shown_rooms():
            t = (r.base_z - o[2]) / d[2]
            if t <= 0 or (best is not None and t >= best[0]):
                continue
            p = o + t * d
            if Polygon(r.world_inside()).buffer(1e-9).contains(Point(p[0], p[1])):
                best = (float(t), float(r.base_z), r.id)
        return best

    def _room_base_at(self, x, y) -> float:
        """The height a room drawn from (x, y) stands at: the room floor, roof or flat face clicked, else the
        ground."""
        if getattr(self, "_room_height", None) is not None:  # typed: the next rooms stand there
            return float(self._room_height)
        o, d = self._room_ray(x, y)
        ground = float(self.project.ground_z()) if hasattr(self.project, "ground_z") else 0.0
        cands = []
        floor = self._room_floor_hit(o, d)
        if floor is not None:
            cands.append(floor[:2])
        t, hit = self._room_surface_t(x, y, o)
        if hit is not None and float(np.asarray(hit[1], float)[2]) > 0.7:
            cands.append((t, float(np.asarray(hit[0], float)[2])))
        return min(cands)[1] if cands else ground

    def room_wall_at(self, o, d, editable=True):
        """(t along the ray, room id, wall index, world point) of the nearest room wall the ray meets, or None."""
        o, d = np.asarray(o, float), np.asarray(d, float)
        best = None
        for r in self.project.rooms:
            if not (self._room_editable(r) if editable else self._room_shown(r)):
                continue
            h = r.thickness / 2.0
            z0, z1 = r.base_z, r.base_z + r.height
            for i in range(len(r.outline)):
                a, b = (np.asarray(p, float) for p in r.wall_segment(i))
                length = float(np.linalg.norm(b - a))
                if length < 1e-9:
                    continue
                u = (b - a) / length
                n = np.array([u[1], -u[0]])  # outward (the outline is counter-clockwise)
                hits = []
                dn = float(d[:2] @ n)
                if abs(dn) > 1e-12:
                    for off in (h, -h):  # the outside and inside faces
                        t = float(((a + n * off) - o[:2]) @ n) / dn
                        hits.append(t)
                if abs(d[2]) > 1e-12:
                    hits.append((z1 - o[2]) / d[2])  # the top of the wall
                for t in hits:
                    if t <= 0 or (best is not None and t >= best[0]):
                        continue
                    p = o + t * d
                    s, w = float((p[:2] - a) @ u), float((p[:2] - a) @ n)
                    if -h - 1e-6 <= s <= length + h + 1e-6 and abs(w) <= h + 1e-6 and z0 - 1e-6 <= p[2] <= z1 + 1e-6:
                        best = (float(t), r.id, i, p)
        if best is None:
            return None
        floor = self._room_floor_hit(o, d)
        if floor is not None and floor[0] < best[0] - 1e-6:  # a floor in front of it
            return None
        return best

    def _room_wall_under(self, x, y):
        """The room wall under the mouse when nothing else is in front of it: (room id, wall index, point)."""
        if not features.enabled("rooms") or not getattr(self.project, "rooms", None):
            return None
        o, d = self._room_ray(x, y)
        hit = self.room_wall_at(o, d)
        if hit is None:
            return None
        t, _surface = self._room_surface_t(x, y, o)
        if t < hit[0] - 0.01:
            return None
        return hit[1], hit[2], hit[3]

    # ------------------------------------------------------------------ mouse: press, move, release
    def _room_press(self, x, y) -> bool:
        """A left press in the Room tool: on a room wall a Wall pull, else a room's box (or its corner)."""
        if self.click_mode != ROOM_MODE or not features.enabled("rooms"):
            return False
        if self._room_first is None:
            wall = self._room_wall_under(x, y)
            if wall is not None:
                return self._room_wall_begin(*wall)
        if self._room_first is not None:
            a, z = self._room_first
        else:
            z = self._room_base_at(x, y)
            a = self._room_on_plane(x, y, z)
            if a is None:
                return False
        self._drag = {"room": True, "kind": "roombox", "a": a, "z": z, "press": (x, y), "xy": None, "b": None}
        return True

    def _room_wall_press(self, x, y) -> bool:
        """A Push/Pull press: on a room wall, a Wall pull."""
        wall = self._room_wall_under(x, y)
        return wall is not None and self._room_wall_begin(*wall)

    def _room_wall_begin(self, rid, edge, pos) -> bool:
        from .. import wallpull

        prj = self.project
        try:
            plan = wallpull.pull_plan(prj.rooms, rid, edge)
        except rm.RoomError as e:
            self._hint(_first_upper(e))
            return False
        base = prj.room_pose()
        self._drag = {"room": True, "kind": "roomwall", "rid": int(rid), "edge": int(edge),
                      "pos": np.asarray(pos, float), "dir": np.array([plan.normal[0], plan.normal[1], 0.0]),
                      "base": base, "t": 0.0, "saved": None}  # no undo step until the wall really moves
        name = rm.find(prj.rooms, rid).name
        self.statusBar().showMessage(f"Pulling a wall of {name} · drag sideways, Esc puts it back")
        return True

    def _room_checkpoint(self, d):
        """The Wall pull's undo step, made at its first real move; what the history was is kept to take it back."""
        prj = self.project
        if d.get("saved") is None:
            d["saved"] = (list(prj._undo), list(prj._redo), prj._rev)
            prj.checkpoint()

    def _room_uncheckpoint(self, d):
        """Take the Wall pull's undo step back: undo, redo and the unsaved mark as they were before the press."""
        saved, d["saved"] = d.get("saved"), None
        if saved is not None:
            prj = self.project
            prj._undo[:], prj._redo[:] = saved[0], saved[1]
            prj._rev = saved[2]

    def _room_cancel_pull(self, d):
        self._room_put_back(d)
        self._room_uncheckpoint(d)
        d["t"] = 0.0
        self._room_redraw(d)

    def _room_put_back(self, d):
        """A Wall pull under way, undone: the rooms and the doors and windows as they were at the press."""
        from .. import room_ops

        prj = self.project
        base = d["base"]
        prj.rooms = list(base["rooms"])
        for k, v in base.items():
            if isinstance(k, tuple) and k and k[0] == "pull":
                room_ops.move_groups(prj, v[1], (0.0, 0.0, 0.0))

    def _room_drag_to(self, x, y):
        d = self._drag
        if d["kind"] == "roombox":
            d["xy"] = (x, y)
            b = self._room_on_plane(x, y, d["z"])
            if b is None:
                return
            d["b"] = b
            self._room_show_preview(d["a"], b, d["z"])
            return
        from ..modeling import line_ray_param

        o, ray = self._room_ray(x, y)
        step = self._snap_step() if hasattr(self, "_snap_step") else 0.0
        t = line_ray_param(d["pos"], d["dir"], o, ray)
        if step:
            t = round(t / step) * step
        prj = self.project
        if abs(t) < 1e-9:
            self._room_put_back(d)
            d["t"] = 0.0
            msg = "Wall where it was"
        else:
            fresh = d.get("saved") is None
            self._room_checkpoint(d)
            try:
                prj.pull_room_wall(d["rid"], d["edge"], t, checkpoint=False, base=d["base"])
            except rm.RoomError as e:
                if fresh:  # refused before anything moved: no undo step
                    self._room_uncheckpoint(d)
                text = f"Can't pull it {abs(t):.2f} m: {e}"
                self.statusBar().showMessage(text)
                self._hint(text)
                return
            d["t"] = t
            msg = f"Wall pulled {'out' if t > 0 else 'in'} {abs(t):.2f} m · type an exact distance after"
        self._room_redraw(d)
        self.statusBar().showMessage(msg)

    def _room_redraw(self, d):
        """During a Wall pull: the rooms, and the models too when doors or windows move with the wall."""
        moved = any(v[0] for k, v in d["base"].items() if isinstance(k, tuple) and k and k[0] == "pull")
        if moved:
            self.render_model()  # calls render_rooms
        else:
            self.render_rooms()

    def _room_drag_end(self, d):
        prj = self.project
        if d["kind"] == "roomwall":
            if not d["t"]:  # pressed and let go without pulling: nothing changed, no undo step
                self._room_cancel_pull(d)
                return
            self._after_model_change()
            self._room_last = {"kind": "wall", "rid": d["rid"], "edge": d["edge"], "base": d["base"],
                               "sign": 1.0 if d["t"] > 0 else -1.0, **self._room_mark()}
            name = rm.find(prj.rooms, d["rid"]).name
            msg = f"Wall of {name} pulled {'out' if d['t'] > 0 else 'in'} {abs(d['t']):.2f} m"
            self._room_prompt("Type the exact distance")
            self.statusBar().showMessage(msg + " · type an exact distance · Ctrl+Z to undo")
            return
        press, xy = d["press"], d["xy"]
        moved = xy is not None and abs(xy[0] - press[0]) + abs(xy[1] - press[1]) > CLICK_PIXELS
        if not moved:  # a click: the first corner, or the opposite corner of click-click
            if self._room_first is None:
                self._room_first = (d["a"], d["z"])
                self._hint("Click the opposite corner, or type the inside size like 4,3.5 · Alt cuts a notch · "
                           "Esc cancels")
                return
            b = self._room_on_plane(*press, d["z"])
        else:
            b = d["b"]
        self._room_first = self._room_hover = None
        self._room_clear_preview()
        if b is None:
            self.plotter.render()
            return
        self._room_make(d["a"], b, d["z"])

    def _room_move(self, x, y):
        """The mouse moving (no button): with the first corner clicked, the preview follows."""
        if self.click_mode != ROOM_MODE or self._room_first is None or self._drag is not None:
            return
        a, z = self._room_first
        b = self._room_on_plane(x, y, z)
        if b is None:
            return
        self._room_hover = b
        self._room_show_preview(a, b, z)

    def _room_click(self, x, y, ctrl=False) -> bool:
        """click_at in the Room tool (a press that started nothing: off the ground)."""
        return False

    def _room_mode_changed(self, mode):
        """set_mode: another tool or Esc drops what the Room tool was doing; a Wall pull under way is put back."""
        d = getattr(self, "_drag", None)
        if d is not None and d.get("room"):
            self._drag = None
            if d["kind"] == "roomwall":
                self._room_cancel_pull(d)  # nothing changed: no undo step, redo and the unsaved mark kept
                self._press_pos = None  # the release that follows is no click
                self.statusBar().showMessage("Wall pull cancelled: the wall is back where it was")
        if getattr(self, "plotter", None) is not None and hasattr(self, "_room_first"):
            had = self.room_preview is not None
            self._room_clear_preview()
            if had:
                self.plotter.render()
        self._room_first = self._room_hover = None
        self._room_last = None
        if mode == ROOM_MODE and getattr(self, "_room_height", None) is not None:
            self._hint(f"{ROOM_HINT} · rooms at {self._room_height:.2f} m")

    # ------------------------------------------------------------------ making the room
    def _room_make(self, a, b, z, mode=None) -> bool:
        prj = self.project
        mode = mode or self._room_mode_now()
        before = {r.id for r in prj.rooms}
        try:
            room, removed = prj.add_room(a, b, mode, base_z=z)
        except rm.RoomError as e:
            text = f"Can't make that room: {e}"
            self._hint(text)
            self.statusBar().showMessage(text)
            return False
        new = room.id not in before
        self._after_model_change()
        name, area, size = rm.labels(room)
        if new:
            msg = f"{name} made: {area}" + (f", {size} m" if size else "")
        elif mode == "subtract":
            msg = f"Cut out of {name}: now {area}"
        else:
            msg = f"Added to {name}: now {area}"
        if removed:
            msg += f" · removed with the walls that are gone: {', '.join(removed)}"
        self._room_last = {"kind": "box", "a": tuple(a), "b": tuple(b), "z": float(z), "mode": mode, "new": new,
                           "thickness": room.thickness, **self._room_mark()}
        self._room_prompt("Type the inside size (4,3.5)" if new else "Type the box size (4,3.5)")
        self.statusBar().showMessage(msg + " · Ctrl+Z to undo")
        self._hint(msg)
        return True

    def _room_mark(self) -> dict:
        """Which state the project is in right after a room action: its undo step (by identity) and revision."""
        prj = self.project
        return {"state": prj._undo[-1] if prj._undo else None, "rev": prj._rev}

    def _room_mark_holds(self, last) -> bool:
        """The project is still exactly as the room action left it (no undo, redo or other change since)."""
        prj = self.project
        return (last.get("state") is not None and bool(prj._undo) and prj._undo[-1] is last["state"]
                and prj._rev == last.get("rev"))

    def _room_prompt(self, text):
        bar = getattr(self, "cmd_bar", None)
        if bar is not None and hasattr(bar, "set_prompt"):
            bar.set_prompt(text)

    def _room_log(self, text):
        bar = getattr(self, "cmd_bar", None)
        if bar is not None and hasattr(bar, "log"):
            bar.log(text)
        self.statusBar().showMessage(text)

    # ------------------------------------------------------------------ typed exact values
    @staticmethod
    def _room_sizes(text):
        from .. import cad
        from ..cad import CadInputError

        parts = [p for p in str(text).replace(";", ",").split(",")]
        if len(parts) != 2 or not all(p.strip() for p in parts):
            return None
        try:
            w, h = (cad.parse_length(p.strip()) for p in parts)
        except CadInputError:
            return None
        return float(w), float(h)

    def _room_far_corner(self, a, toward, w, h, extra):
        """The corner *w* × *h* (+ *extra* each way) from *a*, on the side of *toward*, in the drawing axes."""
        ang = self._room_angle()
        fa = rm.to_frame(a, ang)
        ft = rm.to_frame(toward, ang) if toward is not None else (fa[0] + 1.0, fa[1] + 1.0)
        sx = 1.0 if ft[0] >= fa[0] else -1.0
        sy = 1.0 if ft[1] >= fa[1] else -1.0
        return rm.from_frame((fa[0] + sx * (w + extra), fa[1] + sy * (h + extra)), ang)

    def _room_typed(self, text) -> bool:
        """A size typed in the command line for the room being drawn or just made, or a distance for the wall just
        pulled. False when it isn't for the Room tool."""
        if not text or not features.enabled("rooms"):
            return False
        prj = self.project
        if self.click_mode == ROOM_MODE and self._room_first is not None:
            sizes = self._room_sizes(text)
            if sizes is None:
                return False
            a, z = self._room_first
            if min(sizes) <= 0:
                self._room_log("Type two sizes more than 0, like 4,3.5")
                return True
            mode = self._room_mode_now()
            b = self._room_far_corner(a, self._room_hover, *sizes, rm.DEFAULT_THICKNESS)
            try:  # over a room, the typed sizes are the box's (wall centre lines), as for a typed size after
                from .. import room_ops

                plan = room_ops.plan_room(prj, a, b, mode, z, rm.DEFAULT_THICKNESS, self._room_angle())
                if plan.mode != "new":
                    b = self._room_far_corner(a, self._room_hover, *sizes, 0.0)
            except rm.RoomError:
                pass
            self._room_first = self._room_hover = None
            self._room_clear_preview()
            self._room_make(a, b, z, mode)
            return True
        last = self._room_last
        valid = last is not None and self._room_mark_holds(last)
        if self.click_mode == ROOM_MODE and "," not in text and ";" not in text and not (
                valid and last["kind"] == "wall"):  # one number before the first corner: the rooms' height
            from .. import cad
            from ..cad import CadInputError

            try:
                h = cad.parse_length(text)
            except CadInputError:
                return False
            self._room_height = float(h)
            msg = f"Rooms at {h:.2f} m"
            self._room_log(msg + " · draw the next rooms, or type another height")
            self._hint(f"{ROOM_HINT} · rooms at {h:.2f} m")
            return True
        if not valid:
            self._room_last = None
            return False
        if last["kind"] == "wall":
            from .. import cad
            from ..cad import CadInputError

            try:
                value = cad.parse_length(text)
            except CadInputError:
                return False
            value *= last["sign"]
            try:
                prj.pull_room_wall(last["rid"], last["edge"], value, checkpoint=False, base=last["base"])
            except rm.RoomError as e:
                self._room_log(f"Can't pull it {abs(value):.2f} m: {e}")
                return True
            self._after_model_change()
            last.update(self._room_mark())
            self._room_log(f"Wall pulled {'out' if value > 0 else 'in'} exactly {abs(value):.2f} m (Ctrl+Z to undo)")
            return True
        sizes = self._room_sizes(text)
        if sizes is None:
            return False
        if min(sizes) <= 0:
            self._room_log("Type two sizes more than 0, like 4,3.5")
            return True
        extra = last["thickness"] if last["new"] else 0.0
        b = self._room_far_corner(last["a"], last["b"], *sizes, extra)
        if not prj.undo():  # the room as dragged goes; the exact one takes its place (still one undo step)
            return False
        try:
            room, removed = prj.add_room(last["a"], b, last["mode"], base_z=last["z"])
        except rm.RoomError as e:
            prj.redo()
            last.update(self._room_mark())  # the room as dragged is back: a new size can still be typed
            self._room_log(f"Can't make it {sizes[0]:g} × {sizes[1]:g}: {e}")
            return True
        self._after_model_change()
        last.update(b=tuple(b), thickness=room.thickness, **self._room_mark())
        name, area, size = rm.labels(room)
        msg = f"{name} made exactly {sizes[0]:g} × {sizes[1]:g}: {area}" + (f", {size} m" if size else "")
        if removed:
            msg += f" · removed with the walls that are gone: {', '.join(removed)}"
        self._room_log(msg + " (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ Eraser
    def room_under(self, x, y):
        """The editable room whose wall or floor is under the mouse with nothing in front of it, or None."""
        if not features.enabled("rooms") or not getattr(self.project, "rooms", None):
            return None
        o, d = self._room_ray(x, y)
        cands = []
        wall = self.room_wall_at(o, d)
        if wall is not None:
            cands.append((wall[0], wall[1], True))
        floor = self._room_floor_hit(o, d)
        if floor is not None:
            cands.append((floor[0], floor[2], False))
        if not cands:
            return None
        t, rid, on_wall = min(cands)
        room = rm.find(self.project.rooms, rid)
        # a wall: a door or window standing in it (within its thickness) comes first; a floor: only what is clearly
        # in front of it (a roof the room stands on is level with its floor: the room wins)
        allowance = room.thickness + 0.01 if on_wall else -0.01
        if self._room_surface_t(x, y, o)[0] < t + allowance:
            return None
        return room if self._room_editable(room) else None

    def delete_room(self, rid) -> tuple:
        """Delete room *rid* with the doors and windows standing only in its walls (one undo step). Returns the
        names of the doors and windows deleted."""
        from .. import room_ops

        prj = self.project
        room = rm.find(prj.rooms, rid)
        rest = [r for r in prj.rooms if r.id != room.id]
        theirs = set()
        for r in rest:  # a door in a wall shared with another room stays: that room's wall stays
            theirs |= set(room_ops.room_openings(prj, r))
        gone = room_ops.deletable_groups(prj, [g for g in room_ops.room_openings(prj, room) if g not in theirs])
        names = tuple(prj.group_label(g) for g in gone)
        prj.checkpoint()
        prj.rooms = rest
        if gone:
            room_ops._delete_groups(prj, gone)
        return names

    def _room_erase_click(self, x, y) -> bool:
        """The Eraser on a room: it goes, with its doors and windows."""
        room = self.room_under(x, y)
        if room is None:
            return False
        names = self.delete_room(room.id)
        self._after_model_change()
        msg = f"{room.name} deleted" + (f" with {', '.join(names)}" if names else "") + " · Ctrl+Z to undo"
        self.statusBar().showMessage(msg)
        self._hint(msg)
        return True

    # ------------------------------------------------------------------ doors and windows in room walls
    def _room_design_click(self, d, values, x, y, ctrl=False):
        """The Designs panel's door or window clicked onto a room wall: it goes into that wall (room_ops), its
        middle where clicked. None when the click isn't on a room wall (a building's wall then)."""
        if d.place != "wall":
            return None
        wall = self._room_wall_under(x, y)
        if wall is None:
            return None
        from .. import room_ops

        rid, edge, pos = wall
        prj = self.project
        room = rm.find(prj.rooms, rid)
        a, b = (np.asarray(p, float) for p in room.wall_segment(edge))
        length = float(np.linalg.norm(b - a))
        at = float(np.clip((np.asarray(pos, float)[:2] - a) @ ((b - a) / length), 0.0, length))
        tx = self._design_textured() if hasattr(self, "_design_textured") else True
        try:
            group, _model = room_ops.place_in_room_wall(prj, d.key, rid, edge, at, values, textured=tx)
        except ValueError as e:
            self._hint(str(e))
            return False
        if not ctrl:
            self.set_mode("select")
            self._design_key = None
        self._after_model_change()
        if hasattr(self, "select_group"):
            self.select_group(group.id)
        self._hint(f"{d.name} put in a wall of {room.name} · Ctrl+Z takes it back"
                   + (" · click to place another" if ctrl else ""))
        return True
