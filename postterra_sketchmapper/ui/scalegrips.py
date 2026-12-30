"""Scale grips in the 3D view, as SketchUp's (docs/superpowers/specs/2026-12-14-scale-stretch-design.md).

With the Scale tool, the selection (or, with nothing selected, what the mouse is on: a building, a model, a group or
a room) shows its box with green grips: 8 corners, 12 edge middles and 6 face middles (a room: its 8 plan grips and
its top, in its own axes). Pressing a grip and moving stretches it: a face grip one way, an edge grip two ways, a
corner grip every way keeping proportions; Ctrl holds the middle still instead of the opposite side, Shift turns
keeping proportions on or off. Drag and let go, or click, move and click again. A value typed during or right after
(2, 2,1.5, 2,1,1 or 9m) makes it exact; Esc puts it back. One undo step. A press away from the grips is the old
Scale (evenly, from the middle or a corner: gui._begin_item_drag).

The pure logic (grips, factors, typed values, stretching) is in stretch.py; this mixin only takes the mouse.
"""
from __future__ import annotations

import numpy as np
import pyvista as pv
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from .. import opening_fit, overlap
from .. import rooms as rm
from .. import stretch as sg
from .redraw import one_redraw

MODE = "scalebld"
PRIORITY = 27.0  # before the Cut pencil (26), Walk (25), the camera (20) and the tools (10)
PICK_PX = 10.0  # a press this near a grip takes it
ON_LABEL_PX = 5.0  # ... on a size label, only this near (a click on the label types its size)
MOVED_PX = 4.0  # a press and release this near each other is a click (click-move-click)
GRIP_RGB, HOT_RGB, BOX_COLOR = (46, 204, 64), (255, 59, 48), "#f5c400"
HINT = ("Scale: drag a green grip to stretch · Ctrl: about the middle · Shift: keep proportions · then type 2 or "
        "2,1,1 · press elsewhere to resize evenly")
_ROOM_KEYS = [g.key for g in sg.grips((0, 0, 0), (1, 1, 1)) if g.key[2] == 0] + [(0, 0, 1)]
_BOX_EDGES = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7), (0, 4), (1, 5), (2, 6), (3, 7)]


class _Frame:
    """The box's own axes: the world's, those of a building turned from them (*turn*, degrees), or a room's (turned
    about its origin, z as it is)."""

    def __init__(self, room=None, turn: float = 0.0):
        self.room, self.turn = room, float(turn)

    def world(self, pts) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, float))
        if self.room is None:
            return pts @ sg.turned(self.turn)[:3, :3].T if self.turn else pts
        xy = np.asarray(self.room.to_world([tuple(p[:2]) for p in pts]), float)
        return np.column_stack([xy, pts[:, 2]])

    def local(self, pts) -> np.ndarray:
        pts = np.atleast_2d(np.asarray(pts, float))
        if self.room is None:
            return pts @ sg.turned(-self.turn)[:3, :3].T if self.turn else pts
        xy = np.asarray(self.room.from_world([tuple(p[:2]) for p in pts]), float)
        return np.column_stack([xy, pts[:, 2]])

    def ray(self, o, d):
        o, d = np.asarray(o, float), np.asarray(d, float)
        a, b = self.local([o, o + d])
        return a, b - a


class ScaleGrips:
    def _init_scale_grips(self):
        self._grip = None  # the stretch under way: {"key", "lo", "hi", "base", "frame", ...}
        self._grip_target = None  # ("items", bids, mids) or ("room", room id): what the grips are on
        self._grip_list = []  # [(key, world point)] shown
        self._grip_box = None  # (lo, hi, frame, pad) of the grips shown
        self._grip_hot = None  # the key of the grip under the mouse
        self._grip_last = None  # the stretch just done, for a value typed after it
        self._grip_eat_release = False
        self._grip_sig = None
        iren = getattr(getattr(self.plotter, "iren", None), "interactor", None)
        self._grip_obs = {}
        if iren is not None:
            self._grip_obs = {
                "press": iren.AddObserver("LeftButtonPressEvent", self._grip_vtk_press, PRIORITY),
                "move": iren.AddObserver("MouseMoveEvent", self._grip_vtk_move, PRIORITY),
                "release": iren.AddObserver("LeftButtonReleaseEvent", self._grip_vtk_release, PRIORITY),
            }

    # ---- the view: rays, screen points, keys (tests put their own in)
    def _grip_ray(self, x, y):
        return self._display_ray(x, y)

    def _grip_screen(self, p):
        ren = self.plotter.renderer
        ren.SetWorldPoint(float(p[0]), float(p[1]), float(p[2]), 1.0)
        ren.WorldToDisplay()
        return ren.GetDisplayPoint()

    def _grip_keys(self):
        mods = QtWidgets.QApplication.queryKeyboardModifiers()
        return bool(mods & Qt.ControlModifier), bool(mods & Qt.ShiftModifier)

    # ---- what the grips are on
    def _grip_find_target(self, x=None, y=None):
        roof = self._grip_target_roof() if hasattr(self, "_grip_target_roof") else None
        if roof is not None:  # a free roof selected on its own: the grips are on it (ui/roofobject.py)
            return roof
        bids, mids = self._selection()
        if bids or mids:
            return "items", tuple(bids), tuple(mids)
        if x is None:
            return None
        if self._grip_target is not None and self._grip_pick(x, y) is not None:
            return self._grip_target  # on a grip of what the mouse was on (a grip may stand out of it)
        hit = self._model_hit(x, y)
        if hit is not None and (hit.get("bid") is not None or hit.get("mid") is not None):
            b, m = self._hit_items(hit.get("bid"), hit.get("mid"))
            if b or m:
                return "items", tuple(b), tuple(m)
        under = getattr(self, "_room_wall_under", None)
        wall = under(x, y) if under is not None else None
        return ("room", int(wall[0])) if wall is not None else None

    def _grip_box_of(self, target):
        """(lo, hi, frame, pad, keys) of *target*'s box, or None (gone, or all on locked layers)."""
        prj = self.project
        if target[0] == "room":
            try:
                room = rm.find(prj.rooms, target[1])
            except rm.RoomError:
                return None
            xy = np.asarray(room.outline, float)
            lo = np.array([*xy.min(axis=0), room.base_z])
            hi = np.array([*xy.max(axis=0), room.base_z + room.height])
            return lo, hi, _Frame(room), room.thickness / 2.0, _ROOM_KEYS
        pose = self._grip_items_pose(target, holes=False)
        turn = sg.pose_angle(prj, pose)  # along the building's own walls, not the map's north
        bounds = prj._pose_bounds(pose, turn)
        if bounds is None:
            return None
        return np.asarray(bounds[0], float), np.asarray(bounds[1], float), _Frame(turn=turn), 0.0, None

    def _grip_items_pose(self, target, holes: bool = True) -> dict:
        """What a stretch of *target* ("items" or a free "roof") starts from (Project.item_pose / roof_pose)."""
        if hasattr(self, "_grip_pose"):
            return self._grip_pose(target, holes)
        return self.project.item_pose(list(target[1]), list(target[2]), holes)

    def _grip_refresh(self, x=None, y=None, force=False) -> None:
        """The grips on the selection or what is under the mouse, drawn again when that or the project changed."""
        target = self._grip_find_target(x, y) if self.click_mode == MODE else None
        sig = (target, self.project._rev, len(self.project._undo))
        if not force and sig == self._grip_sig and self._grip_shown():
            return
        self._grip_sig = sig
        self._grip_target = target
        box = self._grip_box_of(target) if target is not None else None
        self._grip_set_box(box)

    def _grip_set_box(self, box) -> None:
        if box is None:
            self._grip_box, self._grip_list, self._grip_hot = None, [], None
        else:
            lo, hi, frame, pad, keys = box
            self._grip_box = (lo, hi, frame, pad, keys)
            keys = keys or [g.key for g in sg.grips(lo, hi)]
            pts = [sg.grip_at(lo, hi, k) + pad * np.array([k[0], k[1], 0.0]) for k in keys]
            self._grip_list = list(zip(keys, frame.world(pts)))
        self._grip_draw()

    def _grip_shown(self) -> bool:
        if not self._grip_list:
            return True
        actor = self.plotter.actors.get("scale_grips") if hasattr(self.plotter, "actors") else None
        return actor is not None and self.plotter.renderer.HasViewProp(actor)

    def _grip_draw(self) -> None:
        pl = self.plotter
        if not self._grip_list:
            for name in ("scale_grips", "scale_box"):
                pl.remove_actor(name, render=False)
            return
        pts = np.array([p for _k, p in self._grip_list], float)
        rgb = np.tile(np.array(GRIP_RGB, np.uint8), (len(pts), 1))
        for i, (k, _p) in enumerate(self._grip_list):
            if k == self._grip_hot:
                rgb[i] = HOT_RGB
        cloud = pv.PolyData(pts)
        cloud["rgb"] = rgb
        pl.add_mesh(cloud, scalars="rgb", rgb=True, point_size=14, render_points_as_spheres=True, name="scale_grips",
                    pickable=False, reset_camera=False, lighting=False, render=False, show_scalar_bar=False)
        lo, hi, frame, pad, _keys = self._grip_box
        lo2, hi2 = lo - pad * np.array([1.0, 1.0, 0.0]), hi + pad * np.array([1.0, 1.0, 0.0])
        corners = frame.world([[(lo2, hi2)[i][0], (lo2, hi2)[j][1], (lo2, hi2)[k][2]]
                               for i in (0, 1) for j in (0, 1) for k in (0, 1)])
        lines = np.concatenate([[2, a, b] for a, b in _BOX_EDGES])
        pl.add_mesh(pv.PolyData(corners, lines=lines), color=BOX_COLOR, line_width=1.5, name="scale_box",
                    pickable=False, reset_camera=False, lighting=False, render=False)

    def _grip_pick(self, x, y):
        """The key of the grip at screen (x, y), the nearest the eye when two are there, or None. On a size label
        (typed into with a click: ui/sizeboxes.py) only a press right on a grip takes it."""
        on_label = bool(getattr(self, "_size_boxes", None)) and self._size_box_at(x, y) is not None
        reach = ON_LABEL_PX if on_label else PICK_PX
        best = None
        for k, p in self._grip_list:
            sx, sy, depth = (float(c) for c in self._grip_screen(p)[:3])
            dist = float(np.hypot(sx - x, sy - y))
            if dist <= reach:
                rank = (round(dist / 3.0), depth)
                if best is None or rank < best[0]:
                    best = (rank, k)
        return None if best is None else best[1]

    # ---- press, move, release
    def _grip_press(self, x, y) -> bool:
        """A left press in Scale: on a grip, a stretch begins; the second click of click-move-click ends it."""
        if self.click_mode != MODE:
            return False
        if self._grip is not None:  # the second click
            self._grip_follow(x, y)
            self._grip_finish()
            self._grip_eat_release = True
            return True
        self._grip_refresh(x, y)
        key = self._grip_pick(x, y)
        if key is None or self._grip_box is None:
            return False
        lo, hi, frame, pad, _keys = self._grip_box
        prj = self.project
        target = self._grip_target
        if target[0] == "room":
            from .. import room_ops

            try:
                room_ops.check_editable(prj, [rm.find(prj.rooms, target[1])], "scale it")
            except rm.RoomError as e:
                self.statusBar().showMessage(str(e))
                return True
            base = sg.room_base(prj, target[1])
        else:
            base = self._grip_items_pose(target)
        prj.checkpoint()
        self._grip_last = None
        self._grip = {"key": key, "lo": lo, "hi": hi, "frame": frame, "pad": pad, "base": base, "target": target,
                      "down": (float(x), float(y)), "moved": False, "f": None,
                      "wall": None if target[0] == "room" else self._grip_wall(target, frame),
                      "uniform": sg.default_uniform(key)}
        self._grip["a"] = self._grip_anchor(self._grip)
        self._grip_hot = key
        self._grip_draw()
        self.plotter.render()
        self._hint(sg.describe(np.ones(3), lo, hi, key, sg.default_uniform(key)) + " · move the grip, then click "
                   "or let go · type a value to make it exact · Esc puts it back")
        return True

    def _grip_move(self, x, y) -> bool:
        """The mouse moved: the stretch under way follows it (True), or the grips under it light up."""
        if self._grip is not None:
            st = self._grip
            if st["down"] is not None and not st["moved"] and np.hypot(x - st["down"][0], y - st["down"][1]) > MOVED_PX:
                st["moved"] = True
            self._grip_follow(x, y)
            return True
        if self.click_mode != MODE or getattr(self, "_drag", None) is not None:
            return False
        self._grip_refresh(x, y)
        hot = self._grip_pick(x, y)
        if hot != self._grip_hot:
            self._grip_hot = hot
            self._grip_draw()
            self.plotter.render()
        return False

    def _grip_release(self, x, y) -> bool:
        if self._grip_eat_release:
            self._grip_eat_release = False
            return True
        st = self._grip
        if st is None or st.get("down") is None:
            return False
        moved = st["moved"] or np.hypot(x - st["down"][0], y - st["down"][1]) > MOVED_PX
        st["down"] = None
        if moved:  # a drag: let go, it is done
            self._grip_follow(x, y)
            self._grip_finish()
        # else a click on the grip: it follows the mouse until the next click
        return True

    def _grip_wall(self, target, frame):
        """(a point, the normal) in the box's axes of the wall that the doors or windows in it sit on, or None."""
        items = self.project, target[1], target[2]
        n = None if target[0] == "roof" else opening_fit.glued_normal(*items)
        if n is None:
            return None
        return frame.local([opening_fit.on_its_wall(*items, np.zeros(3)), n])

    @staticmethod
    def _grip_anchor(st, centre: bool = False) -> np.ndarray:
        """What stays still in the stretch *st*: for a door or window a point on its wall, so it stays on that."""
        a = sg.anchor(st["lo"], st["hi"], st["key"], centre=centre)
        if st["wall"] is None:
            return a
        p, n = st["wall"]
        return a + n * float((p - a) @ n)

    def _grip_follow(self, x, y) -> None:
        st = self._grip
        ctrl, shift = self._grip_keys()
        key, lo, hi = st["key"], st["lo"], st["hi"]
        uniform = sg.default_uniform(key) != bool(shift)
        a = self._grip_anchor(st, centre=bool(ctrl))
        o, d = st["frame"].ray(*self._grip_ray(x, y))
        p = sg.grip_point(lo, hi, key, a, o, d, uniform)
        if p is None:
            return
        p = p - st["pad"] * np.array([key[0], key[1], 0.0])  # a room's grip is on its walls' outer face
        f = sg.factors(lo, hi, key, a, p, uniform)
        f = sg.snapped(lo, hi, key, f, self._snap_step(), uniform)
        self._grip_apply(st, f, a, uniform)

    def _grip_apply(self, st, f, a, uniform) -> bool:
        """Stretch the target by *f* about *a* from where it started (no undo step of its own)."""
        prj, target = self.project, st["target"]
        try:
            if target[0] == "room":
                sg.stretch_room(prj, target[1], f, st["frame"].world([a])[0][:2], checkpoint=False, base=st["base"])
            else:
                bids, mids = list(target[1]), list(target[2])
                sg.stretch_items(prj, bids, mids, f, a, checkpoint=False, base=st["base"],
                                 turn=st["frame"].turn)
                static = st.get("_overlap_static")
                if static is None:
                    static = overlap.let_go(overlap.colliders_from_pose(prj, st["base"], bids, mids),
                                            self._overlap_colliders(ignore_buildings=bids, ignore_models=mids))
                    st["_overlap_static"] = static
                if static:
                    cands = overlap.mark_on_walls(prj, (
                        [overlap.collider_from_building(prj.building(i)) for i in bids if prj.building(i) is not None]
                        + [overlap.collider_from_model(prj.model(i)) for i in mids
                           if prj.model(i) is not None and not overlap.is_ground_or_terrain_model(prj.model(i))]
                    ))
                    blocker = overlap.first_overlap(cands, static)
                    if blocker is not None:
                        prev_f = st.get("f")
                        prev_a = st.get("a")
                        if prev_f is not None and prev_a is not None:
                            sg.stretch_items(prj, bids, mids, prev_f, prev_a, checkpoint=False, base=st["base"],
                                             turn=st["frame"].turn)
                        else:
                            sg.stretch_items(prj, bids, mids, np.ones(3), a, checkpoint=False, base=st["base"],
                                             turn=st["frame"].turn)
                        msg = overlap.stopped_msg(blocker)
                        self.statusBar().showMessage(msg)
                        self._hint(msg)
                        return False
        except (rm.RoomError, ValueError) as e:
            self.statusBar().showMessage(str(e))
            return False
        st["f"], st["a"], st["uniform"] = np.asarray(f, float), np.asarray(a, float), uniform
        lo, hi = st["lo"], st["hi"]
        new_lo, new_hi = a + st["f"] * (lo - a), a + st["f"] * (hi - a)
        with one_redraw(self):
            self.render_model()
            self.render_stickers()
            self.render_outlines()
            self._grip_box = (np.minimum(new_lo, new_hi), np.maximum(new_lo, new_hi), st["frame"], st["pad"],
                              self._grip_box[4] if self._grip_box else None)
            self._grip_set_box(self._grip_box)
        self._hint(sg.describe(st["f"], lo, hi, st["key"], uniform) + " · type a value to make it exact")
        return True

    def _grip_drop_step(self) -> None:
        """Put everything back as before the press, and drop its undo step."""
        prj = self.project
        if prj.undo():
            prj._redo.pop()

    def _grip_finish(self) -> None:
        st, self._grip = self._grip, None
        if st is None:
            return
        f = st.get("f")
        if f is None or np.allclose(f, 1.0):  # nothing changed: no undo step
            self._grip_drop_step()
            self._after_model_change()
        else:
            self._after_model_change()
            self._grip_last = dict(st, top=self.project._undo[-1] if self.project._undo else None)
            self.statusBar().showMessage(sg.describe(f, st["lo"], st["hi"], st["key"], st["uniform"])
                                         + " · type a value like 2, -1 or 2,1,1 to make it exact")
        self._grip_hot = None
        self._grip_refresh(force=True)

    def _grip_cancel(self) -> bool:
        """Esc: the stretch under way is put back."""
        st, self._grip = self._grip, None
        if st is None:
            return False
        self._grip_eat_release = False
        self._grip_drop_step()
        self._after_model_change()
        return True

    def _grips_mode_changed(self, mode) -> None:
        """Another tool (or Scale again, as Esc does): a stretch under way is put back; the grips show in Scale."""
        self._grip_cancel()
        self._grip_last = None
        self._grip_hot = None
        self._grip_refresh(force=True)
        if mode == MODE:
            self._hint(HINT)

    # ---- a value typed (cadtools._cmd_submit)
    def _grip_typed(self, text) -> bool:
        if self.click_mode != MODE or not text:
            return False
        st, live = self._grip, self._grip is not None
        if st is None:
            st = self._grip_last
            prj = self.project
            if st is None or not prj._undo or prj._undo[-1] is not st["top"]:
                return False
        try:
            f = sg.typed(text, st["lo"], st["hi"], st["key"], st["uniform"])
        except ValueError as e:
            if not live:
                return False  # not a scale value: maybe a command
            self.statusBar().showMessage(str(e))
            return True
        if self._grip_apply(st, f, st["a"], st["uniform"]):
            if live:
                self._grip_finish()
            else:
                self._after_model_change()
                self._grip_refresh(force=True)
                self.statusBar().showMessage(sg.describe(f, st["lo"], st["hi"], st["key"], st["uniform"])
                                             + " (Ctrl+Z to undo)")
        return True

    # ---- the VTK side (gui.py's interactor)
    def _grip_abort(self, name) -> None:
        self.plotter.iren.interactor.GetCommand(self._grip_obs[name]).SetAbortFlag(1)

    def _grip_in_view(self, x, y) -> bool:
        view_at = getattr(self, "_view_at", None)
        return not getattr(self, "is_presenting", False) and (view_at is None or view_at(x, y) is self.main_view)

    def _grip_vtk_press(self, obj, _event):
        if self.click_mode != MODE or getattr(self, "_photo_place", None) is not None:
            return
        x, y = obj.GetEventPosition()
        if self._grip_in_view(x, y) and self._grip_press(x, y):
            self._grip_abort("press")

    def _grip_vtk_move(self, obj, _event):
        if getattr(self, "_photo_place", None) is not None:
            return
        if self.click_mode != MODE and self._grip is None:
            return
        x, y = obj.GetEventPosition()
        if (self._grip is not None or self._grip_in_view(x, y)) and self._grip_move(x, y):
            self._grip_abort("move")

    def _grip_vtk_release(self, obj, _event):
        if getattr(self, "_photo_place", None) is not None:
            return
        if self._grip is None and not self._grip_eat_release:
            return
        if self._grip_release(*obj.GetEventPosition()):
            self._grip_abort("release")
            self.plotter.render()
