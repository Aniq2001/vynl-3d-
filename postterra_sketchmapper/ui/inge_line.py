"""The Line tool on open ground as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code:
IngeTrazo is GPL, only what its tool does on screen was looked at.

Before, Line on open ground switched to the Polygon tool and nothing was kept until the shape closed. Now:

* the tool stays **Line**; every click keeps **one more piece** at once (one undo step each), and the line goes on from
  the new point;
* a click on the **first point** closes the shape: the pieces become a **face** (a flat face, or a block when New
  height is set, as a Polygon gave), one undo step; the next click starts a new line;
* a click on the last point again does nothing; **Esc** or **Enter** ends the line (what was drawn stays);
* **Ctrl+Z** while drawing takes the last piece back and the line goes on from the point before;
* **Right / Left / Up** hold the next piece on the red / green / blue direction (the same arrow again lets go);
* typed: a **length** (along the mouse; negative goes the other way) or **dx;dy;dz**;
* a piece **parallel to an earlier line and as long**, or that ends **in line with an earlier corner**, goes exactly
  there, with a dashed line to show it, and every corner shows its **angle** (ui/line_refs.py).

On a building's face the Line works as before (it splits the face: ui/facetools.py) while the mouse stays on that
face; once it goes onto another face, an edge or a corner (the owner's video of 18 December), the line is a free 3D
line that follows the mouse there, as SketchUp's. Off the ground (a start on a building or a model, or the mouse on
one) the points are found in 3D, not on the ground at the start's height. A line from corner to corner of an opened
block fills the flat shape it closes with a face again (face_pick.fill_with_chord).
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Qt

from .. import cad, lines3d

KEY_AXIS = {Qt.Key_Right: "x", Qt.Key_Left: "y", Qt.Key_Up: "z"}
AXIS_WORD = {"x": "red", "y": "green", "z": "blue"}
AXIS_RGB = {"x": "#e11d48", "y": "#16a34a", "z": "#2563eb", None: "#00e5ff"}
START = "Line: click the start point · arrows hold an axis"
NEXT = "Line: click the end point, or type the length and Enter · click the start to close it into a face"


class IngeLine:
    _il = None  # the line under way: {"project", "pts", "mid", "lock", "way"}

    def _install_inge_line(self) -> tuple:
        return [], {}

    # ------------------------------------------------------------------ the hooks
    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        if getattr(self, "click_mode", None) != "line" or self._face_draw is not None or self.is_presenting:
            return False
        self._il_forget_old()
        if self._il is None:
            hit = None if (self._in_plan(x, y) or not self.model_actors) else self._model_hit(x, y)
            if not (hit is None or hit.get("bid") is None or self._is_ground_model_hit(hit)):
                return False  # on a building's face: it splits the face (ui/facetools.py)
        self._last_mouse = (x, y)
        self._il_click(x, y)
        return True

    # ------------------------------------------------------------------ leaving the face it started on
    def _face_preview(self, x, y):
        if self._il_leaving_face(x, y):
            self._il_move(x, y)
            return None
        return super()._face_preview(x, y)

    def _face_tool_click(self, mode, x, y):
        if mode == "line" and self._il_leaving_face(x, y):
            self._last_mouse = (x, y)
            self._il_click(x, y)
            return True
        return super()._face_tool_click(mode, x, y)

    def _il_leaving_face(self, x, y) -> bool:
        """While a Line on a face has only its first point, the mouse is on something off that face's plane (another
        face, an edge or corner of it, a model, the ground): the line goes on as a free 3D line (True)."""
        fd = getattr(self, "_face_draw", None)
        if (fd is None or fd.get("mode") != "line" or len(fd.get("path", ())) != 1 or self._il is not None
                or getattr(self, "click_mode", None) != "line" or self._in_plan(x, y)):
            return False
        try:
            self._line_onto_face_under(fd, x, y)  # onto the face beside it along the start's edge: still on a face
        except Exception:  # noqa: BLE001
            pass
        hit = self._model_hit(x, y)
        p = None if hit is None else np.asarray(hit["pos"], float)[:3]
        if p is None:
            g = self._ground_point(x, y)
            p = None if g is None else np.asarray(g, float)[:3]
        if p is None or abs(float((p - np.asarray(fd["pos"], float)) @ np.asarray(fd["normal"], float))) <= 0.05:
            return False
        start = np.asarray(fd["path"][0], float)
        self._face_draw = None
        self._il = {"project": self.project, "pts": [start], "mid": None, "mids": [], "lock": None, "way": None}
        self._hint(NEXT)
        return True

    def _il_over_thing(self, x, y) -> bool:
        """Is a building or a model (not the map on the ground) under the mouse?"""
        if self._in_plan(x, y) or not self.model_actors:
            return False
        hit = self._model_hit(x, y)
        return hit is not None and not self._is_ground_model_hit(hit)

    def _il_snap_up(self, x, y) -> bool:
        """Does the mouse snap to a corner or an edge up off the ground (SketchUp's inference)? At a corner of an
        opened block the mouse sees through the opening to the ground behind it (the owner's picture of 18 December:
        the line started 80 m away)."""
        if self._in_plan(x, y) or not self.model_actors or not hasattr(self, "pinpoint_pick_3d"):
            return False
        try:
            hit = self.pinpoint_pick_3d(x, y, allow_face=False, show=False)
        except Exception:  # noqa: BLE001
            return False
        return hit is not None and hit.kind not in ("on_face", "guide") and not self._il_low(np.asarray(hit.point))

    def _il_low(self, p) -> bool:
        """Does point *p* lie on the ground, where flat faces are drawn?"""
        try:
            return abs(float(p[2]) - float(self._flat_z((float(p[0]), float(p[1]))))) < 0.05
        except Exception:  # noqa: BLE001
            return True

    def _il_fill_block(self, a, b) -> bool:
        """A piece from corner *a* to corner *b* of an opened block fills the flat shapes it closes with faces (one
        undo step; SketchUp, the owner's video of 18 December). False: it closes nothing."""
        from .. import face_pick as fp
        from ..project import _solid_of, _with_solid

        prj = self.project
        off = set(self._hidden_now()[0]) | set(prj.locked_items()[0])
        for bld in prj.buildings:
            if bld.id in off or not bld.exploded or not self._loose(bld.id):
                continue
            s = _solid_of(bld)
            if s is None:
                continue
            ns, n = fp.fill_with_chord(s, a, b, tol=0.02)
            if ns is None:
                continue
            prj.checkpoint()
            prj.buildings = [_with_solid(bld, ns) if x.id == bld.id else x for x in prj.buildings]
            prj._rebuild()
            self._after_model_change(select=[])
            left = len(fp.open_rims(ns))
            self.statusBar().showMessage(f"{n} face{'s' if n != 1 else ''} filled in" + (
                " · the block is closed again" if not left else "") + " (Ctrl+Z to undo)")
            return True
        return False

    def _su_draw_move(self, x, y) -> bool:
        if self._il is None or getattr(self, "click_mode", None) != "line":
            return super()._su_draw_move(x, y)
        self._il_forget_old()
        if self._il is not None:
            self._il_move(x, y)
        return True

    def _su_draw_typed(self, text) -> bool:
        if self._il is None or getattr(self, "click_mode", None) != "line":
            return super()._su_draw_typed(text)
        try:
            self._il_typed(str(text).strip())
        except ValueError as e:
            self.statusBar().showMessage(str(e))
        return True

    def _ext_finish(self) -> bool:
        if self._il is not None and getattr(self, "click_mode", None) == "line":
            self._il_end("The line ends here · click to start another")
            return True
        return super()._ext_finish()

    def escape_pressed(self):
        if self._il is not None and getattr(self, "click_mode", None) == "line":
            self._il_end("The line ends here · what was drawn stays")
            return
        super().escape_pressed()

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._il is not None)

    def _cut_interrupted(self) -> bool:
        if super()._cut_interrupted():
            return True
        st = self._il
        if st is None:
            return False
        if st["project"] is not self.project:
            self._il_drop()
            return False
        if len(st["pts"]) > 1:  # the last piece back: the line goes on from the point before
            self.project.undo()
            del self.project._redo[-1:]
            st["pts"].pop()
            st["mid"] = st["mids"].pop()
            st["way"], st["lock"] = None, None
            self._after_model_change(select=[])
            self._il_show()
            QtCore.QTimer.singleShot(0, self, lambda: self.statusBar().showMessage(
                "The last piece was taken back · the line goes on from the point before"))
        else:
            self._il_drop()
            QtCore.QTimer.singleShot(0, self, lambda: self.statusBar().showMessage("The start point was let go"))
        return True

    def arrow_lock(self, key) -> bool:
        st = self._il
        if st is None or getattr(self, "click_mode", None) != "line" or (key not in KEY_AXIS and key != Qt.Key_Down):
            return super().arrow_lock(key)
        if key == Qt.Key_Down:  # along the edge under the mouse, then square to it, then any way
            return self._il_down()
        axis = KEY_AXIS[key]
        st["lock"] = None if st["lock"] == axis else axis
        self.statusBar().showMessage("The line goes any way" if st["lock"] is None
                                     else f"Held on the {AXIS_WORD[axis]} axis · the same arrow again lets go")
        if self._last_mouse is not None:
            self._il_move(*self._last_mouse)
        return True

    def _il_down(self) -> bool:
        from ..inference import InferenceLock
        from .line_ways import MAGENTA

        st = self._il
        if st["lock"] is not None or not self._il_flat_start():
            st["lock"] = None
        kind = self._edge_way_next(np.array([0.0, 0.0, 1.0]))
        if kind is None:
            self.statusBar().showMessage("Put the mouse on an edge, then Down: the line runs parallel to it")
            return True
        self._infer_lock = None
        if kind:
            w = np.asarray(self._edge_way_dir, float)[:2]
            if float(np.hypot(*w)) < 1e-6:
                self._edge_way_off()
                self.statusBar().showMessage("That edge goes straight up: press Up to draw that way")
                return True
            w = w / float(np.hypot(*w))
            o = np.asarray(st["pts"][-1], float)[:2]
            self._infer_lock = InferenceLock((float(o[0]), float(o[1])), (float(w[0]), float(w[1])), kind,
                                             kind.title(), MAGENTA)
        self._edge_way_say(kind)
        if self._last_mouse is not None:
            self._il_move(*self._last_mouse)
        return True

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if mode != "line" and self._il is not None:
            self._il = None  # what was drawn stays
        if mode == "line":
            self._hint(START)

    # ------------------------------------------------------------------ the line
    def _il_forget_old(self):
        if self._il is not None and self._il["project"] is not self.project:
            self._il_drop()

    def _il_drop(self):
        self._il = None
        self._cancel_drawing()

    def _il_point(self, x, y):
        """(point, axis or None, closes the shape?) under the mouse, from the last point."""
        st = self._il
        pts = [] if st is None else st["pts"]
        base = pts[-1] if pts else None
        lock = None if st is None else st["lock"]
        if base is not None and lock is not None:
            from ..modeling import line_ray_param

            u = np.eye(3)[{"x": 0, "y": 1, "z": 2}[lock]]
            eye, way = self._display_ray(x, y)
            p = base + u * self._md_stepped(line_ray_param(base, u, eye, way))
            return self._lr_point(pts, p, x, y, held=True), lock, False
        on_ground = base is None or abs(float(base[2]) - float(pts[0][2])) < 1e-6 and self._il_flat_start()
        if on_ground and (self._il_over_thing(x, y) or (pts and not self._il_low(pts[0])) or self._il_snap_up(x, y)):
            on_ground = False  # on a building or model, or from a point up on one: found in 3D (owner, 18 Dec)
        g = self._ground_point(x, y) if on_ground else None
        if g is None:  # off the ground (after Up): the 3D Line's picking (ui/more_drawing.py)
            got = self._md_point(x, y, base, pts)
            if got is None:
                return None
            p, axis, closes = got
            if base is not None and not closes:  # (ui/line_refs.py)
                p = self._lr_point(pts, p, x, y, held=axis is not None)
            return np.asarray(p, float), axis, bool(closes)
        anchor = None if base is None else np.array([base[0], base[1], g[2]], float)
        xy = np.asarray(self._cad_xy(g[:2], anchor, (x, y))[0], float)[:2]  # the same snaps as the Polygon had
        z = float(pts[0][2]) if pts else self._flat_z((float(xy[0]), float(xy[1])))  # as flat faces are
        p = np.array([xy[0], xy[1], z], float)
        if len(pts) >= 3 and self._il_near(pts[0], p, x, y):
            return np.asarray(pts[0], float), None, True
        if pts:
            p = self._lr_point(pts, p, x, y, held=self._lr_ground_held(), flat=True)
        return p, None, False

    def _il_flat_start(self) -> bool:
        return all(abs(float(q[2]) - float(self._il["pts"][0][2])) < 1e-6 for q in self._il["pts"])

    def _il_near(self, a, p, x, y) -> bool:
        """Is the mouse on point *a* (9 px on the screen, or 1 mm)?"""
        if float(np.linalg.norm(np.asarray(a, float) - p)) < 1e-3:
            return True
        try:
            project = self._pp_make_projector(self._renderer_at(x, y))
            at, front = project(np.asarray([a], float))
            return bool(front[0]) and float(np.linalg.norm(at[0] - np.array([x, y], float))) <= 9.0 * self._md_scale(
                self._renderer_at(x, y))
        except Exception:  # noqa: BLE001 (no 3D view: the 1 mm above only)
            return False

    def _il_click(self, x, y):
        got = self._il_point(x, y)
        if got is None:
            self._hint("Click on the ground, a building or a model")
            return
        p, _axis, closes = got
        if self._il is None:
            self._il = {"project": self.project, "pts": [p], "mid": None, "mids": [], "lock": None, "way": None}
            self._hint(NEXT)
            self._il_show()
            return
        if closes:
            self._il_close()
            return
        if np.linalg.norm(p - self._il["pts"][-1]) < 1e-4:
            return  # the last point again: nothing (no piece of no length)
        self._il_add(p)

    def _il_add(self, p):
        """One more piece, kept at once (one undo step)."""
        st = self._il
        prj = self.project
        pts = st["pts"] + [np.asarray(p, float)]
        if len(pts) == 2 and st["mid"] is None and self._il_fill_block(pts[0], pts[1]):
            self._il = None  # corner to corner of an opened block: the faces are back, the line ends
            self._cancel_drawing()
            self._hint(START)
            return
        before = len(prj._undo)
        old = st["mid"] if st["mid"] is not None and prj.model(st["mid"]) is not None else None
        prj.checkpoint()
        if old is not None:
            prj.remove_models([old])
        got = self._il_auto_face(pts)
        if got is not None:  # it closed a loop with lines or faces already there, or cut a face: the line ends
            from .. import overlap

            ok_ov, dz_ov, ref_ov = overlap.check_new_items(
                prj, [], got["faces"], allow_stack=(got["what"] == "face"), hidden=self._overlap_hidden()
            )
            if not ok_ov:
                prj.undo()
                del prj._redo[-1:]
                self._il = None
                self._cancel_drawing()
                self._after_model_change(select=[])
                self._overlap_notify_blocked(ref_ov)
                return
            del prj._undo[before + 1:]
            self._il = None
            self._cancel_drawing()
            msg = (f"{overlap.stacked_msg(ref_ov)} · Face made" if abs(dz_ov) > 1e-6 and ref_ov else
                   {"face": "Face made", "cut": "Face made, cut out of the one round it",
                    "split": "The line cut the face in two"}.get(got["what"], "Face made"))
            self._md_done(got["faces"], msg)
            self._hint(START)
            return
        m = lines3d.add_lines(prj, [(np.array(pts), False)])
        m.source = lines3d.DRAWN  # its start and finish pins stay shown (ui/line_pins.py)
        del prj._undo[before + 1:]  # one step: the piece
        st["mids"].append(old)
        st["pts"], st["mid"], st["lock"] = pts, m.id, None
        if getattr(self, "_edge_way_kind", None) is not None:  # a Down hold lasts one piece
            self._edge_way_off()
            self._infer_lock = None
        self._after_model_change(select=[])
        self._il_show()
        size = float(np.linalg.norm(pts[-1] - pts[-2]))
        self.statusBar().showMessage(f"Line {self._md_len(size)} · {len(pts) - 1} piece"
                                     f"{'s' if len(pts) > 2 else ''} · click the start to close it into a face")

    def _il_auto_face(self, pts):
        """face_make.auto_face for the line so far (no undo step): a dict when it made or cut a face, else None."""
        from .. import face_make

        if len(pts) < 2:
            return None
        hidden = self._hidden_now()[1] | set(self.outside_context()[1])
        try:
            got = face_make.auto_face(self.project, np.array(pts, float), False, hidden)
        except Exception:  # noqa: BLE001 (no face: the piece stays a line)
            return None
        return None if got is None or got.get("what") == "there" else got

    def _il_close(self):
        """The click on the start: the pieces become a face (one undo step); the next click starts a new line."""
        from shapely.geometry import Polygon

        st = self._il
        prj = self.project
        pts = np.asarray(st["pts"], float)
        flat = float(np.ptp(pts[:, 2])) < 1e-3
        poly = Polygon(pts[:, :2]).buffer(0) if flat else None
        if flat and (not isinstance(poly, Polygon) or poly.area < 0.01):
            self._hint("That shape crosses itself · go on, or Esc")
            return
        before = len(prj._undo)
        prj.checkpoint()
        if st["mid"] is not None and prj.model(st["mid"]) is not None:
            prj.remove_models([st["mid"]])
        self._il = None
        self._cancel_drawing()
        if flat:
            ok = self._create_building(poly)
        else:
            ok = self._pd_finish(pts, True)
        if ok:
            del prj._undo[before + 1:]  # one step: the face
        else:  # no face: the pieces stay as they were
            prj.undo()
            del prj._redo[-1:]
            self._after_model_change(select=[])
        self._hint(START)

    def _il_end(self, text):
        self._il_drop()
        self.statusBar().showMessage(text)
        self._hint(START)

    def _il_move(self, x, y):
        st = self._il
        got = self._il_point(x, y)
        if got is None:
            return
        p, axis, closes = got
        last = st["pts"][-1]
        if np.linalg.norm(p - last) < 1e-6:
            return
        st["way"] = (p - last) / np.linalg.norm(p - last)
        self._il_show(p, axis, closes)

    def _il_show(self, to=None, axis=None, closes=False):
        pts = self._il["pts"]
        up = np.array([0.0, 0.0, max(0.0, float(self._ground_overlay_z(float(pts[0][2]), 0.002)) - float(pts[0][2]))])
        last = pts[-1] + up  # (drawn just over a ground photo)
        self._lp_preview([q + up for q in pts] + ([] if to is None else [to + up]))  # start / finish pins
        if to is None:
            self._lr_clear()
            self._show_preview([np.array([last, last])], [last], [""])
            return
        size = float(np.linalg.norm(to - pts[-1]))
        flat = self._il_flat_start() and abs(float(to[2] - pts[0][2])) < 1e-6
        # the dashed references and the angle (ui/line_refs.py)
        same = self._lr_show(pts, to, up, np.array([0.0, 0.0, 1.0]) if flat else None)
        to = to + up
        word = "Close" if closes else (f"on the {AXIS_WORD[axis]} axis" if axis in AXIS_WORD else "")
        word = " · ".join(w for w in (word, same) if w)
        self._show_preview([np.array([last, to])], [(to + last) / 2.0],
                           [self._md_len(size) + (f" · {word}" if word else "")],
                           active_line=[np.array([last, to])], active_color=AXIS_RGB.get(axis, AXIS_RGB[None]))

    def _il_typed(self, text):
        st = self._il
        body = text.replace(" ", ";") if text.count(" ") == 2 and ";" not in text else text
        if body.count(";") == 2:  # dx;dy;dz from the last point
            d = np.array([cad.parse_length(v) for v in body.split(";")], float)
            p = st["pts"][-1] + d
        elif ";" in body or "," in body:
            raise ValueError("Type a length, or dx;dy;dz")
        else:
            size = cad.parse_length(body)
            if st["way"] is None:
                raise ValueError("Move the mouse to show which way, then type the length")
            if abs(size) < 1e-4:
                raise ValueError("Type a length of more than 0")
            p = st["pts"][-1] + st["way"] * size
        self.cmd_bar.log(f"Line: {text}")
        if len(st["pts"]) > 2 and np.linalg.norm(p - st["pts"][0]) < 1e-4:
            self._il_close()
        else:
            self._il_add(p)
