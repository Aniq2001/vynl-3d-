"""Move, Rotate and Push/Pull by two clicks (a part of the main window), beside press, drag and let go.

A press and release on nearly the same spot picks the thing up: it follows the mouse with the same preview and snapping
as a drag, and the next click puts it down. A typed value or Enter ends it too; Esc, another tool or Ctrl+Z puts it
back with nothing changed. The drag is gui's own (``_drag``) with ``held`` set, so locks, copies and typed values work.

Ctrl copying stays on until Ctrl is tapped again or the tool changes; a tap while a thing is on the move switches it.

Rotate round a point: a click beside the things (or on a corner) sets the centre, the second click the direction to
turn from, the third click or a typed angle ends it. Ctrl, 5x and /5 work as in any turn."""
from __future__ import annotations

import math

import numpy as np

from .sketchup_extras import COPY_TOOLS, parse_array, project_to_display

HELD_TOOLS = ("movebld", "rotatebld", "pushpull")
HELD_KINDS = ("move", "rotate", "roof", "wall", "face", "edge", "corner", "shape", "shapeturn", "turnthing")
PUT_BACK = HELD_KINDS + ("scale", "curve")
CLICK_PX = 4  # gui._release_click: a press and release this near each other is a click
CORNER_PX = 10.0  # a click this near a corner of the thing is on the corner
WORDS = {"movebld": ("click where it goes", "a distance"), "rotatebld": ("click where the turn ends", "an angle"),
         "pushpull": ("click where the face goes", "a distance")}
_AXIS_VECS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}


def _far(a, b) -> bool:
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) > CLICK_PX


def looks_like_value(text: str) -> bool:
    """A distance, an angle, a slope, x,y,z or a row of copies, and not the name of a command."""
    return bool(text) and (text[0] in "0123456789.-+@<[" or text.lower().startswith("z=") or
                           parse_array(text) is not None)


class ClickDrags:
    _spin = None  # Rotate round a clicked centre, waiting for the direction to turn from
    _press_was = None  # the design as the last press found it
    _copy_force = None
    _copy_tool_before = None

    # ------------------------------------------------------------------ what a press found, to put back
    def _drag_snapshot(self) -> dict:
        prj = self.project
        return {"prj": prj, "undo": list(prj._undo), "redo": list(prj._redo), "sel": self._selection()}

    def _heldable(self, d) -> bool:
        return (isinstance(d, dict) and self.click_mode in HELD_TOOLS and d.get("kind") in HELD_KINDS
                and not d.get("room"))

    def _drag_held(self):
        """The thing that follows the mouse between two clicks, or None."""
        d = getattr(self, "_drag", None)
        return d if isinstance(d, dict) and d.get("held") else None

    def _drag_changed(self, d) -> bool:
        kind = d["kind"]
        if kind == "roof":
            b = self.project.building(d["ids"][0])
            return b is not None and abs(float(b.height) - float(d["h0"])) > 1e-9
        if kind == "move":
            return bool(np.any(np.abs(np.asarray(d.get("last", (0.0,)), float)) > 1e-9))
        if kind in ("rotate", "shapeturn", "turnthing"):
            return bool(d.get("angle"))
        if kind == "shape":
            return bool(np.any(d["delta"]))
        return bool(d.get("t")) or bool(np.any(d.get("delta", 0.0)))

    def _put_drag_back(self, d, was) -> bool:
        """Everything as it was before the press that started *d*, its undo step included. False when something
        else has been done since (then nothing is touched)."""
        prj = self.project
        if d.get("turn") in ("guide", "section"):  # no undo step of their own
            self._turn_apply(d, 0.0)
            return True
        if was is None or was["prj"] is not prj:
            return False
        if hasattr(self, "_live_clear"):
            self._live_clear()
        undo = was["undo"]
        last = undo[-1] if undo else None
        if not prj._undo or prj._undo[-1] is last:
            return True  # no step was made
        if undo and (len(prj._undo) < 2 or prj._undo[-2] is not last) or (not undo and len(prj._undo) > 1):
            return False
        prj.undo()
        prj._undo[:], prj._redo[:] = undo, was["redo"]
        self._after_model_change()
        if hasattr(self, "render_dimensions"):
            self.render_dimensions()
        self._set_selection(*(set(v) for v in was["sel"]))
        return True

    def _dragged_back(self, d) -> bool:
        """gui._cancel_active_drag (Esc, or another tool): what was moving is put back as it was."""
        if not isinstance(d, dict) or d.get("kind") not in PUT_BACK or d.get("room") or d.get("turn") == "fold_axis":
            return False
        was = d.get("was") or getattr(self, "_press_was", None)
        self._press_was = None
        if was is None or not self._put_drag_back(d, was):
            return False
        self._last_drag = None
        if hasattr(self, "_pg_clear"):
            self._pg_clear(render=False)
        self.plotter.render()
        self.statusBar().showMessage("Cancelled: nothing changed")
        if hasattr(self, "_ig_drag_done"):
            self._ig_drag_done(d)  # a cancelled move ends its Ctrl copying too (ui/inge_move.py)
        return True

    # ------------------------------------------------------------------ the mouse (gui._on_left_press / move / release)
    def _held_press(self, x, y) -> bool:
        """A press while something follows the mouse: this click puts it down (at the release)."""
        d = self._drag_held()
        if d is None:
            self._press_was = self._drag_snapshot() if self.click_mode in HELD_TOOLS + ("select", "scalebld",
                                                                                        "curve") else None
            return self._spin_press(x, y)
        if self._held_stale(d):
            return False
        d["ending"] = True
        self._press_pos = None
        if d.get("far") or _far((x, y), d["held_at"]):
            d["far"] = True
            self._drag_update(x, y)
        return True

    def _held_stale(self, d) -> bool:
        """Something else changed the design while *d* followed the mouse (a menu, a script): it lets go."""
        prj = self.project
        if d["was"]["prj"] is prj and (not prj._undo or prj._undo[-1] is d["top"]):
            return False
        self._drag_proxy_cleanup()
        self._drag = None
        self._clear_lock_line()
        if hasattr(self, "_level_end"):
            self._level_end()  # the level snap's dotted line and dot (ui/level_snap_tools.py)
        self._live_clear()
        self._after_model_change()
        return True

    def _held_move(self, x, y) -> bool:
        """gui._on_mouse_move with a drag: True when this move is not for the thing (a shaky click, or the view
        being turned with the other buttons)."""
        d = self._drag
        if not self._heldable(d):
            return False
        if d.get("held"):
            if self._nav is not None:
                return True
            if self._held_stale(d):
                return True
        at = d.get("held_at") or self._press_pos
        if not d.get("far"):
            if at is None or not _far((x, y), at):
                return at is not None
            d["far"] = True
        return False

    def _held_release(self, x, y) -> bool:
        """gui._on_left_release with a drag: True when it goes on after the button is let go."""
        d = self._drag
        if not self._heldable(d):
            return False
        if d.get("held"):
            if d.get("ending") or d.get("far"):
                self._held_end(d)
            return True
        press = self._press_pos
        if press is None or d.get("far") or _far((x, y), press):
            if press is not None and self.click_mode == "movebld" and d.get("turn") != "fold_axis":
                self._hold_drag(d, press)  # IngeTrazo: letting go drops nothing, the next click does (inge_move.py)
                d["far"] = True
                return True
            return False
        if self._spin_from_click(d, *press):
            return True
        if d.get("turn") == "fold_axis":
            return False
        self._hold_drag(d, press)
        if self.click_mode == "pushpull":
            self._pp_click = self._click_stamp(x, y)  # a second click here at once repeats the last distance
        return True

    def _hold_drag(self, d, at):
        was = d.get("was") or self._press_was or self._drag_snapshot()
        prj = self.project
        d.update(held=True, held_at=tuple(at), was=was, top=prj._undo[-1] if prj._undo else None)
        self._press_pos = None
        what, value = WORDS[self.click_mode]
        copying = " a copy" if d.get("copy") else ""
        self.statusBar().showMessage(f"On the move{copying}: {what}, or type {value} · Esc cancels")
        self.cmd_bar.set_prompt(f"Type {value}")

    def _held_on(self, old, new):
        """facetools._choose_roof_edge: another drag takes over from *old* on the way; it is held if that was."""
        new.update({k: old[k] for k in ("held", "held_at", "was", "top", "far", "ending") if k in old})
        return new

    def _held_end(self, d, typed: bool = False):
        """The second click: as letting go of a drag; with nothing changed, no undo step is left behind."""
        was = d["was"]
        d["held"] = False
        self._end_drag()
        if not typed and not self._drag_changed(d):
            self._put_drag_back(d, was)
            self._last_drag = None
            self.statusBar().showMessage("Nothing moved")

    # ------------------------------------------------------------------ typed values, Esc, other commands
    def _cmd_submit(self, text):
        value = str(text).strip()
        if self._spin is not None and self._cmd is None and looks_like_value(value):
            self._spin_begin(None, None)  # no direction clicked: the angle alone is enough
        d = self._drag_held()
        if d is not None and self._cmd is None:
            if not value:
                self.cmd_bar.edit.clear()
                self._drag_pacer.flush()
                return self._held_end(d)
            if looks_like_value(value):
                self._drag_pacer.flush()
                self._held_end(d, typed=True)
                top = len(self.project._undo)
                super()._cmd_submit(text)
                if len(self.project._undo) == top and not self._drag_changed(d):
                    self._put_drag_back(d, d["was"])  # it could not be read: nothing changed
                return None
            self._cancel_active_drag()
        return super()._cmd_submit(text)

    def run_command(self, *args, **kwargs):
        if self._drag_held() is not None:
            self._cancel_active_drag()
        return super().run_command(*args, **kwargs)

    def delete_selected_label(self, *args, **kwargs):  # the Delete key comes by here first (gui.delete_selection)
        if self._drag_held() is not None:
            self._cancel_active_drag()
        return super().delete_selected_label(*args, **kwargs)

    def view_menu_at(self, x, y):
        if self._drag_held() is not None:
            self._cancel_active_drag()
        return super().view_menu_at(x, y)

    def _held_undone(self) -> bool:
        """gui._undo_redo: Ctrl+Z while a thing follows the mouse puts it back, and undoes nothing else."""
        if self._spin is not None:
            self._spin_drop()
            self.statusBar().showMessage("The turn was cancelled; nothing was undone")
            return True
        if self._drag_held() is None:
            return False
        self._cancel_active_drag()
        self.statusBar().showMessage("Put back; nothing else was undone")
        return True

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._spin is not None)

    # ------------------------------------------------------------------ Ctrl: copying stays on
    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._spin = None
        if mode != self._copy_tool_before and getattr(self, "_copy_mode", None) != "pushpull":
            self._copy_mode = None
        self._copy_tool_before = mode

    def _copy_wanted(self) -> bool:
        return super()._copy_wanted() if self._copy_force is None else self._copy_force

    def _ctrl_tapped(self):
        d = self._drag
        if (not isinstance(d, dict) or d.get("kind") not in ("move", "rotate") or self.click_mode not in COPY_TOOLS
                or d.get("roof_alone")):
            return super()._ctrl_tapped()
        on = not d.get("copy")
        self._copy_mode = self.click_mode if on else None
        self._drag_swap_copy(d, on)
        self.statusBar().showMessage(f"{'Move' if self.click_mode == 'movebld' else 'Rotate'} a copy: "
                                     f"{'on' if on else 'off'}")  # (IngeTrazo's words: ui/inge_move.py)
        return on

    def _drag_swap_copy(self, d, on: bool):
        """Ctrl tapped on the way: the copy goes on from here and the thing itself goes back, or the other way."""
        self._drag_pacer.cancel()
        self._drag_proxy_cleanup()
        was = d.get("was") or self._press_was
        bids, mids = d["copy"] or (d["ids"], d["mids"])
        press, self._drag = self._press_pos, None
        if was is None or not self._put_drag_back(d, was):
            self._drag = d
            return
        self._set_selection(set(bids), set(mids))
        self._copy_force = on
        try:
            ok = self._begin_item_drag({"bid": bids[0] if bids else None, "mid": None if bids else mids[0],
                                        "pos": d["pos"]})
        finally:
            self._copy_force = None
        new = self._drag
        if not ok or new is None:
            return
        for key in ("origin", "a0", "r0", "axis", "centre3", "start3", "lock", "free_3d", "held", "held_at", "far",
                    "ending"):
            if key in d:
                new[key] = d[key]
        new["was"], new["top"] = was, self.project._undo[-1] if self.project._undo else None
        self._press_pos = press
        if d.get("far"):
            self._drag_update(*self.plotter.iren.interactor.GetEventPosition())

    # ------------------------------------------------------------------ Rotate round a clicked centre
    def _spin_corner(self, x, y, hit):
        """The corner of the thing *hit* that the mouse is on, or None."""
        if hit is None or hit.get("pos") is None:
            return None
        if hit.get("mid") is not None:
            P = np.asarray(self.project.model(hit["mid"]).world_mesh()[0], float)
        elif hit.get("bid") is not None:
            P = np.asarray(self.project.view_solid(hit["bid"]).vertices, float)
        else:
            return None
        pos, n = np.asarray(hit["pos"], float), np.asarray(hit["normal"], float)
        if not len(P):
            return None
        P = P[np.abs((P - pos) @ n) < 0.05]  # of the face under the mouse, so none behind it
        if not len(P):
            return None
        xy, front = project_to_display(self._renderer_at(x, y), P)
        gap = np.where(front, np.hypot(xy[:, 0] - x, xy[:, 1] - y), np.inf)
        k = int(np.argmin(gap))
        px = CORNER_PX * float(self.plotter.interactor.devicePixelRatioF() or 1.0)
        return P[k].copy() if gap[k] <= px else None

    def _spin_from_click(self, d, x, y) -> bool:
        """A click (no drag) in Rotate on a corner, an edge or beside the selected things: that is the centre."""
        if self.click_mode != "rotatebld" or self._in_plan(x, y):
            return False
        hit = self._model_hit(x, y)
        if d.get("turn") == "fold_axis":
            pivot, sel = d["pivot"], (d["bids"], d["mids"])
            corner = self._spin_corner(x, y, hit)
            pivot = pivot if corner is None else corner
            was = None
        elif d.get("kind") == "rotate":
            pivot, sel = self._spin_corner(x, y, hit), d.get("copy") or (d["ids"], d["mids"])
            if pivot is None and hit is not None and hit.get("pos") is not None:
                pivot = hit["pos"]  # IngeTrazo: the point clicked on the thing is the centre (ui/inge_move.py)
            if pivot is None:
                return False
            was = d.get("was") or self._press_was
        else:
            return False
        self._drag_proxy_cleanup()
        self._drag = self._press_pos = None
        if was is not None:
            self._put_drag_back(d, was)
            self._set_selection(set(sel[0]), set(sel[1]))
        self._spin_set(pivot, hit, *sel)
        return True

    def _spin_set(self, pivot, hit, bids, mids):
        axis, name = self._turn_axis_now(), getattr(self, "_pg_axis_override", None)
        locked = getattr(self, "_pg_locked_plane", None)
        n = np.asarray(_AXIS_VECS["z"], float)
        if axis != "z" or name is not None:
            n = np.asarray(_AXIS_VECS[axis if axis != "z" else name], float)
        elif locked is not None:
            n = np.asarray(locked[0], float)
        elif hit is not None and hit.get("normal") is not None:
            n = np.asarray(hit["normal"], float)
        note = ""
        if bids and abs(n[2]) < 0.999:
            n, note = np.asarray(_AXIS_VECS["z"], float), "Buildings stay upright, so this turns round the blue axis · "
        k = int(np.argmax(np.abs(n)))
        name = "xyz"[k] if abs(n[k]) > 1.0 - 1e-6 else None
        if name is not None:
            n = np.asarray(_AXIS_VECS[name], float)
        self._spin = {"pivot": np.asarray(pivot, float), "n": n / np.linalg.norm(n), "axis": name,
                      "bids": list(bids), "mids": list(mids)}
        self.cmd_bar.set_prompt("Click where the turn starts, or type an angle")
        self.statusBar().showMessage(note + "Centre set: click the direction to turn from, or type an angle · "
                                     "Esc cancels")
        self._pg_show(self._spin["pivot"], self._spin["n"], label="Centre", locked=True, render=True)

    def _spin_drop(self):
        self._spin = None
        self._pg_clear(render=True)

    def _pg_hover_move(self, x, y, *, render: bool = True) -> bool:
        st = self._spin if self.click_mode == "rotatebld" and self._drag is None else None
        if st is None:
            return super()._pg_hover_move(x, y, render=render)
        p = self._plane_point_n(*self._display_ray(x, y), st["pivot"], st["n"])
        arm = None if p is None else p - st["pivot"]
        self._pg_show(st["pivot"], st["n"], label="Centre", locked=True,
                      base_u=arm if arm is not None and float(np.linalg.norm(arm)) > 1e-6 else None, render=render)
        return True

    def _spin_press(self, x, y) -> bool:
        """The second click: the direction the turn starts from; from here it follows the mouse."""
        st = self._spin
        if st is None or self.click_mode != "rotatebld" or self._in_plan(x, y) or self._nav is not None:
            return False
        p = self._plane_point_n(*self._display_ray(x, y), st["pivot"], st["n"])
        if p is None or float(np.linalg.norm(p - st["pivot"])) < 1e-6:
            self.statusBar().showMessage("Click a little away from the centre: that is the direction to turn from")
            return True
        self._spin_begin(p, (x, y))
        return True

    def _spin_begin(self, p, at):
        st, self._spin = self._spin, None
        bids = [b for b in st["bids"] if self.project.building(b) is not None]
        mids = [m for m in st["mids"] if self.project.model(m) is not None]
        if not bids and not mids:
            self._pg_clear(render=True)
            return
        o, n = st["pivot"], st["n"]
        if p is None:
            side = np.cross(n, (0.0, 0.0, 1.0))
            p = o + (side / np.linalg.norm(side) if np.linalg.norm(side) > 1e-6 else np.array([1.0, 0.0, 0.0]))
        was = self._drag_snapshot()
        self._set_selection(set(bids), set(mids))
        if st["axis"] is None:  # square to a sloping face: the two-click fold turn (ui/turntools.py) does it
            self._fold_rot = {"pivot": o, "axis": n, "p1": o + n, "bids": bids, "mids": mids, "base": None,
                              "ref_u": None, "angle": 0.0, "checkpointed": False}
            if at is not None:
                self._fold_rot_click(*at)
            return
        if not self._begin_item_drag({"bid": bids[0] if bids else None, "mid": None if bids else mids[0],
                                      "pos": np.array([p[0], p[1], o[2]]) if st["axis"] == "z" else p}):
            return
        d = self._drag
        d["origin"], d["axis"] = o[:2].copy(), st["axis"]
        d["a0"] = math.atan2(p[1] - o[1], p[0] - o[0])
        if st["axis"] != "z":
            d["centre3"], d["start3"] = o.copy(), np.asarray(p, float)
        d["was"] = was
        self._hold_drag(d, at or (-1e9, -1e9))
        self._press_pos = None

    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        if self.click_mode != "rotatebld" or self._in_plan(x, y) or self._placing is not None \
                or self._axes_pick is not None:
            return False
        if self._model_hit(x, y) is not None:
            return False
        bids, mids = self._selection()
        if not bids and not mids:
            self.statusBar().showMessage("Click the thing to turn first, then the point to turn it round")
            return True
        pivot = self._ground_point(x, y)
        if pivot is None:
            return False
        self._spin_set(np.asarray(pivot, float)[:3], None, sorted(bids), sorted(mids))
        return True

