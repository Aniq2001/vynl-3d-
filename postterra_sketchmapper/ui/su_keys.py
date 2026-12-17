"""The keys of SketchUp's Quick Reference Card that the other tools don't cover yet, for the main window (a mixin
placed first in MainWindow's bases, chaining the hooks it takes over with super()).

Typed values (the command line, as SketchUp's Measurements box):

* **24s** in Circle: circles get 24 sides; right after a circle is drawn it is made again with them (one undo step).
* **5r / 12s** right after a Curve bend: the bent wall's radius becomes 5 m; the arc is made of 12 pieces.
* **10m** (a length with its unit: 850cm, 1200mm) right after a Scale drag: the side you pulled becomes that long,
  the rest in step. A plain number (1.5) is still a factor.
* **3:12** wherever an angle is typed (Rotate): a slope, rise over run (cad.parse_angle).
* **x5** right after a Ctrl copy with Move or Rotate: X goes to the command line (instead of picking Text), so x5
  makes the array as 5x does.
* A number (35, 35deg) with the **Zoom** tool: the field of view.

Push/Pull with **Ctrl** held at the press (or Ctrl tapped first: the tool says *Copy*): a pull leaves the face where
it was, as a line round the new part, whose sides are faces of their own (the walls round it don't stretch).

Held keys (as SketchUp's inference locks): **Shift** held during a Move drag holds it to the axis it is going along
most (red, green or blue) until let go; **Alt** (or Shift) held while drawing a Line or Polygon side on the ground holds
the side to the red or green axis it is nearest.

Camera: **Shift** + drag in Zoom changes the field of view (drag up: narrower); **Ctrl** or **Alt** held in Orbit
turns freely, the horizon may tilt (no gravity); **Shift** held in an Orbit drag (LMB or MMB) or MMB+LMB chord pans.

Eraser: **Shift**+click hides an edge or object; **Ctrl**+click on a line of a building softens it (the line goes, the
faces each side read as one surface); **Ctrl+Shift**+click (or **Alt**+click) unsoftens it (hardened: drawn even on a
soft fold; clicking again puts it back as it was).

Protractor: a tap of **Ctrl** switches between making a guide line (as before) and only measuring the angle.
Flip Along (right-click menu) chosen with **Ctrl** held flips a copy (red or green), the original stays.

Line on a wall or roof: a length typed (2.5, 120cm) puts the next point that far from the last one, the way the mouse
points (as on the ground).

Select clicks: **Ctrl** adds what is clicked, **Shift** adds it or takes it out, **Ctrl+Shift** takes it out (as the
selection box does already).
"""
from __future__ import annotations

import math
import re

import numpy as np
from PySide6 import QtCore
from PySide6.QtCore import Qt

from .. import cad
from ..modeling import arc_steps

_SEGMENTS = re.compile(r"^\s*(\d+)\s*s\s*$", re.I)
_RADIUS = re.compile(r"^\s*(.*\S)\s*r\s*$", re.I)
_UNIT = re.compile(r"\d\s*(?:(?:mm|cm|km|m|ft|in)\b|['\"′″])", re.I)


def parse_segments(text: str) -> int | None:
    """24 from "24s" (SketchUp's segments), None for anything else."""
    m = _SEGMENTS.match(text or "")
    return int(m.group(1)) if m and int(m.group(1)) > 0 else None


def parse_radius(text: str) -> float | None:
    """5.0 from "5r" (SketchUp's radius for an arc), None for anything else."""
    m = _RADIUS.match(text or "")
    if not m:
        return None
    try:
        r = cad.parse_length(m.group(1))
    except cad.CadInputError:
        return None
    return r if r > 0 else None


def has_length_unit(text: str) -> bool:
    """Whether *text* is a length with its unit (10m, 850cm), not a bare number."""
    return bool(_UNIT.search(text or ""))


def bulge_for_radius(chord: float, radius: float) -> float:
    """How far the middle of an arc of *radius* over a *chord* stands off it (the smaller arc)."""
    half = float(chord) / 2.0
    if radius < half - 1e-9:
        raise ValueError(f"A radius of {radius:.2f} m is too small for this {chord:.2f} m wall: at least "
                         f"{half:.2f} m")
    return float(radius) - math.sqrt(max(float(radius) ** 2 - half * half, 0.0))


def per_turn_for_segments(n: int, chord: float, bulge: float) -> int:
    """The sides a full turn would have (bulge_arc's per_turn) for the arc over *chord* to be *n* pieces (rounded up
    to an even count: an arc keeps a corner at its middle)."""
    want = int(n) + int(n) % 2
    sweep = 4.0 * math.atan2(2.0 * abs(float(bulge)), float(chord))
    guess = max(3, int(want * 2 * math.pi / max(sweep, 1e-9)))
    for per_turn in sorted(range(max(3, guess - 3), guess + 4), key=lambda p: abs(p - guess)):
        k = arc_steps(sweep, per_turn)
        if k + k % 2 == want:
            return per_turn
    return guess


HOLD_KEYS = (Qt.Key_Shift, Qt.Key_Alt)
AXIS_NAMES = {"x": "red (X)", "y": "green (Y)", "z": "blue (up)"}


def dominant_axis(v) -> str | None:
    """"x", "y" or "z": the axis *v* goes along most; None when it hardly goes anywhere."""
    v = np.zeros(3) if v is None else np.asarray(list(v) + [0.0] * (3 - len(v)), float)[:3]
    if float(np.linalg.norm(v)) < 1e-6:
        return None
    return "xyz"[int(np.argmax(np.abs(v)))]


EDGE_NEAR_PX = 10  # the Eraser's Ctrl / Alt: how near a line (screen pixels) the click must be
FOV_DEG_PER_PX = 0.1  # Shift + drag in Zoom: 300 pixels up narrows the view 30 degrees


def _turned(v, axis, deg: float) -> np.ndarray:
    """*v* turned *deg* degrees about the unit *axis* (right hand)."""
    k = np.asarray(axis, float)
    v = np.asarray(v, float)
    t = math.radians(deg)
    return v * math.cos(t) + np.cross(k, v) * math.sin(t) + k * float(np.dot(k, v)) * (1.0 - math.cos(t))


def free_orbit_camera(cam, pivot, azimuth: float, elevation: float):
    """Orbit with no gravity (SketchUp's Orbit with Ctrl on Windows, or Alt): *azimuth* degrees round the screen's up
    and *elevation* degrees over its right (the camera rises), both about *pivot*. The view is not levelled: the
    horizon may tilt."""
    p = np.asarray(pivot, float)
    c, f = np.array(cam.GetPosition(), float), np.array(cam.GetFocalPoint(), float)
    up = np.array(cam.GetViewUp(), float)
    dop = (f - c) / max(float(np.linalg.norm(f - c)), 1e-12)
    up = up - dop * float(np.dot(up, dop))
    up = up / max(float(np.linalg.norm(up)), 1e-12)
    right = np.cross(dop, up)
    for axis, deg in ((up, azimuth), (-right, elevation)):
        c, f, up = p + _turned(c - p, axis, deg), p + _turned(f - p, axis, deg), _turned(up, axis, deg)
    cam.SetPosition(*c)
    cam.SetFocalPoint(*f)
    cam.SetViewUp(*up)
    cam.OrthogonalizeViewUp()


class _HoldKeys(QtCore.QObject):
    """Shift / Alt pressed and let go over the 3D view (SketchUp's held inference locks)."""

    def __init__(self, win):
        super().__init__(win)
        self.win = win

    def eventFilter(self, obj, e):
        t = e.type()
        if t in (QtCore.QEvent.KeyPress, QtCore.QEvent.KeyRelease) and e.key() in HOLD_KEYS                 and not e.isAutoRepeat():
            if t == QtCore.QEvent.KeyPress:
                self.win._hold_lock_on(e.key())
            else:
                self.win._hold_lock_off(e.key())
        return False


class SuKeys:
    """Mixed into MainWindow (see the module docstring)."""

    def _init_su_keys(self):
        self._hold_keys = _HoldKeys(self)
        self.plotter.interactor.installEventFilter(self._hold_keys)

    # ------------------------------------------------------------------ typed values
    def _su_keys_typed(self, text) -> bool:
        """cadtools._cmd_submit: True when *text* was one of the typed values above."""
        if hasattr(self, "_arc3_typed") and self._arc3_typed(text):  # 3 Point Arc: 12s, a length (ui/arc3.py)
            return True
        if hasattr(self, "_su_draw_typed") and self._su_draw_typed(text):  # Freehand, Arc, Pie
            return True
        if self.click_mode == "zoom":
            try:
                self.set_field_of_view(cad.parse_angle(text))
            except cad.CadInputError:
                return False
            return True
        n = parse_segments(text)
        d = self._recent_drag()
        if d is not None and d["kind"] == "curve" and (n is not None or parse_radius(text) is not None
                                                    or "segments" in d):
            return self._typed_curve(d, text, n)
        if d is not None and d["kind"] == "scale" and has_length_unit(text):
            return self._typed_scale_length(d, text)
        if n is not None and self.click_mode in ("circle", "ngon"):
            return self._typed_circle_sides(n)
        return False

    def _recent_drag(self):
        """The last drag, while a typed number still makes it exact (sketchtools._remember_drag)."""
        d = getattr(self, "_last_drag", None)
        return d if d is not None and len(self.project._undo) == self._last_drag_undo else None

    def _array_possible(self) -> bool:
        """Right after a Ctrl copy with Move or Rotate: x5 makes an array (cadtools._TypeToCommandLine)."""
        d = self._recent_drag()
        return bool(d is not None and d.get("copy") and d["kind"] in ("move", "rotate"))

    def _typed_circle_sides(self, n: int) -> bool:
        box = self._round_sides_box()  # the Circle's or the equal-sided Polygon's (ui/ngon.py)
        what = "Polygon" if self.click_mode == "ngon" else "Circle"
        sides = min(max(n, box.minimum()), box.maximum())
        box.setValue(sides)
        note = "" if sides == n else f" ({what.lower()}s have {box.minimum()} to {box.maximum()})"
        last = getattr(self, "_su_circle", None)
        if (last is not None and last[4] == self.click_mode and self._circle_center is None  # no new centre clicked
                and len(self.project._undo) == last[2] and self.project._undo[-1] is last[3]):  # (flat or a block)
            center, radius = last[0], last[1]
            self.undo()  # the circle just drawn goes, and comes back with its new sides: one undo step still
            self._circle_center = np.asarray(center, float)
            self._circle_radius(radius)
            msg = f"{what} made again with {sides} sides{note}"
        else:
            msg = f"{what}s now have {sides} sides{note}"
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)
        return True

    def _circle_radius(self, radius):
        """sketchtools._circle_radius, remembering the circle so 24s right after it can make it again."""
        center = getattr(self, "_circle_center", None)
        center = None if center is None else np.array(center, float)
        done = super()._circle_radius(radius)
        if done and center is not None and self.project._undo:
            self._su_circle = (center, float(radius), len(self.project._undo), self.project._undo[-1],
                               self.click_mode)
        return done

    def _typed_curve(self, d, text, n) -> bool:
        """After a Curve bend: 12s (pieces), 5r (radius), or, once the pieces are set, a bulge that keeps them."""
        prj = self.project
        r = parse_radius(text)
        try:
            if n is not None:
                bulge = float(d.get("t", 0.0))
                if abs(bulge) < 1e-6:
                    raise ValueError("Bend the wall first, then type the pieces (12s)")
                d["segments"] = n
                msg = f"Wall bent in {n + n % 2} pieces"
            elif r is not None:
                bulge = math.copysign(bulge_for_radius(d["chord"], r), d.get("t", 0.0) or 1.0)
                msg = f"Wall bent to a radius of exactly {r:.2f} m ({abs(bulge):.2f} m {'out' if bulge > 0 else 'in'})"
            else:
                try:
                    bulge = cad.parse_length(text)
                except cad.CadInputError:
                    return False
                msg = f"Wall bent exactly {abs(bulge):.2f} m {'out' if bulge >= 0 else 'in'}"
            per_turn = self.circle_sides.value()
            if "segments" in d and abs(bulge) > 1e-6:
                per_turn = per_turn_for_segments(d["segments"], d["chord"], bulge)
            prj.curve_wall(d["ids"][0], d["ring"], d["edge"], bulge, per_turn=per_turn, checkpoint=False,
                           base=d["base"])
            d["t"] = bulge
        except ValueError as e:
            self.cmd_bar.log(str(e))
            return True
        self._after_model_change()
        self._last_drag_undo = len(prj._undo)
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        return True

    def _typed_scale_length(self, d, text) -> bool:
        """A length after a Scale drag: the side pressed on (east/west: the width, north/south: the depth) becomes
        that long, as SketchUp's typed length for the grip pulled."""
        try:
            length = cad.parse_length(text)
        except cad.CadInputError as e:
            self.cmd_bar.log(str(e))
            return True
        bounds = self.project._pose_bounds(d["base"])
        if bounds is None or abs(length) < 1e-6:
            self.cmd_bar.log("Type a non-zero length, like 10m or -10m")
            return True
        lo, hi = np.asarray(bounds[0], float), np.asarray(bounds[1], float)
        size, ctr = hi - lo, (lo + hi) / 2
        pos = np.asarray(d["pos"], float)
        across = [abs(pos[k] - ctr[k]) / max(size[k] / 2, 1e-9) for k in (0, 1)]
        k = 0 if across[0] >= across[1] else 1
        if size[k] < 1e-6:
            k = 1 - k
        factor = float(length / max(size[k], 1e-9))  # a plain float: its repr is the typed text
        if not self._typed_after_drag(repr(factor)):
            return False
        side = "width" if k == 0 else "depth"
        msg = f"Scaled so its {side} is exactly {length:.2f} m (× {factor:.3g})"
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ Select: Ctrl adds, Shift toggles, both take out
    def _shift_held(self) -> bool:
        """Shift down at the click: the 3D view's last mouse event, or the keyboard now."""
        from PySide6 import QtWidgets
        from PySide6.QtCore import Qt

        try:
            if self.plotter.iren.interactor.GetShiftKey():
                return True
        except AttributeError:
            pass
        return bool(QtWidgets.QApplication.keyboardModifiers() & Qt.ShiftModifier)

    def _su_select_click(self, x, y, ctrl, shift):
        """gui.click_at in the Select tool: SketchUp's keys on a click, Ctrl adds, Shift adds or takes out, Ctrl+Shift
        takes out (gui's own Ctrl click adds or takes out, as Shift does here). None: a plain click, gui's own."""
        if shift is None:
            shift = self._shift_held()
        if not (ctrl or shift):
            return None
        before_b, before_m = set(self._selected_building_ids()), set(self.selected_models)
        done = self.click_at(x, y, True, keys=False)  # keeps the selection, turns what was clicked on or off
        after_b, after_m = set(self._selected_building_ids()), set(self.selected_models)
        hit_b, hit_m = before_b ^ after_b, before_m ^ after_m
        if not shift:  # Ctrl: adds only
            want_b, want_m = before_b | hit_b, before_m | hit_m
        elif ctrl:  # Ctrl+Shift: takes out only
            want_b, want_m = before_b - hit_b, before_m - hit_m
        else:
            return done
        if (want_b, want_m) != (after_b, after_m):
            self._set_selection(want_b, want_m)
            self.plotter.render()
        return done

    # ------------------------------------------------------------------ Push/Pull: Ctrl pulls a copy of the face
    def _pushpull_copy(self) -> bool:
        """Push/Pull pressed with Ctrl held, or after a tap of Ctrl turned copying on."""
        if self.click_mode != "pushpull":
            return False
        try:
            held = bool(self.plotter.iren.interactor.GetControlKey())
        except AttributeError:
            held = False
        return held or getattr(self, "_copy_mode", None) == "pushpull"

    def _ctrl_tapped(self):
        """sketchup_extras._CtrlTap: in Push/Pull a tap of Ctrl turns copying on or off; in the Protractor it switches
        between making guides and only measuring."""
        if self.click_mode == "protractor":
            self._protractor_measure = not getattr(self, "_protractor_measure", False)
            self._hint("Protractor: measures the angle only, no guide · tap Ctrl to make guides again"
                       if self._protractor_measure else "Protractor: makes a guide line at the angle · tap Ctrl to "
                       "only measure")
            return True
        if self.click_mode != "pushpull":
            return super()._ctrl_tapped()
        on = getattr(self, "_copy_mode", None) != "pushpull"
        self._copy_mode = "pushpull" if on else None
        self._hint("Copy: the next Push/Pull makes a new part and leaves a line where the face was · tap Ctrl again "
                   "to stop" if on else "Copy off: Push/Pull moves the face itself")
        return True

    # ------------------------------------------------------------------ Shift held in Move, Alt held in Line
    def _mouse_xy(self):
        return self.plotter.iren.interactor.GetEventPosition()

    def _hold_lock_on(self, key) -> bool:
        """Shift pressed during a Move drag, or Alt / Shift while a Line side is drawn on the ground: hold it to the
        axis it is going along most, until the key is let go."""
        d = self._drag
        if d is not None and d.get("kind") == "move":
            if key != Qt.Key_Shift:
                return False
            axis = dominant_axis(d.get("last"))
            if axis is None or self._move_lock(d) is not None:
                return False  # not moving yet, or an arrow key holds it already
            d["lock"], d["held_lock"] = axis, True
            self._drag_update(*self._mouse_xy())
            self.statusBar().showMessage(f"Locked to the {AXIS_NAMES[axis]} axis while Shift is held")
            return True
        if self.click_mode in ("poly", "line") and self._draw_pts and getattr(self, "_axis_lock", None) is None:
            x, y = self._mouse_xy()
            p = self._ground_point(x, y)
            if p is None:
                return False
            axis = dominant_axis(np.asarray(p[:2], float) - np.asarray(self._draw_pts[-1], float))
            if axis is None:
                return False
            self._axis_lock = {"axis": axis, "mode": self.click_mode, "base": None, "held": True}
            self._update_preview(x, y)
            self.plotter.render()
            name = "Alt" if key == Qt.Key_Alt else "Shift"
            self.statusBar().showMessage(f"Locked to the {AXIS_NAMES[axis]} axis while {name} is held")
            return True
        return False

    def _hold_lock_off(self, key) -> bool:
        d = self._drag
        if d is not None and d.get("held_lock") and key == Qt.Key_Shift:
            d["lock"] = None
            d.pop("held_lock", None)
            self._clear_lock_line()
            self._drag_update(*self._mouse_xy())
            self.statusBar().showMessage("Axis lock off")
            return True
        lock = getattr(self, "_axis_lock", None)
        if lock is not None and lock.get("held"):
            self._axis_lock = None
            if self._draw_pts:
                self._update_preview(*self._mouse_xy())
                self.plotter.render()
            self.statusBar().showMessage("Axis lock off")
            return True
        return False

    # ------------------------------------------------------------------ Zoom with Shift: the field of view
    def _nav_fov(self, cam, dy) -> float:
        """navigation._nav_move: a Shift + drag in Zoom, *dy* pixels up, narrows the field of view."""
        deg = float(min(max(cam.GetViewAngle() - dy * FOV_DEG_PER_PX, 1.0), 120.0))
        cam.SetViewAngle(deg)
        self.statusBar().showMessage(f"Field of view {deg:.0f}°" + (" (it shows in Perspective)"
                                                                     if cam.GetParallelProjection() else ""))
        return deg

    # ------------------------------------------------------------------ Eraser: Ctrl softens a line, Alt shows it again
    def _su_alt_held(self) -> bool:
        from PySide6 import QtWidgets

        try:
            if self.plotter.iren.interactor.GetAltKey():
                return True
        except AttributeError:
            pass
        return bool(QtWidgets.QApplication.keyboardModifiers() & Qt.AltModifier)

    def _su_edge_near(self, x, y, bid):
        """(a, b): the ends of the building's wall line nearest the click, within EDGE_NEAR_PX, or None."""
        from ..project import _solid_of

        b = self.project.building(bid)
        if b is None:
            return None
        s = _solid_of(b)
        ren = self._renderer_at(x, y)

        def disp(p):
            ren.SetWorldPoint(*p, 1.0)
            ren.WorldToDisplay()
            return np.array(ren.GetDisplayPoint()[:2])

        m = np.array([x, y], float)
        best = None
        for i, j in s.edges():
            da, db = disp(s.vertices[i]), disp(s.vertices[j])
            d = db - da
            t = float(np.clip(np.dot(m - da, d) / max(float(np.dot(d, d)), 1e-9), 0.0, 1.0))
            px = float(np.linalg.norm(m - (da + t * d)))
            if px <= EDGE_NEAR_PX and (best is None or px < best[0]):
                best = (px, s.vertices[i].copy(), s.vertices[j].copy())
        return None if best is None else best[1:]

    def _su_hide_edge_click(self, x, y) -> bool:
        """sketchtools._sketch_click in the Eraser with Shift: hide the building edge under the mouse (unless the
        building is inside a closed group, in which case _hide_at hides the group)."""
        hit = self._model_hit(x, y)
        if hit is None or hit.get("mid") is not None or hit.get("bid") is None:
            return False
        bid = hit["bid"]
        prj = self.project
        if prj.groups and prj.pick_target("building", bid, getattr(self, "edit_context", None)) is not None:
            return False
        edge = self._su_edge_near(x, y, bid)
        if edge is None:
            return False
        a, b = edge
        try:
            prj.mark_edge(bid, a, b, "hidden")
        except ValueError:
            return False
        self._after_model_change(select=[bid])
        msg = "Edge hidden (Shift+Eraser) · Ctrl+Shift+click or Edit > Unhide All shows it again"
        self._hint(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        return True

    def _soften_click(self, x, y, ctrl=False, shift=None) -> bool:
        """sketchtools._sketch_click in the Eraser: Ctrl softens the line clicked, Ctrl+Shift or Alt unsoftens it."""
        alt = self._su_alt_held()
        shift_on = self._shift_held() if shift is None else bool(shift)
        unsoften = bool(alt or (ctrl and shift_on))
        if not (ctrl or unsoften):
            return False
        hit = self._model_hit(x, y)
        bid = None if hit is None else hit.get("bid")
        if bid is None:
            self._hint("Click on a line of a building" + (" to unsoften it" if unsoften else " to soften it"))
            return True
        edge = self._su_edge_near(x, y, bid)
        if edge is None:
            self._hint("Click right on a line (an edge) of the building")
            return True
        from ..project import _solid_of
        from ..solid import mark_key

        a, b = edge
        now = (_solid_of(self.project.building(bid)).marks or {}).get(mark_key(a, b))
        if unsoften:
            kind, msg = (None, "Line back as it was") if now == "hard" else (
                "hard", "Line unsoftened (shown again) · Ctrl+Shift+click or Alt+click again to reset")
        else:
            kind, msg = "soft", "Line softened: faces read as one surface · Ctrl+Shift+click (or Alt) unsoftens"
        try:
            self.project.mark_edge(bid, a, b, kind)
        except ValueError as e:
            self._hint(str(e))
            self.statusBar().showMessage(str(e))
            return True
        self._after_model_change(select=[bid])
        self._hint(msg)
        self.statusBar().showMessage(msg + " (Ctrl+Z to undo)")
        return True

    # ------------------------------------------------------------------ Protractor: Ctrl measures only
    def add_angle_guide(self, centre, base_u, degrees: float) -> bool:
        """sketchup_tools.add_angle_guide, or, after a tap of Ctrl in the Protractor, the angle measured only."""
        if self.click_mode != "protractor" or not getattr(self, "_protractor_measure", False):
            return super().add_angle_guide(centre, base_u, degrees)
        self._su_state = None
        self._cancel_drawing()
        msg = f"Angle {float(degrees):.1f}° (measured only, no guide · tap Ctrl to make guides again)"
        self.cmd_bar.log(msg)
        self.statusBar().showMessage(msg)
        return True

    # ------------------------------------------------------------------ Line on a face: a typed length
    def _face_line_length(self, fd, text):
        """facetools._face_typed for a Line on a face: a length puts the next point that far from the last one, the
        way the mouse points. None when *text* is not a length (R 9.5 and the rest go on as before)."""
        try:
            length = cad.parse_length(text)
        except cad.CadInputError:
            return None
        path = fd.get("path") or []
        mouse = getattr(self, "_last_mouse", None)
        p = None if mouse is None or not path else self._on_face_plane(*mouse, fd)
        if p is None:
            self._hint("Move the mouse the way the line should go, then type its length")
            return True
        n = np.asarray(fd["normal"], float)
        d = np.asarray(p, float) - path[-1]
        d = d - n * float(np.dot(d, n))  # in the face's plane
        if float(np.linalg.norm(d)) < 1e-6 or length <= 0:
            self._hint("Move the mouse the way the line should go, then type a length above 0")
            return True
        q = path[-1] + d / float(np.linalg.norm(d)) * length
        return bool(self._line_click(fd, q)) or True
