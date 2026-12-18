"""The Guide Point tool (a part of the main window): one click leaves a guide point wherever the snap lands.

A corner, a midpoint, a centre, a spot on a face, the ground, the crossing of two guides: the point goes there. It is
the same guide point the Measure tool leaves (project.guide_points), so it snaps, is selected, erased, undone, saved
and deleted with the other guides (Edit › Delete Guides). Typing x,y,z places one exactly; @dx,dy,dz places one that
far from the last guide point. Each point is one undo step."""
from __future__ import annotations

import numpy as np

from .. import cad
from .section_box_part import add_tool

MODE = "guidepoint"
LABEL = "Guide Point"
ICON = "guide-point"
HINT = ("Guide Point: click where the point goes (corners, midpoints, centres, faces, the ground, guide crossings "
        "snap) · type x,y,z or @dx,dy,dz · Enter: done")
STEPS = ("Leave a guide point to draw and measure from.",
         ["Point at a corner, a midpoint, a centre, a face, the ground or where two guides cross.",
          "Click: a guide point is left there."],
         ["Type x,y,z: a guide point at exactly those coordinates",
          "Type @dx,dy,dz: that far from the last guide point",
          "Edit › Delete Guides takes all guides away; Ctrl+Z takes back the last point"])
PREVIEW = "#d946ef"  # the 3D snap's guide-point colour
SAME = 1e-4  # a guide point closer than this to another one is the same point
SIZE_PX = 9.0  # the half size of the cross that follows the mouse, in pixels


def typed_point(text, last, ground_z=0.0):
    """The point of *text* ("x,y", "x,y,z", "@dx,dy[,dz]", "d<a", "@d<a"), else None when it is no point at all.

    The @ forms are from *last*; a height not typed is the last point's, or *ground_z*. Raises cad.CadInputError
    when the text is meant as a point but can't be read (or there is no last point)."""
    raw = str(text or "").strip()
    if not raw or not (raw.startswith("@") or "," in raw or "<" in raw):
        return None
    last = None if last is None else tuple(float(c) for c in np.asarray(last, float)[:3])
    x, y, z = cad.parse_point(raw, last=last)
    if z is None:
        z = last[2] if raw.startswith("@") and last is not None else ground_z
    q = np.array([x, y, z], float)
    if not np.all(np.isfinite(q)):
        raise cad.CadInputError("That point is too far away")
    return q


class GuidePointPart:
    _gpt_at = None  # (point, what it snapped to) under the mouse

    def _install_guide_point(self) -> tuple:
        act = add_tool(self, MODE, LABEL, HINT, STEPS, ICON)
        tools = self._menu_named("Tools")
        acts = tools.actions()
        tape = self.tool_actions.get("tape")
        at = acts.index(tape) + 1 if tape in acts else len(acts)
        tools.insertAction(acts[at] if at < len(acts) else None, act)

        def run(text=""):
            if str(text).strip():
                return self.place_guide_point_typed(text)
            self._tool_chosen(MODE)
            return self.click_mode == MODE

        return [(MODE, "gpoint guidept", "Leave a guide point (GUIDEPOINT x,y,z places one exactly).", LABEL)], {
            MODE: run}

    # ------------------------------------------------------------------ the point
    def _gpt_ground_z(self) -> float:
        prj = self.project
        return float(prj.ground_z()) if hasattr(prj, "ground_z") else 0.0

    def _gpt_last(self):
        """The point @ counts from: the last guide point, else the command line's last point."""
        pts = getattr(self.project, "guide_points", None) or ()
        if len(pts):
            return np.asarray(pts[-1], float)[:3]
        last = getattr(self, "_last_pt", None)
        return None if last is None else np.array([*last[:2], last[2] if len(last) > 2 and last[2] is not None
                                                   else self._gpt_ground_z()], float)

    def _gpt_point(self, x, y, show=True):
        """(point, what it is) where a click at (x, y) leaves the guide point: the 3D snap (corners, midpoints, centres,
        guides and their crossings, faces), else the face under the mouse, else the ground (its own snaps)."""
        actors = list(getattr(self, "model_actors", ()) or []) + list(getattr(self, "sticker_actors", {}).values())
        hit = self._pick(x, y, actors) if actors else None
        on = None if hit is None else np.asarray(hit[2], float)
        p, what = on, "On Face"
        if getattr(self, "osnap_on", True) and hasattr(self, "pinpoint_pick_3d"):
            pp = self.pinpoint_pick_3d(x, y, base=None, hit=on, allow_face=True, show=show)
            if pp is not None:
                p, what = np.asarray(pp.point, float), pp.label or what
        elif hasattr(self, "_pp_clear"):
            self._pp_clear()
        if p is None:
            p, what = self._cad_point_at(x, y), "On Ground"
        if p is None:
            return None, None
        if hasattr(self, "_survey_snap"):
            p = self._survey_snap(p, x, y)  # onto a survey point near the mouse (ui/survey_tools.py)
        p = np.asarray(p, float)[:3]
        return (p, what) if np.all(np.isfinite(p)) else (None, None)

    def place_guide_point(self, q, what="") -> bool:
        """A guide point at *q*: one undo step. False when there is one there already."""
        q = np.asarray(q, float)[:3]
        if not np.all(np.isfinite(q)):
            return False
        prj = self.project
        if any(np.linalg.norm(np.asarray(g, float)[:3] - q) < SAME for g in prj.guide_points):
            self._hint("There is a guide point there already")
            return False
        prj.add_guide_point(q)
        self._last_pt = tuple(float(c) for c in q)  # the command line's @ counts from it too
        self._snap_cache = None
        self.render_guides()
        say = f"Guide point at {cad.format_point(q)}" + (f" ({what})" if what else "")
        self.statusBar().showMessage(say + " · drawing snaps to it · Edit › Delete Guides removes guides "
                                           "(Ctrl+Z to undo)")
        return True

    def place_guide_point_typed(self, text) -> bool:
        try:
            q = typed_point(text, self._gpt_last(), self._gpt_ground_z())
        except cad.CadInputError as e:
            self._hint(str(e))
            return False
        if q is None:
            self._hint("Type x,y,z, or @dx,dy,dz from the last guide point")
            return False
        return self.place_guide_point(q, "typed")

    def _gpt_show(self, x, y):
        """The point the click would leave: a cross there, its coordinates, and the snap's own dot and name."""
        p, what = self._gpt_point(x, y)
        self._gpt_at = None if p is None else (p, what)
        if p is None:
            self.plotter.remove_actor("preview", render=False)
            self.plotter.remove_actor("preview_label", render=False)
            self._preview_kept = None
            return
        r = SIZE_PX * self._gpt_metres_per_px(p)
        cross = [np.vstack([p - v, p + v]) for v in np.eye(3) * r]
        self._show_preview(cross, [p], [cad.format_point(p)], color=PREVIEW, label_color="#86198f")
        self.statusBar().showMessage(f"Guide Point: {what} · {cad.format_point(p)} · click to leave it, "
                                     "or type x,y,z")

    def _gpt_metres_per_px(self, p) -> float:
        """About how many metres one pixel of the view is at *p* (only the cross's size)."""
        try:
            ren = self.plotter.renderer
            cam = ren.GetActiveCamera()
            h = max(int(ren.GetSize()[1]), 1)
            if cam.GetParallelProjection():
                mpp = 2.0 * float(cam.GetParallelScale()) / h
            else:
                dist = max(float(np.linalg.norm(np.asarray(p, float)[:3] - np.array(cam.GetPosition(), float))), 0.1)
                mpp = 2.0 * dist * float(np.tan(np.radians(max(float(cam.GetViewAngle()), 1.0)) / 2)) / h
        except Exception:  # noqa: BLE001 - only the cross's size
            return 0.02
        return float(mpp) if np.isfinite(mpp) and mpp > 0 else 0.02

    # ------------------------------------------------------------------ the window's hooks
    def _gpt_click(self, x, y) -> bool:
        p, what = self._gpt_point(x, y, show=False)
        if p is None:
            self._hint("Point at the model or the ground")
            return True
        self.place_guide_point(p, what)
        self._gpt_show(x, y)
        return True

    def _cad_click(self, x, y, ctrl=False) -> bool:
        if super()._cad_click(x, y, ctrl):
            return True
        return self.click_mode == MODE and self._gpt_click(x, y)

    def _su_draw_click(self, x, y) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_click(x, y)
        return self._gpt_click(x, y)

    def _su_draw_move(self, x, y) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_move(x, y)
        self._gpt_show(x, y)
        return True

    def _pp_hover(self, x, y):
        if self.click_mode == MODE:  # the move above showed the snap already
            return getattr(self, "_pp_last", None)
        return super()._pp_hover(x, y)

    def _su_draw_typed(self, text) -> bool:
        if self.click_mode != MODE:
            return super()._su_draw_typed(text)
        try:
            q = typed_point(text, self._gpt_last(), self._gpt_ground_z())
        except cad.CadInputError as e:
            self._hint(str(e))
            return True
        if q is None:
            return False  # not a point: a command, perhaps
        self.place_guide_point(q, "typed")
        return True

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._gpt_at = None

    def _ext_finish(self) -> bool:
        if super()._ext_finish():
            return True
        if self.click_mode != MODE:
            return False
        self.set_mode("select")
        return True
