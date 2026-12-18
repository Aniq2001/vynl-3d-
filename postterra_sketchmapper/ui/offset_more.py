"""Offset outside a face and beside lines (a part of the main window).

The mouse inside the face copies its outline inwards, as before; outside it, outwards: on the wall round a window, or as
a flat face that stands alone where the building ends. With 3D lines selected, or a click on a line, the tool makes
parallel lines. Typed distances go to the side the mouse is on, minus to the other; a double-click repeats the last."""
from __future__ import annotations

import numpy as np

from .. import cad, lines3d, offsets


class OffsetMore:
    _lo = None  # the lines being offset: {"project", "runs", "planes", "d", "click"}
    _lo_last = None  # the last distance beside a line, with its side

    # ------------------------------------------------------------------ outside a face
    def _offset_distance(self, fd, p):
        d = super()._offset_distance(fd, p)
        if d is not None:
            return d
        poly, _o, _u, _v, q = self._face_2d(fd, p)
        if any(hole.contains(q) for hole in _holes(poly)):
            return None
        return -self._md_stepped(float(poly.exterior.distance(q))) or None

    def _finish_offset(self, d):
        if d >= 0:
            return super()._finish_offset(d)
        self._last_offset = d
        fd = self._face_draw
        self._cancel_drawing()
        prj, words = self.project, f"Offset {-d:.2f} m outwards"

        def edit():
            return prj._edit_drawn(fd["bid"], fd["pos"], fd["normal"], None,
                                   lambda s, f: offsets.offset_out(s, f, -d))

        try:
            offsets.offset_out(fd["solid"], fd["face"], -d)
        except offsets.NoRoom:
            m = offsets.face_round(prj, fd["solid"], fd["face"], -d)
            self._md_done([m.id], words + ": a flat face round it that stands alone")
            return True
        except ValueError as e:
            self._hint(str(e))
            return False
        return self._face_edit(edit, words + " · Push/Pull (P) the new face round it")

    def _face_typed(self, text) -> bool:
        if hasattr(self, "_ig_off_typed"):  # IngeTrazo's typed distance (ui/inge_offset.py)
            got = self._ig_off_typed(text)
            if got is not None:
                return got
        fd = self._face_draw
        mouse = getattr(self, "_last_mouse", None)
        if fd is not None and fd.get("mode") == "offset" and mouse is not None:
            p = self._on_face_plane(*mouse, fd)
            try:
                size = cad.parse_length(text)
            except cad.CadInputError:
                size = 0.0
            if p is not None and size and ((self._offset_distance(fd, p) or 1.0) < 0) != (size < 0):
                self._finish_offset(-abs(size))
                return True
            if size < 0:  # minus turns it round: the mouse is outside, so inwards
                self._finish_offset(-size)
                return True
        return super()._face_typed(text)

    # ------------------------------------------------------------------ beside lines
    def _face_tool_click(self, mode, x, y):
        if mode == "offset" and self._face_draw is None:
            if self._lo is not None:
                return self._lo_click(x, y)
            if self._md_ready() and self._lo_start(x, y):
                return True
        return super()._face_tool_click(mode, x, y)

    def _lo_ids(self, x, y) -> set:
        """The selected lines, or the line under the mouse."""
        mine = {m.id for m in self._md_shown_lines()}
        found = self._md_line_at(x, y) if mine else None
        if found is not None:
            from .more_drawing import _addr

            at = next((int(o.model_id) for a, o in zip(self.model_actors, self.model_objs)
                       if _addr(a) == _addr(found[0])), None)
            chosen = mine & set(self._selection()[1])
            return chosen if at in chosen else ({at} & mine)
        return mine & set(self._selection()[1])

    def _lo_start(self, x, y) -> bool:
        ids = self._lo_ids(x, y)
        if not ids:
            return False
        _o, ray = self._display_ray(x, y)
        try:
            runs = offsets.chains(self.project, ids)
            planes = [offsets.line_plane(P, -np.asarray(ray, float)) for P, _closed in runs]
        except ValueError as e:
            self._hint(str(e))
            return True
        self._lo = {"project": self.project, "runs": runs, "planes": planes, "d": None,
                    "click": self._click_stamp(x, y)}
        self._last_mouse = (x, y)
        self._hint("Move the mouse to one side and click, or type the distance · double-click repeats the last "
                   "Offset · Esc cancels")
        return True

    def _lo_distance(self, x, y):
        """The distance the mouse is beside the nearest of the lines."""
        st, best = self._lo, None
        for run, plane in zip(st["runs"], st["planes"]):
            p = self._plane_point_n(*self._display_ray(x, y), plane[0], plane[3])
            if p is not None:
                d = offsets.side_distance(run, plane, p)
                best = d if best is None or abs(d) < abs(best) else best
        return None if best is None else self._md_stepped(best)

    def _lo_click(self, x, y) -> bool:
        st = self._lo
        if st["project"] is not self.project:
            self._lo = None
            return False
        if self._clicked_again(st["click"], x, y):
            if not self._lo_last:
                self._hint("Move the mouse to one side and click, or type the distance")
                return True
            return self._lo_make(self._lo_last)
        d = self._lo_distance(x, y)
        return self._lo_make(d) if d else False

    def _lo_make(self, d) -> bool:
        st = self._lo
        try:
            runs = [r for run, plane in zip(st["runs"], st["planes"]) for r in offsets.parallel(run, plane, d)]
        except ValueError as e:
            self._hint(str(e))
            return False
        self._lo, self._lo_last = None, d
        self._cancel_drawing()
        self.project.checkpoint()
        m = lines3d.add_lines(self.project, runs)
        self._md_done([m.id], f"Parallel line {abs(d):.2f} m away")
        return True

    def _su_draw_move(self, x, y) -> bool:
        st = self._lo
        if st is None or self.click_mode != "offset":
            return super()._su_draw_move(x, y)
        self._last_mouse = (x, y)
        d = self._lo_distance(x, y)
        if d:
            st["d"] = d
            try:
                runs = [r for run, plane in zip(st["runs"], st["planes"]) for r in offsets.parallel(run, plane, d)]
            except ValueError:
                return True
            lines = [np.vstack([P, P[:1]]) if closed else P for P, closed in runs]
            self._show_preview(lines, [lines[0][len(lines[0]) // 2]], [f"Offset {abs(d):.2f} m"])
        return True

    def _su_draw_typed(self, text) -> bool:
        st = self._lo
        if st is None or self.click_mode != "offset":
            return super()._su_draw_typed(text)
        try:
            size = cad.parse_length(str(text))
        except cad.CadInputError as e:
            self._hint(str(e))
            return True
        if abs(size) < 1e-4:
            self._hint("Type a distance of more than 0")
        else:
            self._lo_make(size * (-1.0 if (st["d"] or self._lo_last or 1.0) < 0 else 1.0))
        return True

    def _tool_busy(self) -> bool:
        return bool(super()._tool_busy() or self._lo is not None)

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        self._lo = None


def _holes(poly) -> list:
    from shapely.geometry import Polygon

    return [Polygon(r) for r in poly.interiors]
