"""Dimension and Text as IngeTrazo's (a part of the main window, in ui/more_tools.PARTS). Our own code: IngeTrazo is
GPL, only what its tools do on screen was looked at.

Dimension
* A first click on the **body of an edge** (not at a corner or a middle) takes both its ends at once: the next click
  places the dimension (two clicks in all).
* Hints: "Click the first point of the dimension" / "Click the 2nd point, then place it".

Text
* Always **two clicks**: the point the label is about, then where the label goes (before, a click on empty space made a
  note at once). On empty space the text offered is the point's coordinates "(x, y, z)"; on an edge its length, on a
  face its area, as before.
* The leader goes where the mouse is (no 15 cm minimum, no jump to a default end).
* The text is asked in a **multi-line** box "Text" / "Label text:"; editing later uses the same box (blank or unchanged
  does nothing).
"""
from __future__ import annotations

import numpy as np
from PySide6 import QtWidgets

DIM_IDLE = "Click the first point of the dimension"
DIM_STARTED = "Click the 2nd point, then place it"
TEXT_IDLE = "Click a point for a label"
TEXT_STARTED = "Click where the label goes; the text is asked for next"


def ask_text(parent, text):
    """The multi-line "Text" box: the trimmed text, or None (Cancel or blank)."""
    got, ok = QtWidgets.QInputDialog.getMultiLineText(parent, "Text", "Label text:", text)
    got = (got or "").strip()
    return got if ok and got else None


class IngeAnnotate:
    def _install_inge_annotate(self) -> tuple:
        return [], {}

    def _su_tools_mode_changed(self, mode):
        super()._su_tools_mode_changed(mode)
        if mode == "dimension":
            self._hint(DIM_IDLE)
        elif mode == "text":
            self._hint(TEXT_IDLE)

    # ------------------------------------------------------------------ Dimension
    def _ext_tools_click(self, mode, x, y):
        if mode == "dimension":
            st = self._ext_state
            first = st is None or st.get("mode") != "dimension" or not st.get("pts")
            if first:
                got = self._ig_dim_edge(x, y)
                if got is not None:
                    a, b = got
                    self._ext_state = {"mode": "dimension", "pts": [a, b]}
                    self.statusBar().showMessage(f"{np.linalg.norm(b - a):.2f} m · click where the dimension line goes")
                    self._hint("Click where the dimension goes")
                    return True
        return super()._ext_tools_click(mode, x, y)

    def _ig_dim_edge(self, x, y):
        """Both ends of the edge whose body (not a corner or a middle) is under the mouse, else None."""
        raw = self._tape_point(x, y)
        if raw is None or not hasattr(self, "_ig_edge_under"):
            return None
        snapped = self._ext_snap(raw, x, y)
        if snapped is not None and float(np.linalg.norm(np.asarray(snapped, float) - np.asarray(raw, float))) > 1e-9:
            return None  # held by a corner or a middle: that point
        try:
            seg = self._ig_edge_under(x, y)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError):
            return None
        if seg is None:
            return None
        from ..gui import _world_to_display
        from .extension_tools import SNAP_PIXELS

        ren = self._renderer_at(x, y)
        a, b = seg
        for q in (a, b, (a + b) / 2.0):  # at an end or the middle: that point, not the edge
            sx, sy = _world_to_display(self.plotter, q, ren)[:2]
            if float(np.hypot(sx - x, sy - y)) <= SNAP_PIXELS:
                return None
        return seg

    def dimension_click_at(self, p) -> bool:
        ok = super().dimension_click_at(p)
        st = self._ext_state or {}
        n = len(st.get("pts", []))
        self._hint(DIM_STARTED if n == 1 else "Click where the dimension goes" if n == 2 else DIM_IDLE)
        return ok

    # ------------------------------------------------------------------ Text
    def _text_at(self, x, y):
        pending = getattr(self, "_text_callout_pending", None)
        if pending is not None:  # the second click: where the label goes, as the mouse is
            anc = np.asarray(pending["anchor"], float)
            return self._text_callout_commit(self._text_callout_endpoint_at(x, y, anc), exact=True)
        point, info = self._ig_tx_target(x, y)
        if point is None:
            return False
        if info is not None:  # on a corner, an edge or a face: sketchtools' first click (its length, area ...)
            ok = super()._text_at(x, y)
            self._hint(TEXT_STARTED)
            return ok
        p = np.asarray(point, float)[:3]  # empty space: the point's coordinates
        info = {"anchor": p.tolist(), "text": f"({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f})", "auto_kind": "note",
                "normal": None}
        from .. import section_fill

        anchor = np.asarray(info["anchor"], float)
        default_end = section_fill.default_leader_end(anchor, info.get("normal"))
        self._text_callout_pending = {**info, "auto_text": info["text"], "default_end": default_end.tolist()}
        self._show_preview([np.vstack([anchor, default_end])], [default_end], [info["text"] or "..."])
        self._hint(TEXT_STARTED)
        return True

    def _ig_tx_target(self, x, y):
        """(the point clicked, what it measures or None) as sketchtools._text_at's first click finds them."""
        from .. import section_fill

        mhit = self._model_hit(x, y) if hasattr(self, "_model_hit") else None
        hit = self._pick(x, y, self.model_actors)
        mesh_p = mhit["pos"] if mhit is not None else (hit[2] if hit is not None else None)
        point = mesh_p if mesh_p is not None else self._ground_point(x, y)
        pp = None
        if getattr(self, "osnap_on", True) and hasattr(self, "pinpoint_pick_3d"):
            pp = self.pinpoint_pick_3d(x, y, hit=mesh_p, allow_face=True, show=False)
            if pp is not None:
                point = pp.point
        if point is None:
            return None, None
        bid = mhit.get("bid") if isinstance(mhit, dict) else None
        normal = mhit.get("normal") if isinstance(mhit, dict) else None
        if bid is None and not (pp is not None and pp.kind in ("endpoint", "midpoint", "on_edge", "on_face")):
            return point, None
        info = section_fill.inspect_callout_target(self.project, point, bid=bid, normal=normal,
                                                   snap_kind=(pp.kind if pp is not None else None))
        if info["auto_kind"] in ("vertex", "edge", "face") and info["text"]:
            return point, info
        return point, None

    def _text_callout_commit(self, leader_end=None, exact=False) -> bool:
        pending = getattr(self, "_text_callout_pending", None)
        if pending is None:
            return super()._text_callout_commit(leader_end)
        self._text_callout_pending = None
        for name in ("preview", "preview_label"):
            self.plotter.remove_actor(name, render=False)
        anc = np.asarray(pending["anchor"], float)
        end = np.asarray(pending["default_end"] if leader_end is None else leader_end, float)
        if not exact and float(np.linalg.norm(end - anc)) < 0.15:  # (Enter: the default end)
            end = np.asarray(pending["default_end"], float)
        text = ask_text(self, pending["auto_text"])
        self._hint(TEXT_IDLE)
        if text is None:
            self.plotter.render()
            return False
        self.add_text_callout(text, anc, end, auto_kind=pending["auto_kind"], owner=pending.get("owner"))
        return True

    def edit_annotation(self, index: int, text: str | None = None) -> bool:
        anns = getattr(self.project, "annotations", [])
        if text is None and 0 <= index < len(anns):
            old = str(anns[index]["text"])
            text = ask_text(self, old)
            if text is None or text == old.strip():
                return False  # blank or unchanged: nothing
        return super().edit_annotation(index, text)
