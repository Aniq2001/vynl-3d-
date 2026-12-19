"""A wall with a roof on it follows the mouse smoothly under Push/Pull (a part of the main window; the shapes are
push_path.py). Nothing else changes: the same distances, snaps and shapes, and the change itself is made as before.

* a mouse move that gives the same distance as the one before works nothing out again;
* between two shapes worked out already the corners are placed on their straight lines, in well under a millisecond; the
  next shape is worked out in the moment after a frame;
* where the mouse rests, and wherever the distance snaps to something, the shape is worked out in full."""
from __future__ import annotations

from PySide6 import QtCore

from ..push_path import PushPath

REST_MS = 120  # the mouse has not moved for this long: the full shape


class SmoothPush:
    def _push_shape(self, d, t: float) -> tuple:
        """Project.face_push_preview for the drag *d* at *t*."""
        prj, bid = self.project, d["ids"][0]
        copy, soft = bool(d.get("pushcopy", False)), d.get("soft")

        def solve(v):
            return prj.face_push_preview(bid, d["pos"], d["normal"], v, base=d["base"], soft=soft, copy=copy)

        if getattr(self, "synchronous", False) or d.get("base") is None:  # (a scripted run or a test)
            return solve(t)
        kept = d.get("_push_path")
        if kept is None or kept[0] != copy:
            kept = d["_push_path"] = (copy, PushPath(solve))
        path = kept[1]
        if d.get("_lvl_kind"):  # level with something: two faces may have become one just there
            return path.exact(t)
        got, full = path.at(t)
        was = d.get("_push_t")
        if was is not None and was != t:
            d["_push_way"] = 1.0 if t > was else -1.0
        d["_push_t"] = t
        self._push_later(d, t, full)
        return got

    def _push_timers(self) -> tuple:
        got = self.__dict__.get("_push_clocks")
        if got is None:
            idle = QtCore.QTimer(self, singleShot=True, interval=0, timeout=self._push_idle)
            rest = QtCore.QTimer(self, singleShot=True, interval=REST_MS, timeout=self._push_rest)
            got = self._push_clocks = (idle, rest)
        return got

    def _push_later(self, d, t, full: bool) -> None:
        idle, rest = self._push_timers()
        self._push_now = (d, t)
        idle.start()
        if full:
            rest.stop()
        else:
            rest.start()

    def _push_current(self):
        """(drag, distance, path) when the drag on the screen is still the one the timers were set for, else None."""
        d, t = self.__dict__.get("_push_now") or (None, None)
        if d is None or getattr(self, "_drag", None) is not d or d.get("t") != t or d.get("_push_path") is None:
            self._push_now = None
            return None
        return d, t, d["_push_path"][1]

    def _push_idle(self) -> None:
        now = self._push_current()
        if now is None:
            return
        d, t, path = now
        if path.ahead(t, d.get("_push_way", 1.0 if t >= 0 else -1.0)):
            self._push_timers()[0].start()  # after what the mouse has done meanwhile

    def _push_rest(self) -> None:
        now = self._push_current()
        if now is None or getattr(self, "_live", None) is None:
            return
        d, t, path = now
        try:
            V, F, K, s = path.exact(t)
        except ValueError:
            return
        self._live_show(d["ids"][0], V, F, K, solid=s)

    def _push_same(self, d, t) -> bool:
        """The drag shows this very shape already."""
        live = getattr(self, "_live", None)
        shown = d.get("_push_shown")
        key = (t, bool(d.get("pushcopy", False)), tuple(d["push_dir"]) if d.get("push_dir") is not None else None)
        d["_push_shown"] = key
        return (shown == key and live is not None and d.get("t") == t and live["bid"] == int(d["ids"][0])
                and live["drawn"] == tuple(id(a) for a in getattr(self, "model_actors", ())))
