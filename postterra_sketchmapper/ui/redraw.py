"""Drawing once instead of many times.

One edit redraws the model, the stickers and the outlines, and each of those draws the 3D view (and the plan views)
straight away, so a single step of a drag drew everything three times. Inside ``with one_redraw(win):`` those draws
are only noted; the plans and the 3D view are drawn once when the block ends.
"""
from __future__ import annotations

import hashlib
import time
from contextlib import contextmanager

import numpy as np

_MISSING = object()


def piece_digest(o) -> bytes:
    """What surface *o* shows, as 16 bytes: its points, triangles and (with a picture) texture coordinates. The same
    shape in new arrays gives the same digest, so a redraw can keep the surface's actor from the last one."""
    h = hashlib.blake2b(digest_size=16)
    for a in (o.vertices, o.faces, o.uv if o.image is not None else None):
        if a is None:
            h.update(b"none")
            continue
        a = np.ascontiguousarray(a)
        h.update(f"{a.dtype.str}{a.shape}".encode())
        h.update(a.data)
    return h.digest()


@contextmanager
def one_redraw(win):
    if getattr(win, "_redraw_held", False):  # inside another block already: that one draws at its end
        yield
        return
    plotter = win.plotter
    due = {"view": False, "plan": False}

    def note_view(*args, **kwargs):
        due["view"] = True

    def note_plan(*args, **kwargs):
        due["plan"] = True

    # the instance's own attributes (if any) are put back afterwards; normally these are the class's methods
    old_render = plotter.__dict__.get("render", _MISSING)
    old_plan = win.__dict__.get("render_plan", _MISSING)
    win._redraw_held = True
    plotter.render = note_view
    win.render_plan = note_plan
    try:
        yield
    finally:
        _restore(plotter, "render", old_render)
        _restore(win, "render_plan", old_plan)
        win._redraw_held = False
        if due["plan"]:
            win.render_plan()
        if due["view"] or due["plan"]:
            plotter.render()
            pacer = getattr(win, "_nav_pacer", None)
            mark = getattr(pacer, "mark_drawn", None)
            if mark is not None:
                mark()


def _restore(obj, name, old):
    if old is _MISSING:
        obj.__dict__.pop(name, None)
    else:
        setattr(obj, name, old)


class RedrawCoalescer:
    """Coalesce bursts of view/plan redraw requests onto a single precise-timer frame tick.

    Rapid slider drags or property edits can ask for many redraws inside one 16 ms frame; this batches them into at
    most one ``render_plan`` + one ``plotter.render`` per frame budget. Inside ``with one_redraw(win):`` requests
    hand straight off to the held block so nothing is scheduled twice.
    """

    def __init__(self, win, fps: float = 60.0):
        from PySide6 import QtCore
        from PySide6.QtCore import Qt

        self._win = win
        self._interval = 1.0 / max(1.0, float(fps))
        self._last = None
        self._view = False
        self._plan = False
        parent = win if isinstance(win, QtCore.QObject) else None
        self._timer = QtCore.QTimer(parent, singleShot=True, timeout=self.flush)
        self._timer.setTimerType(Qt.PreciseTimer)

    def set_fps(self, fps: float) -> None:
        self._interval = 1.0 / max(1.0, float(fps))

    def is_pending(self) -> bool:
        return self._view or self._plan

    def request_view(self) -> None:
        if getattr(self._win, "_redraw_held", False):
            self._win.plotter.render()
            return
        self._view = True
        self._schedule()

    def request_plan(self) -> None:
        if getattr(self._win, "_redraw_held", False):
            self._win.render_plan()
            return
        self._plan = True
        self._schedule()

    def _schedule(self) -> None:
        now = time.perf_counter()
        if self._last is None or now - self._last >= self._interval:
            self.flush()
            return
        if not self._timer.isActive():
            wait_ms = max(1, round((self._interval - (now - self._last)) * 1000.0))
            self._timer.start(wait_ms)

    def flush(self) -> None:
        self._timer.stop()
        if not (self._view or self._plan):
            return
        plan, view = self._plan, self._view
        self._plan = self._view = False
        self._last = time.perf_counter()
        if plan:
            self._win.render_plan()
        if view or plan:
            self._win.plotter.render()
            pacer = getattr(self._win, "_nav_pacer", None)
            mark = getattr(pacer, "mark_drawn", None)
            if mark is not None:
                mark()

    def cancel(self) -> None:
        self._timer.stop()
        self._view = self._plan = False


def set_point_labels(actor, points, labels) -> bool:
    """Give a label actor made by ``plotter.add_point_labels`` new places and texts, keeping the actor (making it
    again on each mouse move took a few ms). False if the actor is not built that way: then make a new one."""
    try:
        data = actor.GetMapper().GetInputConnection(0, 0).GetProducer().GetInputDataObject(0, 0)
    except AttributeError:
        return False
    if data is None:
        return False
    import pyvista as pv
    from vtkmodules.vtkCommonCore import vtkStringArray

    new = pv.PolyData(np.asarray(points, float).reshape(-1, 3))
    texts = vtkStringArray()
    texts.SetName("labels")
    for text in labels:
        texts.InsertNextValue(str(text))
    new.GetPointData().AddArray(texts)
    data.ShallowCopy(new)  # (marks it changed: the labels are placed again at the next frame)
    return True

