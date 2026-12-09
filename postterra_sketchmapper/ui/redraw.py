"""Drawing once instead of many times.

One edit redraws the model, the stickers and the outlines, and each of those draws the 3D view (and the plan views)
straight away, so a single step of a drag drew everything three times. Inside ``with one_redraw(win):`` those draws
are only noted; the plans and the 3D view are drawn once when the block ends.
"""
from __future__ import annotations

import hashlib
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


def _restore(obj, name, old):
    if old is _MISSING:
        obj.__dict__.pop(name, None)
    else:
        setattr(obj, name, old)
