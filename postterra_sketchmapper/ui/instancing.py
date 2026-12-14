"""Copies of a component share their geometry: one VTK mapper (one upload to the graphics card) for all of them,
each copy an actor of its own placed by a user matrix (Speed for big scenes, switch "speed").

``Project.model_objects`` marks the surfaces that may share (``SceneObject.instance`` and ``.source``). Their
``vertices`` stay in world coordinates as everyone else expects; only the actor draws the part's local geometry.

The first copy of a part is made by ``plotter.add_mesh`` as any surface is, the others are cloned from it
(``add_mesh`` for each of 1,500 surfaces took 2 s).
"""
from __future__ import annotations

import pyvista as pv
from vtkmodules.vtkCommonMath import vtkMatrix4x4


def _vtk_matrix(m) -> vtkMatrix4x4:
    out = vtkMatrix4x4()
    out.DeepCopy([float(x) for x in m.ravel()])
    return out


class Instancer:
    """The shared mappers of one redraw. Those of the last redraw are kept while the very same part arrays are
    drawn again (an entry holds its part, so the arrays' ids cannot be handed to other arrays meanwhile)."""

    def __init__(self, win):
        self.win = win
        self.old = getattr(win, "_shared_mappers", {})
        self.new: dict = {}  # key -> (vertices, faces, uv, mapper)
        self.props = win.__dict__.setdefault("_shared_props", {})  # (textured, smooth) -> property as add_mesh made it

    def _entry(self, obj, smooth):
        key = obj.instance[0] + (smooth,)
        e = self.new.get(key)
        if e is None:
            e = self.old.get(key)
            p = obj.source
            if e is None or e[0] is not p.vertices or e[1] is not p.faces or (obj.uv is not None and e[2] is not p.uv):
                return key, None
            self.new[key] = e
        return key, e

    def keep(self, obj, actor, smooth) -> None:
        """Place *actor* at its copy's place and give it the mapper its copies draw with (its own becomes that
        mapper when it is the first)."""
        key, e = self._entry(obj, smooth)
        if e is None:
            p = obj.source
            self.new[key] = (p.vertices, p.faces, p.uv, actor.GetMapper())
        elif actor.GetMapper().__this__ != e[3].__this__:
            actor.SetMapper(e[3])
        matrix = obj.instance[1]
        actor.SetUserMatrix(_vtk_matrix(matrix))
        actor._pt_matrix = matrix  # marks it as sharing: ui/copy_glyphs.py, not ui/batch.py, stands in for it
        v = obj.vertices  # VTK's own bounds of a turned copy are those of its turned box, too big for Fit
        lo, hi = v.min(axis=0), v.max(axis=0)
        actor._pt_box = (lo[0], hi[0], lo[1], hi[1], lo[2], hi[2])

    def actor_for(self, obj, texture, colour, smooth, name):
        """A new model actor for copy *obj* drawn with its copies' mapper, in the 3D view; None when there is no
        mapper to share yet (the caller makes this one with ``add_mesh`` from ``local_mesh`` and calls ``first``)."""
        _key, e = self._entry(obj, smooth)
        prop = self.props.get((texture is not None, smooth))
        if e is None or prop is None:
            return None
        prop = prop.copy()
        actor = pv.Actor(prop=prop, name=name)
        actor.SetMapper(e[3])
        if texture is not None:
            actor.SetTexture(texture)
        prop.color = "white" if texture is not None else colour
        self.keep(obj, actor, smooth)
        self.win.plotter.renderer.AddActor(actor)
        return actor

    def local_mesh(self, obj):
        from ..gui import poly_mesh

        p = obj.source
        return poly_mesh(p.vertices, p.faces, p.uv if obj.uv is not None and obj.image is not None else None)

    def first(self, obj, actor, textured: bool, smooth) -> None:
        """*actor* was just made by add_mesh from ``local_mesh(obj)`` and is not styled yet."""
        self.props[(textured, smooth)] = actor.prop.copy()
        self.keep(obj, actor, smooth)

    def done(self) -> None:
        self.win._shared_mappers = self.new


def is_shared(actor) -> bool:
    return getattr(actor, "_pt_matrix", None) is not None


def bounds(actor):
    """The actor's box in the world, (x0, x1, y0, y1, z0, z1)."""
    box = getattr(actor, "_pt_box", None)
    return actor.GetBounds() if box is None else box
