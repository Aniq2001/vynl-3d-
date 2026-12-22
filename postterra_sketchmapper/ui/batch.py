"""Smooth orbiting on designs of many parts: while the camera moves, the model's small surfaces are drawn as a few
merged ones, one per look (picture and material), and the real surfaces are back the moment it stops.

VTK spends its own time on the processor for every surface in every frame. On St Peter's (311 surfaces, 39k
triangles) that was nearly all of a ~16 ms frame; drawn as 17 merged surfaces the frame took ~5.5 ms. Nothing is cut
down: the copies hold the same triangles, normals, picture coordinates and colours (a plain surface's colour goes into
its triangles), so the moving picture looks the same.

Only the real surfaces are ever clicked or picked: the copies are not pickable, and they are hidden again as soon as
the camera stops (before any click can land). They are made again only after a surface's shape, look or picture
changed. Left as they are: surfaces of more than SMALL_CELLS triangles (merging them saves nothing and would copy a
lot: a huge SketchUp model stays as it is), surfaces cut by a section, moved by their own transform (copies that face
the camera), shown in more than one view, or coloured by their own data; and a model of fewer than MIN_ACTORS
surfaces, which draws fast enough as it is. Copies that share a mapper (ui/instancing.py) are merged like any other
surface, at their own places, unless a glyph stands in for them (ui/copy_glyphs.py)."""
from __future__ import annotations

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk, vtk_to_numpy
from vtkmodules.vtkCommonCore import vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkFiltersCore import vtkAppendPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

from .. import depth_order
from .instancing import is_shared

MIN_ACTORS = 40
SMALL_CELLS = 50_000
MAX_CELLS = 2_000_000  # the copies together hold at most this many triangles
COLOURS = "batch_rgb"


def _addr(obj):
    """The VTK object's own address: Python's id() of a VTK object is not stable (each GetTexture() can hand back a new
    wrapper of the same texture)."""
    return None if obj is None else obj.__this__


def _look(actor) -> tuple:
    """What, besides a plain colour, decides how a surface looks: surfaces with the same look can be one."""
    p = actor.GetProperty()
    data = actor.GetMapper().GetInput()
    pd = data.GetPointData()
    tex = actor.GetTexture()
    return (_addr(tex),
            tuple(p.GetColor()) if tex is not None else None,  # a picture is tinted by the colour
            round(p.GetOpacity(), 4), round(p.GetAmbient(), 4), round(p.GetDiffuse(), 4), round(p.GetSpecular(), 4),
            round(p.GetSpecularPower(), 2), p.GetInterpolation(), p.GetRepresentation(), p.GetEdgeVisibility(),
            tuple(p.GetEdgeColor()), round(p.GetLineWidth(), 2), p.GetLighting(), p.GetBackfaceCulling(),
            p.GetFrontfaceCulling(), pd.GetNormals() is not None, tex is not None and pd.GetTCoords() is not None,
            tuple(depth_order.offset(actor)))  # how far back it is drawn: a plain wall behind a painted one


def _eligible(actor) -> bool:
    if not actor.GetVisibility():
        return False
    mapper = actor.GetMapper()
    data = mapper.GetInput() if mapper is not None else None
    if not isinstance(data, vtkPolyData) or not 0 < data.GetNumberOfCells() <= SMALL_CELLS:
        return False
    planes = mapper.GetClippingPlanes()
    if planes is not None and planes.GetNumberOfItems():
        return False
    if mapper.GetScalarVisibility() and data.GetPointData().GetScalars() is not None:
        return False
    if mapper.GetScalarVisibility() and data.GetCellData().GetScalars() is not None:
        return False
    # placed by a transform of its own (position, turn, scale, user matrix); a shared copy's is applied when merged
    if not is_shared(actor) and not actor.GetMatrix().IsIdentity():
        return False
    return actor.GetNumberOfConsumers() <= 1  # in one view only (a split view's other renderer holds it too)


def _placed(data, matrix) -> vtkPolyData:
    """A shared copy's mesh (the part's own) at the copy's place: new points and normals, the rest shared. *matrix*
    only turns, moves and scales evenly. (VTK's transform filter took twice as long on 1,500 small surfaces.)"""
    turn = matrix[:3, :3]
    out = vtkPolyData()
    out.ShallowCopy(data)
    points = vtkPoints()
    points.SetData(numpy_to_vtk(vtk_to_numpy(data.GetPoints().GetData()) @ turn.T + matrix[:3, 3], deep=True))
    out.SetPoints(points)
    normals = data.GetPointData().GetNormals()
    if normals is not None:
        n = vtk_to_numpy(normals)
        turned = numpy_to_vtk((n @ (turn.T / np.linalg.norm(turn[:, 0]))).astype(n.dtype), deep=True)
        turned.SetName(normals.GetName())
        out.GetPointData().SetNormals(turned)
    return out


def _quick_key(actors) -> tuple:
    """What every surface is now, cheaply: an actor's own time stamp covers its look, picture, visibility and place;
    its mapper's and its input's cover cuts, colouring and shape."""
    key = []
    for a in actors:
        m = a.GetMapper()
        data = m.GetInput() if m is not None else None
        key.append((_addr(a), a.GetMTime(), m.GetMTime() if m is not None else 0,
                    data.GetMTime() if data is not None else 0, a.GetNumberOfConsumers()))
    return tuple(key)


class MovingBatch:
    """See the module text. *renderer* is the view the model is drawn in."""

    def __init__(self, renderer):
        self._ren = renderer
        self._groups: list[tuple] = []  # (merged actor, [real actors it stands for])
        self._actors: list = []  # the surfaces the camera last moved over
        self._sig = None
        self._shown = False
        self._still = None  # _quick_key of the surfaces when the copy was last put away: unchanged, it is reused as is
        from .copy_glyphs import CopyGlyphs  # (it imports from this module)

        self.copies = CopyGlyphs(renderer)  # copies that share a mapper are drawn by glyphs, never merged

    @property
    def shown(self) -> bool:
        return self._shown

    def moving(self, actors) -> None:
        """The camera started moving: show the merged copies (made first if anything changed)."""
        actors = self.copies.moving(actors)
        if self._shown:
            return
        if self._still is not None and self._still == _quick_key(actors):  # nothing changed since the last time
            if self._groups:
                self._show(True)
            return
        self._still = None
        members = [a for a in actors if _eligible(a)]
        if len(members) < MIN_ACTORS or sum(a.GetMapper().GetInput().GetNumberOfCells() for a in members) > MAX_CELLS:
            self._drop()  # not worth merging: drawn as they are, and not looked over again until something changes
            self._sig = None
            self._still = _quick_key(actors)
            return
        sig = tuple((_addr(a), a.GetProperty().GetMTime(), a.GetMapper().GetInput().GetMTime(),
                     _addr(a.GetTexture())) for a in members)
        if sig != self._sig:
            self._drop()
            self._build(members)
            self._sig = sig
        self._actors = list(actors)
        self._show(True)

    def stopped(self) -> None:
        """The camera stopped: the real surfaces are back (no new frame is needed: they look the same)."""
        if self._shown:
            self._show(False)
            self._still = _quick_key(self._actors)  # after showing them again (that changed their time stamps)
        self.copies.stopped()  # last: it notes the copies' time stamps, and showing them again changes those

    def _show(self, merged_on: bool) -> None:
        for merged, group in self._groups:
            merged.SetVisibility(merged_on)
            for a in group:
                a.SetVisibility(not merged_on)
        self._shown = merged_on

    def forget(self) -> None:
        """The model is being drawn again: the real surfaces are shown and the copies dropped."""
        self.stopped()
        self.copies.forget()
        self._drop()
        self._sig = None
        self._still = None

    def _drop(self) -> None:
        for merged, _group in self._groups:
            self._ren.RemoveActor(merged)
        self._groups = []

    def _build(self, members) -> None:
        groups: dict = {}
        for a in members:
            groups.setdefault(_look(a), []).append(a)
        for look, group in groups.items():
            first = group[0]
            plain = first.GetTexture() is None
            append = vtkAppendPolyData()
            for a in group:
                data = a.GetMapper().GetInput()
                if is_shared(a):
                    data = _placed(data, a._pt_matrix)
                if plain:  # its colour goes into its triangles (on a shallow copy: the surface itself is untouched)
                    copy = vtkPolyData()
                    copy.ShallowCopy(data)
                    rgb = np.rint(np.asarray(a.GetProperty().GetColor()) * 255).astype(np.uint8)
                    arr = numpy_to_vtk(np.tile(rgb, (data.GetNumberOfCells(), 1)), deep=True)
                    arr.SetName(COLOURS)
                    copy.GetCellData().AddArray(arr)
                    data = copy
                append.AddInputData(data)
            append.Update()
            out = vtkPolyData()
            out.ShallowCopy(append.GetOutput())
            mapper = vtkPolyDataMapper()
            mapper.SetInputData(out)
            if plain:
                out.GetCellData().SetActiveScalars(COLOURS)
                mapper.ScalarVisibilityOn()
                mapper.SetScalarModeToUseCellData()
                mapper.SetColorModeToDirectScalars()
            else:
                mapper.ScalarVisibilityOff()
            merged = vtkActor()
            merged.SetMapper(mapper)
            mapper.SetRelativeCoincidentTopologyPolygonOffsetParameters(*depth_order.offset(first))
            depth_order.fix(merged.GetShaderProperty())
            merged.GetProperty().DeepCopy(first.GetProperty())
            if not plain:
                merged.SetTexture(first.GetTexture())
            merged.PickableOff()
            merged.SetVisibility(False)
            self._ren.AddActor(merged)
            self._groups.append((merged, group))
