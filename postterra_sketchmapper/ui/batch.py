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
surfaces, which draws fast enough as it is."""
from __future__ import annotations

import numpy as np
from vtkmodules.util.numpy_support import numpy_to_vtk
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkFiltersCore import vtkAppendPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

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
            p.GetFrontfaceCulling(), pd.GetNormals() is not None, tex is not None and pd.GetTCoords() is not None)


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
    if not actor.GetMatrix().IsIdentity():  # placed by a transform of its own (position, turn, scale, user matrix)
        return False
    return actor.GetNumberOfConsumers() <= 1  # in one view only (a split view's other renderer holds it too)


class MovingBatch:
    """See the module text. *renderer* is the view the model is drawn in."""

    def __init__(self, renderer):
        self._ren = renderer
        self._groups: list[tuple] = []  # (merged actor, [real actors it stands for])
        self._sig = None
        self._shown = False

    @property
    def shown(self) -> bool:
        return self._shown

    def moving(self, actors) -> None:
        """The camera started moving: show the merged copies (made first if anything changed)."""
        if self._shown:
            return
        members = [a for a in actors if _eligible(a)]
        if len(members) < MIN_ACTORS or sum(a.GetMapper().GetInput().GetNumberOfCells() for a in members) > MAX_CELLS:
            return
        sig = tuple((_addr(a), a.GetProperty().GetMTime(), a.GetMapper().GetInput().GetMTime(),
                     _addr(a.GetTexture())) for a in members)
        if sig != self._sig:
            self._drop()
            self._build(members)
            self._sig = sig
        for merged, group in self._groups:
            for a in group:
                a.SetVisibility(False)
            merged.SetVisibility(True)
        self._shown = True

    def stopped(self) -> None:
        """The camera stopped: the real surfaces are back (no new frame is needed: they look the same)."""
        if not self._shown:
            return
        for merged, group in self._groups:
            merged.SetVisibility(False)
            for a in group:
                a.SetVisibility(True)
        self._shown = False

    def forget(self) -> None:
        """The model is being drawn again: the real surfaces are shown and the copies dropped."""
        self.stopped()
        self._drop()
        self._sig = None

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
            merged.GetProperty().DeepCopy(first.GetProperty())
            if not plain:
                merged.SetTexture(first.GetTexture())
            merged.PickableOff()
            merged.SetVisibility(False)
            self._ren.AddActor(merged)
            self._groups.append((merged, group))
