"""While the camera moves, many copies that share a mapper (ui/instancing.py) are drawn by one glyph actor per
(mapper, look): one draw call for all of them and no merged copy of their triangles. Part of ``MovingBatch``
(ui/batch.py), which hands it the surfaces and merges those no glyph stands in for, copies among them, as before."""
from __future__ import annotations

from vtkmodules.vtkCommonCore import vtkDoubleArray, vtkMath, vtkPoints
from vtkmodules.vtkCommonDataModel import vtkPolyData
from vtkmodules.vtkRenderingCore import vtkActor, vtkGlyph3DMapper

from .batch import _addr, _look, _quick_key
from .instancing import is_shared

MIN_COPIES = 20


def _plain(actor) -> bool:
    """Whether a glyph can stand in for this copy: shown, in one view only, not cut by a section and not see-through
    (one draw of many copies does not blend them as separate surfaces do)."""
    if (not actor.GetVisibility() or actor.GetNumberOfConsumers() > 1
            or actor.HasTranslucentPolygonalGeometry()):
        return False
    planes = actor.GetMapper().GetClippingPlanes()
    return planes is None or not planes.GetNumberOfItems()


class CopyGlyphs:
    def __init__(self, renderer):
        self._ren = renderer
        self._groups: list[tuple] = []  # (glyph actor, [the copies it stands for])
        self._shared: list = []
        self._rest: list = []
        self._key = None  # _quick_key of the copies the glyphs were made for, as they are when shown again
        self.shown = False

    def moving(self, actors) -> list:
        """Show the glyph actors; returns the surfaces they do not stand in for."""
        if self.shown:
            return self._rest
        shared = [a for a in actors if is_shared(a)]
        if not shared:
            self._drop()
            return actors
        if self._key != _quick_key(shared):
            self._drop()
            self._build(shared)
        self._shared = shared
        glyphed = {id(a) for _glyph, group in self._groups for a in group}
        self._rest = [a for a in actors if id(a) not in glyphed]
        self._show(True)
        return self._rest

    def stopped(self) -> None:
        if not self.shown:
            return
        self._show(False)
        self._key = _quick_key(self._shared)  # after showing them again (that changed their time stamps)

    def forget(self) -> None:
        self.stopped()
        self._drop()

    def _show(self, on: bool) -> None:
        for glyph, group in self._groups:
            glyph.SetVisibility(on)
            for a in group:
                a.SetVisibility(not on)
        self.shown = on

    def _drop(self) -> None:
        for glyph, _group in self._groups:
            self._ren.RemoveActor(glyph)
        self._groups, self._shared, self._key = [], [], None

    def _build(self, shared) -> None:
        groups: dict = {}
        for a in shared:
            if _plain(a):
                key = (_addr(a.GetMapper()), _look(a), tuple(a.GetProperty().GetColor()))
                groups.setdefault(key, []).append(a)
        for group in groups.values():
            if len(group) >= MIN_COPIES:
                self._groups.append((self._glyph(group), group))

    def _glyph(self, group):
        points = vtkPoints()
        points.SetDataTypeToDouble()
        turn, size = vtkDoubleArray(), vtkDoubleArray()
        turn.SetName("turn")
        turn.SetNumberOfComponents(4)
        size.SetName("size")
        for a in group:
            m = a._pt_matrix  # rotation, uniform scale and translation only (Project.model_objects)
            s = float((m[:3, 0] @ m[:3, 0]) ** 0.5)
            q = [0.0] * 4
            vtkMath.Matrix3x3ToQuaternion((m[:3, :3] / s).tolist(), q)
            points.InsertNextPoint(*m[:3, 3])
            turn.InsertNextTuple(q)
            size.InsertNextValue(s)
        data = vtkPolyData()
        data.SetPoints(points)
        data.GetPointData().AddArray(turn)
        data.GetPointData().AddArray(size)
        first = group[0]
        mapper = vtkGlyph3DMapper()
        mapper.SetInputData(data)
        mapper.SetSourceData(first.GetMapper().GetInput())
        mapper.SetOrientationArray("turn")
        mapper.SetOrientationModeToQuaternion()
        mapper.SetScaleArray("size")
        mapper.SetScaleModeToScaleByMagnitude()
        mapper.SetScaleFactor(1.0)
        mapper.ScalarVisibilityOff()
        glyph = vtkActor()
        glyph.SetMapper(mapper)
        glyph.GetProperty().DeepCopy(first.GetProperty())
        if first.GetTexture() is not None:
            glyph.SetTexture(first.GetTexture())
        glyph.PickableOff()
        glyph.SetVisibility(False)
        self._ren.AddActor(glyph)
        return glyph
