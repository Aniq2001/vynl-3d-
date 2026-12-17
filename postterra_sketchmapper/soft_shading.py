"""Soft shading in corners (ambient occlusion) on the 3D views, with VTK's own screen-space pass.

Only each renderer's own switch is used (``SetUseSSAO``), never ``SetPass``: depth peeling and edge smoothing stay as
they are, and switching it off gives exactly the old way of drawing back.

VTK's pass forgets a background that runs from one colour to another, so while the shading is on :class:`SkyQuad` draws
that background itself: a rectangle as wide as the view just in front of the camera's far end, behind everything.
No Qt here.
"""
from __future__ import annotations

import numpy as np
from vtkmodules.vtkCommonCore import vtkPoints, vtkUnsignedCharArray
from vtkmodules.vtkCommonDataModel import vtkCellArray, vtkPolyData
from vtkmodules.vtkCommonMath import vtkMatrix4x4
from vtkmodules.vtkRenderingCore import vtkActor, vtkPolyDataMapper

DEFAULT_STRENGTH = 50  # per cent
MIN_RADIUS, MAX_RADIUS = 0.4, 4.0  # metres: how far from a corner the shade reaches, at 0 and 100 %
SMALL_SHARE = 0.08  # ... and never more than this share of a small design (a chair, a model of a room)


def clean_strength(value) -> int:
    """A strength as a whole per cent, 5 to 100; anything that is not a number is the usual one."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return DEFAULT_STRENGTH
    return DEFAULT_STRENGTH if not np.isfinite(v) else int(round(min(100.0, max(5.0, v))))


def shading_numbers(strength, size: float) -> tuple[float, float]:
    """(radius, bias) in metres for a strength in per cent and a design *size* metres from corner to corner."""
    t = clean_strength(strength) / 100.0
    radius = MIN_RADIUS + (MAX_RADIUS - MIN_RADIUS) * t
    if np.isfinite(size) and size > 0:
        radius = min(radius, SMALL_SHARE * float(size) * (0.4 + 1.2 * t))
    radius = max(radius, 1e-4)
    return radius, radius * (0.06 - 0.05 * t)


class SkyQuad:
    """The two-colour background as a surface (see the module text). One for all the views: it is put right for each
    view's camera just before that view is drawn."""

    def __init__(self):
        self._points = vtkPoints()
        self._points.SetDataTypeToDouble()
        self._points.SetNumberOfPoints(4)
        self._colours = vtkUnsignedCharArray()
        self._colours.SetNumberOfComponents(3)
        self._colours.SetNumberOfTuples(4)
        cells = vtkCellArray()
        cells.InsertNextCell(4)
        for i in range(4):
            cells.InsertCellPoint(i)
        self.data = vtkPolyData()
        self.data.SetPoints(self._points)
        self.data.SetPolys(cells)
        self.data.GetPointData().SetScalars(self._colours)
        mapper = vtkPolyDataMapper()
        mapper.SetInputData(self.data)
        mapper.SetColorModeToDirectScalars()
        self.actor = vtkActor()
        self.actor.SetMapper(mapper)
        self.actor.GetProperty().SetLighting(False)
        self.actor.PickableOff()
        self.actor.UseBoundsOff()  # it never counts as part of the design (Fit, the camera's range)
        self.actor.ForceOpaqueOn()
        self._key = None

    def place(self, renderer) -> bool:
        """Fit it to *renderer* as its camera is now. False: the view has one plain background colour."""
        if not renderer.GetGradientBackground():
            return False
        cam = renderer.GetActiveCamera()
        m = cam.GetCompositeProjectionTransformMatrix(renderer.GetTiledAspectRatio(), -1.0, 1.0)
        low = [int(round(255 * c)) for c in renderer.GetBackground()]
        top = [int(round(255 * c)) for c in renderer.GetBackground2()]
        key = (tuple(m.GetElement(i, j) for i in range(4) for j in range(4)), tuple(low), tuple(top))
        if key == self._key:
            return True
        inv = vtkMatrix4x4()
        vtkMatrix4x4.Invert(m, inv)
        a = np.array([[inv.GetElement(i, j) for j in range(4)] for i in range(4)])
        for i, (x, y) in enumerate(((-1, -1), (1, -1), (1, 1), (-1, 1))):
            near, far = (a @ np.array([x, y, z, 1.0]) for z in (-1.0, 1.0))
            near, far = near[:3] / near[3], far[:3] / far[3]
            p = near + 0.995 * (far - near)
            if not np.all(np.isfinite(p)):
                return False
            self._points.SetPoint(i, *p)
            self._colours.SetTuple3(i, *(low if y < 0 else top))
        self._points.Modified()
        self._colours.Modified()
        self.data.Modified()
        self._key = key
        return True


class SoftShading:
    """The shading on a set of renderers. ``apply`` as often as you like: only what changed is touched."""

    def __init__(self):
        self.sky = SkyQuad()
        self._on: dict = {}  # renderer's address -> (renderer, observer tag)

    @property
    def active(self) -> bool:
        return bool(self._on)

    def apply(self, renderers, strength, size: float) -> None:
        """Shade exactly *renderers* (the others it was on go back to the plain way)."""
        radius, bias = shading_numbers(strength, size)
        wanted = {r.__this__: r for r in renderers}
        for key in [k for k in self._on if k not in wanted]:
            self._plain(key)
        for key, ren in wanted.items():
            if key not in self._on:
                self._on[key] = (ren, ren.AddObserver("StartEvent", self._before_frame, 5.0))
                ren.SetUseSSAO(True)
                ren.AddActor(self.sky.actor)
            if not ren.GetUseSSAO():
                ren.SetUseSSAO(True)
            for get, put, value in ((ren.GetSSAORadius, ren.SetSSAORadius, radius),
                                    (ren.GetSSAOBias, ren.SetSSAOBias, bias),
                                    (ren.GetSSAOKernelSize, ren.SetSSAOKernelSize, 64),
                                    (ren.GetSSAOBlur, ren.SetSSAOBlur, True)):
                if get() != value:
                    put(value)

    def off(self) -> None:
        for key in list(self._on):
            self._plain(key)

    def _plain(self, key) -> None:
        ren, tag = self._on.pop(key)
        ren.RemoveObserver(tag)
        ren.RemoveActor(self.sky.actor)
        ren.SetUseSSAO(False)

    def _before_frame(self, ren, _event) -> None:
        shown = self.sky.place(ren)
        if bool(self.sky.actor.GetVisibility()) != shown:
            self.sky.actor.SetVisibility(shown)


_works: tuple[bool, str] | None = None


def works(again: bool = False) -> tuple[bool, str]:
    """(True, "") when this computer's graphics can draw the shading, else (False, why). Tried once for real, on a small
    picture that is never shown: two boxes, whose corner must come out darker and the rest not black."""
    global _works
    if _works is None or again:
        _works = _try()
    return _works


def _try() -> tuple[bool, str]:
    plotter = None
    try:
        import pyvista as pv

        plotter = pv.Plotter(off_screen=True, window_size=(96, 96))
        plotter.set_background("white")
        plotter.add_mesh(pv.Box((-3, 3, -3, 3, -1, 0)), color="white", ambient=0.4)
        plotter.add_mesh(pv.Box((0, 3, 0, 3, 0, 3)), color="white", ambient=0.4)
        plotter.camera_position = [(-7, -8, 7), (0, 0, 0.5), (0, 0, 1)]
        before = np.asarray(plotter.screenshot(return_img=True))[..., :3].astype(float)
        shade = SoftShading()
        shade.apply([plotter.renderer], 80, 9.0)
        plotter.render()
        after = np.asarray(plotter.screenshot(return_img=True))[..., :3].astype(float)
        shade.off()
    except Exception as e:  # noqa: BLE001 - any failure means "this computer cannot"
        return False, str(e).strip().split("\n")[0] or type(e).__name__
    finally:
        if plotter is not None:
            try:
                plotter.close()
            except Exception:  # noqa: BLE001
                pass
    if after.mean() < 0.5 * before.mean():
        return False, "the test picture came out dark"
    if float((before - after).max()) < 5.0:
        return False, "the test picture came out without any shading"
    return True, ""
