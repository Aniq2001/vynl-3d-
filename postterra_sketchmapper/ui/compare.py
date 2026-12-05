"""Present's Compare: the design as it is now (plain colours, no stickers) on the left of a slider line, and the
finished design on the right, in one 3D view that still orbits and zooms as one.

How it works: a second renderer on a layer above the 3D view covers the left part of the window (its viewport is
(0, 0, s, 1)) and draws only the plain copies. Before each of its frames it takes the 3D view's camera and shifts its
window centre, so the left part is drawn exactly as that part of the full view would be: the two halves meet at the
line without a jump. The ground, the grid and the scan points are the 3D view's own actors, shown in both.
"""
from __future__ import annotations

from typing import Callable

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtCore import Qt

from .. import _vtk as vtk  # not ``import vtk``: that loads every VTK module and slows the start

MIN_SPLIT, MAX_SPLIT = 0.05, 0.95


def window_center_shift(s: float) -> float:
    """The camera window centre (x) that makes a viewport of width *s* (of 1) show what the left *s* of the whole
    window would show: the projection's middle moves to the middle of the whole window."""
    return 1.0 - 1.0 / float(s)


def _clamp(s: float) -> float:
    return min(MAX_SPLIT, max(MIN_SPLIT, float(s)))


class CompareSplit:
    """The left renderer of Compare. *build_actors* gives the actors for the left side: called on start and on
    :meth:`rebuild` (after an edit or undo)."""

    def __init__(self, plotter, build_actors: Callable[[], list]):
        self._plotter = plotter
        self._build = build_actors
        self.renderer = None
        self.split = 0.5
        self._actors: list = []
        self._tag = None
        self._layers = None
        self._background = None

    @property
    def active(self) -> bool:
        return self.renderer is not None

    def start(self, s: float = 0.5) -> None:
        if self.active:
            self.set_split(s)
            return
        main = self._plotter.renderer
        rw = self._plotter.ren_win
        self._layers = rw.GetNumberOfLayers()
        rw.SetNumberOfLayers(max(2, self._layers))
        ren = vtk.vtkRenderer()
        ren.SetLayer(1)
        ren.PreserveColorBufferOff()
        ren.PreserveDepthBufferOff()
        ren.InteractiveOff()
        ren.SetLightCollection(main.GetLights())
        ren.AutomaticLightCreationOff()
        ren.SetUseFXAA(main.GetUseFXAA())  # edges smoothed as the 3D view's
        if self._background is not None:
            self._apply_background(ren)
        else:
            ren.SetBackground(*main.GetBackground())
            if main.GetGradientBackground():
                ren.GradientBackgroundOn()
                ren.SetBackground2(*main.GetBackground2())
        self.renderer = ren
        rw.AddRenderer(ren)
        # take the 3D view's camera just before each frame of the left side (the 3D view has drawn by then)
        self._tag = ren.AddObserver("StartEvent", self._follow)
        self.set_split(s)
        self.rebuild()

    def _follow(self, *_):
        ren = self.renderer
        if ren is None:
            return
        src = self._plotter.renderer.GetActiveCamera()
        cam = ren.GetActiveCamera()
        cam.SetPosition(src.GetPosition())
        cam.SetFocalPoint(src.GetFocalPoint())
        cam.SetViewUp(src.GetViewUp())
        cam.SetViewAngle(src.GetViewAngle())
        cam.SetParallelProjection(src.GetParallelProjection())
        cam.SetParallelScale(src.GetParallelScale())
        cam.SetClippingRange(src.GetClippingRange())
        cam.SetWindowCenter(window_center_shift(self.split), 0.0)

    def set_split(self, s: float) -> None:
        """Move the line to *s* (a share of the view's width, kept between 0.05 and 0.95)."""
        self.split = _clamp(s)
        if self.renderer is not None:
            x0, y0, x1, y1 = self._plotter.renderer.GetViewport()
            self.renderer.SetViewport(x0, y0, x0 + (x1 - x0) * self.split, y1)

    def rebuild(self) -> None:
        """Draw the left side again from *build_actors* (the design changed)."""
        ren = self.renderer
        if ren is None:
            return
        for a in self._actors:
            ren.RemoveViewProp(a)
        self._actors = [a for a in self._build() if a is not None]
        for a in self._actors:
            ren.AddViewProp(a)

    def set_background(self, bottom_rgb, top_rgb) -> None:
        """The left side's sky: *bottom_rgb* to *top_rgb* (0..1 each), as the 3D view's own."""
        self._background = (tuple(bottom_rgb), tuple(top_rgb))
        if self.renderer is not None:
            self._apply_background(self.renderer)

    def _apply_background(self, ren) -> None:
        bottom, top = self._background
        ren.SetBackground(*bottom)
        ren.SetBackground2(*top)
        ren.GradientBackgroundOn()

    def stop(self) -> None:
        ren = self.renderer
        if ren is None:
            return
        if self._tag is not None:
            ren.RemoveObserver(self._tag)
            self._tag = None
        for a in self._actors:
            ren.RemoveViewProp(a)
        self._actors = []
        rw = self._plotter.ren_win
        rw.RemoveRenderer(ren)
        if self._layers is not None:
            rw.SetNumberOfLayers(self._layers)
        self.renderer = None


class CompareHandle(QtWidgets.QWidget):
    """The slider line over the 3D view: a thin white line with a round knob in the middle. Dragging it sends
    :attr:`moved` with the line's place as a share of the view's width.

    It lives in *host* (the view's parent, as Present's controls do; the view itself when not given) and is masked
    to the line and the knob, so the 3D view shows all round them."""

    moved = QtCore.Signal(float)
    WIDTH = 28
    KNOB = 26

    def __init__(self, view: QtWidgets.QWidget, host: QtWidgets.QWidget | None = None):
        super().__init__(host if host is not None else view)
        self.setObjectName("CompareHandle")
        self.setAttribute(Qt.WA_TranslucentBackground, True)
        self.setCursor(Qt.SplitHCursor)
        self.setToolTip("Drag to compare the design before and after")
        self._view = view
        self._split = 0.5
        self._grab = None
        view.installEventFilter(self)
        self._place()

    def set_split(self, s: float) -> None:
        self._split = _clamp(s)
        self._place()

    def _origin(self) -> QtCore.QPoint:
        """The view's top left in this widget's parent."""
        v = self._view
        return QtCore.QPoint(0, 0) if self.parentWidget() is v else v.geometry().topLeft()

    def _place(self) -> None:
        v = self._view
        o = self._origin()
        x = int(round(v.width() * self._split - self.WIDTH / 2))
        self.setGeometry(o.x() + x, o.y(), self.WIDTH, v.height())
        cx, cy, r = self.WIDTH // 2, v.height() // 2, self.KNOB // 2 + 1
        shape = QtGui.QRegion(cx - 2, 0, 4, v.height())
        shape = shape.united(QtGui.QRegion(cx - r, cy - r, 2 * r, 2 * r, QtGui.QRegion.Ellipse))
        self.setMask(shape)

    def eventFilter(self, obj, e):
        if obj is self._view and e.type() in (QtCore.QEvent.Resize, QtCore.QEvent.Move):
            self._place()
        return False

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._grab = e.position().x()
            e.accept()

    def mouseMoveEvent(self, e):
        if self._grab is None or self._view.width() <= 0:
            return
        left = self.mapToParent(e.position().toPoint()).x() - self._origin().x() - self._grab
        s = _clamp((left + self.WIDTH / 2) / self._view.width())
        self.set_split(s)
        self.moved.emit(s)
        e.accept()

    def mouseReleaseEvent(self, e):
        self._grab = None
        e.accept()

    def paintEvent(self, _e):
        p = QtGui.QPainter(self)
        try:
            p.setRenderHint(QtGui.QPainter.Antialiasing)
            cx, cy = self.width() / 2, self.height() / 2
            p.fillRect(QtCore.QRectF(cx - 2, 0, 4, self.height()), QtGui.QColor(0, 0, 0, 90))  # the dark edge
            p.fillRect(QtCore.QRectF(cx - 1, 0, 2, self.height()), QtGui.QColor(255, 255, 255))
            r = self.KNOB / 2
            knob = QtCore.QRectF(cx - r, cy - r, 2 * r, 2 * r)
            p.setPen(QtGui.QPen(QtGui.QColor(0, 0, 0, 110), 1.0))
            p.setBrush(QtGui.QColor(255, 255, 255, 225))
            p.drawEllipse(knob)
            p.setPen(QtGui.QColor(30, 34, 44))
            f = p.font()
            f.setPointSizeF(9.0)
            p.setFont(f)
            p.drawText(knob, Qt.AlignCenter, "◂▸")
        finally:
            p.end()
