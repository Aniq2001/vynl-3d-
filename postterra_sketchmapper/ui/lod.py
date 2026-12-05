"""Smooth orbiting on huge scenes: while the camera moves (orbit, pan, wheel zoom), big point clouds and big models
are drawn from light copies, and the full detail comes back a moment after the camera stops.

* A point cloud of more than LIGHT_POINTS points is drawn from a fixed random LIGHT_POINTS of them, colours kept.
* A model of more than BIG_MODEL_TRIS triangles is drawn from a copy cut to about MODEL_KEEP of its triangles
  (texture coordinates kept).

Light copies are kept by what the mesh holds, not by the mesh object, so an unchanged model redrawn after an edit to
something else is not cut down again.

The light copies are made in the background from a copy of the data taken when it is registered, so the window never
waits for them; until a copy is ready its actor simply stays at full detail. The turntable moves the camera without
any interaction events, so a turning presentation always shows full detail. The window's own navigation moves the
camera itself too, so it says when it starts and stops (``moving`` / ``stopped``).
"""
from __future__ import annotations

from collections import OrderedDict
from typing import Callable

import numpy as np
import pyvista as pv
from PySide6 import QtCore

LIGHT_POINTS = 300_000
BIG_MODEL_TRIS = 200_000
MODEL_KEEP = 0.15
RESTORE_MS = 250
_CACHE = 16  # light copies kept for data that may be registered again (a cloud shown, hidden and shown again)


def light_points(mesh: pv.PolyData, n: int = LIGHT_POINTS) -> pv.PolyData:
    """*n* of *mesh*'s points (the same ones every time), with their point data; *mesh* itself when it is small."""
    if mesh.n_points <= n:
        return mesh
    idx = np.sort(np.random.default_rng(0).choice(mesh.n_points, n, replace=False))
    out = pv.PolyData(np.asarray(mesh.points)[idx])
    for name in mesh.point_data.keys():
        out.point_data[name] = np.asarray(mesh.point_data[name])[idx]
    active = mesh.point_data.active_scalars_name
    if active:
        out.point_data.active_scalars_name = active
    return out


def light_mesh(mesh: pv.PolyData, keep: float = MODEL_KEEP) -> pv.PolyData:
    """*mesh* cut to about *keep* of its triangles, its shape, texture coordinates and normals kept."""
    from vtkmodules.vtkFiltersCore import vtkQuadricDecimation  # here, not at the start of the app

    tri = mesh if mesh.is_all_triangles else mesh.triangulate()
    dec = vtkQuadricDecimation()
    dec.SetInputData(tri)
    dec.SetTargetReduction(1.0 - float(keep))
    dec.VolumePreservationOn()
    dec.AttributeErrorMetricOn()
    dec.TCoordsAttributeOn()
    dec.NormalsAttributeOn()
    dec.ScalarsAttributeOff()
    dec.VectorsAttributeOff()
    dec.TensorsAttributeOff()
    dec.Update()
    return pv.wrap(dec.GetOutput())


def _content(data) -> tuple:
    """What a mesh holds, cheaply: its sizes and a sample of its points and cells. The same data in a new mesh object
    (every edit draws the models again from new objects) gives the same answer, so its light copy is reused."""
    from vtkmodules.util.numpy_support import vtk_to_numpy

    n_pts, n_cells = data.GetNumberOfPoints(), data.GetNumberOfCells()
    pts = data.GetPoints()
    sample = b""
    if pts is not None and n_pts:
        arr = vtk_to_numpy(pts.GetData())
        sample += np.ascontiguousarray(arr[:: max(1, n_pts // 4096)]).tobytes()
    polys = data.GetPolys() if hasattr(data, "GetPolys") else None
    if polys is not None and polys.GetNumberOfCells():
        conn = vtk_to_numpy(polys.GetConnectivityArray())
        sample += np.ascontiguousarray(conn[:: max(1, len(conn) // 4096)]).tobytes()
    return n_pts, n_cells, hash(sample)


class _Signals(QtCore.QObject):
    done = QtCore.Signal(object, object)  # (signature, light copy or None)


class _Job(QtCore.QRunnable):
    def __init__(self, sig, data, make_light):
        super().__init__()
        self.setAutoDelete(False)  # the LevelOfDetail keeps it until its signal arrives
        self.sig, self.data, self.make_light = sig, data, make_light
        self.signals = _Signals()

    def run(self):
        try:
            light = self.make_light(self.data)
        except Exception:  # a copy that can't be made: that actor just stays at full detail
            light = None
        self.data = None
        self.signals.done.emit(self.sig, light)


class LevelOfDetail(QtCore.QObject):
    """Swaps light copies into registered actors while the camera moves (see the module text). *interactor* is the
    VTK render window interactor; *render* draws the view again once full detail is back."""

    def __init__(self, interactor, render: Callable[[], None], parent=None):
        super().__init__(parent)
        self._render = render
        self._items: dict = {}  # key -> {"actor", "full", "sig", "light"}
        self._cache: OrderedDict = OrderedDict()  # signature -> light copy
        self._jobs: dict = {}  # signature -> running job
        self._light = False
        self.built = 0
        self._restore = QtCore.QTimer(self, singleShot=True, interval=RESTORE_MS, timeout=self._go_full)
        interactor.AddObserver("StartInteractionEvent", self._go_light)
        interactor.AddObserver("EndInteractionEvent", self._ended)

    # ------------------------------------------------------------------ registering
    def register(self, key: str, actor, make_light: Callable) -> None:
        """Draw *actor* from a light copy (made by *make_light* from its current data) while the camera moves."""
        full = actor.GetMapper().GetInput()
        if full is None:
            return
        sig = _content(full)
        item = self._items.get(key)
        if item is not None and item["sig"] == sig and item["actor"] is actor:
            return  # the same data again: nothing to make
        if item is not None:
            self._put_back(item)
        light = self._cache.get(sig)
        if light is not None:
            self._cache.move_to_end(sig)
        self._items[key] = {"actor": actor, "full": full, "sig": sig, "light": light}
        if light is None and sig not in self._jobs:
            job = _Job(sig, pv.wrap(full).copy(deep=True), make_light)  # copied here, on the main thread
            job.signals.done.connect(self._made, QtCore.Qt.QueuedConnection)
            self._jobs[sig] = job
            QtCore.QThreadPool.globalInstance().start(job)

    def _made(self, sig, light):
        self._jobs.pop(sig, None)
        if light is None:
            return
        self.built += 1
        self._cache[sig] = light
        while len(self._cache) > _CACHE:
            self._cache.popitem(last=False)
        for item in self._items.values():  # every name still showing this data (none: forgotten meanwhile)
            if item["sig"] == sig and item["light"] is None:
                item["light"] = light
                if self._light:
                    item["actor"].GetMapper().SetInputData(light)

    def forget(self, prefix: str) -> None:
        """Stop making light copies for the names starting with *prefix* (their actors are being replaced); any
        actor showing a light copy gets its full data back."""
        for key in [k for k in self._items if k.startswith(prefix)]:
            self._put_back(self._items.pop(key))

    def _put_back(self, item) -> None:
        mapper = item["actor"].GetMapper()
        if mapper.GetInput() is not item["full"]:
            mapper.SetInputData(item["full"])

    def is_light(self) -> bool:
        return self._light

    def light_copy(self, key: str):
        item = self._items.get(key)
        return None if item is None else item["light"]

    # ------------------------------------------------------------------ the camera moving
    def moving(self) -> None:
        """The camera is moving (the window's own orbit, pan and wheel zoom, which send no VTK interaction events):
        draw the light copies."""
        self._go_light()

    def stopped(self) -> None:
        """The camera stopped: full detail comes back a moment later, unless it moves again first."""
        self._ended()

    def _go_light(self, *_):
        self._restore.stop()
        self._light = True
        for item in self._items.values():
            if item["light"] is not None:
                item["actor"].GetMapper().SetInputData(item["light"])

    def _ended(self, *_):
        self._restore.start()  # a wheel zoom ends every tick: stay light until the ticks stop

    def _go_full(self):
        if not self._light:
            return
        self._light = False
        for item in self._items.values():
            self._put_back(item)
        self._render()
