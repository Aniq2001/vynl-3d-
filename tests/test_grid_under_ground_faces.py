"""The ground grid stays under a model's face lying on the ground (a site photo in a SketchUp model, a floor): its
lines must not show through it, and must still show on the open ground around it. Pixels, grid on vs off."""
import numpy as np
import pytest
import pyvista as pv

from postterra_sketchmapper.ui.scene_axes import NAMES

# a 60 x 60 m flat face on the ground with a 10 m box on it, in an OBJ (Y up)
FLAT = """o site
v -30 0 30
v 30 0 30
v 30 0 -30
v -30 0 -30
v -5 0 5
v 5 0 5
v 5 0 -5
v -5 0 -5
v -5 10 5
v 5 10 5
v 5 10 -5
v -5 10 -5
f 1 2 3
f 1 3 4
f 9 10 11
f 9 11 12
f 5 6 10
f 5 10 9
f 6 7 11
f 6 11 10
f 7 8 12
f 7 12 11
f 8 5 9
f 8 9 12
"""
VIEWS = {"45 degrees, 120 m": (60, -100, 85), "20 degrees, 150 m": (0, -140, 50), "from above": (0.1, 0.1, 200),
         "60 degrees, 60 m": (20, -25, 50), "12 degrees, 40 m": (5, -40, 9), "4 degrees, 80 m": (10, -80, 6)}


@pytest.fixture
def win(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    w = gui.MainWindow()
    w.synchronous = True
    w.map_wanted = False  # no satellite tiles from the internet here
    w.show_ground.setChecked(True)  # off at the start: these tests look at it
    yield w
    w._may_close = lambda *a: True
    w.close()


def _view(win):
    """The window's 3D objects and lights in a separate off-screen view: (plotter, grid actor, model actors)."""
    p = pv.Plotter(off_screen=True, window_size=(640, 420))
    p.render_window.SetMultiSamples(0)
    acts = win.plotter.renderer.GetActors()
    acts.InitTraversal()
    for _ in range(acts.GetNumberOfItems()):
        a = acts.GetNextActor()
        if a.GetVisibility():
            p.renderer.AddActor(a)
    lights = win.plotter.renderer.GetLights()
    lights.InitTraversal()
    found = [lights.GetNextItem() for _ in range(lights.GetNumberOfItems())]
    p.renderer.RemoveAllLights()
    for light in found:
        p.renderer.AddLight(light)
    models = [a for n, a in win.plotter.actors.items() if n not in ("ground", "grid", *NAMES) and a.GetVisibility()]
    return p, win.plotter.actors["grid"], models


def _shot(p, pos):
    p.camera_position = [pos, (0, 0, 0), (0, 0, 1)]
    p.camera.view_angle = 35
    p.renderer.ResetCameraClippingRange()
    p.render()
    return np.asarray(p.screenshot(return_img=True))[..., :3].astype(int)


def test_the_grid_does_not_show_through_a_face_lying_on_the_ground(win, tmp_path):
    path = tmp_path / "site.obj"
    path.write_text(FLAT)
    win.import_model_dialog(path)
    assert len(win.project.models) == 1 and abs(win.project.models[0].bounds()[0][2]) < 1e-6  # lying on the ground
    win.render_ground()
    p, grid, models = _view(win)
    try:
        for name, pos in VIEWS.items():
            on = _shot(p, pos)
            grid.SetVisibility(False)
            off = _shot(p, pos)
            for a in models:
                a.SetVisibility(False)
            bare = _shot(p, pos)
            for a in models:
                a.SetVisibility(True)
            grid.SetVisibility(True)
            model = np.abs(off - bare).sum(-1) > 0  # where the model covers the ground
            lines = np.abs(on - off).sum(-1) > 0  # where the grid changes the picture (it is faint from some sides)
            assert model.sum() > 1000, name
            assert (lines & model).sum() == 0, f"{name}: {(lines & model).sum()} grid pixels show through the face"
            assert (lines & ~model).sum() > 500, f"{name}: the grid must still show on the open ground"
    finally:
        p.close()
