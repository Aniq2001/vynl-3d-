"""A line that passes the eye stays as thin as it was asked for (wide_lines.py)."""
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import pyvista as pv

from postterra_sketchmapper import wide_lines

ROOT = Path(__file__).resolve().parents[1]

DRAW = """
import ctypes, sys
try:
    ctypes.WinDLL("nvapi64.dll")  # on a laptop with two graphics cards: the one that leaves wide lines to VTK
except (AttributeError, OSError):
    pass
import pyvista as pv
from vtkmodules.vtkCommonCore import vtkOutputWindow, vtkStringOutputWindow
from postterra_sketchmapper import view_shade, wide_lines

p = pv.Plotter(off_screen=True, window_size=(900, 570))
p.set_background("white")
p.add_mesh(pv.Box((0, 17.5, 0, 11.65, 0, 10)), color="white", lighting=False)
p.show(auto_close=False)
width = 12  # wider than the card draws by itself, so VTK's own program makes the line, as in the 3D view
if p.ren_win.GetMaximumHardwareLineWidth() >= width:
    print("by itself")
    sys.exit()

def thickness(reach):
    p.add_mesh(pv.Line((9 - reach, -0.01, 6), (9 + reach, -0.01, 6)), color="red", line_width=width, name="line",
               lighting=False, reset_camera=False)
    c = p.camera
    c.position, c.focal_point, c.up, c.view_angle = (27, -22, 22), (9, 5, 4), (0, 0, 1), 30
    p.renderer.ResetCameraClippingRange()
    p.render()
    img = p.screenshot(return_img=True).astype(int)
    red = (img[..., 0] > 150) & (img[..., 1] < 90) & (img[..., 2] < 90)
    return float(red.sum() / max(1, red.any(0).sum(), red.any(1).sum()) / width)

print(thickness(2000))
said = vtkStringOutputWindow()
vtkOutputWindow.SetInstance(said)
wide_lines.WideLines(p.ren_win)
print(*(thickness(r) for r in (20, 400, 2000)))
shade = view_shade.ViewShade(p.ren_win)
shade.set_fog(500, 9000, (1, 1, 1))
print(thickness(2000))
shade.off()
print(thickness(2000))
# every other kind of thing is still drawn, with no word from VTK
p.remove_actor("line")
for more in ({"show_edges": True}, {"show_edges": True, "lighting": False}, {"style": "wireframe"}, {"opacity": 0.5},
             {"show_edges": True, "opacity": 0.5}, {"scalars": "z", "show_edges": True}, {"style": "points", "point_size": 20}):
    box = pv.Box((0, 17.5, 0, 11.65, 0, 10))
    box["z"] = box.points[:, 2]
    if "scalars" not in more:
        box.clear_data()
    p.clear_actors()
    p.add_mesh(box, color=None if "scalars" in more else "navy", line_width=width, name="box", reset_camera=False,
               show_scalar_bar=False, **more)
    p.render()
    if (p.screenshot(return_img=True) < 200).any(2).mean() < 0.0005:
        print("not drawn:", more)
print((said.GetOutput() or "").strip()[:600] or "quiet")
"""


def test_a_line_that_passes_the_eye_is_not_a_band():
    """Drawn in a process of its own, with no window: thickness over the width asked for."""
    got = subprocess.run([sys.executable, "-c", DRAW], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert got.returncode == 0, got.stderr[-800:]
    if got.stdout.strip() == "by itself":
        pytest.skip("this computer's graphics draws wide lines by itself")
    *numbers, last = got.stdout.strip().splitlines()
    assert last == "quiet" and len(numbers) == 4, got.stdout
    before, after, fog, off = ([float(v) for v in line.split()] for line in numbers)
    assert before[0] > 2.5  # what VTK's program does alone
    assert all(0.3 < v <= 1.25 for v in after + fog + off), got.stdout


@pytest.fixture
def view():
    p = pv.Plotter(off_screen=True, window_size=(200, 150))
    p.add_mesh(pv.Box(), color="white")
    p.add_mesh(pv.Line((-2000, 0, 0), (2000, 0, 0)), color="red", line_width=3)
    p.show(auto_close=False)
    yield p
    p.close()


def test_everything_in_a_view_gets_it_once(view):
    w = wide_lines.WideLines(view.ren_win)
    view.render()
    props = [a.GetShaderProperty() for a in view.renderer.actors.values()]
    assert props and all(wide_lines.fixed(q) for q in props)
    times = [q.GetMTime() for q in props]
    w._seen = {}
    w._before_frame()
    assert times == [q.GetMTime() for q in props]  # not made again: the graphics card keeps its programs


def test_the_axis_held_while_moving_is_in_the_window_s_care(qapp, tmp_path, monkeypatch):
    monkeypatch.setenv("POSTTERRA_HOME", str(tmp_path / "home"))
    from postterra_sketchmapper import gui

    win = gui.MainWindow()
    win.synchronous = True
    try:
        win._show_lock_line(np.array([0.0, 0.0, 1.0]), "x")
        win.wide_lines._before_frame()
        assert wide_lines.fixed(win.plotter.actors["axis_lock_line"].GetShaderProperty())
    finally:
        win._may_close = lambda *a: True
        win.close()
