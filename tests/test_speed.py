"""Speed-ups: one redraw per edit or drag step, and a start-up that loads only what the window needs."""
import subprocess
import sys

import numpy as np
import pytest

from postterra_sketchmapper.ui.redraw import one_redraw


class _Plotter:
    def __init__(self):
        self.renders = 0

    def render(self):
        self.renders += 1


class _Window:
    def __init__(self):
        self.plotter = _Plotter()
        self.plans = 0

    def render_plan(self):
        self.plans += 1


def test_inside_one_redraw_the_views_are_drawn_once_at_the_end():
    w = _Window()
    with one_redraw(w):
        w.plotter.render()
        w.render_plan()
        w.plotter.render()
        assert (w.plotter.renders, w.plans) == (0, 0)
    assert (w.plotter.renders, w.plans) == (1, 1)
    w.plotter.render()  # afterwards each call draws straight away again
    w.render_plan()
    assert (w.plotter.renders, w.plans) == (2, 2)


def test_a_block_inside_another_leaves_the_drawing_to_the_outer_one():
    w = _Window()
    with one_redraw(w):
        with one_redraw(w):
            w.plotter.render()
        assert w.plotter.renders == 0
        w.plotter.render()
    assert w.plotter.renders == 1


def test_nothing_to_draw_draws_nothing():
    w = _Window()
    with one_redraw(w):
        pass
    assert (w.plotter.renders, w.plans) == (0, 0)


def test_a_failing_edit_still_draws_and_puts_drawing_back():
    w = _Window()
    with pytest.raises(ValueError):
        with one_redraw(w):
            w.plotter.render()
            raise ValueError("bad value")
    assert w.plotter.renders == 1
    w.plotter.render()
    assert w.plotter.renders == 2


def test_the_window_starts_without_scipy_or_all_of_vtk():
    code = ("import sys, postterra_sketchmapper.gui; "
            "print(sorted(m for m in ('scipy', 'contourpy', 'vtk') if m in sys.modules))")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "[]", "these load only when a scan is processed"


def test_the_material_presets_are_made_without_scipy():
    # the tray draws a thumbnail of every preset when the window opens: scipy alone would add about 20 MB
    code = ("import sys, postterra_sketchmapper.texturing as t; [t.preset_texture(n) for n in t.PRESETS]; "
            "print('scipy' in sys.modules)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    assert out.stdout.strip().splitlines()[-1] == "False"


def _surface(v, f, uv=None, image=None):
    from postterra_sketchmapper.export import SceneObject

    return SceneObject("s", np.asarray(v, float), np.asarray(f, np.int64), uv=uv, image=image)


def test_the_same_surface_in_new_arrays_has_the_same_digest():
    from postterra_sketchmapper.ui.redraw import piece_digest

    v, f = [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]
    assert piece_digest(_surface(v, f)) == piece_digest(_surface(list(v), list(f)))
    assert len(piece_digest(_surface(v, f))) == 16


def test_a_moved_point_another_triangle_or_a_picture_changes_the_digest():
    from postterra_sketchmapper.ui.redraw import piece_digest

    v, f = [[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]
    base = piece_digest(_surface(v, f))
    assert piece_digest(_surface([[0, 0, 0], [1, 0, 0], [0, 1, 1e-9]], f)) != base
    assert piece_digest(_surface(v, [[0, 2, 1]])) != base
    uv, img = np.zeros((3, 2)), np.zeros((2, 2, 3), np.uint8)
    assert piece_digest(_surface(v, f, uv, img)) != base  # drawn with texture coordinates
    assert piece_digest(_surface(v, f, uv)) == base  # (without a picture they are not drawn)
    assert piece_digest(_surface(v, f, uv + 0.5, img)) != piece_digest(_surface(v, f, uv, img))
