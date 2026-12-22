"""An unpainted roof hides the painted walls under it from far away too (the owner's video of 22 December: a red roof
over stone walls, seen from 40 m the walls, the windows and the air conditioner showed through it). The plain roof was
drawn "a hair" behind the paint, and that hair was half a metre and more from afar (depth_order.py)."""
import numpy as np
import pytest
from shapely.geometry import box

from test_erase_edges import win  # noqa: F401
from test_shared_wall_paint import ORANGE

import pyvista as pv


@pytest.fixture
def actors(win):  # noqa: F811
    prj = win.project
    b = prj.add_building(box(0, 0, 14, 9), 5.0)
    win._after_model_change()
    prj.set_surface_texture("walls", np.full((8, 8, 3), ORANGE, np.uint8), 1, 1, "Stone", building_ids=[b.id])
    win.render_model()
    return win.model_actors


@pytest.mark.parametrize("dist, near", [(15, .5), (40, .5), (80, .5), (40, .05), (80, .05)])
def test_walls_do_not_show_through_a_plain_roof(actors, dist, near):
    """The far wall is a hand's breadth behind these places on the roof."""
    pl = pv.Plotter(off_screen=True, window_size=(900, 700))
    pl.set_background("black")
    try:
        for a in actors:
            pl.renderer.AddActor(a)
        pl.camera_position = [(7, 4.5 - dist * .75, 5 + dist * .66), (7, 4.5, 5), (0, 0, 1)]
        pl.camera.clipping_range = (near, 600.0)
        pl.render()
        im = pl.screenshot(return_img=True).astype(int)
        seen = []
        for x in np.linspace(1, 13, 25):
            pl.renderer.SetWorldPoint(x, 8.8, 5.0, 1.0)
            pl.renderer.WorldToDisplay()
            u, v, _ = pl.renderer.GetDisplayPoint()
            seen.append(im[699 - int(v), int(u)])
    finally:
        for a in actors:
            pl.renderer.RemoveActor(a)
        pl.close()
    seen = np.array(seen)
    assert seen.max(axis=1).min() > 60  # the roof is there
    assert not (seen[:, 0] - seen[:, 2] > 60).any()  # and no wall through it
